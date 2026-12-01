"""Optimized Inkling-2-Loop target model with custom Metal kernels and mx.compile."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx

from inkling_mlx.kernels.attention import inkling_flash_attn, inkling_flash_attn_prefill
from inkling_mlx.kernels.glue import (
    fused_block_mix,
    fused_clip_l2,
    fused_control_apply,
    fused_control_pair_norm,
    fused_control_prefill,
    fused_shortconv_l4,
    fused_shortconv_l4_prefill,
)
from inkling_mlx.kernels.moe import _get_kernels as _get_moe_kernels
from inkling_mlx.kernels.moe import inkling_moe_fused
from inkling_mlx.kernels.moe_prefill import inkling_moe_prefill


@dataclass
class QuantTensor:
    weight: mx.array
    scales: mx.array
    biases: mx.array
    bits: int
    group_size: int = 64

    def matmul(self, x: mx.array) -> mx.array:
        xh = x.astype(mx.float16) if x.dtype != mx.float16 else x
        return mx.quantized_matmul(
            xh,
            self.weight,
            scales=self.scales,
            biases=self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
        ).astype(mx.float32)

    def embed(self, token_ids: mx.array) -> mx.array:
        return mx.dequantize(
            self.weight[token_ids],
            scales=self.scales[token_ids],
            biases=self.biases[token_ids],
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
        ).astype(mx.float32)


def _rms_norm(x: mx.array, weight: mx.array | None, eps: float = 1e-6) -> mx.array:
    xf = x.astype(mx.float32) if x.dtype != mx.float32 else x
    return mx.fast.rms_norm(xf, weight, eps)


class Inkling2Cache:
    """Pre-allocated static-bucket KV + ShortConv state cache across 48 layer visits."""

    @staticmethod
    def layout(cfg: dict[str, Any]) -> tuple[int, list[bool], int]:
        """Return (n_visits, is_swa_visit flags, n_phys) for a model config."""
        n_phys = int(cfg["block_count"])
        loop_start = int(cfg["loop_start"])
        loop_end = int(cfg["loop_end"])
        loop_count = int(cfg["loop_count"])
        n_visits = n_phys + (loop_count - 1) * (loop_end - loop_start)
        swa_pattern = [bool(x) for x in cfg["sliding_window_pattern"]]
        is_swa_visit = [
            swa_pattern[il if il < n_phys else loop_start + (il - n_phys) % (loop_end - loop_start)]
            for il in range(n_visits)
        ]
        return n_visits, is_swa_visit, n_phys

    @staticmethod
    def kv_bytes_per_token(cfg: dict[str, Any]) -> int:
        """FP16 K+V bytes stored per token by the full-attention layer visits."""
        n_visits, is_swa_visit, _ = Inkling2Cache.layout(cfg)
        n_full = sum(1 for il in range(n_visits) if not is_swa_visit[il])
        n_head_kv = int(cfg["head_count_kv"][0])
        head_dim = int(cfg["key_length"])
        return n_full * n_head_kv * head_dim * 2 * 2

    def __init__(self, cfg: dict[str, Any], max_ctx: int = 32768, init_full_cap: int = 512):
        self.n_phys = int(cfg["block_count"])
        self.loop_start = int(cfg["loop_start"])
        self.loop_end = int(cfg["loop_end"])
        self.loop_count = int(cfg["loop_count"])
        self.n_visits = self.n_phys + (self.loop_count - 1) * (self.loop_end - self.loop_start)

        self.swa_pattern = [bool(x) for x in cfg["sliding_window_pattern"]]
        self.n_swa = int(cfg["sliding_window"])
        self.n_head_kv = int(cfg["head_count_kv"][0])
        self.head_dim = int(cfg["key_length"])
        self.n_embd = int(cfg["embedding_length"])
        self.max_ctx = max_ctx

        # SWA ring capacity: 1024 + 128 margin so verify rollback never overwrites active window
        self.swa_cap = self.n_swa + 128
        self.init_full_cap = min(init_full_cap, max_ctx)
        self.full_cap = self.init_full_cap
        self.offset = 0

        self.is_swa_visit = [self.swa_pattern[self.phys_layer(il)] for il in range(self.n_visits)]
        self.swa_visits = [il for il in range(self.n_visits) if self.is_swa_visit[il]]
        self.full_visits = [il for il in range(self.n_visits) if not self.is_swa_visit[il]]

        self.k_cache: list[mx.array] = []
        self.v_cache: list[mx.array] = []
        self.swa_pos = mx.full((self.swa_cap,), -1, dtype=mx.int32)
        self.full_pos = mx.arange(self.full_cap, dtype=mx.int32)

        self.conv_k: list[mx.array] = []
        self.conv_v: list[mx.array] = []
        self.conv_attn: list[mx.array] = []
        self.conv_ffn: list[mx.array] = []
        self.reset()

    def phys_layer(self, visit_idx: int) -> int:
        if visit_idx < self.n_phys:
            return visit_idx
        return self.loop_start + (visit_idx - self.n_phys) % (self.loop_end - self.loop_start)

    def reset(self) -> None:
        shrank = self.full_cap > self.init_full_cap
        self.offset = 0
        self.full_cap = self.init_full_cap
        if hasattr(self, "_verify_conv"):
            del self._verify_conv
        self.swa_pos = mx.full((self.swa_cap,), -1, dtype=mx.int32)
        self.full_pos = mx.arange(self.full_cap, dtype=mx.int32)
        self.k_cache = []
        self.v_cache = []
        for il in range(self.n_visits):
            cap = self.swa_cap if self.is_swa_visit[il] else self.full_cap
            self.k_cache.append(mx.zeros((self.n_head_kv, cap, self.head_dim), dtype=mx.float16))
            self.v_cache.append(mx.zeros((self.n_head_kv, cap, self.head_dim), dtype=mx.float16))

        n_gqa = self.n_head_kv * self.head_dim
        self.conv_k = [mx.zeros((3, n_gqa), dtype=mx.float32) for _ in range(self.n_visits)]
        self.conv_v = [mx.zeros((3, n_gqa), dtype=mx.float32) for _ in range(self.n_visits)]
        self.conv_attn = [
            mx.zeros((3, self.n_embd), dtype=mx.float32) for _ in range(self.n_visits)
        ]
        self.conv_ffn = [mx.zeros((3, self.n_embd), dtype=mx.float32) for _ in range(self.n_visits)]
        if shrank:
            mx.clear_cache()

    def reserve_full(self, cap: int) -> None:
        """Allocate full-attention KV at `cap` in one step.

        Unlike ensure_full_capacity(), this never holds an old and a new buffer of
        comparable size at the same time, so startup memory stays flat.
        """
        if cap <= self.full_cap:
            return
        self.full_cap = cap
        self.full_pos = mx.arange(cap, dtype=mx.int32)
        for il in self.full_visits:
            self.k_cache[il] = mx.zeros((self.n_head_kv, cap, self.head_dim), dtype=mx.float16)
            self.v_cache[il] = mx.zeros((self.n_head_kv, cap, self.head_dim), dtype=mx.float16)
        mx.eval(*self.k_cache, *self.v_cache, self.full_pos)
        mx.clear_cache()

    def ensure_full_capacity(self, needed: int) -> None:
        if needed <= self.full_cap:
            return
        new_cap = self.full_cap
        while new_cap < needed:
            new_cap = min(new_cap * 2, max(needed, self.max_ctx))
        pad_len = new_cap - self.full_cap
        for il in self.full_visits:
            pk = mx.zeros((self.n_head_kv, pad_len, self.head_dim), dtype=mx.float16)
            pv = mx.zeros((self.n_head_kv, pad_len, self.head_dim), dtype=mx.float16)
            self.k_cache[il] = mx.concatenate([self.k_cache[il], pk], axis=1)
            self.v_cache[il] = mx.concatenate([self.v_cache[il], pv], axis=1)
        self.full_cap = new_cap
        self.full_pos = mx.arange(new_cap, dtype=mx.int32)
        # Materialize now and drop the pre-growth buffers, so the transient spike
        # stays at one old step instead of old + new for every layer at once.
        mx.eval(*self.k_cache, *self.v_cache, self.full_pos)
        mx.clear_cache()

    def rollback(self, new_offset: int) -> None:
        self.offset = new_offset


class Inkling2LoopModel:
    """Fast Inkling-2-Loop model using fused Metal kernels and mx.compile."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self.cfg = json.loads((self.model_dir / "config.json").read_text())

        qcfg = self.cfg["quantization"]
        self.group_size = int(qcfg["group_size"])
        self.moe_bits = int(qcfg["moe_bits"])
        self.attn_bits = int(qcfg["attn_bits"])
        self.embed_bits = int(qcfg["embed_bits"])

        self.n_phys = int(self.cfg["block_count"])
        self.n_embd = int(self.cfg["embedding_length"])
        self.n_head = int(self.cfg["head_count"][0])
        self.n_head_kv = int(self.cfg["head_count_kv"][0])
        self.head_dim = int(self.cfg["key_length"])
        self.rms_eps = float(self.cfg["rms_norm_eps"])
        self.n_expert = int(self.cfg["expert_count"])
        self.top_k = int(self.cfg["expert_used_count"])
        self.exp_w_scale = float(self.cfg["expert_weights_scale"])
        self.situ_beta = float(self.cfg["situ_beta"])
        self.situ_lb = float(self.cfg["situ_linear_beta"])
        self.block_size = int(self.cfg["attn_res_block_size"])
        self.softcap = float(self.cfg["final_logit_softcapping"])
        self.n_rel = int(self.cfg["relative_length"])
        self.n_rel_extent = int(self.cfg["relative_extent"])
        self.qk_clip = float(self.cfg["qk_clip"])
        self.rel_clip = float(self.cfg["relative_clip"])
        self.log_floor = float(self.cfg["log_scale_floor"])
        self.log_alpha = float(self.cfg["log_scale_alpha"])
        self.n_swa = int(self.cfg["sliding_window"])
        self.swa_pattern = [bool(x) for x in self.cfg["sliding_window_pattern"]]
        self.loop_start = int(self.cfg["loop_start"])
        self.loop_end = int(self.cfg["loop_end"])
        self.loop_count = int(self.cfg["loop_count"])
        self.n_visits = self.n_phys + (self.loop_count - 1) * (self.loop_end - self.loop_start)

        self._compiled_steps: dict[tuple[int, int, tuple[int, ...] | None, bool], Callable] = {}
        self._load_weights()

    def _load_weights(self) -> None:
        index = json.loads((self.model_dir / "model.safetensors.index.json").read_text())
        raw: dict[str, mx.array] = {}
        for shard_name in sorted(set(index["weight_map"].values())):
            raw.update(mx.load(str(self.model_dir / shard_name)))

        def q(prefix: str, bits: int) -> QuantTensor:
            return QuantTensor(
                weight=raw[f"{prefix}.weight"],
                scales=raw[f"{prefix}.scales"],
                biases=raw[f"{prefix}.biases"],
                bits=bits,
                group_size=self.group_size,
            )

        def q_concat(prefixes: list[str], bits: int) -> QuantTensor:
            qts = [q(pr, bits) for pr in prefixes]
            return QuantTensor(
                weight=mx.concatenate([t.weight for t in qts], axis=0),
                scales=mx.concatenate([t.scales for t in qts], axis=0),
                biases=mx.concatenate([t.biases for t in qts], axis=0),
                bits=bits,
                group_size=self.group_size,
            )

        self.token_embd = q("token_embd", self.embed_bits)
        self.output = q("output", self.embed_bits)
        self.token_embd_norm = raw["token_embd_norm.weight"].astype(mx.float32)
        self.output_norm = raw["output_norm.weight"].astype(mx.float32)
        self.output_res_query = raw["output_res_query.weight"].astype(mx.float32)

        self.layers: list[dict[str, Any]] = []
        for i in range(self.n_phys):
            p = f"blk.{i}"
            is_swa = self.swa_pattern[i]
            in_loop = self.loop_start <= i < self.loop_end
            ld: dict[str, Any] = {
                "is_swa": is_swa,
                "wo": q(f"{p}.attn_output", self.attn_bits),
                "attn_q_clip": raw[f"{p}.attn_q_clip.weight"].astype(mx.float32),
                "attn_rel_clip": raw[f"{p}.attn_rel_clip.weight"].astype(mx.float32),
                "attn_rel_bias_pad": mx.pad(
                    raw[f"{p}.attn_rel_bias.weight"].astype(mx.float32),
                    [(0, 1), (0, 0)],
                ),
                "attn_rel_bias_h16": raw[f"{p}.attn_rel_bias.weight"].astype(mx.float16),
                "attn_sink_proj_T": raw[f"{p}.attn_sink_proj.weight"].astype(mx.float32).T,
                "attn_k_conv": raw[f"{p}.attn_k_conv.weight"].astype(mx.float32),
                "attn_v_conv": raw[f"{p}.attn_v_conv.weight"].astype(mx.float32),
                "attn_post_conv": raw[f"{p}.attn_post_conv.weight"].astype(mx.float32),
                "ffn_post_conv": raw[f"{p}.ffn_post_conv.weight"].astype(mx.float32),
                "ffn_res_query": raw[f"{p}.ffn_res_query.weight"].astype(mx.float32),
                "ffn_norm": raw[f"{p}.ffn_norm.weight"].astype(mx.float32),
                "ffn_gate_inp_T": raw[f"{p}.ffn_gate_inp.weight"].astype(mx.float32).T,
                "exp_probs_b": raw[f"{p}.exp_probs_b.bias"].astype(mx.float32),
                "ffn_gate_up_exps": q(f"{p}.ffn_gate_up_exps", self.moe_bits),
                "ffn_down_exps": q(f"{p}.ffn_down_exps", self.moe_bits),
            }
            if is_swa and not in_loop:
                ld["wqkvgr"] = q_concat(
                    [
                        f"{p}.attn_q",
                        f"{p}.attn_k",
                        f"{p}.attn_v",
                        f"{p}.attn_gate",
                        f"{p}.attn_rel",
                    ],
                    self.attn_bits,
                )
            else:
                ld["wk"] = q(f"{p}.attn_k", self.attn_bits)
                ld["wv"] = q(f"{p}.attn_v", self.attn_bits)
                ld["wqgr"] = q_concat(
                    [f"{p}.attn_q", f"{p}.attn_gate", f"{p}.attn_rel"], self.attn_bits
                )
            if is_swa:
                ld["attn_norm"] = raw[f"{p}.attn_norm.weight"].astype(mx.float32)
            else:
                ld["attn_q_inp_norm"] = raw[f"{p}.attn_q_inp_norm.weight"].astype(mx.float32)
                ld["attn_k_inp_norm"] = raw[f"{p}.attn_k_inp_norm.weight"].astype(mx.float32)
                ld["attn_v_inp_norm"] = raw[f"{p}.attn_v_inp_norm.weight"].astype(mx.float32)
                ld["attn_k_conv_proj_T"] = raw[f"{p}.attn_k_conv_proj.weight"].astype(mx.float32).T
                ld["attn_v_conv_proj_T"] = raw[f"{p}.attn_v_conv_proj.weight"].astype(mx.float32).T

            if i > 0:
                arq = raw[f"{p}.attn_res_query.weight"].astype(mx.float32)
                if arq.ndim == 1:
                    arq = arq[None, :]
                ld["attn_res_query"] = arq
            else:
                ld["attn_res_query"] = None

            if self.loop_start <= i < self.loop_end:
                ld["loop_msg_query"] = raw[f"{p}.loop_msg_query.weight"].astype(mx.float32)
                ctrls = []
                for name in ("q", "k", "v", "ffn"):
                    wd_t = raw[f"{p}.loop_{name}_ctrl_down.weight"].astype(mx.float32).T
                    wg_t = raw[f"{p}.loop_{name}_ctrl_gain.weight"].astype(mx.float32).T
                    wf_t = raw[f"{p}.loop_{name}_ctrl_forget.weight"].astype(mx.float32).T
                    wd_h16 = wd_t.astype(mx.float16)
                    wgf_h16 = mx.concatenate([wg_t, wf_t], axis=1).astype(mx.float16)
                    ctrls.append((wd_t, wg_t, wf_t, wd_h16, wgf_h16))
                ld["loop_ctrls"] = ctrls
            self.layers.append(ld)
        # Materialize all weights before any mx.compile so compiled graphs share leaf buffers
        to_eval: list[mx.array] = [
            self.token_embd.weight,
            self.token_embd.scales,
            self.token_embd.biases,
            self.output.weight,
            self.output.scales,
            self.output.biases,
            self.token_embd_norm,
            self.output_norm,
            self.output_res_query,
        ]
        for ld in self.layers:
            for v in ld.values():
                if isinstance(v, mx.array):
                    to_eval.append(v)
                elif isinstance(v, QuantTensor):
                    to_eval.extend([v.weight, v.scales, v.biases])
                elif isinstance(v, list):
                    for tup in v:
                        to_eval.extend(tup)
        raw.clear()
        mx.eval(*to_eval)

    def _mix(self, block_norms: list[mx.array], cur: mx.array, query: mx.array) -> mx.array:
        if query.ndim == 1:
            query = query[None, :]
        if block_norms and cur.shape[0] >= 16:
            return fused_block_mix(block_norms, cur, query)
        cur_norm = _rms_norm(cur, None, 1e-6)
        if block_norms:
            states = mx.stack(block_norms + [cur_norm], axis=1)  # [T, S, D]
        else:
            return mx.broadcast_to(
                cur_norm[:, None, :], (cur.shape[0], query.shape[0], self.n_embd)
            )
        scores = mx.matmul(query[None, :, :], states.transpose(0, 2, 1)) * (
            1.0 / math.sqrt(self.n_embd)
        )
        probs = mx.softmax(scores, axis=-1)
        return mx.matmul(probs, states)

    def _control(
        self,
        cur: mx.array,
        message: mx.array,
        ctrl_weights: tuple[mx.array, mx.array, mx.array, mx.array, mx.array],
    ) -> mx.array:
        wd_t, wg_t, wf_t, wd_h16, wgf_h16 = ctrl_weights
        if cur.shape[0] >= 16:
            return fused_control_prefill(cur, message, wd_h16, wgf_h16)
        gate_in = fused_control_pair_norm(cur, message)
        gate = gate_in @ wd_t
        return fused_control_apply(cur, message, gate @ wg_t, gate @ wf_t)

    def _run_layer_functional(
        self,
        visit_idx: int,
        phys_idx: int,
        cur: mx.array,
        block_norms: list[mx.array],
        k_buf: mx.array,
        v_buf: mx.array,
        k_pos: mx.array,
        swa_slots: mx.array,
        full_slots: mx.array,
        n_kv_scan_swa: mx.array,
        n_kv_scan_full: mx.array,
        hk: mx.array,
        hv: mx.array,
        ha: mx.array,
        hf: mx.array,
        tau: mx.array,
        q_pos: mx.array,
        messages: mx.array | None = None,
        prefill_conv: bool = False,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
        ld = self.layers[phys_idx]
        is_swa = ld["is_swa"]
        t_len = cur.shape[0]
        sconv = fused_shortconv_l4_prefill if (prefill_conv and t_len >= 16) else fused_shortconv_l4
        inp_sa = cur

        if ld["attn_res_query"] is not None:
            mixed = self._mix(block_norms, cur, ld["attn_res_query"])
            if is_swa:
                inputs = [mixed[:, 0, :], mixed[:, 0, :], mixed[:, 0, :]]
            else:
                inputs = [mixed[:, 0, :], mixed[:, 1, :], mixed[:, 2, :]]
        else:
            inputs = [cur, cur, cur]

        if messages is not None:
            ctrls = ld["loop_ctrls"]
            inputs = [self._control(inputs[j], messages[:, j, :], ctrls[j]) for j in range(3)]

        if is_swa and messages is not None:
            an = ld["attn_norm"]
            inputs = [_rms_norm(inputs[j], an, self.rms_eps) for j in range(3)]
        elif is_swa:
            n0 = _rms_norm(inputs[0], ld["attn_norm"], self.rms_eps)
            inputs = [n0, n0, n0]
        else:
            inputs = [
                _rms_norm(inputs[0], ld["attn_q_inp_norm"], self.rms_eps),
                _rms_norm(inputs[1], ld["attn_k_inp_norm"], self.rms_eps),
                _rms_norm(inputs[2], ld["attn_v_inp_norm"], self.rms_eps),
            ]

        if "wqkvgr" in ld:
            qkvgr = ld["wqkvgr"].matmul(inputs[0])
            q_cur = qkvgr[:, :3072]
            k_proj = qkvgr[:, 3072:4096]
            v_proj = qkvgr[:, 4096:5120]
            gate_in = qkvgr[:, 5120:8192]
            r_cur = qkvgr[:, 8192:]
        else:
            qgr = ld["wqgr"].matmul(inputs[0])
            q_cur = qgr[:, :3072]
            gate_in = qgr[:, 3072:6144]
            r_cur = qgr[:, 6144:]
            k_proj = ld["wk"].matmul(inputs[1])
            v_proj = ld["wv"].matmul(inputs[2])

        k_dyn = (
            None
            if is_swa
            else (inputs[1] @ ld["attn_k_conv_proj_T"]).reshape(t_len, self.n_head_kv, 4)
        )
        k_cur, xfk = sconv(k_proj, hk, ld["attn_k_conv"], k_dyn)

        v_dyn = (
            None
            if is_swa
            else (inputs[2] @ ld["attn_v_conv_proj_T"]).reshape(t_len, self.n_head_kv, 4)
        )
        v_cur, xfv = sconv(v_proj, hv, ld["attn_v_conv"], v_dyn)

        q_cur = fused_clip_l2(
            q_cur.reshape(t_len, self.n_head, self.head_dim), ld["attn_q_clip"], self.qk_clip
        )
        k_cur = fused_clip_l2(
            k_cur.reshape(t_len, self.n_head_kv, self.head_dim), None, self.qk_clip
        )
        v_cur = _rms_norm(v_cur.reshape(t_len, self.n_head_kv, self.head_dim), None, self.rms_eps)
        r_cur = fused_clip_l2(
            r_cur.reshape(t_len, self.n_head, self.n_rel), ld["attn_rel_clip"], self.rel_clip
        )

        if not is_swa:
            q_cur = q_cur * tau
            r_cur = r_cur * tau

        sinks = inputs[0] @ ld["attn_sink_proj_T"]

        # Update KV buffer
        slots = swa_slots if is_swa else full_slots
        k_buf[:, slots, :] = k_cur.transpose(1, 0, 2).astype(mx.float16)
        v_buf[:, slots, :] = v_cur.transpose(1, 0, 2).astype(mx.float16)

        extent = self.n_swa if is_swa else self.n_rel_extent
        n_scan = n_kv_scan_swa if is_swa else n_kv_scan_full
        if t_len >= 16:
            attn_out = inkling_flash_attn_prefill(
                q_cur,
                k_buf,
                v_buf,
                k_pos,
                q_pos,
                r_cur,
                ld["attn_rel_bias_h16"],
                sinks,
                n_scan,
                extent,
                is_swa,
            ).reshape(t_len, self.n_head * self.head_dim)
        else:
            bias_table = mx.matmul(r_cur, ld["attn_rel_bias_pad"].T) - sinks[:, :, None]
            attn_out = inkling_flash_attn(
                q_cur, k_buf, v_buf, k_pos, q_pos, bias_table, n_scan, extent, is_swa, n_splits=8
            ).reshape(t_len, self.n_head * self.head_dim)

        gate = mx.sigmoid(gate_in)
        attn_out = ld["wo"].matmul(attn_out * gate)
        attn_out, xfa = sconv(attn_out, ha, ld["attn_post_conv"], None)

        if phys_idx % self.block_size == 0:
            block_norms.append(_rms_norm(inp_sa, None, 1e-6))
            cur = attn_out
        else:
            cur = inp_sa + attn_out

        ffn_inp = cur

        cur = self._mix(block_norms, cur, ld["ffn_res_query"])[:, 0, :]
        if messages is not None:
            cur = self._control(cur, messages[:, 3, :], ld["loop_ctrls"][3])
        cur_norm = _rms_norm(cur, ld["ffn_norm"], self.rms_eps)

        router_logits = cur_norm @ ld["ffn_gate_inp_T"]
        probs_moe = mx.sigmoid(router_logits)
        sel_probs = probs_moe + ld["exp_probs_b"][None, :]
        top_idx = mx.argpartition(-sel_probs, kth=self.top_k - 1, axis=-1)[:, : self.top_k]
        top_w = mx.take_along_axis(probs_moe, top_idx, axis=-1)
        top_w = (top_w / (mx.sum(top_w, axis=-1, keepdims=True) + 1e-20)) * self.exp_w_scale

        gu = ld["ffn_gate_up_exps"]
        dn = ld["ffn_down_exps"]
        if t_len <= 8:
            moe_out = inkling_moe_fused(
                cur_norm,
                top_idx,
                top_w,
                gu.weight,
                gu.scales,
                gu.biases,
                dn.weight,
                dn.scales,
                dn.biases,
                bits=self.moe_bits,
                group_size=self.group_size,
            )
        elif t_len >= 128 and self.moe_bits in (3, 4) and self.group_size == 64:
            moe_out = inkling_moe_prefill(
                cur_norm,
                top_idx,
                top_w,
                gu.weight,
                gu.scales,
                gu.biases,
                dn.weight,
                dn.scales,
                dn.biases,
                bits=self.moe_bits,
            )
        elif t_len >= 128:
            # Fallback sorted tiled gather_qmm prefill path
            flat_idx = top_idx.reshape(-1)
            order = mx.argsort(flat_idx)
            s_idx = flat_idx[order]
            tok_idx = order // self.top_k
            h = mx.gather_qmm(
                cur_norm[:, None, :].astype(mx.float16),
                gu.weight,
                scales=gu.scales,
                biases=gu.biases,
                lhs_indices=tok_idx,
                rhs_indices=s_idx,
                transpose=True,
                group_size=self.group_size,
                bits=self.moe_bits,
                mode="affine",
                sorted_indices=True,
            )
            situ_k, wsum_k = _get_moe_kernels()
            (act,) = situ_k(
                inputs=[h],
                grid=(t_len * self.top_k * 1152, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(t_len * self.top_k, 1, 1152)],
                output_dtypes=[mx.float16],
            )
            y = mx.gather_qmm(
                act,
                dn.weight,
                scales=dn.scales,
                biases=dn.biases,
                rhs_indices=s_idx,
                transpose=True,
                group_size=self.group_size,
                bits=self.moe_bits,
                mode="affine",
                sorted_indices=True,
            )[:, 0, :]
            inv = mx.argsort(order)
            y_unsorted = y[inv].reshape(t_len, self.top_k, 2304)
            (moe_out,) = wsum_k(
                inputs=[y_unsorted, top_w],
                grid=(t_len * 2304, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(t_len, 2304)],
                output_dtypes=[mx.float32],
            )
        else:
            # Small-T eager fallback (9 <= T < 32)
            h = mx.gather_qmm(
                cur_norm[:, None, None, :].astype(mx.float16),
                gu.weight,
                scales=gu.scales,
                biases=gu.biases,
                rhs_indices=top_idx,
                transpose=True,
                group_size=self.group_size,
                bits=self.moe_bits,
                mode="affine",
            )[:, :, 0, :].astype(mx.float32)
            g, u = mx.split(h, 2, axis=-1)
            act = (
                (self.situ_beta * mx.tanh(g / self.situ_beta))
                * mx.sigmoid(g)
                * (self.situ_lb * mx.tanh(u / self.situ_lb))
            )
            y = mx.gather_qmm(
                act[:, :, None, :].astype(mx.float16),
                dn.weight,
                scales=dn.scales,
                biases=dn.biases,
                rhs_indices=top_idx,
                transpose=True,
                group_size=self.group_size,
                bits=self.moe_bits,
                mode="affine",
            )[:, :, 0, :].astype(mx.float32)
            moe_out = mx.sum(y * top_w[:, :, None], axis=1)

        ffn_out, xff = sconv(moe_out, hf, ld["ffn_post_conv"], None)
        return ffn_inp + ffn_out, k_buf, v_buf, xfk, xfv, xfa, xff

    def _forward_core(
        self,
        tokens: mx.array,
        start_pos_arr: mx.array,
        swa_pos: mx.array,
        full_pos: mx.array,
        k_list: list[mx.array],
        v_list: list[mx.array],
        hk_list: list[mx.array],
        hv_list: list[mx.array],
        ha_list: list[mx.array],
        hf_list: list[mx.array],
        extract_layers: tuple[int, ...] | None,
        return_all_logits: bool,
        slice_conv_tail: bool,
    ):
        t_len = tokens.shape[0]
        t_range = mx.arange(0, t_len, dtype=mx.int32)
        q_pos = start_pos_arr + t_range
        swa_slots = q_pos % (self.n_swa + 128)
        full_slots = q_pos
        n_kv_scan_swa = mx.minimum(start_pos_arr + t_len, self.n_swa + 128)
        n_kv_scan_full = start_pos_arr + t_len

        swa_pos = swa_pos + 0  # copy view for functional scatter
        swa_pos[swa_slots] = q_pos

        tau = (
            1.0
            + self.log_alpha
            * mx.log(mx.maximum((q_pos.astype(mx.float32) + 1.0) / self.log_floor, 1.0))
        )[:, None, None]

        cur = _rms_norm(self.token_embd.embed(tokens), self.token_embd_norm, self.rms_eps)

        extract_set = set(extract_layers) if extract_layers else set()
        extracted_map: dict[int, mx.array] = {}
        block_norms: list[mx.array] = []
        visit = 0

        new_k = list(k_list)
        new_v = list(v_list)
        new_hk = list(hk_list)
        new_hv = list(hv_list)
        new_ha = list(ha_list)
        new_hf = list(hf_list)

        def run_one(il: int, ip: int, cur_in: mx.array, msgs: mx.array | None = None) -> mx.array:
            is_swa = self.swa_pattern[ip]
            kp = swa_pos if is_swa else full_pos
            use_pf_conv = slice_conv_tail and t_len >= 16
            cur_out, kb, vb, xfk, xfv, xfa, xff = self._run_layer_functional(
                il,
                ip,
                cur_in,
                block_norms,
                new_k[il],
                new_v[il],
                kp,
                swa_slots,
                full_slots,
                n_kv_scan_swa,
                n_kv_scan_full,
                new_hk[il],
                new_hv[il],
                new_ha[il],
                new_hf[il],
                tau,
                q_pos,
                msgs,
                prefill_conv=use_pf_conv,
            )
            new_k[il] = kb
            new_v[il] = vb
            if slice_conv_tail and not use_pf_conv:
                new_hk[il] = xfk[-3:]
                new_hv[il] = xfv[-3:]
                new_ha[il] = xfa[-3:]
                new_hf[il] = xff[-3:]
            else:
                new_hk[il] = xfk
                new_hv[il] = xfv
                new_ha[il] = xfa
                new_hf[il] = xff
            return cur_out

        # Prelude: 0 .. loop_start - 1
        for il in range(self.loop_start):
            if visit in extract_set:
                extracted_map[visit] = cur
            visit += 1
            cur = run_one(il, il, cur)

        # Looped core
        prelude = cur
        prelude_blocks = list(block_norms)
        for p_idx in range(self.loop_count):
            bank_norms: list[mx.array] = []
            bank_out: mx.array | None = None
            if p_idx > 0:
                bank_norms = block_norms[len(prelude_blocks) + 1 :]
                bank_out = cur
                cur = prelude
                block_norms = list(prelude_blocks)
            for ip in range(self.loop_start, self.loop_end):
                il = (
                    ip
                    if p_idx == 0
                    else self.n_phys
                    + (p_idx - 1) * (self.loop_end - self.loop_start)
                    + (ip - self.loop_start)
                )
                if visit in extract_set:
                    extracted_map[visit] = cur
                visit += 1
                if p_idx == 0:
                    cur = run_one(il, ip, cur)
                else:
                    assert bank_out is not None
                    msg = self._mix(bank_norms, bank_out, self.layers[ip]["loop_msg_query"])
                    cur = run_one(il, ip, cur, msg)

        # Postlude
        for ip in range(self.loop_end, self.n_phys):
            if visit in extract_set:
                extracted_map[visit] = cur
            visit += 1
            cur = run_one(ip, ip, cur)

        cur = self._mix(block_norms, cur, self.output_res_query)[:, 0, :]
        cur = _rms_norm(cur, self.output_norm, self.rms_eps)
        if self.n_visits in extract_set:
            extracted_map[self.n_visits] = cur

        logits_in = cur if return_all_logits else cur[-1:]
        logits = self.output.matmul(logits_in)
        if self.softcap != 0.0:
            logits = self.softcap * mx.tanh(logits / self.softcap)

        if extract_layers:
            extracted = mx.concatenate([extracted_map[idx] for idx in extract_layers], axis=-1)
        else:
            extracted = mx.zeros((1, 1), dtype=mx.float32)

        return (logits, extracted, swa_pos, *new_k, *new_v, *new_hk, *new_hv, *new_ha, *new_hf)

    def _get_compiled(
        self,
        t_len: int,
        full_cap: int,
        extract_layers: tuple[int, ...] | None,
        return_all_logits: bool,
        slice_conv_tail: bool,
    ) -> Callable:
        key = (t_len, full_cap, extract_layers, return_all_logits, slice_conv_tail)
        fn = self._compiled_steps.get(key)
        if fn is None:
            n = self.n_visits

            @mx.compile
            def compiled_fn(tokens, start_pos_arr, swa_pos, full_pos, *flat_state):
                k_list = list(flat_state[0:n])
                v_list = list(flat_state[n : 2 * n])
                hk_list = list(flat_state[2 * n : 3 * n])
                hv_list = list(flat_state[3 * n : 4 * n])
                ha_list = list(flat_state[4 * n : 5 * n])
                hf_list = list(flat_state[5 * n : 6 * n])
                return self._forward_core(
                    tokens,
                    start_pos_arr,
                    swa_pos,
                    full_pos,
                    k_list,
                    v_list,
                    hk_list,
                    hv_list,
                    ha_list,
                    hf_list,
                    extract_layers,
                    return_all_logits,
                    slice_conv_tail,
                )

            self._compiled_steps[key] = compiled_fn
            fn = compiled_fn
        return fn

    def forward(
        self,
        tokens: mx.array,
        cache: Inkling2Cache,
        extract_layers: tuple[int, ...] | None = None,
        return_all_logits: bool = False,
        keep_verify_conv: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        """Run forward pass.

        When keep_verify_conv=True, returns (logits, extracted) and stores full [3+T, C]
        conv trajectories on cache._verify_conv for rollback slicing via commit_verify().
        """
        t_len = int(tokens.shape[0])
        start_pos = cache.offset
        cache.ensure_full_capacity(start_pos + t_len)
        start_pos_arr = mx.array([start_pos], dtype=mx.int32)
        slice_conv_tail = not keep_verify_conv

        # Compile for fixed decode / verify batch sizes (T <= 8); prefill T > 8 runs eager
        if t_len <= 8:
            fn = self._get_compiled(
                t_len, cache.full_cap, extract_layers, return_all_logits, slice_conv_tail
            )
            out = fn(
                tokens,
                start_pos_arr,
                cache.swa_pos,
                cache.full_pos,
                *cache.k_cache,
                *cache.v_cache,
                *cache.conv_k,
                *cache.conv_v,
                *cache.conv_attn,
                *cache.conv_ffn,
            )
        else:
            out = self._forward_core(
                tokens,
                start_pos_arr,
                cache.swa_pos,
                cache.full_pos,
                cache.k_cache,
                cache.v_cache,
                cache.conv_k,
                cache.conv_v,
                cache.conv_attn,
                cache.conv_ffn,
                extract_layers,
                return_all_logits,
                slice_conv_tail,
            )

        n = self.n_visits
        logits = out[0]
        extracted = out[1] if extract_layers else None
        cache.swa_pos = out[2]
        cache.k_cache = list(out[3 : 3 + n])
        cache.v_cache = list(out[3 + n : 3 + 2 * n])
        hk = list(out[3 + 2 * n : 3 + 3 * n])
        hv = list(out[3 + 3 * n : 3 + 4 * n])
        ha = list(out[3 + 4 * n : 3 + 5 * n])
        hf = list(out[3 + 5 * n : 3 + 6 * n])

        if keep_verify_conv:
            cache._verify_conv = (hk, hv, ha, hf)  # each [3 + T, C]
        else:
            cache.conv_k = hk
            cache.conv_v = hv
            cache.conv_attn = ha
            cache.conv_ffn = hf

        cache.offset = start_pos + t_len
        return logits, extracted

    @staticmethod
    def commit_verify(cache: Inkling2Cache, pos0: int, n_commit: int) -> None:
        """Commit n_commit tokens from a verify batch starting at pos0."""
        hk, hv, ha, hf = cache._verify_conv
        end = n_commit + 3
        for il in range(cache.n_visits):
            cache.conv_k[il] = hk[il][n_commit:end]
            cache.conv_v[il] = hv[il][n_commit:end]
            cache.conv_attn[il] = ha[il][n_commit:end]
            cache.conv_ffn[il] = hf[il][n_commit:end]
        cache.offset = pos0 + n_commit
