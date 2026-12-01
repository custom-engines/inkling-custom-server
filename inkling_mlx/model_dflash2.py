"""Optimized DFlash2 drafter implementation in MLX with fused conv and mx.compile."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx

from inkling_mlx.kernels.dflash2_attn import dflash2_noncausal_attn
from inkling_mlx.kernels.dflash2_conv import fused_dflash2_conv
from inkling_mlx.model_target import Inkling2LoopModel, QuantTensor, _rms_norm


class DFlash2Cache:
    """Fixed-size ring KV cache for DFlash2 (non-causal sliding window 2048)."""

    def __init__(self, cfg: dict[str, Any]):
        self.n_layers = int(cfg["block_count"])
        self.n_head_kv = int(cfg["head_count_kv"])
        self.head_dim = int(cfg["key_length"])
        self.n_swa = int(cfg["sliding_window"])
        self.cap = self.n_swa + 64  # 2112
        self.offset = 0
        self.k_cache: list[mx.array] = []
        self.v_cache: list[mx.array] = []
        self.k_pos: mx.array = mx.full((self.cap,), -1, dtype=mx.int32)
        self.reset()

    def reset(self) -> None:
        self.offset = 0
        self.k_pos = mx.full((self.cap,), -1, dtype=mx.int32)
        self.k_cache = [
            mx.zeros((self.n_head_kv, self.cap, self.head_dim), dtype=mx.float16)
            for _ in range(self.n_layers)
        ]
        self.v_cache = [
            mx.zeros((self.n_head_kv, self.cap, self.head_dim), dtype=mx.float16)
            for _ in range(self.n_layers)
        ]

    def rollback(self, new_offset: int) -> None:
        self.offset = new_offset

    def append_kv(self, layer_idx: int, k_new: mx.array, v_new: mx.array, slots: mx.array) -> None:
        k_h = k_new.transpose(1, 0, 2).astype(mx.float16)
        v_h = v_new.transpose(1, 0, 2).astype(mx.float16)
        self.k_cache[layer_idx][:, slots, :] = k_h
        self.v_cache[layer_idx][:, slots, :] = v_h


class DFlash2Model:
    """Fast DFlash2 drafter with fused conv kernel and compiled draft block."""

    def __init__(self, draft_dir: str | Path, target: Inkling2LoopModel):
        self.draft_dir = Path(draft_dir)
        self.cfg = json.loads((self.draft_dir / "config.json").read_text())
        self.target = target

        qcfg = self.cfg["quantization"]
        self.bits = int(qcfg["bits"])
        self.group_size = int(qcfg["group_size"])

        self.n_layer = int(self.cfg["block_count"])
        self.n_embd = int(self.cfg["embedding_length"])
        self.n_head = int(self.cfg["head_count"])
        self.n_head_kv = int(self.cfg["head_count_kv"])
        self.head_dim = int(self.cfg["key_length"])
        self.rms_eps = float(self.cfg["rms_norm_eps"])
        self.rope_base = float(self.cfg["rope_freq_base"])
        self.block_size = int(self.cfg["block_size"])
        self.conv_kernel = int(self.cfg["conv_kernel_size"])
        self.conv_group = int(self.cfg["conv_group_size"])
        self.n_conv_groups = self.n_embd // self.conv_group
        self.selector_rank = int(self.cfg["selector_rank"])
        self.selector_top_k = int(self.cfg["selector_top_k"])
        self.softcap_post = bool(self.cfg["selector_softcap_after_correction"])
        self.softcap = float(self.cfg["final_logit_softcapping"])
        self.target_layers = tuple(int(x) for x in self.cfg["target_layers"])
        self.mask_token_id = int(self.cfg["mask_token_id"])
        self.n_swa = int(self.cfg["sliding_window"])

        self._compiled_draft: dict[int, Callable] = {}
        self._load_weights()

    def _load_weights(self) -> None:
        raw = mx.load(str(self.draft_dir / "model.safetensors"))

        def q(prefix: str) -> QuantTensor:
            return QuantTensor(
                weight=raw[f"{prefix}.weight"],
                scales=raw[f"{prefix}.scales"],
                biases=raw[f"{prefix}.biases"],
                bits=self.bits,
                group_size=self.group_size,
            )

        def q_concat(prefixes: list[str]) -> QuantTensor:
            qts = [q(pr) for pr in prefixes]
            return QuantTensor(
                weight=mx.concatenate([t.weight for t in qts], axis=0),
                scales=mx.concatenate([t.scales for t in qts], axis=0),
                biases=mx.concatenate([t.biases for t in qts], axis=0),
                bits=self.bits,
                group_size=self.group_size,
            )

        self.fc = q("fc")
        self.enc_output_norm = raw["enc.output_norm.weight"].astype(mx.float32)
        self.output_norm = raw["output_norm.weight"].astype(mx.float32)
        self.tok_norm = raw["token_embd_norm.weight"].astype(mx.float32)

        self.selector_hidden = q("selector_hidden")
        self.selector_prev = raw["selector_predecessor.weight"].astype(mx.float32)
        self.selector_next = raw["selector_successor.weight"].astype(mx.float32)

        self.layers: list[dict[str, Any]] = []
        for i in range(self.n_layer):
            p = f"blk.{i}"
            self.layers.append(
                {
                    "attn_norm": raw[f"{p}.attn_norm.weight"].astype(mx.float32),
                    "attn_q_norm": raw[f"{p}.attn_q_norm.weight"].astype(mx.float32),
                    "attn_k_norm": raw[f"{p}.attn_k_norm.weight"].astype(mx.float32),
                    "wqkv": q_concat([f"{p}.attn_q", f"{p}.attn_k", f"{p}.attn_v"]),
                    "wkv": q_concat([f"{p}.attn_k", f"{p}.attn_v"]),
                    "wo": q(f"{p}.attn_output"),
                    "attn_conv_base": raw[f"{p}.attn_conv_base"].astype(mx.float32),
                    "attn_conv_proj": q(f"{p}.attn_conv_proj"),
                    "ffn_norm": raw[f"{p}.ffn_norm.weight"].astype(mx.float32),
                    "ffn_conv_base": raw[f"{p}.ffn_conv_base"].astype(mx.float32),
                    "ffn_conv_proj": q(f"{p}.ffn_conv_proj"),
                    "ffn_gu": q_concat([f"{p}.ffn_gate", f"{p}.ffn_up"]),
                    "ffn_down": q(f"{p}.ffn_down"),
                }
            )

        # Materialize all draft weights before mx.compile
        to_eval: list[mx.array] = [
            self.fc.weight, self.fc.scales, self.fc.biases,
            self.enc_output_norm, self.output_norm, self.tok_norm,
            self.selector_hidden.weight, self.selector_hidden.scales, self.selector_hidden.biases,
            self.selector_prev, self.selector_next,
        ]
        for ld in self.layers:
            for v in ld.values():
                if isinstance(v, mx.array):
                    to_eval.append(v)
                elif isinstance(v, QuantTensor):
                    to_eval.extend([v.weight, v.scales, v.biases])
        mx.eval(*to_eval)

    def _rope(self, x: mx.array, offset: int | mx.array) -> mx.array:
        xt = x.transpose(1, 0, 2)  # [H, T, D]
        out = mx.fast.rope(
            xt,
            dims=self.head_dim,
            traditional=False,
            base=self.rope_base,
            scale=1.0,
            offset=offset,
        )
        return out.transpose(1, 0, 2)

    def inject(self, target_features: mx.array, cache: DFlash2Cache) -> None:
        """Encode target layer features and inject into draft K/V cache."""
        start_pos = cache.offset
        t_len = int(target_features.shape[0])
        positions = mx.arange(start_pos, start_pos + t_len, dtype=mx.int32)
        slots = positions % cache.cap
        cache.k_pos[slots] = positions

        inp_g = _rms_norm(self.fc.matmul(target_features), self.enc_output_norm, self.rms_eps)
        for il in range(self.n_layer):
            ld = self.layers[il]
            kv = ld["wkv"].matmul(inp_g)
            k_cur = kv[:, :1024].reshape(t_len, self.n_head_kv, self.head_dim)
            v_cur = kv[:, 1024:].reshape(t_len, self.n_head_kv, self.head_dim)
            k_cur = _rms_norm(k_cur, ld["attn_k_norm"], self.rms_eps)
            k_cur = self._rope(k_cur, offset=start_pos)
            cache.append_kv(il, k_cur, v_cur, slots)
        cache.offset = start_pos + t_len

    def _draft_core(
        self,
        tokens: mx.array,       # [B] int32
        pos0_arr: mx.array,     # [1] int32 (Wait: mx.fast.rope offset takes int or scalar array!)
        k_pos: mx.array,        # [cap] int32
        k_caches: list[mx.array],
        v_caches: list[mx.array],
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        b_len = tokens.shape[0]
        inp_l = _rms_norm(self.target.token_embd.embed(tokens), self.tok_norm, self.rms_eps)
        q_pos = pos0_arr + mx.arange(b_len, dtype=mx.int32)
        n_ctx_scan = mx.minimum(pos0_arr, self.n_swa + 64)
        pos0_scalar = pos0_arr[0]

        for il in range(self.n_layer):
            ld = self.layers[il]
            noise_norm = _rms_norm(inp_l, ld["attn_norm"], self.rms_eps)
            attn_dyn = ld["attn_conv_proj"].matmul(noise_norm)
            noise_norm = fused_dflash2_conv(noise_norm, attn_dyn, ld["attn_conv_base"], side=0)

            qkv = ld["wqkv"].matmul(noise_norm)
            q_cur = _rms_norm(qkv[:, :4096].reshape(b_len, self.n_head, self.head_dim), ld["attn_q_norm"], self.rms_eps)
            k_cur = _rms_norm(qkv[:, 4096:5120].reshape(b_len, self.n_head_kv, self.head_dim), ld["attn_k_norm"], self.rms_eps)
            v_cur = qkv[:, 5120:].reshape(b_len, self.n_head_kv, self.head_dim)

            q_cur = self._rope(q_cur, offset=pos0_scalar)
            k_cur = self._rope(k_cur, offset=pos0_scalar)

            k_cur_h = k_cur.transpose(1, 0, 2).astype(mx.float16)
            v_cur_h = v_cur.transpose(1, 0, 2).astype(mx.float16)

            attn_out = dflash2_noncausal_attn(
                q_cur,
                k_caches[il],
                v_caches[il],
                k_cur_h,
                v_cur_h,
                k_pos,
                q_pos,
                n_ctx_scan,
                n_swa=self.n_swa,
            ).reshape(b_len, self.n_head * self.head_dim)

            cur = ld["wo"].matmul(attn_out)
            cur = fused_dflash2_conv(cur, attn_dyn, ld["attn_conv_base"], side=1)
            ffn_inp = cur + inp_l

            cur = _rms_norm(ffn_inp, ld["ffn_norm"], self.rms_eps)
            ffn_dyn = ld["ffn_conv_proj"].matmul(cur)
            cur = fused_dflash2_conv(cur, ffn_dyn, ld["ffn_conv_base"], side=0)
            gu = ld["ffn_gu"].matmul(cur)
            gate_out = gu[:, :6912]
            up_out = gu[:, 6912:]
            cur = ld["ffn_down"].matmul((gate_out * mx.sigmoid(gate_out)) * up_out)
            cur = fused_dflash2_conv(cur, ffn_dyn, ld["ffn_conv_base"], side=1)
            inp_l = cur + ffn_inp

        cur_pred = _rms_norm(inp_l[1:], self.output_norm, self.rms_eps)  # [n_draft, D]
        logits = self.target.output.matmul(cur_pred)
        if self.softcap > 0.0 and not self.softcap_post:
            logits = self.softcap * mx.tanh(logits / self.softcap)

        top_k = self.selector_top_k
        candidates = mx.argpartition(-logits, kth=top_k - 1, axis=-1)[:, :top_k]  # [n_draft, 16]
        unary = mx.take_along_axis(logits, candidates, axis=-1)  # [n_draft, 16]
        gate = self.selector_hidden.matmul(cur_pred)  # [n_draft, 256]

        s1_prev = self.selector_prev[tokens[0]]
        s1_cond = s1_prev * gate[0]
        s1_succ = self.selector_next[candidates[0]]
        s1 = mx.matmul(s1_succ, s1_cond) + unary[0]
        if self.softcap_post and self.softcap > 0.0:
            s1 = self.softcap * mx.tanh(s1 / self.softcap)

        n_draft = b_len - 1
        if n_draft > 1:
            prev_emb = self.selector_prev[candidates[: n_draft - 1]]
            cond = prev_emb * gate[1:n_draft, None, :]
            succ = self.selector_next[candidates[1:n_draft]]
            s_rest = mx.matmul(cond, succ.transpose(0, 2, 1)) + unary[1:n_draft, None, :]
            if self.softcap_post and self.softcap > 0.0:
                s_rest = self.softcap * mx.tanh(s_rest / self.softcap)
        else:
            s_rest = mx.zeros((0, top_k, top_k), dtype=mx.float32)

        return candidates, s1, s_rest

    def _get_compiled(self, n_draft: int) -> Callable:
        fn = self._compiled_draft.get(n_draft)
        if fn is None:
            n = self.n_layer

            @mx.compile
            def compiled_fn(tokens, pos0_arr, k_pos, *kv_flat):
                return self._draft_core(
                    tokens, pos0_arr, k_pos, list(kv_flat[:n]), list(kv_flat[n:])
                )

            self._compiled_draft[n_draft] = compiled_fn
            fn = compiled_fn
        return fn

    def draft(
        self,
        anchor_token: int,
        pos0: int,
        n_draft: int,
        cache: DFlash2Cache,
    ) -> list[int]:
        """Run one DFlash2 noise block [anchor, MASK*n_draft] and walk selector lattice."""
        tokens = mx.array([anchor_token] + [self.mask_token_id] * n_draft, dtype=mx.int32)
        pos0_arr = mx.array([pos0], dtype=mx.int32)
        fn = self._get_compiled(n_draft)
        candidates, s1, s_rest = fn(
            tokens, pos0_arr, cache.k_pos, *cache.k_cache, *cache.v_cache
        )
        mx.eval(candidates, s1, s_rest)

        cand_list = candidates.tolist()
        s1_list = s1.tolist()
        s_rest_list = s_rest.tolist() if n_draft > 1 else []

        top_k = self.selector_top_k
        draft_tokens: list[int] = []
        pred = max(range(top_k), key=lambda k: s1_list[k])
        draft_tokens.append(int(cand_list[0][pred]))
        for step in range(len(s_rest_list)):
            row_scores = s_rest_list[step][pred]
            pred = max(range(top_k), key=lambda k: row_scores[k])
            draft_tokens.append(int(cand_list[step + 1][pred]))
        return draft_tokens
