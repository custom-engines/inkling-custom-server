"""Inference engine for Inkling-2-Loop + DFlash2 (plain, dflash2, and adaptive auto modes)."""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx

from inkling_mlx.chat_template import InklingTokenizer
from inkling_mlx.model_dflash2 import DFlash2Cache, DFlash2Model
from inkling_mlx.model_target import Inkling2Cache, Inkling2LoopModel


@dataclass
class GenerationStats:
    prompt_tokens: int
    completion_tokens: int
    prompt_ms: float
    predicted_ms: float
    draft_n: int = 0
    draft_n_accepted: int = 0
    mode_used: str = "plain"

    @property
    def prompt_per_second(self) -> float:
        return self.prompt_tokens / (self.prompt_ms / 1000.0) if self.prompt_ms > 0 else 0.0

    @property
    def predicted_per_second(self) -> float:
        return (
            self.completion_tokens / (self.predicted_ms / 1000.0) if self.predicted_ms > 0 else 0.0
        )


@dataclass
class GenerationResult:
    text: str
    content: str
    reasoning_content: str
    finish_reason: str
    stats: GenerationStats
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


_TAG_RE = re.compile(
    r"(<\|(?:message_model|content_thinking|content_text|content_invoke_tool_json|content_invoke_tool_text|end_message)\|>)"
)


def _make_tool_call(name: str, arguments: Any) -> dict[str, Any]:
    args_str = (
        arguments
        if isinstance(arguments, str)
        else json.dumps(arguments if arguments is not None else {}, ensure_ascii=False)
    )
    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": args_str,
        },
    }


def parse_inkling_output(raw_text: str) -> tuple[str, str, list[dict[str, Any]]]:
    """Parse Inkling model output into (content, reasoning_content, tool_calls)."""
    cleaned = raw_text.replace("<|content_model_end_sampling|>", "").replace("<|endoftext|>", "")

    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    mode = "text"
    header_buf = ""
    body_buf = ""
    tool_name_hint = ""

    def flush() -> None:
        nonlocal body_buf, header_buf, tool_name_hint
        if mode == "thinking":
            if body_buf:
                reasoning_parts.append(body_buf)
        elif mode == "text":
            if body_buf:
                content_parts.append(body_buf)
        elif mode == "header":
            if header_buf:
                content_parts.append(header_buf)
        elif mode == "tool_json":
            raw = body_buf.strip()
            if raw:
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    obj = None
                if isinstance(obj, dict):
                    name = str(obj.get("name") or tool_name_hint).strip()
                    args = obj["args"] if "args" in obj else obj.get("arguments", {})
                    if name:
                        tool_calls.append(_make_tool_call(name, args))
                elif tool_name_hint:
                    tool_calls.append(_make_tool_call(tool_name_hint, raw))
        elif mode == "tool_text":
            raw = body_buf.strip()
            name = tool_name_hint.strip()
            if name:
                try:
                    parsed = json.loads(raw) if raw else {}
                    args: Any = parsed if isinstance(parsed, dict) else {"input": raw}
                except json.JSONDecodeError:
                    args = {"input": raw} if raw else {}
                tool_calls.append(_make_tool_call(name, args))
        body_buf = ""
        header_buf = ""
        tool_name_hint = ""

    for part in _TAG_RE.split(cleaned):
        if not part:
            continue
        if part == "<|message_model|>":
            flush()
            mode = "header"
        elif part == "<|end_message|>":
            flush()
            mode = "text"
        elif part == "<|content_thinking|>":
            if mode != "header":
                flush()
            header_buf = ""
            mode = "thinking"
        elif part == "<|content_text|>":
            if mode != "header":
                flush()
            header_buf = ""
            mode = "text"
        elif part == "<|content_invoke_tool_json|>":
            hint = header_buf.strip() if mode == "header" else ""
            if mode != "header":
                flush()
            header_buf = ""
            tool_name_hint = hint
            mode = "tool_json"
        elif part == "<|content_invoke_tool_text|>":
            hint = header_buf.strip() if mode == "header" else ""
            if mode != "header":
                flush()
            header_buf = ""
            tool_name_hint = hint
            mode = "tool_text"
        else:
            if mode == "header":
                header_buf += part
            else:
                body_buf += part

    flush()
    return "".join(content_parts), "".join(reasoning_parts), tool_calls


class StreamingInklingParser:
    """Incremental token-by-token parser for Inkling model output."""

    def __init__(self, tokenizer: InklingTokenizer):
        self._tokenizer = tokenizer
        self._tok_ids: list[int] = []
        self._decoded_len = 0
        self._mode = "text"
        self._header_buf = ""
        self._body_buf = ""
        self._tool_name_hint = ""
        self._tool_idx = 0

    def _flush_tool(self) -> dict[str, Any] | None:
        raw = self._body_buf.strip()
        hint = self._tool_name_hint.strip()
        self._body_buf = ""
        self._header_buf = ""
        self._tool_name_hint = ""
        if self._mode == "tool_json":
            if not raw:
                return None
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict):
                name = str(obj.get("name") or hint).strip()
                args = obj["args"] if "args" in obj else obj.get("arguments", {})
                if name:
                    tc = _make_tool_call(name, args)
                    tc["index"] = self._tool_idx
                    self._tool_idx += 1
                    return {"tool_calls": [tc]}
            elif hint:
                tc = _make_tool_call(hint, raw)
                tc["index"] = self._tool_idx
                self._tool_idx += 1
                return {"tool_calls": [tc]}
        elif self._mode == "tool_text" and hint:
            try:
                parsed = json.loads(raw) if raw else {}
                args: Any = parsed if isinstance(parsed, dict) else {"input": raw}
            except json.JSONDecodeError:
                args = {"input": raw} if raw else {}
            tc = _make_tool_call(hint, args)
            tc["index"] = self._tool_idx
            self._tool_idx += 1
            return {"tool_calls": [tc]}
        return None

    def feed_token(self, tok_id: int) -> list[dict[str, Any]]:
        self._tok_ids.append(tok_id)
        full = self._tokenizer.decode(self._tok_ids, skip_special_tokens=False)
        if full.endswith("\ufffd"):
            return []
        new_text = full[self._decoded_len :]
        self._decoded_len = len(full)
        return self._feed_text(new_text)

    def _feed_text(self, text: str) -> list[dict[str, Any]]:
        cleaned = text.replace("<|content_model_end_sampling|>", "").replace("<|endoftext|>", "")
        deltas: list[dict[str, Any]] = []
        for part in _TAG_RE.split(cleaned):
            if not part:
                continue
            if part == "<|message_model|>":
                if self._mode in ("tool_json", "tool_text"):
                    d = self._flush_tool()
                    if d:
                        deltas.append(d)
                elif self._mode == "header" and self._header_buf:
                    deltas.append({"content": self._header_buf})
                self._header_buf = ""
                self._body_buf = ""
                self._tool_name_hint = ""
                self._mode = "header"
            elif part == "<|end_message|>":
                if self._mode in ("tool_json", "tool_text"):
                    d = self._flush_tool()
                    if d:
                        deltas.append(d)
                elif self._mode == "header" and self._header_buf:
                    deltas.append({"content": self._header_buf})
                self._header_buf = ""
                self._body_buf = ""
                self._tool_name_hint = ""
                self._mode = "text"
            elif part == "<|content_thinking|>":
                if self._mode in ("tool_json", "tool_text"):
                    d = self._flush_tool()
                    if d:
                        deltas.append(d)
                self._header_buf = ""
                self._body_buf = ""
                self._mode = "thinking"
            elif part == "<|content_text|>":
                if self._mode in ("tool_json", "tool_text"):
                    d = self._flush_tool()
                    if d:
                        deltas.append(d)
                self._header_buf = ""
                self._body_buf = ""
                self._mode = "text"
            elif part == "<|content_invoke_tool_json|>":
                hint = self._header_buf.strip() if self._mode == "header" else ""
                if self._mode in ("tool_json", "tool_text"):
                    d = self._flush_tool()
                    if d:
                        deltas.append(d)
                self._header_buf = ""
                self._body_buf = ""
                self._tool_name_hint = hint
                self._mode = "tool_json"
            elif part == "<|content_invoke_tool_text|>":
                hint = self._header_buf.strip() if self._mode == "header" else ""
                if self._mode in ("tool_json", "tool_text"):
                    d = self._flush_tool()
                    if d:
                        deltas.append(d)
                self._header_buf = ""
                self._body_buf = ""
                self._tool_name_hint = hint
                self._mode = "tool_text"
            else:
                if self._mode == "header":
                    self._header_buf += part
                elif self._mode == "thinking":
                    deltas.append({"reasoning_content": part})
                elif self._mode == "text":
                    deltas.append({"content": part})
                else:
                    self._body_buf += part
        return deltas

    def finish(self) -> list[dict[str, Any]]:
        deltas: list[dict[str, Any]] = []
        if self._decoded_len < len(self._tokenizer.decode(self._tok_ids, skip_special_tokens=False)):
            full = self._tokenizer.decode(self._tok_ids, skip_special_tokens=False)
            deltas.extend(self._feed_text(full[self._decoded_len :]))
            self._decoded_len = len(full)
        if self._mode in ("tool_json", "tool_text"):
            d = self._flush_tool()
            if d:
                deltas.append(d)
        elif self._mode == "header" and self._header_buf:
            deltas.append({"content": self._header_buf})
            self._header_buf = ""
        return deltas


def _sample_token(
    logits: mx.array,
    temperature: float,
    top_p: float,
    top_k: int = 0,
    min_p: float = 0.0,
) -> int:
    """Sample a token id from 1D logits [vocab]."""
    if temperature <= 0.0:
        return int(mx.argmax(logits).item())
    scaled = logits / temperature
    if top_k > 0 or min_p > 0.0 or top_p < 1.0:
        probs = mx.softmax(scaled, axis=-1)
        if top_k > 0 and top_k < probs.shape[0]:
            kth = mx.partition(-probs, kth=top_k - 1)[top_k - 1]
            probs = mx.where(probs >= -kth, probs, 0.0)
        if min_p > 0.0:
            p_max = mx.max(probs)
            probs = mx.where(probs >= min_p * p_max, probs, 0.0)
        if top_p < 1.0:
            sorted_idx = mx.argsort(-probs)
            sorted_probs = probs[sorted_idx]
            cum_probs = mx.cumsum(sorted_probs, axis=-1)
            keep = (cum_probs - sorted_probs) < top_p
            keep = (
                keep.at[0].add(True)
                if hasattr(keep, "at")
                else mx.concatenate([mx.array([True]), keep[1:]])
            )
            masked = mx.where(keep, sorted_probs, 0.0)
            masked = masked / mx.sum(masked)
            choice = int(mx.random.categorical(mx.log(mx.maximum(masked, 1e-20))).item())
            return int(sorted_idx[choice].item())
        probs = probs / mx.sum(probs)
        return int(mx.random.categorical(mx.log(mx.maximum(probs, 1e-20))).item())
    return int(mx.random.categorical(scaled).item())


class InklingEngine:
    """Thread-safe inference engine supporting plain, dflash2, and auto modes."""

    def __init__(
        self,
        model_dir: str | Path,
        draft_dir: str | Path | None = None,
        mode: str = "dflash2",
        n_draft_max: int = 5,
        max_ctx: int = 32768,
        warmup: bool = True,
        preallocate_kv: bool = False,
    ):
        self.tokenizer = InklingTokenizer(model_dir)
        self.target = Inkling2LoopModel(model_dir)
        self.draft: DFlash2Model | None = (
            DFlash2Model(draft_dir, self.target) if draft_dir and mode != "plain" else None
        )
        self.mode = mode if self.draft is not None else "plain"
        self.n_draft_max = n_draft_max
        self.max_ctx = max_ctx

        self.t_cache = Inkling2Cache(self.target.cfg, max_ctx=max_ctx)
        self.d_cache = DFlash2Cache(self.draft.cfg) if self.draft is not None else None
        self._prefix_tokens: list[int] = []
        self._prefix_ckpt: dict[str, Any] | None = None

        if warmup:
            self._warmup()
        if preallocate_kv:
            # Reserve the full context once, so long prompts never hit a reallocation
            # spike that briefly needs both the old and the new KV buffers.
            self.t_cache.reserve_full(max_ctx)
            mx.eval(*self.t_cache.k_cache, *self.t_cache.v_cache)

    def _warmup(self) -> None:
        self.t_cache.reset()
        lg, ext = self.target.forward(
            mx.array([100] * 10, dtype=mx.int32),
            self.t_cache,
            extract_layers=self.draft.target_layers if self.draft else None,
        )
        mx.eval(lg)
        # Compile B=1
        lg1, _ = self.target.forward(mx.array([100], dtype=mx.int32), self.t_cache)
        mx.eval(lg1)
        if self.draft is not None and self.d_cache is not None:
            self.d_cache.reset()
            self.draft.inject(ext, self.d_cache)
            mx.eval(self.d_cache.k_pos, *self.d_cache.k_cache)
            n_sizes = {self.n_draft_max}
            for n_d in sorted(n_sizes):
                _ = self.draft.draft(100, self.t_cache.offset, n_d, self.d_cache)
                lg_v, ext_v = self.target.forward(
                    mx.array([100] * (n_d + 1), dtype=mx.int32),
                    self.t_cache,
                    extract_layers=self.draft.target_layers,
                    return_all_logits=True,
                    keep_verify_conv=True,
                )
                mx.eval(lg_v, ext_v)
                self.target.commit_verify(self.t_cache, self.t_cache.offset - (n_d + 1), 1)
        self.t_cache.reset()
        if self.d_cache is not None:
            self.d_cache.reset()

    def generate(
        self,
        prompt_ids: list[int],
        max_tokens: int = 256,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        mode: str | None = None,
        n_draft_max: int | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
        token_cb: Callable[[int], None] | None = None,
    ) -> GenerationResult:
        """Run full generation and return decoded text + timings."""
        use_mode = mode or self.mode
        if self.draft is None or self.d_cache is None or temperature > 0.0:
            # Exact sampling falls back to plain B=1 when temperature > 0
            if use_mode != "plain" and temperature > 0.0:
                use_mode = "plain"
            if self.draft is None:
                use_mode = "plain"

        n_max = n_draft_max or self.n_draft_max
        eos_id = self.tokenizer.eos_token_id
        eot_id = self.tokenizer.eot_token_id
        stop_ids = {eos_id, eot_id, self.tokenizer.pad_token_id}

        prefix_len = 0
        ckpt = self._prefix_ckpt
        can_reuse = (
            ckpt is not None
            and len(self._prefix_tokens) > 0
            and len(prompt_ids) >= len(self._prefix_tokens)
            and prompt_ids[: len(self._prefix_tokens)] == self._prefix_tokens
            and (use_mode == "plain" or ckpt["d_cache"] is not None)
        )
        if can_reuse:
            assert ckpt is not None
            prefix_len = len(self._prefix_tokens)
            self.t_cache.offset = prefix_len
            self.t_cache.swa_pos = mx.array(ckpt["swa_pos"])
            for il, k_snap, v_snap in zip(
                self.t_cache.swa_visits, ckpt["swa_k"], ckpt["swa_v"]
            ):
                self.t_cache.k_cache[il] = mx.array(k_snap)
                self.t_cache.v_cache[il] = mx.array(v_snap)
            self.t_cache.conv_k = [mx.array(x) for x in ckpt["conv_k"]]
            self.t_cache.conv_v = [mx.array(x) for x in ckpt["conv_v"]]
            self.t_cache.conv_attn = [mx.array(x) for x in ckpt["conv_attn"]]
            self.t_cache.conv_ffn = [mx.array(x) for x in ckpt["conv_ffn"]]
            if self.d_cache is not None and ckpt["d_cache"] is not None:
                d_off, d_kpos, d_kc, d_vc = ckpt["d_cache"]
                self.d_cache.offset = d_off
                self.d_cache.k_pos = mx.array(d_kpos)
                self.d_cache.k_cache = [mx.array(x) for x in d_kc]
                self.d_cache.v_cache = [mx.array(x) for x in d_vc]
        else:
            self._prefix_tokens = []
            self._prefix_ckpt = None
            self.t_cache.reset()
            if self.d_cache is not None:
                self.d_cache.reset()

        if progress_cb is not None:
            progress_cb(
                {
                    "phase": "start",
                    "prompt_tokens": len(prompt_ids),
                    "cached_tokens": prefix_len,
                    "max_tokens": max_tokens,
                    "mode": use_mode,
                }
            )

        t_prefill_start = time.perf_counter()
        extract = (
            self.draft.target_layers if (use_mode != "plain" and self.draft is not None) else None
        )

        # Chunk prefill at 1536 tokens for high MoE/Attention kernel occupancy and bounded peak RAM
        chunk_sz = 1536
        lg = ckpt["last_logits"] if (can_reuse and len(prompt_ids) == prefix_len and ckpt) else None
        total_prompt = len(prompt_ids)
        eval_prompt = total_prompt - prefix_len
        if eval_prompt > 0:
            prompt_arr = mx.array(prompt_ids[prefix_len:], dtype=mx.int32)
            for off in range(0, eval_prompt, chunk_sz):
                cap_before = self.t_cache.full_cap
                sub = prompt_arr[off : off + chunk_sz]
                lg, ext = self.target.forward(sub, self.t_cache, extract_layers=extract)
                if extract is not None and self.draft is not None and self.d_cache is not None:
                    self.draft.inject(ext, self.d_cache)
                    mx.eval(lg, self.d_cache.k_pos, *self.d_cache.k_cache, *self.d_cache.v_cache)
                else:
                    mx.eval(lg)
                if self.t_cache.full_cap != cap_before:
                    # Release the pre-growth KV buffers instead of keeping them cached.
                    mx.clear_cache()
                if progress_cb is not None and eval_prompt > chunk_sz:
                    done = min(off + chunk_sz, eval_prompt)
                    progress_cb(
                        {
                            "phase": "prefill",
                            "done": done,
                            "total": eval_prompt,
                            "elapsed_ms": (time.perf_counter() - t_prefill_start) * 1000.0,
                        }
                    )
            if eval_prompt >= 512:
                mx.clear_cache()

        assert lg is not None
        if total_prompt >= 256 and (eval_prompt > 0 or not can_reuse):
            swa_k_snap = [mx.array(self.t_cache.k_cache[il]) for il in self.t_cache.swa_visits]
            swa_v_snap = [mx.array(self.t_cache.v_cache[il]) for il in self.t_cache.swa_visits]
            swa_pos_snap = mx.array(self.t_cache.swa_pos)
            conv_k_snap = [mx.array(x) for x in self.t_cache.conv_k]
            conv_v_snap = [mx.array(x) for x in self.t_cache.conv_v]
            conv_a_snap = [mx.array(x) for x in self.t_cache.conv_attn]
            conv_f_snap = [mx.array(x) for x in self.t_cache.conv_ffn]
            d_snap = None
            to_eval_snap: list[mx.array] = [
                swa_pos_snap,
                *swa_k_snap,
                *swa_v_snap,
                *conv_k_snap,
                *conv_v_snap,
                *conv_a_snap,
                *conv_f_snap,
            ]
            if self.d_cache is not None and use_mode != "plain":
                d_kpos = mx.array(self.d_cache.k_pos)
                d_kc = [mx.array(x) for x in self.d_cache.k_cache]
                d_vc = [mx.array(x) for x in self.d_cache.v_cache]
                d_snap = (self.d_cache.offset, d_kpos, d_kc, d_vc)
                to_eval_snap.extend([d_kpos, *d_kc, *d_vc])
            mx.eval(*to_eval_snap)
            self._prefix_tokens = list(prompt_ids)
            self._prefix_ckpt = {
                "swa_pos": swa_pos_snap,
                "swa_k": swa_k_snap,
                "swa_v": swa_v_snap,
                "conv_k": conv_k_snap,
                "conv_v": conv_v_snap,
                "conv_attn": conv_a_snap,
                "conv_ffn": conv_f_snap,
                "d_cache": d_snap,
                "last_logits": lg,
            }

        prompt_ms = (time.perf_counter() - t_prefill_start) * 1000.0

        t_dec_start = time.perf_counter()
        last_dec_log = t_dec_start
        cur_tok = _sample_token(lg[0], temperature, top_p, top_k, min_p)
        generated: list[int] = []
        finish_reason = "length"
        draft_n = 0
        draft_acc = 0

        def _maybe_report_decode() -> None:
            nonlocal last_dec_log
            if progress_cb is None or not generated:
                return
            now = time.perf_counter()
            if len(generated) % 32 == 0 or (now - last_dec_log) >= 2.0:
                last_dec_log = now
                progress_cb(
                    {
                        "phase": "decode",
                        "generated": len(generated),
                        "max_tokens": max_tokens,
                        "elapsed_ms": (now - t_dec_start) * 1000.0,
                        "draft_n": draft_n,
                        "draft_acc": draft_acc,
                    }
                )

        if cur_tok in stop_ids:
            finish_reason = "stop"
        else:
            generated.append(cur_tok)
            if token_cb is not None:
                token_cb(cur_tok)

        if finish_reason != "stop" and len(generated) < max_tokens:
            if use_mode == "plain":
                # Pipelined B=1 decode with async_eval
                next_lg, _ = self.target.forward(mx.array([cur_tok], dtype=mx.int32), self.t_cache)
                if temperature <= 0.0:
                    next_tok_arr = mx.argmax(next_lg[0])
                else:
                    next_tok_arr = next_lg[0]
                mx.async_eval(next_tok_arr)

                while len(generated) < max_tokens:
                    if temperature <= 0.0:
                        tok_id = int(next_tok_arr.item())
                    else:
                        tok_id = _sample_token(next_tok_arr, temperature, top_p, top_k, min_p)
                    if tok_id in stop_ids:
                        finish_reason = "stop"
                        break
                    generated.append(tok_id)
                    if token_cb is not None:
                        token_cb(tok_id)
                    _maybe_report_decode()
                    if len(generated) >= max_tokens:
                        break
                    next_lg, _ = self.target.forward(
                        mx.array([tok_id], dtype=mx.int32), self.t_cache
                    )
                    next_tok_arr = mx.argmax(next_lg[0]) if temperature <= 0.0 else next_lg[0]
                    mx.async_eval(next_tok_arr)
            else:
                assert self.draft is not None and self.d_cache is not None
                ema_len = float(n_max + 1)
                plain_cooldown = 0
                pending_exts: list[mx.array] = []
                cur_n_draft = n_max

                while len(generated) < max_tokens:
                    if use_mode == "auto" and plain_cooldown > 0:
                        # Fast B=1 plain step while accumulating target features for batched DFlash2 inject
                        lg1, ext1 = self.target.forward(
                            mx.array([cur_tok], dtype=mx.int32),
                            self.t_cache,
                            extract_layers=self.draft.target_layers,
                        )
                        pending_exts.append(ext1)
                        nxt = int(mx.argmax(lg1[0]).item())
                        plain_cooldown -= 1
                        if nxt in stop_ids:
                            finish_reason = "stop"
                            break
                        generated.append(nxt)
                        if token_cb is not None:
                            token_cb(nxt)
                        cur_tok = nxt
                        _maybe_report_decode()
                        if plain_cooldown == 0 and pending_exts:
                            self.draft.inject(mx.concatenate(pending_exts, axis=0), self.d_cache)
                            pending_exts.clear()
                            ema_len = 3.5  # reset optimism for probe
                        continue

                    pos0 = self.t_cache.offset
                    rem = max_tokens - len(generated)
                    step_n = min(cur_n_draft, rem) if rem > 1 else 0
                    if step_n <= 0:
                        lg1, _ = self.target.forward(
                            mx.array([cur_tok], dtype=mx.int32), self.t_cache
                        )
                        nxt = int(mx.argmax(lg1[0]).item())
                        if nxt in stop_ids:
                            finish_reason = "stop"
                        else:
                            generated.append(nxt)
                        break

                    # For compiled shape stability in verify, draft full cur_n_draft if rem allows, else plain
                    if rem < cur_n_draft + 1:
                        lg1, _ = self.target.forward(
                            mx.array([cur_tok], dtype=mx.int32), self.t_cache
                        )
                        nxt = int(mx.argmax(lg1[0]).item())
                        if nxt in stop_ids:
                            finish_reason = "stop"
                            break
                        generated.append(nxt)
                        if token_cb is not None:
                            token_cb(nxt)
                        cur_tok = nxt
                        continue

                    drafts = self.draft.draft(cur_tok, pos0, cur_n_draft, self.d_cache)
                    verify_ids = [cur_tok] + drafts
                    v_lg, v_ext = self.target.forward(
                        mx.array(verify_ids, dtype=mx.int32),
                        self.t_cache,
                        extract_layers=self.draft.target_layers,
                        return_all_logits=True,
                        keep_verify_conv=True,
                    )
                    preds = mx.argmax(v_lg, axis=-1).tolist()

                    n_acc = 0
                    for i, d_tok in enumerate(drafts):
                        if preds[i] == d_tok:
                            n_acc += 1
                        else:
                            break

                    n_commit = 1 + n_acc
                    next_tok = int(preds[n_acc])
                    self.target.commit_verify(self.t_cache, pos0, n_commit)
                    self.draft.inject(v_ext[:n_commit], self.d_cache)

                    draft_n += len(drafts)
                    draft_acc += n_acc

                    # Append accepted draft tokens + bonus target token, stopping on EOS
                    stopped = False
                    for t_id in drafts[:n_acc]:
                        if t_id in stop_ids:
                            finish_reason = "stop"
                            stopped = True
                            break
                        generated.append(t_id)
                        if token_cb is not None:
                            token_cb(t_id)
                        if len(generated) >= max_tokens:
                            stopped = True
                            break
                    if not stopped:
                        if next_tok in stop_ids:
                            finish_reason = "stop"
                            stopped = True
                        else:
                            generated.append(next_tok)
                            if token_cb is not None:
                                token_cb(next_tok)
                            cur_tok = next_tok
                    _maybe_report_decode()
                    if stopped:
                        break

                    if use_mode == "auto":
                        ema_len = 0.65 * ema_len + 0.35 * float(n_commit)
                        if ema_len < 2.6:
                            plain_cooldown = 24

        predicted_ms = (time.perf_counter() - t_dec_start) * 1000.0
        raw_text = self.tokenizer.decode(generated, skip_special_tokens=False)
        content, reasoning, tool_calls = parse_inkling_output(raw_text)
        if tool_calls and finish_reason == "stop":
            finish_reason = "tool_calls"

        return GenerationResult(
            text=raw_text,
            content=content,
            reasoning_content=reasoning,
            finish_reason=finish_reason,
            stats=GenerationStats(
                prompt_tokens=len(prompt_ids),
                completion_tokens=len(generated),
                prompt_ms=prompt_ms,
                predicted_ms=predicted_ms,
                draft_n=draft_n,
                draft_n_accepted=draft_acc,
                mode_used=use_mode,
            ),
            tool_calls=tool_calls,
        )
