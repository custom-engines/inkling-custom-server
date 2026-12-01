"""Inference engine for Inkling-2-Loop + DFlash2 (plain, dflash2, and adaptive auto modes)."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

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
        return self.completion_tokens / (self.predicted_ms / 1000.0) if self.predicted_ms > 0 else 0.0


@dataclass
class GenerationResult:
    text: str
    content: str
    reasoning_content: str
    finish_reason: str
    stats: GenerationStats


_BLOCK_RE = re.compile(
    r"<\|message_model\|>(?:<\|(content_thinking|content_text)\|>)?(.*?)(?:<\|end_message\|>|$)",
    re.DOTALL,
)


def parse_inkling_output(raw_text: str) -> tuple[str, str]:
    """Parse Inkling model output into (content, reasoning_content)."""
    cleaned = raw_text.replace("<|content_model_end_sampling|>", "")
    if "<|message_model|>" not in cleaned:
        return cleaned.replace("<|end_message|>", ""), ""

    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    for kind, body in _BLOCK_RE.findall(cleaned):
        if kind == "content_thinking":
            reasoning_parts.append(body)
        else:
            content_parts.append(body)
    return "".join(content_parts), "".join(reasoning_parts)


def _sample_token(logits: mx.array, temperature: float, top_p: float) -> int:
    """Sample a token id from 1D logits [vocab]."""
    if temperature <= 0.0:
        return int(mx.argmax(logits).item())
    scaled = logits / temperature
    if top_p < 1.0:
        probs = mx.softmax(scaled, axis=-1)
        sorted_idx = mx.argsort(-probs)
        sorted_probs = probs[sorted_idx]
        cum_probs = mx.cumsum(sorted_probs, axis=-1)
        keep = (cum_probs - sorted_probs) < top_p
        # Keep at least top-1
        keep = keep.at[0].add(True) if hasattr(keep, "at") else mx.concatenate([mx.array([True]), keep[1:]])
        masked = mx.where(keep, sorted_probs, 0.0)
        masked = masked / mx.sum(masked)
        choice = int(mx.random.categorical(mx.log(mx.maximum(masked, 1e-20))).item())
        return int(sorted_idx[choice].item())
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

        if warmup:
            self._warmup()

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
        temperature: float = 0.0,
        top_p: float = 1.0,
        mode: str | None = None,
        n_draft_max: int | None = None,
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

        self.t_cache.reset()
        if self.d_cache is not None:
            self.d_cache.reset()

        t_prefill_start = time.perf_counter()
        extract = self.draft.target_layers if (use_mode != "plain" and self.draft is not None) else None
        prompt_arr = mx.array(prompt_ids, dtype=mx.int32)

        # Chunk prefill at 1536 tokens for high MoE/Attention kernel occupancy and bounded peak RAM
        chunk_sz = 1536
        lg = None
        for off in range(0, len(prompt_ids), chunk_sz):
            sub = prompt_arr[off : off + chunk_sz]
            lg, ext = self.target.forward(sub, self.t_cache, extract_layers=extract)
            mx.eval(lg)
            if extract is not None and self.draft is not None and self.d_cache is not None:
                self.draft.inject(ext, self.d_cache)
        if self.d_cache is not None and use_mode != "plain":
            mx.eval(self.d_cache.k_pos, *self.d_cache.k_cache)
        if len(prompt_ids) >= 512:
            mx.clear_cache()

        prompt_ms = (time.perf_counter() - t_prefill_start) * 1000.0

        t_dec_start = time.perf_counter()
        cur_tok = _sample_token(lg[0], temperature, top_p)
        generated: list[int] = []
        finish_reason = "length"
        draft_n = 0
        draft_acc = 0

        if cur_tok in stop_ids:
            finish_reason = "stop"
        else:
            generated.append(cur_tok)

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
                        tok_id = _sample_token(next_tok_arr, temperature, top_p)
                    if tok_id in stop_ids:
                        finish_reason = "stop"
                        break
                    generated.append(tok_id)
                    if len(generated) >= max_tokens:
                        break
                    next_lg, _ = self.target.forward(mx.array([tok_id], dtype=mx.int32), self.t_cache)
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
                        cur_tok = nxt
                        if plain_cooldown == 0 and pending_exts:
                            self.draft.inject(mx.concatenate(pending_exts, axis=0), self.d_cache)
                            pending_exts.clear()
                            ema_len = 3.5  # reset optimism for probe
                        continue

                    pos0 = self.t_cache.offset
                    rem = max_tokens - len(generated)
                    step_n = min(cur_n_draft, rem) if rem > 1 else 0
                    if step_n <= 0:
                        lg1, _ = self.target.forward(mx.array([cur_tok], dtype=mx.int32), self.t_cache)
                        nxt = int(mx.argmax(lg1[0]).item())
                        if nxt in stop_ids:
                            finish_reason = "stop"
                        else:
                            generated.append(nxt)
                        break

                    # For compiled shape stability in verify, draft full cur_n_draft if rem allows, else plain
                    if rem < cur_n_draft + 1:
                        lg1, _ = self.target.forward(mx.array([cur_tok], dtype=mx.int32), self.t_cache)
                        nxt = int(mx.argmax(lg1[0]).item())
                        if nxt in stop_ids:
                            finish_reason = "stop"
                            break
                        generated.append(nxt)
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
                        if len(generated) >= max_tokens:
                            stopped = True
                            break
                    if not stopped:
                        if next_tok in stop_ids:
                            finish_reason = "stop"
                            stopped = True
                        else:
                            generated.append(next_tok)
                            cur_tok = next_tok
                    if stopped:
                        break

                    if use_mode == "auto":
                        ema_len = 0.65 * ema_len + 0.35 * float(n_commit)
                        if ema_len < 2.6:
                            plain_cooldown = 24

        predicted_ms = (time.perf_counter() - t_dec_start) * 1000.0
        raw_text = self.tokenizer.decode(generated, skip_special_tokens=False)
        content, reasoning = parse_inkling_output(raw_text)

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
        )
