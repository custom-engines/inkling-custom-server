"""OpenAI-compatible HTTP server for Inkling-2-Mini + DFlash2 on MLX."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import queue
import signal
import sys
import threading
import time
import uuid
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import mlx.core as mx

from inkling_mlx.engine import GenerationResult, InklingEngine, StreamingInklingParser
from inkling_mlx.model_target import Inkling2Cache


def _log(msg: str) -> None:
    """Write one server log line to stderr, like llama.cpp/server does."""
    print(msg, file=sys.stderr, flush=True)


def _make_progress_logger(req_id: str, endpoint: str, stream: bool):
    """Build a per-request progress callback for start, prefill, and decode."""

    def _cb(ev: dict[str, Any]) -> None:
        phase = ev["phase"]
        if phase == "start":
            cached = ev.get("cached_tokens", 0)
            ptok = ev["prompt_tokens"]
            cache_info = f" (cached {cached}, eval {ptok - cached})" if cached else ""
            _log(
                f"[serve] {req_id} start {endpoint} | prompt {ptok} tok{cache_info} | "
                f"max {ev['max_tokens']} tok | mode={ev['mode']} stream={stream}"
            )
        elif phase == "prefill":
            done = ev["done"]
            total = ev["total"]
            ms = ev["elapsed_ms"]
            tps = done / (ms / 1000.0) if ms > 0 else 0.0
            pct = 100.0 * done / total if total else 100.0
            eta_s = (total - done) / tps if tps > 0 else 0.0
            _log(
                f"[serve] {req_id} prefill {done}/{total} ({pct:.1f}%) | "
                f"{tps:.1f} tok/s | eta {eta_s:.1f}s"
            )
        elif phase == "decode":
            gen = ev["generated"]
            mx_tok = ev["max_tokens"]
            ms = ev["elapsed_ms"]
            tps = gen / (ms / 1000.0) if ms > 0 else 0.0
            draft_n = ev["draft_n"]
            draft_acc = ev["draft_acc"]
            draft = (
                f" | draft {draft_acc}/{draft_n} ({100.0 * draft_acc / draft_n:.1f}%)"
                if draft_n
                else ""
            )
            _log(f"[serve] {req_id} decode {gen}/{mx_tok} tok | {tps:.1f} tok/s{draft}")

    return _cb


def _log_request(req_id: str, endpoint: str, res: GenerationResult) -> None:
    """Log prompt (prefill) and generation throughput for one request."""
    st = res.stats
    prompt_tok = st.prompt_tokens
    gen_tok = st.completion_tokens
    total_ms = st.prompt_ms + st.predicted_ms
    total_tok = prompt_tok + gen_tok
    ms_per_prompt = st.prompt_ms / prompt_tok if prompt_tok else 0.0
    ms_per_gen = st.predicted_ms / gen_tok if gen_tok else 0.0
    accept_pct = 100.0 * st.draft_n_accepted / st.draft_n if st.draft_n else 0.0
    draft = f" | draft {st.draft_n_accepted}/{st.draft_n} ({accept_pct:.1f}%)" if st.draft_n else ""
    _log(
        f"[serve] {req_id} {endpoint} mode={st.mode_used} finish={res.finish_reason}"
        f"{draft} | active {mx_active_gib():.1f} GiB"
    )
    _log(
        f"[serve] {req_id} prompt eval time = {st.prompt_ms:9.2f} ms / {prompt_tok:6d} tokens"
        f" ({ms_per_prompt:6.2f} ms per token, {st.prompt_per_second:8.2f} tokens per second)"
    )
    _log(
        f"[serve] {req_id}        eval time = {st.predicted_ms:9.2f} ms / {gen_tok:6d} tokens"
        f" ({ms_per_gen:6.2f} ms per token, {st.predicted_per_second:8.2f} tokens per second)"
    )
    _log(f"[serve] {req_id}       total time = {total_ms:9.2f} ms / {total_tok:6d} tokens")


class InklingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        req_queue: queue.Queue,
        engine: InklingEngine,
        model_name: str,
        default_reasoning_effort: str = "none",
    ):
        self.req_queue = req_queue
        self.engine = engine
        self.model_name = model_name
        self.default_reasoning_effort = default_reasoning_effort
        self._req_seq = itertools.count(1)
        super().__init__(server_address, _Handler)

    def next_request_id(self) -> int:
        return next(self._req_seq)

    def submit_on_main(self, fn: Any, *args: Any, **kwargs: Any) -> Future:
        fut: Future = Future()
        self.req_queue.put((fn, args, kwargs, fut))
        return fut

    def run_on_main(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        return self.submit_on_main(fn, *args, **kwargs).result()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        pass  # Keep stdout clean for benchmarks

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def _send_context_error(self, prompt_tokens: int, limit: int) -> None:
        _log(
            f"[serve] rejected request: {prompt_tokens} prompt tokens exceeds context limit {limit}"
        )
        self._send_json(
            400,
            {
                "error": {
                    "message": (
                        f"Prompt is {prompt_tokens} tokens, which exceeds the "
                        f"context limit of {limit} tokens. Raise --max-ctx or shorten the prompt."
                    ),
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                }
            },
        )

    def do_GET(self) -> None:
        srv: InklingHTTPServer = self.server  # type: ignore[assignment]
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": srv.model_name,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "inkling-mlx",
                        }
                    ],
                },
            )
        else:
            self._send_json(404, {"error": f"Unknown GET path: {self.path}"})

    def do_POST(self) -> None:
        srv: InklingHTTPServer = self.server  # type: ignore[assignment]
        if self.path == "/v1/chat/completions":
            self._handle_chat(srv)
        elif self.path == "/v1/completions":
            self._handle_completions(srv)
        else:
            self._send_json(404, {"error": f"Unknown POST path: {self.path}"})

    def _handle_chat(self, srv: InklingHTTPServer) -> None:
        req = self._read_json()
        messages = req.get("messages", [])
        tools = req.get("tools")
        temperature = float(req["temperature"]) if req.get("temperature") is not None else 1.0
        top_p = float(req["top_p"]) if req.get("top_p") is not None else 1.0
        top_k = int(req["top_k"]) if req.get("top_k") is not None else 0
        min_p = float(req["min_p"]) if req.get("min_p") is not None else 0.0
        raw_max = (
            req.get("max_completion_tokens")
            if req.get("max_tokens") is None
            else req.get("max_tokens")
        )
        max_tokens = int(raw_max) if raw_max is not None else 1024
        stream = bool(req.get("stream", False))

        ct_kwargs = req.get("chat_template_kwargs") or {}
        effort = req.get(
            "reasoning_effort",
            ct_kwargs.get("reasoning_effort", srv.default_reasoning_effort),
        )

        rendered = srv.engine.tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, reasoning_effort=effort
        )
        prompt_ids = srv.engine.tokenizer.encode(rendered)

        limit = srv.engine.max_ctx
        if len(prompt_ids) >= limit:
            self._send_context_error(len(prompt_ids), limit)
            return
        prompt_tokens = len(prompt_ids)
        max_tokens = min(max_tokens, limit - prompt_tokens)
        max_tokens = max(1, max_tokens)

        req_id = f"req {srv.next_request_id()}"
        now = int(time.time())
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def _send_sse(payload: dict[str, Any]) -> None:
                self.wfile.write(
                    f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                )
                self.wfile.flush()

            _send_sse(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": now,
                    "model": srv.model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
            )

            tok_q: queue.Queue[int | None] = queue.Queue()
            progress_cb = _make_progress_logger(req_id, "chat", True)

            def _run_gen() -> GenerationResult:
                try:
                    return srv.engine.generate(
                        prompt_ids,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        progress_cb=progress_cb,
                        token_cb=tok_q.put,
                    )
                finally:
                    tok_q.put(None)

            fut = srv.submit_on_main(_run_gen)
            parser = StreamingInklingParser(srv.engine.tokenizer)

            while True:
                tid = tok_q.get()
                if tid is None:
                    break
                for delta in parser.feed_token(tid):
                    _send_sse(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": now,
                            "model": srv.model_name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                    )

            res = fut.result()
            for delta in parser.finish():
                _send_sse(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": now,
                        "model": srv.model_name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                )

            _log_request(req_id, "chat", res)
            timings = {
                "prompt_n": res.stats.prompt_tokens,
                "prompt_ms": round(res.stats.prompt_ms, 3),
                "prompt_per_second": round(res.stats.prompt_per_second, 2),
                "predicted_n": res.stats.completion_tokens,
                "predicted_ms": round(res.stats.predicted_ms, 3),
                "predicted_per_second": round(res.stats.predicted_per_second, 2),
                "draft_n": res.stats.draft_n,
                "draft_n_accepted": res.stats.draft_n_accepted,
                "mode": res.stats.mode_used,
            }
            _send_sse(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": now,
                    "model": srv.model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": res.finish_reason}],
                    "usage": {
                        "prompt_tokens": res.stats.prompt_tokens,
                        "completion_tokens": res.stats.completion_tokens,
                        "total_tokens": res.stats.prompt_tokens + res.stats.completion_tokens,
                    },
                    "timings": timings,
                }
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        res = srv.run_on_main(
            srv.engine.generate,
            prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            progress_cb=_make_progress_logger(req_id, "chat", stream),
        )
        _log_request(req_id, "chat", res)

        timings = {
            "prompt_n": res.stats.prompt_tokens,
            "prompt_ms": round(res.stats.prompt_ms, 3),
            "prompt_per_second": round(res.stats.prompt_per_second, 2),
            "predicted_n": res.stats.completion_tokens,
            "predicted_ms": round(res.stats.predicted_ms, 3),
            "predicted_per_second": round(res.stats.predicted_per_second, 2),
            "draft_n": res.stats.draft_n,
            "draft_n_accepted": res.stats.draft_n_accepted,
            "mode": res.stats.mode_used,
        }

        msg: dict[str, Any] = {
            "role": "assistant",
            "content": res.content if (res.content or not res.tool_calls) else None,
        }
        if res.reasoning_content:
            msg["reasoning_content"] = res.reasoning_content
        if res.tool_calls:
            msg["tool_calls"] = res.tool_calls

        self._send_json(
            200,
            {
                "id": cid,
                "object": "chat.completion",
                "created": now,
                "model": srv.model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": msg,
                        "finish_reason": res.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": res.stats.prompt_tokens,
                    "completion_tokens": res.stats.completion_tokens,
                    "total_tokens": res.stats.prompt_tokens + res.stats.completion_tokens,
                },
                "timings": timings,
            },
        )

    def _handle_completions(self, srv: InklingHTTPServer) -> None:
        req = self._read_json()
        prompt = req.get("prompt", "")
        temperature = float(req["temperature"]) if req.get("temperature") is not None else 1.0
        top_p = float(req["top_p"]) if req.get("top_p") is not None else 1.0
        top_k = int(req["top_k"]) if req.get("top_k") is not None else 0
        min_p = float(req["min_p"]) if req.get("min_p") is not None else 0.0
        max_tokens = int(req["max_tokens"]) if req.get("max_tokens") is not None else 256
        prompt_ids = srv.engine.tokenizer.encode(prompt)

        limit = srv.engine.max_ctx
        if len(prompt_ids) >= limit:
            self._send_context_error(len(prompt_ids), limit)
            return
        max_tokens = max(1, min(max_tokens, limit - len(prompt_ids)))

        req_id = f"req {srv.next_request_id()}"
        res = srv.run_on_main(
            srv.engine.generate,
            prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            progress_cb=_make_progress_logger(req_id, "completions", False),
        )
        _log_request(req_id, "completions", res)

        self._send_json(
            200,
            {
                "id": f"cmpl-{uuid.uuid4().hex[:24]}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": srv.model_name,
                "choices": [
                    {
                        "index": 0,
                        "text": res.text,
                        "finish_reason": res.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": res.stats.prompt_tokens,
                    "completion_tokens": res.stats.completion_tokens,
                    "total_tokens": res.stats.prompt_tokens + res.stats.completion_tokens,
                },
                "timings": {
                    "prompt_n": res.stats.prompt_tokens,
                    "prompt_ms": round(res.stats.prompt_ms, 3),
                    "prompt_per_second": round(res.stats.prompt_per_second, 2),
                    "predicted_n": res.stats.completion_tokens,
                    "predicted_ms": round(res.stats.predicted_ms, 3),
                    "predicted_per_second": round(res.stats.predicted_per_second, 2),
                    "draft_n": res.stats.draft_n,
                    "draft_n_accepted": res.stats.draft_n_accepted,
                    "mode": res.stats.mode_used,
                },
            },
        )


def _env_path(name: str, fallback: str) -> Path:
    """Read a model path from the environment, with a repo-relative fallback."""
    return Path(os.environ.get(name, fallback)).expanduser()


GIB = 1024**3
MIN_CTX = 1024
AUTO_CTX_CAP = 262144


def mx_active_gib() -> float:
    """MLX-tracked resident bytes, in GiB."""
    return mx.get_active_memory() / GIB


def _total_ram_bytes() -> int:
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def _weights_bytes(model_dir: Path) -> int:
    """Size of the converted safetensors weights, from the HF index when present."""
    index = model_dir / "model.safetensors.index.json"
    try:
        total = json.loads(index.read_text()).get("metadata", {}).get("total_size")
        if total:
            return int(total)
    except (OSError, ValueError):
        pass
    return sum(p.stat().st_size for p in model_dir.glob("*.safetensors"))


def _resolve_max_ctx(requested: str, model_dir: Path) -> tuple[int, dict[str, int]]:
    """Pick a context limit that fits both the model and this machine's RAM."""
    cfg = json.loads((model_dir / "config.json").read_text())
    model_ctx = int(cfg.get("context_length", 0)) or 0
    kv_per_token = Inkling2Cache.kv_bytes_per_token(cfg)
    ram = _total_ram_bytes()
    weights = _weights_bytes(model_dir)
    # Reserve 45% of RAM (min 16 GiB when available) for OS, prefill activations, and Metal scratch.
    reserve = min(ram, max(int(ram * 0.45), 16 * GIB))
    avail = max(0, ram - weights - reserve)
    safe = max(MIN_CTX, int(avail // kv_per_token))
    if model_ctx:
        safe = min(safe, model_ctx)

    text = requested.strip().lower()
    if text in ("auto", ""):
        ctx = min(safe, AUTO_CTX_CAP)
    else:
        ctx = int(requested)
    if ctx > safe:
        _log(
            f"[serve] --max-ctx {ctx} exceeds the memory-safe ceiling {safe} for this machine; "
            f"clamping to {safe}"
        )
        ctx = safe
    if ctx >= 8192:
        ctx = ctx // 8192 * 8192
    ctx = max(MIN_CTX, ctx)
    return ctx, {
        "model_ctx": model_ctx,
        "kv_per_token": kv_per_token,
        "ram": ram,
        "weights": weights,
        "reserve": reserve,
        "safe": safe,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Inkling-2-Mini MLX + DFlash2 OpenAI server")
    p.add_argument(
        "--model",
        type=Path,
        default=_env_path("INKLING_MODEL_DIR", "models/inkling2-mlx-4bit"),
        help="Converted MLX target model directory (env: INKLING_MODEL_DIR)",
    )
    p.add_argument(
        "--draft",
        type=Path,
        default=_env_path("INKLING_DRAFT_DIR", "models/inkling2-dflash2-q8"),
        help="Converted MLX DFlash2 drafter directory (env: INKLING_DRAFT_DIR)",
    )
    p.add_argument("--mode", choices=["plain", "dflash2", "auto"], default="auto")
    p.add_argument("--n-draft-max", type=int, default=5)
    p.add_argument(
        "--max-ctx",
        default=os.environ.get("INKLING_MAX_CTX", "auto"),
        help=(
            "Context window in tokens, or 'auto' to take the largest value that fits "
            "model context_length and this machine's RAM (env: INKLING_MAX_CTX)"
        ),
    )
    p.add_argument("--reasoning-effort", type=str, default="medium")
    p.add_argument(
        "--preallocate",
        action="store_true",
        default=False,
        help="Preallocate the full --max-ctx KV cache at startup instead of growing on demand",
    )
    p.add_argument(
        "--no-preallocate",
        action="store_false",
        dest="preallocate",
        help=argparse.SUPPRESS,
    )
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args()

    max_ctx, ctx_info = _resolve_max_ctx(args.max_ctx, args.model)
    kv_gib = max_ctx * ctx_info["kv_per_token"] / GIB
    kv_mode = f"preallocated {kv_gib:.1f} GiB" if args.preallocate else f"on-demand (max {kv_gib:.1f} GiB)"
    _log(
        f"[serve] context {max_ctx} tokens | KV {kv_mode} | "
        f"weights {ctx_info['weights'] / GIB:.1f} GiB | RAM {ctx_info['ram'] / GIB:.1f} GiB | "
        f"memory-safe ceiling {ctx_info['safe']} tokens"
    )

    t0 = time.perf_counter()
    print(f"Loading Inkling-2-Mini ({args.mode}) from {args.model}...", flush=True)
    engine = InklingEngine(
        model_dir=args.model,
        draft_dir=args.draft if args.mode != "plain" else None,
        mode=args.mode,
        n_draft_max=args.n_draft_max,
        max_ctx=max_ctx,
        warmup=True,
        preallocate_kv=args.preallocate,
    )
    used_gib = mx_active_gib()
    _log(
        f"[serve] resident after load: weights + KV + scratch = {used_gib:.1f} GiB "
        f"({100.0 * used_gib / (ctx_info['ram'] / GIB):.0f}% of RAM)"
    )
    print(
        f"Ready in {time.perf_counter() - t0:.2f}s on http://{args.host}:{args.port} "
        f"(mode={engine.mode}, max_ctx={engine.max_ctx})",
        flush=True,
    )
    req_queue: queue.Queue = queue.Queue()
    server = InklingHTTPServer(
        (args.host, args.port),
        req_queue=req_queue,
        engine=engine,
        model_name="Inkling-2-Mini-Ora",
        default_reasoning_effort=args.reasoning_effort,
    )
    http_thread = threading.Thread(target=server.serve_forever, daemon=True)
    http_thread.start()

    def _stop(_signum: int, _frame: Any) -> None:
        req_queue.put(None)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    try:
        while True:
            item = req_queue.get()
            if item is None:
                break
            fn, q_args, q_kwargs, fut = item
            try:
                fut.set_result(fn(*q_args, **q_kwargs))
            except BaseException as exc:
                fut.set_exception(exc)
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
