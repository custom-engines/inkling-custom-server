"""OpenAI-compatible HTTP server for Inkling-2-Mini + DFlash2 on MLX."""

from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import threading
import time
import uuid
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from inkling_mlx.engine import InklingEngine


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
        super().__init__(server_address, _Handler)

    def run_on_main(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        fut: Future = Future()
        self.req_queue.put((fn, args, kwargs, fut))
        return fut.result()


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
        temperature = float(req.get("temperature", 0.0))
        top_p = float(req.get("top_p", 1.0))
        max_tokens = int(req.get("max_tokens", 1024))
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

        res = srv.run_on_main(
            srv.engine.generate,
            prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        now = int(time.time())
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        timings = {
            "prompt_n": res.stats.prompt_tokens,
            "prompt_ms": round(res.stats.prompt_ms, 3),
            "prompt_per_second": round(res.stats.prompt_per_second, 2),
            "predicted_n": res.stats.completion_tokens,
            "predicted_ms": round(res.stats.predicted_ms, 3),
            "predicted_per_second": round(res.stats.predicted_per_second, 2),
            "draft_n": res.stats.draft_n,
            "draft_n_accepted": res.stats.draft_n_accepted,
        }

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            delta: dict[str, Any] = {"role": "assistant"}
            if res.reasoning_content:
                delta["reasoning_content"] = res.reasoning_content
            if res.content:
                delta["content"] = res.content

            chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": now,
                "model": srv.model_name,
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            self.wfile.write(
                f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
            )
            end_chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": now,
                "model": srv.model_name,
                "choices": [
                    {"index": 0, "delta": {}, "finish_reason": res.finish_reason}
                ],
                "usage": {
                    "prompt_tokens": res.stats.prompt_tokens,
                    "completion_tokens": res.stats.completion_tokens,
                    "total_tokens": res.stats.prompt_tokens
                    + res.stats.completion_tokens,
                },
                "timings": timings,
            }
            self.wfile.write(
                f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n".encode("utf-8")
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        msg: dict[str, Any] = {"role": "assistant", "content": res.content}
        if res.reasoning_content:
            msg["reasoning_content"] = res.reasoning_content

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
                    "total_tokens": res.stats.prompt_tokens
                    + res.stats.completion_tokens,
                },
                "timings": timings,
            },
        )

    def _handle_completions(self, srv: InklingHTTPServer) -> None:
        req = self._read_json()
        prompt = req.get("prompt", "")
        temperature = float(req.get("temperature", 0.0))
        top_p = float(req.get("top_p", 1.0))
        max_tokens = int(req.get("max_tokens", 256))
        prompt_ids = srv.engine.tokenizer.encode(prompt)

        res = srv.run_on_main(
            srv.engine.generate,
            prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )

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
                    "total_tokens": res.stats.prompt_tokens
                    + res.stats.completion_tokens,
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
                },
            },
        )


def _env_path(name: str, fallback: str) -> Path:
    """Read a model path from the environment, with a repo-relative fallback."""
    return Path(os.environ.get(name, fallback)).expanduser()


def main() -> None:
    p = argparse.ArgumentParser(
        description="Inkling-2-Mini MLX + DFlash2 OpenAI server"
    )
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
    p.add_argument("--max-ctx", type=int, default=32768)
    p.add_argument("--reasoning-effort", type=str, default="none")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args()

    t0 = time.perf_counter()
    print(f"Loading Inkling-2-Mini ({args.mode}) from {args.model}...")
    engine = InklingEngine(
        model_dir=args.model,
        draft_dir=args.draft if args.mode != "plain" else None,
        mode=args.mode,
        n_draft_max=args.n_draft_max,
        max_ctx=args.max_ctx,
        warmup=True,
    )
    print(
        f"Ready in {time.perf_counter() - t0:.2f}s on http://{args.host}:{args.port} (mode={engine.mode})",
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
