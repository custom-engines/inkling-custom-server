#!/usr/bin/env python3
"""Measure memory footprint, TTFT, prefill tok/s, and decode tok/s against a running OpenAI server."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8081
PID = int(sys.argv[2]) if len(sys.argv) > 2 else 0

SHORT_PROMPTS = {
    "prose": "Explain in plain language why unified memory changes the trade-offs for local LLM inference.",
    "math": "A train travels 240 km in 2 hours, then 180 km in 1.5 hours. What is its average speed for the whole journey? Show the steps.",
    "code": "Write a Python function that merges two sorted lists into one sorted list without using sorted() or heapq. Include a docstring.",
}


def make_long_prompt(target_words: int) -> str:
    chunk = (
        "Unified memory architectures allow CPU and GPU cores to access the same physical DRAM pool "
        "without copying tensors across PCIe buses, changing latency and bandwidth trade-offs for "
        "mixture-of-experts language models. "
    )
    words_per_chunk = len(chunk.split())
    reps = max(1, target_words // words_per_chunk)
    return (chunk * reps) + "\nSummarize the key point in one sentence."


def get_mem_mb(pid: int) -> dict[str, float]:
    if pid <= 0:
        return {}
    out: dict[str, float] = {}
    try:
        rss_kb = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip())
        out["rss_gb"] = round(rss_kb / (1024 * 1024), 2)
    except Exception:
        pass
    try:
        fp = subprocess.check_output(["footprint", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL)
        m_cur = re.search(r"phys_footprint:\s+(\d+(?:\.\d+)?)\s*(KB|MB|GB)", fp)
        m_pk = re.search(r"phys_footprint_peak:\s+(\d+(?:\.\d+)?)\s*(KB|MB|GB)", fp)
        scale = {"KB": 1 / (1024 * 1024), "MB": 1 / 1024, "GB": 1.0}
        if m_cur:
            out["footprint_gb"] = round(float(m_cur.group(1)) * scale[m_cur.group(2)], 2)
        if m_pk:
            out["footprint_peak_gb"] = round(float(m_pk.group(1)) * scale[m_pk.group(2)], 2)
    except Exception:
        pass
    return out


def call_chat(content: str, max_tokens: int) -> dict:
    body = json.dumps(
        {
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": max_tokens,
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as r:
        payload = json.load(r)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    tim = payload.get("timings", {})
    usage = payload.get("usage", {})
    return {
        "wall_ms": wall_ms,
        "prompt_n": tim.get("prompt_n") or usage.get("prompt_tokens", 0),
        "prompt_ms": tim.get("prompt_ms", wall_ms),
        "prompt_tok_s": tim.get("prompt_per_second", 0.0),
        "pred_n": usage.get("completion_tokens", 0),
        "pred_tok_s": tim.get("predicted_per_second", 0.0),
    }


def main() -> None:
    mem_idle = get_mem_mb(PID)
    print(f"Memory idle: {mem_idle}")

    short_rows = []
    for k, text in SHORT_PROMPTS.items():
        r = call_chat(text, 256)
        short_rows.append((k, r))
        print(
            f"short/{k:<5} prompt={r['prompt_n']:>3} tok | ttft={r['prompt_ms']:>6.1f} ms "
            f"| prefill={r['prompt_tok_s']:>6.1f} tok/s | decode={r['pred_tok_s']:>5.1f} tok/s"
        )
    mean_dec = sum(r["pred_tok_s"] for _, r in short_rows) / len(short_rows)
    mean_ttft = sum(r["prompt_ms"] for _, r in short_rows) / len(short_rows)
    mean_pref_short = sum(r["prompt_tok_s"] for _, r in short_rows) / len(short_rows)
    print(f"short/mean  ttft={mean_ttft:>6.1f} ms | prefill={mean_pref_short:>6.1f} tok/s | decode={mean_dec:>5.1f} tok/s")

    for target_words in (480, 1950):
        r = call_chat(make_long_prompt(target_words), 1)
        pref = (r["prompt_n"] / (r["wall_ms"] / 1000.0)) if r["wall_ms"] > 0 else 0.0
        print(
            f"long/{r['prompt_n']:>4}t  ttft_wall={r['wall_ms']:>7.1f} ms (prompt_ms={r['prompt_ms']:>7.1f} ms) "
            f"| prefill={r['prompt_tok_s']:>6.1f} tok/s (e2e={pref:>6.1f} tok/s)"
        )

    mem_after = get_mem_mb(PID)
    print(f"Memory peak/after: {mem_after}")


if __name__ == "__main__":
    main()
