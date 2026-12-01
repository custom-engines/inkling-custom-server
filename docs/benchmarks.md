# Benchmarks

## Test machine

| Component | Value |
|---|---|
| Chip | Apple M4 Pro |
| Unified memory | 48 GB |
| OS | macOS (Apple Silicon) |
| Python | 3.12 |
| MLX | 0.32.0 |

## Method

- Server started with `./serve.sh <mode>` at 32k context, `reasoning_effort=none`.
- [`scripts/bench_metrics.py`](../scripts/bench_metrics.py) sends OpenAI chat
  requests and reads the `timings` block from the response, so prefill and
  decode are reported separately.
- Decode prompts: one prose, one math, one code task, greedy sampling.
- Long prompts: repeated neutral text of 759 and 3013 tokens.
- `llama.cpp` baseline: master `e5cd6e34b` with DFlash2, `n_max=5`, 32k context,
  same GGUF source weights.

Treat these numbers as one data point. Thermal state, background load, and
prompt content change them.

## Decode

| Mode | prose | math | code | mean |
|---|---:|---:|---:|---:|
| `llama.cpp` + DFlash2 | 24.5 | 49.0 | 48.8 | 40.8 |
| `plain` | 39.0 | 38.5 | 38.9 | 38.8 |
| `dflash2` | 26.6 | 56.4 | 53.5 | 45.5 |
| **`auto`** | **37.1** | **56.5** | **55.4** | **49.7** |

Units: output tokens per second. `auto` picks plain decode when the drafter
would lose (prose), and speculative decode when draft acceptance is high (math,
code).

## Prefill

| Prompt length | `llama.cpp` + DFlash2 | `plain` | `dflash2` | `auto` |
|---:|---:|---:|---:|---:|
| 32 tokens | 52.8–64.8 tok/s | 115.1 | 113.7 | 114.5 |
| 759 tokens | 221–234 tok/s | 399.8 | 393.4 | 393.1 |
| 3013 tokens | 203 tok/s | **411.8** | 410.7 | 412.5 |

Wall time for the 3013-token prompt: **7.30–7.34 s** (`auto`), down from
~16.5 s before the custom kernels.

## Raw forward scaling

`Inkling2LoopModel.forward` directly, no HTTP, no chunking:

| `T` | Latency | Throughput | Active MLX mem | Peak MLX mem |
|---:|---:|---:|---:|---:|
| 256 | 721.2 ms | 355.0 tok/s | 16.65 GB | 17.08 GB |
| 512 | 1257.7 ms | 407.1 tok/s | 16.65 GB | 17.51 GB |
| 1024 | 2420.8 ms | 423.0 tok/s | 16.65 GB | 17.74 GB |
| 2048 | 4629.7 ms | **442.4 tok/s** | 16.65 GB | 18.01 GB |

## Time to first token

| Mode | Mean TTFT, 32–50 token prompts |
|---|---:|
| `plain` | 345.9 ms |
| `dflash2` | 350.6 ms |
| `auto` | 352.0 ms |

## Memory

| Mode | Idle RSS / footprint | After run / peak footprint |
|---|---:|---:|
| `plain` | 14.09 / 16.0 GB | 16.0 / 20.0 GB |
| `dflash2` | 14.53 / 17.0 GB | 17.0 / 21.0 GB |
| `auto` | 14.58 / 18.0 GB | 17.0 / 21.0 GB |

`engine.py` calls `mx.clear_cache()` after prompts of 512 tokens or more, and
chunks prefill at 1536 tokens. Both keep peak footprint well under the 48 GB
machine limit.

## Reproducing

```bash
./serve.sh auto
python scripts/bench_metrics.py 8080
```

For raw forward numbers, measure `Inkling2LoopModel.forward` with `mx.eval`
inside the timed region and a fresh cache per shape.
