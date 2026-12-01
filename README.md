# CEM — Inkling-2-Mini on MLX + Metal

**CEM — Custom Engines for Models.** Hand-tuned inference engines for open models.

This repo is the first engine: a custom Apple Silicon inference stack for
**Inkling-2-Mini**, a 24-layer looped mixture-of-experts transformer with
DFlash2 speculative decoding. It replaces the generic `llama.cpp` Metal path
with purpose-built Metal kernels for this model's shapes and runs behind an
OpenAI-compatible HTTP endpoint.

> Status: research-grade engine, single-request serving, Apple Silicon only.
> Weights are not included. See [Model weights](#model-weights).

## Results

Measured on an M4 Pro with 48 GB unified memory, 32k context, greedy decode,
[`scripts/bench_metrics.py`](scripts/bench_metrics.py). Numbers are one data
point on one machine, not a guarantee.

| Workload | `llama.cpp` + DFlash2 | **this engine (`auto`)** | Speedup |
|---|---:|---:|---:|
| Prefill, 759 prompt tokens | 221–234 tok/s | **393 tok/s** | ~1.7x |
| Prefill, 3013 prompt tokens | 203 tok/s | **412 tok/s** | **2.0x** |
| Decode, prose | 24.5 tok/s | 37.1 tok/s | 1.5x |
| Decode, math | 49.0 tok/s | 56.5 tok/s | 1.15x |
| Decode, code | 48.8 tok/s | 55.4 tok/s | 1.14x |
| Decode, mean | 40.8 tok/s | **49.7 tok/s** | 1.2x |
| Peak memory footprint | — | 21 GB | — |

Raw `Inkling2LoopModel.forward` prefill scaling, no chunking:

| Tokens | Latency | Throughput |
|---:|---:|---:|
| 256 | 721 ms | 355 tok/s |
| 512 | 1258 ms | 407 tok/s |
| 1024 | 2421 ms | 423 tok/s |
| 2048 | 4630 ms | **442 tok/s** |

## Why it is fast

Generic Metal inference spends most of its time on small dispatches and
dequantization for a model with 128 experts and `top_k=8`. This engine targets
that directly:

1. **Tiled MoE prefill** ([`kernels/moe_prefill.py`](inkling_mlx/kernels/moe_prefill.py)) —
   4-bit grouped GEMM (`BM=32`, `BK=64`) with `situ(gate, up)` fused into the
   `gate_up` epilogue. 2.83x faster than `mx.gather_qmm` for a full 48-visit
   forward at `T=2048`.
2. **Flash attention prefill** ([`kernels/attention.py`](inkling_mlx/kernels/attention.py)) —
   tiled `BQ=32`/`BK=32`, 2x2 `simdgroup_half8x8`, GQA 3x, and the model's
   indexed relative-position bias computed on the fly. Removes the
   `[T, 24, 1025]` fp32 bias table. 1.79x–2.10x faster.
3. **Fused glue kernels** ([`kernels/glue.py`](inkling_mlx/kernels/glue.py)) —
   Block Attention Residuals mixer (3.76x), ShortConv `l_cache=4` (4.6x), and
   control gates in one pass each.
4. **1536-token prefill chunks** so every dispatch runs at high occupancy and
   peak memory stays bounded.

Full kernel inventory: [docs/kernels.md](docs/kernels.md).
Model internals: [docs/architecture.md](docs/architecture.md).

## Quickstart

Requires macOS on Apple Silicon, Python 3.11+, and a working `mlx` install.

```bash
git clone https://github.com/custom-engines/cem-inkling2-mlx.git
cd cem-inkling2-mlx
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
```

### 1. Get the source GGUFs

Place these files under `models/gguf/` (or set the paths in the commands below):

- `Inkling-2-Mini-Ora-2.6bpw.gguf` — target model
- `Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf` — DFlash2 drafter

### 2. Convert to MLX safetensors

Conversion needs `llama.cpp` once, for its ggml dequantization code:

```bash
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cmake -B ~/llama.cpp/build -S ~/llama.cpp -DCMAKE_BUILD_TYPE=Release
cmake --build ~/llama.cpp/build --target ggml-base -j

LLAMA_CPP_DIR=~/llama.cpp ./scripts/build_dequant.sh
python -m inkling_mlx.convert \
  --target-gguf models/gguf/Inkling-2-Mini-Ora-2.6bpw.gguf \
  --target-out  models/inkling2-mlx-4bit \
  --draft-gguf  models/gguf/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf \
  --draft-out   models/inkling2-dflash2-q8
```

Defaults match the layout above, so `python -m inkling_mlx.convert` with
environment variables also works:

```bash
export INKLING_TARGET_GGUF=models/gguf/Inkling-2-Mini-Ora-2.6bpw.gguf
export INKLING_DRAFT_GGUF=models/gguf/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf
```

### 3. Serve

```bash
./serve.sh auto          # adaptive DFlash2 + plain fallback (default, fastest)
./serve.sh dflash2       # pure speculative decoding
./serve.sh plain         # plain B=1 decode, no drafter
```

Then:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Inkling-2-Mini-Ora","messages":[{"role":"user","content":"Explain unified memory in one sentence."}]}'
```

Endpoints: `POST /v1/chat/completions` (streaming and non-streaming),
`POST /v1/completions`, `GET /v1/models`, `GET /health`.

### 4. Benchmark

```bash
python scripts/bench_metrics.py 8080
```

### 5. Test kernels

```bash
python -m pytest -q tests
```

Each kernel is checked against a naive MLX reference, including non-causal
DFlash2 attention and the sampled-token path. Tests need a Metal device, so run
them outside a sandboxed shell.

## Modes

| Mode | Decode | When to use |
|---|---|---|
| `plain` | B=1, pipelined | Sampling with `temperature > 0`; debugging |
| `dflash2` | 6-token verify block, `n_max=5` | Fixed greedy workloads |
| `auto` | Chooses per request | Default; best mean throughput |

Speculative decoding is exact under greedy sampling: accept/reject uses the
target logits, so output matches `plain`.

## Repository layout

```
inkling_mlx/
  model_target.py      target model: 48 layer visits, caches, mx.compile
  model_dflash2.py     DFlash2 drafter and draft block
  engine.py            prefill chunking, plain/dflash2/auto decode loop
  server.py            OpenAI-compatible HTTP server
  convert.py           GGUF -> MLX safetensors converter
  gguf_reader.py       GGUF parser (+ small ggml dequant shim)
  chat_template.py     tokenizer + Inkling chat template
  kernels/             custom Metal kernels
scripts/
  build_dequant.sh     build the ggml dequant shim
  bench_metrics.py     TTFT, prefill and decode benchmark
tests/test_kernels.py  kernel unit tests
docs/                  architecture, kernels, benchmarks, publishing guide
```

## Model weights

This repository contains **code only**. It does not redistribute model weights.

Inkling-2-Mini weights, the DFlash2 drafter, and any fine-tunes remain under
their upstream licenses. Review those licenses before you download, convert, or
redistribute weights, and check whether commercial use is allowed. The MIT /
Apache-2.0 license on this code does not grant rights to the weights.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Security reports: [SECURITY.md](SECURITY.md).
Engine conventions for new models: [docs/publishing.md](docs/publishing.md).

## License

Code is licensed under the Apache License 2.0. See [LICENSE](LICENSE) and
[NOTICE](NOTICE).
