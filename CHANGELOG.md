# Changelog

All notable changes to this engine are recorded here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versioning follows
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-01

### Added

- Initial public engine for Inkling-2-Mini on MLX + Metal.
- Tiled 4-bit grouped MoE prefill with fused `situ` (`BM=32`, `BK=64`).
- 2x2 `simdgroup_half8x8` flash attention prefill with on-the-fly indexed
  relative-position bias.
- Fused Block Attention Residuals, ShortConv `l_cache=4`, control gates, and
  DFlash2 convolution kernels.
- DFlash2 speculative decoding with adaptive `auto` mode.
- OpenAI-compatible server (`chat/completions`, `completions`, `models`,
  `health`) with SSE streaming.
- GGUF to MLX safetensors converter for the target and the drafter.
- 1536-token prefill chunking and cache clearing after long prompts.
- Kernel correctness tests, benchmark script, and publishing documentation.

### Measured

- Prefill: 393–412 tok/s at 759–3013 prompt tokens (M4 Pro, 48 GB).
- Decode: 49.7 tok/s mean in `auto` mode.
- Peak footprint: 21 GB.
