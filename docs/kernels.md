# Kernel inventory

All kernels are written with `mx.fast.metal_kernel`. Every file exposes plain
Python entry points; callers do not build Metal source themselves.

Default dispatch thresholds are in `inkling_mlx/model_target.py`.

## Attention

### `kernels/attention.py`

| Function | Used when | Notes |
|---|---|---|
| `inkling_flash_attn` | `t_len < 16` | Decode attention over cached KV. Bias table is materialized. |
| `inkling_flash_attn_prefill` | `t_len >= 16` | `BQ=32`, `BK=32`, 2x2 `simdgroup_half8x8`. Each simdgroup holds 16 query rows x 64 head-dim columns. |

The prefill kernel:

- handles GQA 3x by broadcasting 8 KV heads over 24 query heads;
- skips fully masked tiles with warp-level `simd_any` for causal and
  sliding-window masks;
- computes `bias = r_cur @ attn_rel_bias - sink` per key tile;
- supports both `extent = 1024` (sliding window) and `extent = 1024` full-context
  bias extents with different scan lengths.

Measured on an M4 Pro: 2.10x faster on `2048/1152` SWA prefill and 1.79x faster
on `2048` full prefill versus the reference MLX path.

### `kernels/dflash2_attn.py`

`dflash2_noncausal_attn` runs the drafter's non-causal attention over the noise
block plus cached history. Split 0 also processes the block tokens, so the
kernel is used only for the drafter.

## Mixture of experts

### `kernels/moe.py`

`inkling_moe_fused` is the decode path (`t_len <= 8`). It fuses
`gate_up -> situ -> down` for the 8 selected experts per token, specialized for
`D=2304`, `F=1152`, 4-bit groups of 64.

### `kernels/moe_prefill.py`

`inkling_moe_prefill` is the prefill path for `t_len >= 128` with 4-bit,
group-size-64 experts. It dispatches three kernels:

1. `inkling_moe_plan_tiles` — builds a `(token, expert)` tile plan and
   per-tile token masks.
2. `inkling_moe_prefill_gu_situ` — tiled grouped GEMM `BM=32`, `BK=64` for
   `gate` and `up`, with `situ` applied in the epilogue.
3. `inkling_moe_prefill_dn` — the matching `down` projection.

Isolated 48-visit MoE at `T=2048`: **2.87 s**, 2.83x faster than
`mx.gather_qmm(sorted_indices=True)`. For other quantization configs the model
falls back to `mx.gather_qmm`.

## Glue and normalization

### `kernels/glue.py`

| Function | Purpose | Measured |
|---|---|---|
| `fused_block_mix` | Depth-wise Block Attention Residuals over `block_norms` | 0.683 ms vs 2.57 ms (3.76x, `S=5`) |
| `fused_shortconv_l4` | Decode ShortConv, emits `(out, x_tail[3, C])` | — |
| `fused_shortconv_l4_prefill` | 2D `(C/4, T)` coalesced FIR ShortConv for prefill | 0.416 ms vs 1.917 ms (4.6x) |
| `fused_clip_l2` | L2 clip + scale for Q/K/relative vectors | — |
| `fused_control_pair_norm` | fp16 pair RMSNorm for the control gate | — |
| `fused_control_apply` | Applies gain/forget gates | — |
| `fused_control_prefill` | fp16 pair norm + both control projections + apply | 1.41 ms vs 1.93 ms |

### `kernels/dflash2_conv.py`

`fused_dflash2_conv` applies the drafter's causal convolution and writes the
conv tail cache in one dispatch.

## Testing

`tests/test_kernels.py` compares every kernel against naive MLX math, including:

- sliding-window and full attention at `t_len = 1` and `6`;
- non-causal drafter attention;
- the prefill MoE plan/GEMM against `gather_qmm`;
- ShortConv prefill against an explicit unrolled loop;
- control and block-mix fusion against the unfused expressions.

Run with:

```bash
python -m pytest -q tests
```

The tests need a Metal device. A sandboxed shell reports
`No Metal device available`; run them in a normal terminal.
