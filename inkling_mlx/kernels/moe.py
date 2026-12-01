"""MoE kernels for Inkling-2-Mini (gather_qmm + fused situ + fused weighted sum)."""

from __future__ import annotations

import mlx.core as mx

_HEADER = r"""
#include <metal_stdlib>
using namespace metal;
"""

# Fused situ(gate, up) on interleaved [..., 2304] -> [..., 1152] fp16
# situ(g, u) = (4 * tanh(g / 4)) * sigmoid(g) * (25 * tanh(u / 25))
_SITU_SOURCE = r"""
    uint idx = thread_position_in_grid.x;
    uint row = idx / 1152;
    uint col = idx % 1152;
    uint base = row * 2304 + col;
    float g = (float)GU[base];
    float u = (float)GU[base + 1152];
    float sg = 1.0f / (1.0f + metal::exp(-g));
    float act = (4.0f * metal::precise::tanh(g * 0.25f)) * sg * (25.0f * metal::precise::tanh(u * 0.04f));
    Act[idx] = (half)act;
"""

# Fused weighted sum across top_k=8 expert outputs: [B, 8, 2304] * [B, 8] -> [B, 2304] f32
_WSUM_SOURCE = r"""
    uint idx = thread_position_in_grid.x;
    uint b = idx / 2304;
    uint d = idx % 2304;
    float acc = 0.0f;
    uint y_base = b * 8 * 2304 + d;
    uint w_base = b * 8;
    for (uint k = 0; k < 8; ++k) {
        acc += (float)Y[y_base + k * 2304] * W[w_base + k];
    }
    Out[idx] = acc;
"""

_SITU_KERNEL = None
_WSUM_KERNEL = None


def _get_kernels():
    global _SITU_KERNEL, _WSUM_KERNEL
    if _SITU_KERNEL is None:
        _SITU_KERNEL = mx.fast.metal_kernel(
            name="inkling_fused_situ_f16",
            input_names=["GU"],
            output_names=["Act"],
            header=_HEADER,
            source=_SITU_SOURCE,
            ensure_row_contiguous=True,
        )
        _WSUM_KERNEL = mx.fast.metal_kernel(
            name="inkling_fused_moe_wsum",
            input_names=["Y", "W"],
            output_names=["Out"],
            header=_HEADER,
            source=_WSUM_SOURCE,
            ensure_row_contiguous=True,
        )
    return _SITU_KERNEL, _WSUM_KERNEL


def inkling_moe_fused(
    x: mx.array,         # [B, 2304] float32 or float16
    top_idx: mx.array,   # [B, 8] int32
    top_w: mx.array,     # [B, 8] float32
    gu_wq: mx.array,     # [128, 2304, 288] uint32
    gu_s: mx.array,      # [128, 2304, 36] float16
    gu_b: mx.array,      # [128, 2304, 36] float16
    dn_wq: mx.array,     # [128, 2304, 144] uint32
    dn_s: mx.array,      # [128, 2304, 18] float16
    dn_b: mx.array,      # [128, 2304, 18] float16
    bits: int = 4,
    group_size: int = 64,
) -> mx.array:
    """Fast MoE forward using MLX gather_qmm + fused situ + fused weighted sum."""
    b_len = x.shape[0]
    xh = x.astype(mx.float16) if x.dtype != mx.float16 else x
    situ_k, wsum_k = _get_kernels()

    h = mx.gather_qmm(
        xh[:, None, None, :],
        gu_wq,
        scales=gu_s,
        biases=gu_b,
        rhs_indices=top_idx,
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode="affine",
    )
    (act,) = situ_k(
        inputs=[h],
        grid=(b_len * 8 * 1152, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b_len, 8, 1, 1152)],
        output_dtypes=[mx.float16],
    )
    y = mx.gather_qmm(
        act,
        dn_wq,
        scales=dn_s,
        biases=dn_b,
        rhs_indices=top_idx,
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode="affine",
    )
    (out,) = wsum_k(
        inputs=[y, top_w],
        grid=(b_len * 2304, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b_len, 2304)],
        output_dtypes=[mx.float32],
    )
    return out
