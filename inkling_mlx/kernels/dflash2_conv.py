"""Fused DFlash2 grouped dynamic convolution Metal kernel."""

from __future__ import annotations

import mlx.core as mx

_HEADER = r"""
#include <metal_stdlib>
using namespace metal;
"""

# Fused DFlash2 conv (kernel_size=2, group_size=16, n_groups=144, D=2304):
# hidden: [T, 2304] float32
# dynamic: [T, 2, 2, 144] float32 (reshaped from [T, 576])
# base: [2, 2, 2304] float32
# side_arr: [1] int32 (0 or 1)
# Grid: (2304, T, 1)
_DFLASH2_CONV_SOURCE = r"""
    uint d = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    uint D = hidden_shape[1];
    if (d >= D) return;

    int side = side_arr[0];
    uint g = d >> 4; // group_size = 16
    // dynamic layout: [T, side=2, kernel=2, n_groups=144]
    uint dyn_base = ((t * 2 + (uint)side) * 2) * 144 + g;
    float c0 = dynamic[dyn_base];
    float c1 = dynamic[dyn_base + 144];

    // base layout: [side=2, kernel=2, D=2304]
    uint b_base = ((uint)side * 2) * D + d;
    float w0 = base[b_base] + c0;
    float w1 = base[b_base + D] + c1;

    float x0 = hidden[t * D + d];
    float x1 = (t > 0) ? hidden[(t - 1) * D + d] : 0.0f;
    Out[t * D + d] = w0 * x0 + w1 * x1;
"""

_KERNEL = None
_SIDE0 = None
_SIDE1 = None


def fused_dflash2_conv(
    hidden: mx.array,   # [T, 2304] float32
    dynamic: mx.array,  # [T, 576] float32
    base: mx.array,     # [2, 2, 2304] float32
    side: int,
) -> mx.array:
    global _KERNEL, _SIDE0, _SIDE1
    if _KERNEL is None:
        _KERNEL = mx.fast.metal_kernel(
            name="inkling_dflash2_conv",
            input_names=["hidden", "dynamic", "base", "side_arr"],
            output_names=["Out"],
            header=_HEADER,
            source=_DFLASH2_CONV_SOURCE,
            ensure_row_contiguous=True,
        )
        _SIDE0 = mx.array([0], dtype=mx.int32)
        _SIDE1 = mx.array([1], dtype=mx.int32)

    t_len, d_dim = hidden.shape
    side_arr = _SIDE0 if side == 0 else _SIDE1
    (out,) = _KERNEL(
        inputs=[hidden, dynamic, base, side_arr],
        grid=(d_dim, t_len, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(t_len, d_dim)],
        output_dtypes=[mx.float32],
    )
    return out
