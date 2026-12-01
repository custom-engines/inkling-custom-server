"""Fused layer-glue Metal kernels (shortconv l=4, L2 clip, control gate) for Inkling-2-Mini."""

from __future__ import annotations

import math
import struct
import mlx.core as mx

_HEADER = r"""
#include <metal_stdlib>
using namespace metal;
"""

# Fused ShortConv (l_cache=4) static-only for B=1..8.
# Inputs:
#   cur: [T, C] float32
#   hist: [3, C] float32 (last 3 tokens before cur)
#   weight: [C, 4] float32
# Outputs:
#   out: [T, C] float32
#   x_full: [3 + T, C] float32 (hist + cur, so caller slices new hist after rollback!)
# Grid: (C, T, 1) for out; actually we can launch (C, 1, 1) and loop over T (T <= 8)!
# Looping over T in 1 kernel computes BOTH out[0..T-1, c] AND copies hist/cur into x_full in 1 launch!
_SCONV_STATIC_SOURCE = r"""
    uint c = thread_position_in_grid.x;
    uint C = cur_shape[1];
    uint T = cur_shape[0];
    if (c >= C) return;

    float w0 = weight[c * 4 + 0];
    float w1 = weight[c * 4 + 1];
    float w2 = weight[c * 4 + 2];
    float w3 = weight[c * 4 + 3];

    float h0 = hist[0 * C + c];
    float h1 = hist[1 * C + c];
    float h2 = hist[2 * C + c];

    x_full[0 * C + c] = h0;
    x_full[1 * C + c] = h1;
    x_full[2 * C + c] = h2;

    const float scale = 0.4472135955f; // 1 / sqrt(5)

    for (uint t = 0; t < T; ++t) {
        float x3 = cur[t * C + c];
        x_full[(3 + t) * C + c] = x3;
        float conv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x3;
        out[t * C + c] = (x3 + conv) * scale;
        h0 = h1;
        h1 = h2;
        h2 = x3;
    }
"""

# Fused ShortConv (l_cache=4) WITH dynamic taps (for full-attn K and V).
# dyn: [T, H_kv, 4] float32 (lag 0 = newest x3, lag 3 = oldest h0)
_SCONV_DYN_SOURCE = r"""
    uint c = thread_position_in_grid.x;
    uint C = cur_shape[1];
    uint T = cur_shape[0];
    if (c >= C) return;

    uint H_kv = dyn_shape[1];
    uint hdim = C / H_kv;
    uint h = c / hdim;

    float w0 = weight[c * 4 + 0];
    float w1 = weight[c * 4 + 1];
    float w2 = weight[c * 4 + 2];
    float w3 = weight[c * 4 + 3];

    float h0 = hist[0 * C + c];
    float h1 = hist[1 * C + c];
    float h2 = hist[2 * C + c];

    x_full[0 * C + c] = h0;
    x_full[1 * C + c] = h1;
    x_full[2 * C + c] = h2;

    const float scale = 1.0f / 3.0f; // 1 / sqrt(9)

    for (uint t = 0; t < T; ++t) {
        float x3 = cur[t * C + c];
        x_full[(3 + t) * C + c] = x3;
        uint d_base = (t * H_kv + h) * 4;
        float d0 = dyn[d_base + 3]; // lag 3 -> h0
        float d1 = dyn[d_base + 2]; // lag 2 -> h1
        float d2 = dyn[d_base + 1]; // lag 1 -> h2
        float d3 = dyn[d_base + 0]; // lag 0 -> x3
        float conv = (w0 + d0) * h0 + (w1 + d1) * h1 + (w2 + d2) * h2 + (w3 + d3) * x3;
        out[t * C + c] = (x3 + conv) * scale;
        h0 = h1;
        h1 = h2;
        h2 = x3;
    }
"""

# Fused L2 clip: x = x * scale; x * (t / max(||x||_2, t))
# Supports head_dim=128 (4 floats/lane, 32 threads/row) and n_rel=16 (1 float/lane, 16 threads/row, padded 32).
# Grid: (32, H, T), Threadgroup: (32, 1, 1)
_CLIP_128_SOURCE = r"""
    uint lane = thread_position_in_threadgroup.x; // 0..31
    uint h = threadgroup_position_in_grid.y;
    uint t = threadgroup_position_in_grid.z;
    uint H = X_shape[1];
    uint base = (t * H + h) * 128 + lane * 4;
    float4 x4 = *(const device float4 *)(X + base);
    if (has_scale[0] != 0) {
        uint si = h * 128 + lane * 4;
        x4 *= float4(Scale[si], Scale[si + 1], Scale[si + 2], Scale[si + 3]);
    }
    float ss = simd_sum(dot(x4, x4));
    float thresh = as_type<float>(has_scale[1]);
    float factor = thresh / max(metal::sqrt(ss), thresh);
    *(device float4 *)(Out + base) = x4 * factor;
"""

_CLIP_16_SOURCE = r"""
    uint lane = thread_position_in_threadgroup.x; // 0..31
    uint h = threadgroup_position_in_grid.y;
    uint t = threadgroup_position_in_grid.z;
    uint H = X_shape[1];
    float x = (lane < 16) ? X[(t * H + h) * 16 + lane] : 0.0f;
    if (lane < 16 && has_scale[0] != 0) {
        x *= Scale[h * 16 + lane];
    }
    float ss = simd_sum(x * x);
    float thresh = as_type<float>(has_scale[1]);
    float factor = thresh / max(metal::sqrt(ss), thresh);
    if (lane < 16) {
        Out[(t * H + h) * 16 + lane] = x * factor;
    }
"""

# Fused RMSNorm(cur) || RMSNorm(msg) -> [T, 2D] fp32
# Grid: (128, 2, T), Threadgroup: (128, 1, 1) -> y=0 does cur into [0..D), y=1 does msg into [D..2D)
_PAIR_NORM_SOURCE = r"""
    uint tid = thread_position_in_threadgroup.x; // 0..127
    uint sgid = tid >> 5;
    uint lane = tid & 31;
    uint which = threadgroup_position_in_grid.y; // 0 or 1
    uint t = threadgroup_position_in_grid.z;
    uint D = Cur_shape[1]; // 2304 -> 18 floats/thread? Better: loop stride 128 floats!

    const device float * src = (which == 0) ? (Cur + t * D) : (Msg + t * D);
    float ss = 0.0f;
    for (uint i = tid; i < D; i += 128) {
        float v = src[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float tg_ss[4];
    if (lane == 0) tg_ss[sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_ss = tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3];
    float inv = metal::rsqrt(tot_ss / (float)D + 1e-6f);

    device float * dst = Out + t * (2 * D) + which * D;
    for (uint i = tid; i < D; i += 128) {
        dst[i] = src[i] * inv;
    }
"""

# Fused control apply: cur - tanh(forget) * cur + tanh(gain) * msg
_CTRL_APPLY_SOURCE = r"""
    uint idx = thread_position_in_grid.x;
    float c = Cur[idx];
    float m = Msg[idx];
    float g = metal::precise::tanh(Gain_in[idx]);
    float f = metal::precise::tanh(Forget_in[idx]);
    Out[idx] = c - f * c + g * m;
"""

# Prefill 2D coalesced ShortConv (l_cache=4): outputs out[T, C] and x_tail[3, C].
_SCONV_STATIC_PREFILL_SOURCE = r"""
    uint c = thread_position_in_grid.x * 4;
    uint t = thread_position_in_grid.y;
    uint C = cur_shape[1], T = cur_shape[0];
    if (c >= C || t >= T) return;

    float4 x0 = (t >= 3) ? *(const device float4 *)(cur + (t - 3) * C + c) : *(const device float4 *)(hist + t * C + c);
    float4 x1 = (t >= 2) ? *(const device float4 *)(cur + (t - 2) * C + c) : *(const device float4 *)(hist + (t + 1) * C + c);
    float4 x2 = (t >= 1) ? *(const device float4 *)(cur + (t - 1) * C + c) : *(const device float4 *)(hist + (t + 2) * C + c);
    float4 x3 = *(const device float4 *)(cur + t * C + c);

    float4 w0 = float4(weight[(c+0)*4+0], weight[(c+1)*4+0], weight[(c+2)*4+0], weight[(c+3)*4+0]);
    float4 w1 = float4(weight[(c+0)*4+1], weight[(c+1)*4+1], weight[(c+2)*4+1], weight[(c+3)*4+1]);
    float4 w2 = float4(weight[(c+0)*4+2], weight[(c+1)*4+2], weight[(c+2)*4+2], weight[(c+3)*4+2]);
    float4 w3 = float4(weight[(c+0)*4+3], weight[(c+1)*4+3], weight[(c+2)*4+3], weight[(c+3)*4+3]);

    const float scale = 0.4472135955f;
    float4 conv = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
    *(device float4 *)(out + t * C + c) = (x3 + conv) * scale;

    if (t + 3 >= T) {
        uint ti = t + 3 - T;
        *(device float4 *)(x_tail + ti * C + c) = x3;
    }
"""

_SCONV_DYN_PREFILL_SOURCE = r"""
    uint c = thread_position_in_grid.x * 4;
    uint t = thread_position_in_grid.y;
    uint C = cur_shape[1], T = cur_shape[0];
    if (c >= C || t >= T) return;

    uint H_kv = dyn_shape[1];
    uint hdim = C / H_kv;
    uint h = c / hdim;
    float4 dvec = *(const device float4 *)(dyn + (t * H_kv + h) * 4);

    float4 x0 = (t >= 3) ? *(const device float4 *)(cur + (t - 3) * C + c) : *(const device float4 *)(hist + t * C + c);
    float4 x1 = (t >= 2) ? *(const device float4 *)(cur + (t - 2) * C + c) : *(const device float4 *)(hist + (t + 1) * C + c);
    float4 x2 = (t >= 1) ? *(const device float4 *)(cur + (t - 1) * C + c) : *(const device float4 *)(hist + (t + 2) * C + c);
    float4 x3 = *(const device float4 *)(cur + t * C + c);

    float4 w0 = float4(weight[(c+0)*4+0], weight[(c+1)*4+0], weight[(c+2)*4+0], weight[(c+3)*4+0]) + dvec.w;
    float4 w1 = float4(weight[(c+0)*4+1], weight[(c+1)*4+1], weight[(c+2)*4+1], weight[(c+3)*4+1]) + dvec.z;
    float4 w2 = float4(weight[(c+0)*4+2], weight[(c+1)*4+2], weight[(c+2)*4+2], weight[(c+3)*4+2]) + dvec.y;
    float4 w3 = float4(weight[(c+0)*4+3], weight[(c+1)*4+3], weight[(c+2)*4+3], weight[(c+3)*4+3]) + dvec.x;

    const float scale = 1.0f / 3.0f;
    float4 conv = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
    *(device float4 *)(out + t * C + c) = (x3 + conv) * scale;

    if (t + 3 >= T) {
        uint ti = t + 3 - T;
        *(device float4 *)(x_tail + ti * C + c) = x3;
    }
"""

_PAIR_NORM_H16_SOURCE = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sgid = tid >> 5, lane = tid & 31;
    uint which = threadgroup_position_in_grid.y;
    uint t = threadgroup_position_in_grid.z;
    uint D = Cur_shape[1];
    const device float * src = (which == 0) ? (Cur + t * D) : (Msg + t * D);
    float ss = 0.0f;
    for (uint i = tid * 4; i < D; i += 512) {
        float4 v = *(const device float4 *)(src + i);
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    threadgroup float tg_ss[4];
    if (lane == 0) tg_ss[sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = metal::rsqrt((tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3]) / (float)D + 1e-6f);
    device half * dst = Out + t * (2 * D) + which * D;
    for (uint i = tid * 4; i < D; i += 512) {
        *(device half4 *)(dst + i) = half4(*(const device float4 *)(src + i) * inv);
    }
"""

_CTRL_APPLY_H16_SOURCE = r"""
    uint t = thread_position_in_grid.y;
    uint d = thread_position_in_grid.x * 4;
    uint D = Cur_shape[1];
    if (d >= D) return;
    float4 c = *(const device float4 *)(Cur + t * D + d);
    float4 m = *(const device float4 *)(Msg + t * D + d);
    float4 g = metal::precise::tanh(float4(*(const device half4 *)(GF + t * (2 * D) + d)));
    float4 f = metal::precise::tanh(float4(*(const device half4 *)(GF + t * (2 * D) + D + d)));
    *(device float4 *)(Out + t * D + d) = c - f * c + g * m;
"""

_KERNELS = None
_PREFILL_GLUE_KERNELS = None
_MIX_KERNELS: dict[int, object] = {}


def _get_prefill_glue_kernels():
    global _PREFILL_GLUE_KERNELS
    if _PREFILL_GLUE_KERNELS is None:
        sc_s = mx.fast.metal_kernel(
            name="inkling_sconv_static_pf",
            input_names=["cur", "hist", "weight"],
            output_names=["out", "x_tail"],
            header=_HEADER,
            source=_SCONV_STATIC_PREFILL_SOURCE,
            ensure_row_contiguous=True,
        )
        sc_d = mx.fast.metal_kernel(
            name="inkling_sconv_dyn_pf",
            input_names=["cur", "hist", "weight", "dyn"],
            output_names=["out", "x_tail"],
            header=_HEADER,
            source=_SCONV_DYN_PREFILL_SOURCE,
            ensure_row_contiguous=True,
        )
        pn16 = mx.fast.metal_kernel(
            name="inkling_pair_norm_h16",
            input_names=["Cur", "Msg"],
            output_names=["Out"],
            header=_HEADER,
            source=_PAIR_NORM_H16_SOURCE,
            ensure_row_contiguous=True,
        )
        ca16 = mx.fast.metal_kernel(
            name="inkling_ctrl_apply_h16",
            input_names=["Cur", "Msg", "GF"],
            output_names=["Out"],
            header=_HEADER,
            source=_CTRL_APPLY_H16_SOURCE,
            ensure_row_contiguous=True,
        )
        _PREFILL_GLUE_KERNELS = (sc_s, sc_d, pn16, ca16)
    return _PREFILL_GLUE_KERNELS


def _get_mix_kernel(num_blocks: int):
    k = _MIX_KERNELS.get(num_blocks)
    if k is not None:
        return k
    s_tot = num_blocks + 1
    b_names = [f"b{i}" for i in range(num_blocks)]
    ptrs = "\n".join([f"    const device float * pb{i} = b{i} + t * D;" for i in range(num_blocks)])
    loads_1 = "\n".join([f"        float4 v{i} = *(const device float4 *)(pb{i} + i);" for i in range(num_blocks)])
    dots_1 = "\n".join([f"            dots[q][{i}] += dot(qv, v{i});" for i in range(num_blocks)])
    sums_w = " + ".join([f"tg_w[q][{i}] * v{i}" for i in range(num_blocks)] + [f"tg_w[q][{num_blocks}] * v{num_blocks}"])
    source = f"""
    uint tid = thread_position_in_threadgroup.x;
    uint sgid = tid >> 5, lane = tid & 31;
    uint t = threadgroup_position_in_grid.y;
    uint n_q = query_shape[0]; // 1..4
    uint D = cur_shape[1];     // 2304
    float scale = 1.0f / metal::sqrt((float)D);

    threadgroup float tg_cur[2304];
    float ss = 0.0f;
    const device float * pc = cur + t * D;
    for (uint i = tid * 4; i < D; i += 512) {{
        float4 v = *(const device float4 *)(pc + i);
        ss += dot(v, v);
        *(threadgroup float4 *)(tg_cur + i) = v;
    }}
    ss = simd_sum(ss);
    threadgroup float tg_ss[4];
    if (lane == 0) tg_ss[sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = metal::rsqrt((tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3]) / (float)D + 1e-6f);
    for (uint i = tid * 4; i < D; i += 512) {{
        *(threadgroup float4 *)(tg_cur + i) *= inv;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float dots[4][{s_tot}];
    for (uint q = 0; q < 4; ++q) for (uint s = 0; s < {s_tot}; ++s) dots[q][s] = 0.0f;
{ptrs}
    for (uint i = tid * 4; i < D; i += 512) {{
{loads_1}
        float4 v{num_blocks} = *(const threadgroup float4 *)(tg_cur + i);
        for (uint q = 0; q < n_q; ++q) {{
            float4 qv = *(const device float4 *)(query + q * D + i);
{dots_1}
            dots[q][{num_blocks}] += dot(qv, v{num_blocks});
        }}
    }}
    threadgroup float tg_sc[4][{s_tot}][4];
    for (uint q = 0; q < n_q; ++q) {{
        for (uint s = 0; s < {s_tot}; ++s) {{
            float dsum = simd_sum(dots[q][s]);
            if (lane == 0) tg_sc[q][s][sgid] = dsum;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float tg_w[4][{s_tot}];
    if (tid < n_q) {{
        uint q = tid;
        float sc[{s_tot}];
        float mxv = -INFINITY;
        for (uint s = 0; s < {s_tot}; ++s) {{
            sc[s] = (tg_sc[q][s][0] + tg_sc[q][s][1] + tg_sc[q][s][2] + tg_sc[q][s][3]) * scale;
            mxv = max(mxv, sc[s]);
        }}
        float lsum = 0.0f;
        for (uint s = 0; s < {s_tot}; ++s) {{ sc[s] = metal::exp(sc[s] - mxv); lsum += sc[s]; }}
        float invl = 1.0f / lsum;
        for (uint s = 0; s < {s_tot}; ++s) tg_w[q][s] = sc[s] * invl;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid * 4; i < D; i += 512) {{
{loads_1}
        float4 v{num_blocks} = *(const threadgroup float4 *)(tg_cur + i);
        for (uint q = 0; q < n_q; ++q) {{
            float4 res = {sums_w};
            *(device float4 *)(Out + (t * n_q + q) * D + i) = res;
        }}
    }}
"""
    k = mx.fast.metal_kernel(
        name=f"inkling_block_mix_{num_blocks}",
        input_names=["cur", "query", *b_names],
        output_names=["Out"],
        header=_HEADER,
        source=source,
        ensure_row_contiguous=True,
    )
    _MIX_KERNELS[num_blocks] = k
    return k


def _get_kernels():
    global _KERNELS
    if _KERNELS is None:
        sconv_s = mx.fast.metal_kernel(
            name="inkling_sconv_static",
            input_names=["cur", "hist", "weight"],
            output_names=["out", "x_full"],
            header=_HEADER,
            source=_SCONV_STATIC_SOURCE,
            ensure_row_contiguous=True,
        )
        sconv_d = mx.fast.metal_kernel(
            name="inkling_sconv_dyn",
            input_names=["cur", "hist", "weight", "dyn"],
            output_names=["out", "x_full"],
            header=_HEADER,
            source=_SCONV_DYN_SOURCE,
            ensure_row_contiguous=True,
        )
        clip128 = mx.fast.metal_kernel(
            name="inkling_clip_128",
            input_names=["X", "Scale", "has_scale"],
            output_names=["Out"],
            header=_HEADER,
            source=_CLIP_128_SOURCE,
            ensure_row_contiguous=True,
        )
        clip16 = mx.fast.metal_kernel(
            name="inkling_clip_16",
            input_names=["X", "Scale", "has_scale"],
            output_names=["Out"],
            header=_HEADER,
            source=_CLIP_16_SOURCE,
            ensure_row_contiguous=True,
        )
        pair_norm = mx.fast.metal_kernel(
            name="inkling_pair_norm",
            input_names=["Cur", "Msg"],
            output_names=["Out"],
            header=_HEADER,
            source=_PAIR_NORM_SOURCE,
            ensure_row_contiguous=True,
        )
        ctrl_apply = mx.fast.metal_kernel(
            name="inkling_ctrl_apply",
            input_names=["Cur", "Msg", "Gain_in", "Forget_in"],
            output_names=["Out"],
            header=_HEADER,
            source=_CTRL_APPLY_SOURCE,
            ensure_row_contiguous=True,
        )
        _KERNELS = (sconv_s, sconv_d, clip128, clip16, pair_norm, ctrl_apply)
    return _KERNELS


def _f32_bits(v: float) -> int:
    return struct.unpack("<i", struct.pack("<f", v))[0]


_DUMMY_SCALE = mx.zeros((1,), dtype=mx.float32)


def fused_shortconv_l4(
    cur: mx.array,           # [T, C] float32
    hist: mx.array,          # [3, C] float32
    weight: mx.array,        # [C, 4] float32
    dyn: mx.array | None,    # [T, H_kv, 4] float32 or None
) -> tuple[mx.array, mx.array]:
    """Run causal shortconv (l=4) and return (out [T, C], x_full [3+T, C])."""
    t_len, c_dim = cur.shape
    sconv_s, sconv_d, *_ = _get_kernels()
    if dyn is None:
        out, x_full = sconv_s(
            inputs=[cur, hist, weight],
            grid=(c_dim, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(t_len, c_dim), (3 + t_len, c_dim)],
            output_dtypes=[mx.float32, mx.float32],
        )
    else:
        out, x_full = sconv_d(
            inputs=[cur, hist, weight, dyn],
            grid=(c_dim, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(t_len, c_dim), (3 + t_len, c_dim)],
            output_dtypes=[mx.float32, mx.float32],
        )
    return out, x_full


def fused_clip_l2(x: mx.array, scale: mx.array | None, threshold: float) -> mx.array:
    """Fused (x * scale) + L2 clip to threshold for head_dim=128 or n_rel=16."""
    t_len, n_head, dim = x.shape
    _, _, clip128, clip16, _, _ = _get_kernels()
    params = mx.array([1 if scale is not None else 0, _f32_bits(threshold)], dtype=mx.int32)
    sc = scale if scale is not None else _DUMMY_SCALE
    k = clip128 if dim == 128 else clip16
    (out,) = k(
        inputs=[x, sc, params],
        grid=(32, n_head, t_len),
        threadgroup=(32, 1, 1),
        output_shapes=[(t_len, n_head, dim)],
        output_dtypes=[mx.float32],
    )
    return out


def fused_control_pair_norm(cur: mx.array, msg: mx.array) -> mx.array:
    """Compute concat(rms_norm(cur), rms_norm(msg)) in one kernel."""
    t_len, d_dim = cur.shape
    _, _, _, _, pair_norm, _ = _get_kernels()
    (out,) = pair_norm(
        inputs=[cur, msg],
        grid=(128, 2, t_len),
        threadgroup=(128, 1, 1),
        output_shapes=[(t_len, 2 * d_dim)],
        output_dtypes=[mx.float32],
    )
    return out


def fused_control_apply(
    cur: mx.array, msg: mx.array, gain_in: mx.array, forget_in: mx.array
) -> mx.array:
    """Compute cur - tanh(forget_in)*cur + tanh(gain_in)*msg in one kernel."""
    t_len, d_dim = cur.shape
    _, _, _, _, _, ctrl_apply = _get_kernels()
    (out,) = ctrl_apply(
        inputs=[cur, msg, gain_in, forget_in],
        grid=(t_len * d_dim, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(t_len, d_dim)],
        output_dtypes=[mx.float32],
    )
    return out


def fused_shortconv_l4_prefill(
    cur: mx.array,           # [T, C] float32
    hist: mx.array,          # [3, C] float32
    weight: mx.array,        # [C, 4] float32
    dyn: mx.array | None,    # [T, H_kv, 4] float32 or None
) -> tuple[mx.array, mx.array]:
    """2D coalesced causal shortconv (l=4) for prefill: returns (out [T, C], x_tail [3, C])."""
    t_len, c_dim = cur.shape
    sc_s, sc_d, _, _ = _get_prefill_glue_kernels()
    if dyn is None:
        out, x_tail = sc_s(
            inputs=[cur, hist, weight],
            grid=(c_dim // 4, t_len, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(t_len, c_dim), (3, c_dim)],
            output_dtypes=[mx.float32, mx.float32],
        )
    else:
        out, x_tail = sc_d(
            inputs=[cur, hist, weight, dyn],
            grid=(c_dim // 4, t_len, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(t_len, c_dim), (3, c_dim)],
            output_dtypes=[mx.float32, mx.float32],
        )
    return out, x_tail


def fused_block_mix(block_norms: list[mx.array], cur: mx.array, query: mx.array) -> mx.array:
    """Single-pass depth-wise Block Attention Residuals mix without mx.stack."""
    t_len, d_dim = cur.shape
    if query.ndim == 1:
        query = query[None, :]
    n_q = query.shape[0]
    k_fn = _get_mix_kernel(len(block_norms))
    (out,) = k_fn(
        inputs=[cur, query, *block_norms],
        grid=(128, t_len, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(t_len, n_q, d_dim)],
        output_dtypes=[mx.float32],
    )
    return out


def fused_control_prefill(
    cur: mx.array, msg: mx.array, wd_h16: mx.array, wgf_h16: mx.array
) -> mx.array:
    """Fast fp16-projection loop control apply for prefill."""
    t_len, d_dim = cur.shape
    _, _, pn16, ca16 = _get_prefill_glue_kernels()
    (pn,) = pn16(
        inputs=[cur, msg],
        grid=(128, 2, t_len),
        threadgroup=(128, 1, 1),
        output_shapes=[(t_len, 2 * d_dim)],
        output_dtypes=[mx.float16],
    )
    gate = mx.matmul(pn, wd_h16)
    gf = mx.matmul(gate, wgf_h16)
    (out,) = ca16(
        inputs=[cur, msg, gf],
        grid=(d_dim // 4, t_len, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(t_len, d_dim)],
        output_dtypes=[mx.float32],
    )
    return out
