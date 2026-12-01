"""Fused Non-Causal GQA-4 Attention Metal kernel for DFlash2."""

from __future__ import annotations

import math
import struct

import mlx.core as mx

_HEADER = r"""
#include <metal_stdlib>
using namespace metal;
"""

# GQA-4 (32 Q heads, 8 KV heads) + Split-K over context ring + current noise block.
# Grid: (128, 8 * B, n_splits), Threadgroup: (128, 1, 1)
_SPLIT_SOURCE = r"""
    uint tid = thread_position_in_threadgroup.x; // 0..127
    uint sgid = tid >> 5;                         // 0..3
    uint lane = tid & 31;                         // 0..31

    uint n_head_kv = K_ctx_shape[0]; // 8
    uint ctx_cap = K_ctx_shape[1];   // 2112
    uint B = Q_shape[0];
    uint n_head = Q_shape[1];        // 32

    uint y_idx = threadgroup_position_in_grid.y;
    uint q_idx = y_idx / n_head_kv;
    uint kv_head = y_idx % n_head_kv;
    uint split_id = threadgroup_position_in_grid.z;
    uint n_splits = (uint)params[2];

    int n_ctx_scan = params[0];
    int n_swa = params[1];
    float kq_scale = as_type<float>(params[3]);

    int pq = q_pos[q_idx];
    uint h0 = kv_head * 4;

    float4 q0 = *(const device float4 *)(Q + ((q_idx * n_head + h0 + 0) * 128 + lane * 4));
    float4 q1 = *(const device float4 *)(Q + ((q_idx * n_head + h0 + 1) * 128 + lane * 4));
    float4 q2 = *(const device float4 *)(Q + ((q_idx * n_head + h0 + 2) * 128 + lane * 4));
    float4 q3 = *(const device float4 *)(Q + ((q_idx * n_head + h0 + 3) * 128 + lane * 4));

    uint ctx_base = kv_head * ctx_cap * 128 + lane * 4;
    uint cur_base = kv_head * B * 128 + lane * 4;

    int chunk = (n_ctx_scan + (int)n_splits - 1) / (int)n_splits;
    int k_beg = (int)split_id * chunk;
    int k_end = min(k_beg + chunk, n_ctx_scan);

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);

    #define UPDATE_HEAD(S, M, L, A, VF) \
        if (S > M) { \
            float al = (M > -INFINITY) ? metal::exp(M - S) : 0.0f; \
            L = L * al + 1.0f; \
            A = A * al + VF; \
            M = S; \
        } else { \
            float w = metal::exp(S - M); \
            L += w; \
            A += w * VF; \
        }

    for (int k = k_beg + (int)sgid; k < k_end; k += 4) {
        int pk = k_pos[k];
        int dist = pq - pk;
        if (pk >= 0 && dist > 0 && dist < n_swa) {
            uint k_off = ctx_base + (uint)k * 128;
            float4 kf = float4(*(const device half4 *)(K_ctx + k_off));
            float4 vf = float4(*(const device half4 *)(V_ctx + k_off));

            float s0 = simd_sum(dot(q0, kf)) * kq_scale;
            float s1 = simd_sum(dot(q1, kf)) * kq_scale;
            float s2 = simd_sum(dot(q2, kf)) * kq_scale;
            float s3 = simd_sum(dot(q3, kf)) * kq_scale;

            UPDATE_HEAD(s0, m0, l0, a0, vf)
            UPDATE_HEAD(s1, m1, l1, a1, vf)
            UPDATE_HEAD(s2, m2, l2, a2, vf)
            UPDATE_HEAD(s3, m3, l3, a3, vf)
        }
    }

    // Split 0 also processes the B tokens of the current noise block (non-causal)
    if (split_id == 0) {
        for (int k = (int)sgid; k < (int)B; k += 4) {
            uint k_off = cur_base + (uint)k * 128;
            float4 kf = float4(*(const device half4 *)(K_cur + k_off));
            float4 vf = float4(*(const device half4 *)(V_cur + k_off));

            float s0 = simd_sum(dot(q0, kf)) * kq_scale;
            float s1 = simd_sum(dot(q1, kf)) * kq_scale;
            float s2 = simd_sum(dot(q2, kf)) * kq_scale;
            float s3 = simd_sum(dot(q3, kf)) * kq_scale;

            UPDATE_HEAD(s0, m0, l0, a0, vf)
            UPDATE_HEAD(s1, m1, l1, a1, vf)
            UPDATE_HEAD(s2, m2, l2, a2, vf)
            UPDATE_HEAD(s3, m3, l3, a3, vf)
        }
    }
    #undef UPDATE_HEAD

    threadgroup float tg_m[4][4];
    threadgroup float tg_l[4][4];
    threadgroup float4 tg_a[4][4 * 32];

    if (lane == 0) {
        tg_m[0][sgid] = m0; tg_l[0][sgid] = l0;
        tg_m[1][sgid] = m1; tg_l[1][sgid] = l1;
        tg_m[2][sgid] = m2; tg_l[2][sgid] = l2;
        tg_m[3][sgid] = m3; tg_l[3][sgid] = l3;
    }
    tg_a[0][sgid * 32 + lane] = a0;
    tg_a[1][sgid * 32 + lane] = a1;
    tg_a[2][sgid * 32 + lane] = a2;
    tg_a[3][sgid * 32 + lane] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each of the 4 simdgroups merges one of the 4 GQA heads
    uint hh = sgid;
    uint head = h0 + hh;
    float rm0 = tg_m[hh][0], rm1 = tg_m[hh][1], rm2 = tg_m[hh][2], rm3 = tg_m[hh][3];
    float rmax = max(max(rm0, rm1), max(rm2, rm3));

    float c0 = (rm0 > -INFINITY) ? metal::exp(rm0 - rmax) : 0.0f;
    float c1 = (rm1 > -INFINITY) ? metal::exp(rm1 - rmax) : 0.0f;
    float c2 = (rm2 > -INFINITY) ? metal::exp(rm2 - rmax) : 0.0f;
    float c3 = (rm3 > -INFINITY) ? metal::exp(rm3 - rmax) : 0.0f;

    float rltot = c0 * tg_l[hh][0] + c1 * tg_l[hh][1] + c2 * tg_l[hh][2] + c3 * tg_l[hh][3];
    float4 rout = c0 * tg_a[hh][0 * 32 + lane]
                + c1 * tg_a[hh][1 * 32 + lane]
                + c2 * tg_a[hh][2 * 32 + lane]
                + c3 * tg_a[hh][3 * 32 + lane];

    uint ml_off = ((q_idx * n_head + head) * n_splits + split_id) * 2;
    if (lane == 0) {
        ML_part[ml_off] = rmax;
        ML_part[ml_off + 1] = rltot;
    }
    uint o_off = ((q_idx * n_head + head) * n_splits + split_id) * 128 + lane * 4;
    *(device float4 *)(O_part + o_off) = rout;
"""

_MERGE_SOURCE = r"""
    uint lane = thread_position_in_threadgroup.x;
    uint head = threadgroup_position_in_grid.y;
    uint q_idx = threadgroup_position_in_grid.z;
    uint n_head = O_part_shape[1];
    uint n_splits = O_part_shape[2];

    float m_tot = -INFINITY;
    float l_tot = 0.0f;
    float4 acc_tot = float4(0.0f);

    uint base = (q_idx * n_head + head) * n_splits;
    for (uint s = 0; s < n_splits; ++s) {
        float ms = ML_part[(base + s) * 2];
        float ls = ML_part[(base + s) * 2 + 1];
        if (ms > -INFINITY && ls > 0.0f) {
            float4 as = *(const device float4 *)(O_part + (base + s) * 128 + lane * 4);
            if (m_tot == -INFINITY) {
                m_tot = ms;
                l_tot = ls;
                acc_tot = as;
            } else if (ms > m_tot) {
                float al = metal::exp(m_tot - ms);
                l_tot = l_tot * al + ls;
                acc_tot = acc_tot * al + as;
                m_tot = ms;
            } else {
                float w = metal::exp(ms - m_tot);
                l_tot += w * ls;
                acc_tot += w * as;
            }
        }
    }

    uint o_off = (q_idx * n_head + head) * 128 + lane * 4;
    *(device float4 *)(O + o_off) = acc_tot / l_tot;
"""

_KERNELS = None
_KQ_SCALE_BITS = struct.unpack("<i", struct.pack("<f", 1.0 / math.sqrt(128.0)))[0]


def _get_kernels():
    global _KERNELS
    if _KERNELS is None:
        sk = mx.fast.metal_kernel(
            name="dflash2_attn_split",
            input_names=["Q", "K_ctx", "V_ctx", "K_cur", "V_cur", "k_pos", "q_pos", "params"],
            output_names=["O_part", "ML_part"],
            header=_HEADER,
            source=_SPLIT_SOURCE,
            ensure_row_contiguous=True,
        )
        mk = mx.fast.metal_kernel(
            name="dflash2_attn_merge",
            input_names=["O_part", "ML_part"],
            output_names=["O"],
            header=_HEADER,
            source=_MERGE_SOURCE,
            ensure_row_contiguous=True,
        )
        _KERNELS = (sk, mk)
    return _KERNELS


def dflash2_noncausal_attn(
    q: mx.array,              # [B, 32, 128] float32
    k_ctx: mx.array,          # [8, cap, 128] float16
    v_ctx: mx.array,          # [8, cap, 128] float16
    k_cur: mx.array,          # [8, B, 128] float16
    v_cur: mx.array,          # [8, B, 128] float16
    k_pos: mx.array,          # [cap] int32
    q_pos: mx.array,          # [B] int32
    n_ctx_scan: mx.array,     # [1] int32
    n_swa: int = 2048,
    n_splits: int = 4,
) -> mx.array:
    b_len, n_head, head_dim = q.shape
    n_head_kv = k_ctx.shape[0]
    tail = mx.array([n_swa, n_splits, _KQ_SCALE_BITS], dtype=mx.int32)
    params = mx.concatenate([n_ctx_scan.reshape(1).astype(mx.int32), tail])
    sk, mk = _get_kernels()
    o_part, ml_part = sk(
        inputs=[q, k_ctx, v_ctx, k_cur, v_cur, k_pos, q_pos, params],
        grid=(128, n_head_kv * b_len, n_splits),
        threadgroup=(128, 1, 1),
        output_shapes=[(b_len, n_head, n_splits, head_dim), (b_len, n_head, n_splits, 2)],
        output_dtypes=[mx.float32, mx.float32],
    )
    (out,) = mk(
        inputs=[o_part, ml_part],
        grid=(32, n_head, b_len),
        threadgroup=(32, 1, 1),
        output_shapes=[(b_len, n_head, head_dim)],
        output_dtypes=[mx.float32],
    )
    return out
