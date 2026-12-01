"""Fused Flash Attention + Indexed Relative Position Bias + Zero-Sink Metal kernel.

Uses GQA-grouped KV loads (all 3 Q heads per KV head share one K/V read)
and Split-K (n_splits=8) for high occupancy across decode (T=1..8) and prefill.
"""

from __future__ import annotations

import math
import struct

import mlx.core as mx

_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
"""

# Kernel 1: GQA-3 + Split-K partial attention
# Grid: (128, n_head_kv * T, n_splits), Threadgroup: (128, 1, 1)
_SPLIT_SOURCE = r"""
    uint tid = thread_position_in_threadgroup.x; // 0..127
    uint sgid = tid >> 5;                         // 0..3
    uint lane = tid & 31;                         // 0..31

    uint n_head_kv = K_shape[0];
    uint kv_cap = K_shape[1];
    uint n_head = Q_shape[1];

    uint y_idx = threadgroup_position_in_grid.y;
    uint q_idx = y_idx / n_head_kv;
    uint kv_head = y_idx % n_head_kv;
    uint split_id = threadgroup_position_in_grid.z;
    uint n_splits = (uint)params[4];

    int n_kv_scan = params[0];
    int extent = params[1];
    int is_swa = params[2];
    float kq_scale = as_type<float>(params[3]);

    int pq = q_pos[q_idx];
    uint h0 = kv_head * 3;
    uint h1 = h0 + 1;
    uint h2 = h0 + 2;

    float4 q0 = *(const device float4 *)(Q + ((q_idx * n_head + h0) * 128 + lane * 4));
    float4 q1 = *(const device float4 *)(Q + ((q_idx * n_head + h1) * 128 + lane * 4));
    float4 q2 = *(const device float4 *)(Q + ((q_idx * n_head + h2) * 128 + lane * 4));

    uint b_stride = (uint)(extent + 1);
    uint b_base0 = (q_idx * n_head + h0) * b_stride;
    uint b_base1 = (q_idx * n_head + h1) * b_stride;
    uint b_base2 = (q_idx * n_head + h2) * b_stride;

    uint kv_head_base = kv_head * kv_cap * 128 + lane * 4;

    int chunk = (n_kv_scan + (int)n_splits - 1) / (int)n_splits;
    int k_beg = (int)split_id * chunk;
    int k_end = min(k_beg + chunk, n_kv_scan);

    // Seed zero-sink (m=0, l=1, acc=0) in split 0, simdgroup 0
    bool seed_sink = (split_id == 0 && sgid == 0);
    float m0 = seed_sink ? 0.0f : -INFINITY;
    float m1 = seed_sink ? 0.0f : -INFINITY;
    float m2 = seed_sink ? 0.0f : -INFINITY;
    float l0 = seed_sink ? 1.0f : 0.0f;
    float l1 = seed_sink ? 1.0f : 0.0f;
    float l2 = seed_sink ? 1.0f : 0.0f;
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    float4 a2 = float4(0.0f);

    for (int k = k_beg + (int)sgid; k < k_end; k += 4) {
        int pk = k_pos[k];
        int dist = pq - pk;
        if (pk >= 0 && dist >= 0 && (is_swa == 0 || dist < extent)) {
            uint k_off = kv_head_base + (uint)k * 128;
            float4 kf = float4(*(const device half4 *)(K + k_off));
            float4 vf = float4(*(const device half4 *)(V + k_off));

            float s0 = simd_sum(dot(q0, kf)) * kq_scale;
            float s1 = simd_sum(dot(q1, kf)) * kq_scale;
            float s2 = simd_sum(dot(q2, kf)) * kq_scale;

            uint b_idx = (uint)((dist < extent) ? dist : extent);
            s0 += bias_table[b_base0 + b_idx];
            s1 += bias_table[b_base1 + b_idx];
            s2 += bias_table[b_base2 + b_idx];

            if (s0 > m0) {
                float al = metal::exp(m0 - s0);
                l0 = l0 * al + 1.0f;
                a0 = a0 * al + vf;
                m0 = s0;
            } else {
                float w = metal::exp(s0 - m0);
                l0 += w;
                a0 += w * vf;
            }
            if (s1 > m1) {
                float al = metal::exp(m1 - s1);
                l1 = l1 * al + 1.0f;
                a1 = a1 * al + vf;
                m1 = s1;
            } else {
                float w = metal::exp(s1 - m1);
                l1 += w;
                a1 += w * vf;
            }
            if (s2 > m2) {
                float al = metal::exp(m2 - s2);
                l2 = l2 * al + 1.0f;
                a2 = a2 * al + vf;
                m2 = s2;
            } else {
                float w = metal::exp(s2 - m2);
                l2 += w;
                a2 += w * vf;
            }
        }
    }

    // Reduce 4 simdgroups in shared memory (3 heads * 4 sgs)
    threadgroup float tg_m[3][4];
    threadgroup float tg_l[3][4];
    threadgroup float4 tg_a[3][4 * 32];

    if (lane == 0) {
        tg_m[0][sgid] = m0; tg_l[0][sgid] = l0;
        tg_m[1][sgid] = m1; tg_l[1][sgid] = l1;
        tg_m[2][sgid] = m2; tg_l[2][sgid] = l2;
    }
    tg_a[0][sgid * 32 + lane] = a0;
    tg_a[1][sgid * 32 + lane] = a1;
    tg_a[2][sgid * 32 + lane] = a2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Simdgroups 0, 1, 2 merge head 0, 1, 2 in parallel
    if (sgid < 3) {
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
    }
"""

# Kernel 2: Merge splits
# Grid: (32, n_head, T), Threadgroup: (32, 1, 1)
_MERGE_SOURCE = r"""
    uint lane = thread_position_in_threadgroup.x; // 0..31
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

_SPLIT_KERNEL = None
_MERGE_KERNEL = None
_PREFILL_KERNEL = None

# Kernel 3: 2x2 simdgroup_half8x8 Flash Attention for Prefill (T >= 16)
# Computes indexed relative-position bias on the fly (eliminates [T, 24, 1025] bias_table!).
# BQ = 32, BK = 32, D = 128. 4 simdgroups arranged 2x2 over (16 Q rows x 64 D cols).
# Grid: (128 * ceil(T / 32), n_head, 1), Threadgroup: (128, 1, 1)
_PREFILL_SOURCE = r"""
    uint tid = thread_position_in_threadgroup.x; // 0..127
    uint sgid = tid >> 5;                         // 0..3
    uint lane = tid & 31;                         // 0..31

    uint q_tile = threadgroup_position_in_grid.x;
    uint head = threadgroup_position_in_grid.y;

    uint T = Q_shape[0];
    uint n_head = Q_shape[1];
    uint kv_cap = K_shape[1];
    uint kv_head = head / 3;

    int n_kv_scan = params[0];
    int extent = params[1];
    int is_swa = params[2];
    float kq_scale = as_type<float>(params[3]);

    uint q_base = q_tile * 32;
    if (q_base >= T) return;

    // sgid 0,1 share Q rows 0..15 (d_half 0=0..63, 1=64..127); sgid 2,3 share rows 16..31
    uint sg_q_grp = sgid >> 1;
    uint sg_d_half = sgid & 1;
    uint sg_q_off = sg_q_grp * 16;
    uint sg_d_off = sg_d_half * 64;

    threadgroup union { half h[2 * 32 * 136]; float f[32 * 128]; } tg;
    threadgroup half * tg_Q = tg.h;
    threadgroup half * tg_KV = tg.h + 32 * 136;
    threadgroup float tg_S[32 * 32];
    threadgroup float tg_al[32];
    threadgroup int tg_kpos[32];
    threadgroup int tg_tile_active;

    uint l_row = tid >> 2;
    uint l_col = (tid & 3) * 32;
    {
        uint gq = q_base + l_row;
        threadgroup half * dst = tg_Q + l_row * 136 + l_col;
        if (gq < T) {
            const device float * src = Q + (gq * n_head + head) * 128 + l_col;
            for (uint c = 0; c < 32; c += 4) {
                *(threadgroup half4 *)(dst + c) = half4(*(const device float4 *)(src + c));
            }
        } else {
            for (uint c = 0; c < 32; c += 4) {
                *(threadgroup half4 *)(dst + c) = half4(0);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Softmax mapping: 4 threads per Q row (8 K cols each)
    uint sm_q = tid >> 2;
    uint sm_c0 = (tid & 3) * 8;
    uint q_row_sm = q_base + sm_q;
    bool q_valid_sm = (q_row_sm < T);
    int pq_sm = q_valid_sm ? q_pos[q_row_sm] : -1;
    float sink_sm = q_valid_sm ? Sinks[q_row_sm * n_head + head] : 0.0f;

    half4 r0 = half4(0), r1 = half4(0), r2 = half4(0), r3 = half4(0);
    if (q_valid_sm) {
        uint r_off = (q_row_sm * n_head + head) * 16;
        r0 = half4(*(const device float4 *)(R_cur + r_off + 0));
        r1 = half4(*(const device float4 *)(R_cur + r_off + 4));
        r2 = half4(*(const device float4 *)(R_cur + r_off + 8));
        r3 = half4(*(const device float4 *)(R_cur + r_off + 12));
    }

    float m_old = 0.0f;
    float l_old = 1.0f;
    int pq_min = q_pos[q_base];
    int pq_max = q_pos[min(q_base + 31, T - 1)];

    simdgroup_float8x8 O_frag[2][8];
    for (int qi = 0; qi < 2; ++qi) {
        for (int di = 0; di < 8; ++di) {
            O_frag[qi][di] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint r_in_sg = ((lane & 16) >> 2) | ((lane >> 1) & 3);
    uint sg_row0 = sg_q_off + r_in_sg;
    uint sg_row1 = sg_q_off + 8 + r_in_sg;
    uint kv_head_base = kv_head * kv_cap * 128;

    for (int k_beg = 0; k_beg < n_kv_scan; k_beg += 32) {
        if (tid < 32) {
            int k_idx = k_beg + (int)tid;
            int pk = (k_idx < n_kv_scan) ? k_pos[k_idx] : -1;
            tg_kpos[tid] = pk;
            bool act = (pk >= 0 && pk <= pq_max && (is_swa == 0 || (pq_min - pk) < extent));
            bool any_act = simd_any(act);
            if (tid == 0) tg_tile_active = any_act ? 1 : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tg_tile_active != 0) {
            {
                int k_row_idx = k_beg + (int)l_row;
                int pk_row = tg_kpos[l_row];
                threadgroup half * dk = tg_KV + l_row * 136 + l_col;
                if (k_row_idx < n_kv_scan && pk_row >= 0) {
                    const device half * sk = K + kv_head_base + (uint)k_row_idx * 128 + l_col;
                    for (uint c = 0; c < 32; c += 4) {
                        *(threadgroup half4 *)(dk + c) = *(const device half4 *)(sk + c);
                    }
                } else {
                    for (uint c = 0; c < 32; c += 4) {
                        *(threadgroup half4 *)(dk + c) = half4(0);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 S_frag[2][4];
            for (int qi = 0; qi < 2; ++qi) {
                for (int kt = 0; kt < 4; ++kt) {
                    S_frag[qi][kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
            }
            for (uint d = 0; d < 8; ++d) {
                uint dc = sg_d_off + d * 8;
                simdgroup_half8x8 q0, q1;
                simdgroup_load(q0, tg_Q + (sg_q_off + 0) * 136 + dc, 136);
                simdgroup_load(q1, tg_Q + (sg_q_off + 8) * 136 + dc, 136);
                for (uint kt = 0; kt < 4; ++kt) {
                    simdgroup_half8x8 km;
                    simdgroup_load(km, tg_KV + (kt * 8) * 136 + dc, 136, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(S_frag[0][kt], q0, km, S_frag[0][kt]);
                    simdgroup_multiply_accumulate(S_frag[1][kt], q1, km, S_frag[1][kt]);
                }
            }

            if (sg_d_half == 0) {
                for (int qi = 0; qi < 2; ++qi) {
                    for (int kt = 0; kt < 4; ++kt) {
                        simdgroup_store(S_frag[qi][kt], tg_S + (sg_q_off + qi * 8) * 32 + kt * 8, 32);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_d_half == 1) {
                for (int qi = 0; qi < 2; ++qi) {
                    for (int kt = 0; kt < 4; ++kt) {
                        simdgroup_float8x8 prev;
                        threadgroup float * ptr = tg_S + (sg_q_off + qi * 8) * 32 + kt * 8;
                        simdgroup_load(prev, ptr, 32);
                        prev.thread_elements()[0] += S_frag[qi][kt].thread_elements()[0];
                        prev.thread_elements()[1] += S_frag[qi][kt].thread_elements()[1];
                        simdgroup_store(prev, ptr, 32);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float s_arr[8];
            bool v_arr[8];
            float m_tile = -INFINITY;
            for (int c = 0; c < 8; ++c) {
                int col = (int)sm_c0 + c;
                int pk = tg_kpos[col];
                int dist = pq_sm - pk;
                bool ok = q_valid_sm && ((k_beg + col) < n_kv_scan) && pk >= 0 && dist >= 0 && (is_swa == 0 || dist < extent);
                v_arr[c] = ok;
                if (ok) {
                    float b = -sink_sm;
                    if (dist < extent) {
                        const device half * rb = Rel_bias + (uint)dist * 16;
                        b += (float)(dot(r0, *(const device half4 *)(rb + 0))
                                   + dot(r1, *(const device half4 *)(rb + 4))
                                   + dot(r2, *(const device half4 *)(rb + 8))
                                   + dot(r3, *(const device half4 *)(rb + 12)));
                    }
                    float sv = tg_S[sm_q * 32 + col] * kq_scale + b;
                    s_arr[c] = sv;
                    m_tile = max(m_tile, sv);
                } else {
                    s_arr[c] = -INFINITY;
                }
            }
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1));
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, 2));
            float m_new = max(m_old, m_tile);
            float al = metal::exp(m_old - m_new);
            if ((tid & 3) == 0) tg_al[sm_q] = al;

            float l_local = 0.0f;
            float p_arr[8];
            for (int c = 0; c < 8; ++c) {
                float p = v_arr[c] ? metal::exp(s_arr[c] - m_new) : 0.0f;
                p_arr[c] = p;
                l_local += p;
            }
            l_local += simd_shuffle_xor(l_local, 1);
            l_local += simd_shuffle_xor(l_local, 2);
            l_old = l_old * al + l_local;
            m_old = m_new;

            {
                int k_row_idx = k_beg + (int)l_row;
                int pk_row = tg_kpos[l_row];
                threadgroup half * dv = tg_KV + l_row * 136 + l_col;
                if (k_row_idx < n_kv_scan && pk_row >= 0) {
                    const device half * sv = V + kv_head_base + (uint)k_row_idx * 128 + l_col;
                    for (uint c = 0; c < 32; c += 4) {
                        *(threadgroup half4 *)(dv + c) = *(const device half4 *)(sv + c);
                    }
                } else {
                    for (uint c = 0; c < 32; c += 4) {
                        *(threadgroup half4 *)(dv + c) = half4(0);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup half * tg_P = (threadgroup half *)tg_S;
            for (int c = 0; c < 8; ++c) {
                tg_P[sm_q * 32 + sm_c0 + c] = (half)p_arr[c];
            }
            float al0 = tg_al[sg_row0];
            float al1 = tg_al[sg_row1];
            for (int di = 0; di < 8; ++di) {
                O_frag[0][di].thread_elements()[0] *= al0;
                O_frag[0][di].thread_elements()[1] *= al0;
                O_frag[1][di].thread_elements()[0] *= al1;
                O_frag[1][di].thread_elements()[1] *= al1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kt = 0; kt < 4; ++kt) {
                simdgroup_half8x8 p0, p1;
                simdgroup_load(p0, tg_P + (sg_q_off + 0) * 32 + kt * 8, 32);
                simdgroup_load(p1, tg_P + (sg_q_off + 8) * 32 + kt * 8, 32);
                for (uint di = 0; di < 8; ++di) {
                    simdgroup_half8x8 vm;
                    simdgroup_load(vm, tg_KV + (kt * 8) * 136 + sg_d_off + di * 8, 136);
                    simdgroup_multiply_accumulate(O_frag[0][di], p0, vm, O_frag[0][di]);
                    simdgroup_multiply_accumulate(O_frag[1][di], p1, vm, O_frag[1][di]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if ((tid & 3) == 0) tg_al[sm_q] = 1.0f / l_old;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float il0 = tg_al[sg_row0];
    float il1 = tg_al[sg_row1];
    for (int di = 0; di < 8; ++di) {
        O_frag[0][di].thread_elements()[0] *= il0;
        O_frag[0][di].thread_elements()[1] *= il0;
        O_frag[1][di].thread_elements()[0] *= il1;
        O_frag[1][di].thread_elements()[1] *= il1;
        simdgroup_store(O_frag[0][di], tg.f + (sg_q_off + 0) * 128 + sg_d_off + di * 8, 128);
        simdgroup_store(O_frag[1][di], tg.f + (sg_q_off + 8) * 128 + sg_d_off + di * 8, 128);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        uint gq = q_base + l_row;
        if (gq < T) {
            const threadgroup float * src = tg.f + l_row * 128 + l_col;
            device float * dst = O + (gq * n_head + head) * 128 + l_col;
            for (uint c = 0; c < 32; c += 4) {
                *(device float4 *)(dst + c) = *(const threadgroup float4 *)(src + c);
            }
        }
    }
"""


def _get_kernels():
    global _SPLIT_KERNEL, _MERGE_KERNEL, _PREFILL_KERNEL
    if _SPLIT_KERNEL is None:
        _SPLIT_KERNEL = mx.fast.metal_kernel(
            name="inkling_flash_attn_split",
            input_names=["Q", "K", "V", "k_pos", "q_pos", "bias_table", "params"],
            output_names=["O_part", "ML_part"],
            header=_HEADER,
            source=_SPLIT_SOURCE,
            ensure_row_contiguous=True,
        )
        _MERGE_KERNEL = mx.fast.metal_kernel(
            name="inkling_flash_attn_merge",
            input_names=["O_part", "ML_part"],
            output_names=["O"],
            header=_HEADER,
            source=_MERGE_SOURCE,
            ensure_row_contiguous=True,
        )
        _PREFILL_KERNEL = mx.fast.metal_kernel(
            name="inkling_flash_attn_prefill",
            input_names=["Q", "K", "V", "k_pos", "q_pos", "R_cur", "Rel_bias", "Sinks", "params"],
            output_names=["O"],
            header=_HEADER,
            source=_PREFILL_SOURCE,
            ensure_row_contiguous=True,
        )
    return _SPLIT_KERNEL, _MERGE_KERNEL, _PREFILL_KERNEL


_KQ_SCALE_BITS = struct.unpack("<i", struct.pack("<f", 1.0 / math.sqrt(128.0)))[0]


def inkling_flash_attn(
    q: mx.array,           # [T, 24, 128] float32
    k: mx.array,           # [8, kv_cap, 128] float16
    v: mx.array,           # [8, kv_cap, 128] float16
    k_pos: mx.array,       # [kv_cap] int32
    q_pos: mx.array,       # [T] int32
    bias_table: mx.array,  # [T, 24, extent + 1] float32
    n_kv_scan: int | mx.array,
    extent: int,
    is_swa: bool,
    n_splits: int = 8,
) -> mx.array:
    """Compute Inkling2 GQA attention with indexed rel bias and zero-sink."""
    t_len, n_head, head_dim = q.shape
    n_head_kv = k.shape[0]
    tail = mx.array(
        [extent, 1 if is_swa else 0, _KQ_SCALE_BITS, n_splits],
        dtype=mx.int32,
    )
    if isinstance(n_kv_scan, mx.array):
        params = mx.concatenate([n_kv_scan.reshape(1).astype(mx.int32), tail])
    else:
        params = mx.concatenate([mx.array([n_kv_scan], dtype=mx.int32), tail])
    split_k, merge_k, _ = _get_kernels()
    o_part, ml_part = split_k(
        inputs=[q, k, v, k_pos, q_pos, bias_table, params],
        grid=(128, n_head_kv * t_len, n_splits),
        threadgroup=(128, 1, 1),
        output_shapes=[(t_len, n_head, n_splits, head_dim), (t_len, n_head, n_splits, 2)],
        output_dtypes=[mx.float32, mx.float32],
    )
    (out,) = merge_k(
        inputs=[o_part, ml_part],
        grid=(32, n_head, t_len),
        threadgroup=(32, 1, 1),
        output_shapes=[(t_len, n_head, head_dim)],
        output_dtypes=[mx.float32],
    )
    return out


def inkling_flash_attn_prefill(
    q: mx.array,          # [T, 24, 128] float32
    k: mx.array,          # [8, kv_cap, 128] float16
    v: mx.array,          # [8, kv_cap, 128] float16
    k_pos: mx.array,      # [kv_cap] int32
    q_pos: mx.array,      # [T] int32
    r_cur: mx.array,      # [T, 24, 16] float32
    rel_bias_h16: mx.array,  # [extent, 16] float16
    sinks: mx.array,      # [T, 24] float32
    n_kv_scan: int | mx.array,
    extent: int,
    is_swa: bool,
) -> mx.array:
    """Register-resident simdgroup_half8x8 Flash Attention for prefill (no bias_table alloc)."""
    t_len, n_head, head_dim = q.shape
    tail = mx.array([extent, 1 if is_swa else 0, _KQ_SCALE_BITS], dtype=mx.int32)
    if isinstance(n_kv_scan, mx.array):
        params = mx.concatenate([n_kv_scan.reshape(1).astype(mx.int32), tail])
    else:
        params = mx.concatenate([mx.array([n_kv_scan], dtype=mx.int32), tail])
    _, _, prefill_k = _get_kernels()
    n_q_tiles = (t_len + 31) // 32
    (out,) = prefill_k(
        inputs=[q, k, v, k_pos, q_pos, r_cur, rel_bias_h16, sinks, params],
        grid=(128 * n_q_tiles, n_head, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(t_len, n_head, head_dim)],
        output_dtypes=[mx.float32],
    )
    return out
