"""High-throughput simdgroup_matrix 3-bit/4-bit grouped MoE kernels for prefill (T >= 64)."""

from __future__ import annotations

import mlx.core as mx

_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline void unpack32_3bit(
    const device uint *w,
    half s,
    half b,
    threadgroup half *dst,
    uint stride
) {
    uint w0 = w[0];
    uint w1 = w[1];
    uint w2 = w[2];
    for (uint j = 0; j < 10; ++j) {
        dst[j * stride] = (half)((w0 >> (3 * j)) & 7u) * s + b;
    }
    dst[10 * stride] = (half)(((w0 >> 30) | (w1 << 2)) & 7u) * s + b;
    for (uint j = 0; j < 10; ++j) {
        dst[(11 + j) * stride] = (half)((w1 >> (1 + 3 * j)) & 7u) * s + b;
    }
    dst[21 * stride] = (half)(((w1 >> 31) | (w2 << 1)) & 7u) * s + b;
    for (uint j = 0; j < 10; ++j) {
        dst[(22 + j) * stride] = (half)((w2 >> (2 + 3 * j)) & 7u) * s + b;
    }
}
"""

# Step 1: Plan M-tiles of size BM across sorted expert ids (sorted_exp: [M_tot] int32).
# Grid: (128, 1, 1), Threadgroup: (128, 1, 1)
# Outputs:
#   tile_exp[max_tiles] (int32): expert id for tile
#   tile_beg[max_tiles] (int32): start index in sorted order
#   tile_len[max_tiles] (int32): valid token count in tile (1..BM)
#   total_tiles[1] (int32)
_PLAN_SOURCE = r"""
    uint e = thread_position_in_threadgroup.x; // 0..127
    uint M_tot = sorted_exp_shape[0];
    int BM = bm_arr[0];

    // Binary search for lower_bound(e) and upper_bound(e)
    int lo = 0, hi = (int)M_tot;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (sorted_exp[mid] < (int)e) lo = mid + 1;
        else hi = mid;
    }
    int start = lo;

    lo = start; hi = (int)M_tot;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (sorted_exp[mid] <= (int)e) lo = mid + 1;
        else hi = mid;
    }
    int count = lo - start;
    int n_tiles = (count + BM - 1) / BM;

    threadgroup int tg_counts[128];
    tg_counts[e] = n_tiles;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Prefix sum across 128 experts in thread 0..127 (small, 128 items)
    threadgroup int tg_offs[128];
    if (e == 0) {
        int acc = 0;
        for (int i = 0; i < 128; ++i) {
            tg_offs[i] = acc;
            acc += tg_counts[i];
        }
        total_tiles[0] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int base = tg_offs[e];
    for (int t = 0; t < n_tiles; ++t) {
        int tb = start + t * BM;
        int tl = min(BM, lo - tb);
        tile_exp[base + t] = (int)e;
        tile_beg[base + t] = tb;
        tile_len[base + t] = tl;
    }
"""

# Step 2: Fused gate_up + situ using simdgroup_half8x8.
# BM = 32, BN_PAIR = 32 (32 gate rows + 32 up rows), BK = 64 (= group_size).
# Grid: (128 * max_tiles, 1152 / 32, 1), Threadgroup: (128, 1, 1) (4 simdgroups)
# Simdgroup layout: 2x2 over (BM=32, BN=32) -> each sg handles (16 x 16) = 2x2 of 8x8.
_GU_SGMM_SOURCE = r"""
    uint tid = thread_position_in_threadgroup.x; // 0..127
    uint sgid = tid >> 5;                         // 0..3
    uint m_tile = threadgroup_position_in_grid.x;
    uint n_tile = threadgroup_position_in_grid.y; // 0..35 (1152 / 32 = 36)

    if ((int)m_tile >= total_tiles[0]) return;

    int e = tile_exp[m_tile];
    int m_beg = tile_beg[m_tile];
    int m_len = tile_len[m_tile];
    uint n_base = n_tile * 32;

    // Shared memory:
    //   tg_A:  [32][72] half (padded +8) = 4608 B
    //   tg_Bg: [64][40] half (padded +8) = 5120 B
    //   tg_Bu: [64][40] half (padded +8) = 5120 B
    // Total = 14848 B (< 16 KB)
    threadgroup half tg_A[32 * 72];
    threadgroup half tg_Bg[64 * 40];
    threadgroup half tg_Bu[64 * 40];

    uint sg_m = (sgid >> 1) * 16; // 0 or 16
    uint sg_n = (sgid & 1) * 16;  // 0 or 16

    simdgroup_float8x8 acc_g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    simdgroup_float8x8 acc_u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint e_wq_g = ((uint)e * 2304 + n_base) * 288;
    uint e_wq_u = ((uint)e * 2304 + n_base + 1152) * 288;
    uint e_sb_g = ((uint)e * 2304 + n_base) * 36;
    uint e_sb_u = ((uint)e * 2304 + n_base + 1152) * 36;

    // Pre-fetch token indices for the 32 rows of this tile (invalid rows get 0 and are zeroed in tg_A)
    uint a_row = tid >> 2;         // 0..31
    uint a_col4 = (tid & 3) * 16;  // 0, 16, 32, 48
    int tok_for_row = ((int)a_row < m_len) ? tok_idx[m_beg + (int)a_row] : -1;

    // Unpack coordinates for B (32 rows * 8 uint32 words = 256 words across 128 threads -> 2 words/thread)
    uint b_row0 = tid >> 3;        // 0..15
    uint b_row1 = b_row0 + 16;     // 16..31
    uint b_w = tid & 7;            // 0..7 (8 k-values per word: k = b_w*8 .. b_w*8+7)
    uint bk = b_w * 8;

    // Loop over K = 2304 in 36 groups of BK=64
    for (uint grp = 0; grp < 36; ++grp) {
        uint k_base = grp * 64;

        // 1. Load A[32, 64] -> tg_A (each thread loads 16 halves = 4x half4)
        if (tok_for_row >= 0) {
            uint x_off = (uint)tok_for_row * 2304 + k_base + a_col4;
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 0)  = *(const device half4 *)(X + x_off + 0);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 4)  = *(const device half4 *)(X + x_off + 4);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 8)  = *(const device half4 *)(X + x_off + 8);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 12) = *(const device half4 *)(X + x_off + 12);
        } else {
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 0)  = half4(0);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 4)  = half4(0);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 8)  = half4(0);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 12) = half4(0);
        }

        // 2. Dequantize Bg[32, 64] and Bu[32, 64] -> transposed tg_Bg[64][40], tg_Bu[64][40]
        #define LOAD_B_ROW(BR) { \
            uint qg = W_q[e_wq_g + (BR) * 288 + grp * 8 + b_w]; \
            uint qu = W_q[e_wq_u + (BR) * 288 + grp * 8 + b_w]; \
            half sg = W_s[e_sb_g + (BR) * 36 + grp]; \
            half bg = W_b[e_sb_g + (BR) * 36 + grp]; \
            half su = W_s[e_sb_u + (BR) * 36 + grp]; \
            half bu = W_b[e_sb_u + (BR) * 36 + grp]; \
            for (uint j = 0; j < 8; ++j) { \
                half fg = (half)((qg >> (4 * j)) & 0xFu) * sg + bg; \
                half fu = (half)((qu >> (4 * j)) & 0xFu) * su + bu; \
                tg_Bg[(bk + j) * 40 + (BR)] = fg; \
                tg_Bu[(bk + j) * 40 + (BR)] = fu; \
            } \
        }
        LOAD_B_ROW(b_row0)
        LOAD_B_ROW(b_row1)
        #undef LOAD_B_ROW

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. 8x simdgroup_multiply_accumulate along BK=64 (steps of 8)
        for (uint ks = 0; ks < 64; ks += 8) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, tg_A + (sg_m + 0) * 72 + ks, 72);
            simdgroup_load(a1, tg_A + (sg_m + 8) * 72 + ks, 72);

            simdgroup_half8x8 bg0, bg1, bu0, bu1;
            simdgroup_load(bg0, tg_Bg + ks * 40 + (sg_n + 0), 40);
            simdgroup_load(bg1, tg_Bg + ks * 40 + (sg_n + 8), 40);
            simdgroup_load(bu0, tg_Bu + ks * 40 + (sg_n + 0), 40);
            simdgroup_load(bu1, tg_Bu + ks * 40 + (sg_n + 8), 40);

            simdgroup_multiply_accumulate(acc_g00, a0, bg0, acc_g00);
            simdgroup_multiply_accumulate(acc_g01, a0, bg1, acc_g01);
            simdgroup_multiply_accumulate(acc_g10, a1, bg0, acc_g10);
            simdgroup_multiply_accumulate(acc_g11, a1, bg1, acc_g11);

            simdgroup_multiply_accumulate(acc_u00, a0, bu0, acc_u00);
            simdgroup_multiply_accumulate(acc_u01, a0, bu1, acc_u01);
            simdgroup_multiply_accumulate(acc_u10, a1, bu0, acc_u10);
            simdgroup_multiply_accumulate(acc_u11, a1, bu1, acc_u11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store gate and up accumulators into shared memory (reusing tg_Bg & tg_Bu buffer space as float[32][32])
    // Note: tg_Bg is 5120 B = 1280 floats >= 1024 floats (32*32)!
    threadgroup float * tg_out_g = (threadgroup float *)tg_Bg;
    threadgroup float * tg_out_u = (threadgroup float *)tg_Bu;

    simdgroup_store(acc_g00, tg_out_g + (sg_m + 0) * 32 + (sg_n + 0), 32);
    simdgroup_store(acc_g01, tg_out_g + (sg_m + 0) * 32 + (sg_n + 8), 32);
    simdgroup_store(acc_g10, tg_out_g + (sg_m + 8) * 32 + (sg_n + 0), 32);
    simdgroup_store(acc_g11, tg_out_g + (sg_m + 8) * 32 + (sg_n + 8), 32);

    simdgroup_store(acc_u00, tg_out_u + (sg_m + 0) * 32 + (sg_n + 0), 32);
    simdgroup_store(acc_u01, tg_out_u + (sg_m + 0) * 32 + (sg_n + 8), 32);
    simdgroup_store(acc_u10, tg_out_u + (sg_m + 8) * 32 + (sg_n + 0), 32);
    simdgroup_store(acc_u11, tg_out_u + (sg_m + 8) * 32 + (sg_n + 8), 32);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Apply situ(g, u) and write Act[m_beg + rm, n_base + cn] (1024 elements / 128 threads = 8/thread)
    for (uint i = 0; i < 8; ++i) {
        uint elem = i * 128 + tid;
        uint rm = elem >> 5;   // 0..31
        uint cn = elem & 31;   // 0..31
        if ((int)rm < m_len) {
            float g = tg_out_g[elem];
            float u = tg_out_u[elem];
            float sg = 1.0f / (1.0f + metal::exp(-g));
            float act = (4.0f * metal::precise::tanh(g * 0.25f)) * sg * (25.0f * metal::precise::tanh(u * 0.04f));
            Act[(uint)(m_beg + (int)rm) * 1152 + n_base + cn] = (half)act;
        }
    }
"""

# Step 3: Down projection using simdgroup_half8x8.
# BM = 32, BN = 64, BK = 64 (18 groups for K=1152).
# Grid: (max_tiles, 2304 / 64, 1), Threadgroup: (128, 1, 1) (4 simdgroups)
# Simdgroup layout: 2x2 over (32 x 64) -> each sg handles (16 x 32) = 2x4 of 8x8.
_DN_SGMM_SOURCE = r"""
    uint tid = thread_position_in_threadgroup.x; // 0..127
    uint sgid = tid >> 5;                         // 0..3
    uint m_tile = threadgroup_position_in_grid.x;
    uint n_tile = threadgroup_position_in_grid.y; // 0..35 (2304 / 64 = 36)

    if ((int)m_tile >= total_tiles[0]) return;

    int e = tile_exp[m_tile];
    int m_beg = tile_beg[m_tile];
    int m_len = tile_len[m_tile];
    uint n_base = n_tile * 64;

    // Shared memory:
    //   tg_A: [32][72] half = 4608 B
    //   tg_B: [64][72] half = 9216 B
    // Total = 13824 B
    threadgroup half tg_A[32 * 72];
    threadgroup half tg_B[64 * 72];

    uint sg_m = (sgid >> 1) * 16; // 0 or 16
    uint sg_n = (sgid & 1) * 32;  // 0 or 32

    simdgroup_float8x8 acc[2][4];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint e_wq = ((uint)e * 2304 + n_base) * 144;
    uint e_sb = ((uint)e * 2304 + n_base) * 18;

    uint a_row = tid >> 2;
    uint a_col4 = (tid & 3) * 16;
    bool a_valid = ((int)a_row < m_len);

    // B is 64 rows * 8 uint32 words = 512 words -> 4 words/thread
    uint b_row_base = tid >> 3; // 0..15
    uint b_w = tid & 7;         // 0..7
    uint bk = b_w * 8;

    for (uint grp = 0; grp < 18; ++grp) {
        uint k_base = grp * 64;

        if (a_valid) {
            uint x_off = (uint)(m_beg + (int)a_row) * 1152 + k_base + a_col4;
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 0)  = *(const device half4 *)(Act + x_off + 0);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 4)  = *(const device half4 *)(Act + x_off + 4);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 8)  = *(const device half4 *)(Act + x_off + 8);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 12) = *(const device half4 *)(Act + x_off + 12);
        } else {
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 0)  = half4(0);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 4)  = half4(0);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 8)  = half4(0);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 12) = half4(0);
        }

        for (uint r_it = 0; r_it < 4; ++r_it) {
            uint br = b_row_base + r_it * 16;
            uint q = W_q[e_wq + br * 144 + grp * 8 + b_w];
            half s = W_s[e_sb + br * 18 + grp];
            half b = W_b[e_sb + br * 18 + grp];
            for (uint j = 0; j < 8; ++j) {
                tg_B[(bk + j) * 72 + br] = (half)((q >> (4 * j)) & 0xFu) * s + b;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < 64; ks += 8) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, tg_A + (sg_m + 0) * 72 + ks, 72);
            simdgroup_load(a1, tg_A + (sg_m + 8) * 72 + ks, 72);

            simdgroup_half8x8 b0, b1, b2, b3;
            simdgroup_load(b0, tg_B + ks * 72 + (sg_n + 0), 72);
            simdgroup_load(b1, tg_B + ks * 72 + (sg_n + 8), 72);
            simdgroup_load(b2, tg_B + ks * 72 + (sg_n + 16), 72);
            simdgroup_load(b3, tg_B + ks * 72 + (sg_n + 24), 72);

            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);

            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store [32, 64] float into tg_B (9216 B >= 8192 B = 32*64*4!)
    threadgroup float * tg_out = (threadgroup float *)tg_B;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(acc[i][j], tg_out + (sg_m + i * 8) * 64 + (sg_n + j * 8), 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scatter-write weighted output directly into unsorted slots Out_slots[orig_idx * 2304 + n_base + cn]
    // 32 * 64 = 2048 floats -> 16 floats/thread
    for (uint i = 0; i < 16; ++i) {
        uint elem = i * 128 + tid;
        uint rm = elem >> 6;   // 0..31
        uint cn = elem & 63;   // 0..63
        if ((int)rm < m_len) {
            uint sorted_m = (uint)(m_beg + (int)rm);
            uint orig_slot = (uint)order[sorted_m];
            float wt = Top_w_flat[orig_slot];
            Out_slots[orig_slot * 2304 + n_base + cn] = tg_out[elem] * wt;
        }
    }
"""

_GU_SGMM_3BIT_SOURCE = r"""
    uint tid = thread_position_in_threadgroup.x; // 0..127
    uint sgid = tid >> 5;                         // 0..3
    uint m_tile = threadgroup_position_in_grid.x;
    uint n_tile = threadgroup_position_in_grid.y; // 0..35 (1152 / 32 = 36)

    if ((int)m_tile >= total_tiles[0]) return;

    int e = tile_exp[m_tile];
    int m_beg = tile_beg[m_tile];
    int m_len = tile_len[m_tile];
    uint n_base = n_tile * 32;

    threadgroup half tg_A[32 * 72];
    threadgroup half tg_Bg[64 * 40];
    threadgroup half tg_Bu[64 * 40];

    uint sg_m = (sgid >> 1) * 16;
    uint sg_n = (sgid & 1) * 16;

    simdgroup_float8x8 acc_g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    simdgroup_float8x8 acc_u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 3-bit packed: 36 groups * 6 uint32/group = 216 uint32 per row
    uint e_wq_g = ((uint)e * 2304 + n_base) * 216;
    uint e_wq_u = ((uint)e * 2304 + n_base + 1152) * 216;
    uint e_sb_g = ((uint)e * 2304 + n_base) * 36;
    uint e_sb_u = ((uint)e * 2304 + n_base + 1152) * 36;

    uint a_row = tid >> 2;
    uint a_col4 = (tid & 3) * 16;
    int tok_for_row = ((int)a_row < m_len) ? tok_idx[m_beg + (int)a_row] : -1;

    // 128 threads = 32 rows * 2 halves (32 elems each) * 2 matrices (gate/up)
    uint br = tid & 31;
    uint half_grp = (tid >> 5) & 1;
    uint is_up = tid >> 6;
    uint bk = half_grp * 32;

    for (uint grp = 0; grp < 36; ++grp) {
        uint k_base = grp * 64;

        if (tok_for_row >= 0) {
            uint x_off = (uint)tok_for_row * 2304 + k_base + a_col4;
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 0)  = *(const device half4 *)(X + x_off + 0);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 4)  = *(const device half4 *)(X + x_off + 4);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 8)  = *(const device half4 *)(X + x_off + 8);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 12) = *(const device half4 *)(X + x_off + 12);
        } else {
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 0)  = half4(0);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 4)  = half4(0);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 8)  = half4(0);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 12) = half4(0);
        }

        uint w_base = (is_up ? e_wq_u : e_wq_g) + br * 216 + grp * 6 + half_grp * 3;
        uint sb_idx = (is_up ? e_sb_u : e_sb_g) + br * 36 + grp;
        threadgroup half *tg_dst = (is_up ? tg_Bu : tg_Bg) + bk * 40 + br;
        unpack32_3bit(W_q + w_base, W_s[sb_idx], W_b[sb_idx], tg_dst, 40);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < 64; ks += 8) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, tg_A + (sg_m + 0) * 72 + ks, 72);
            simdgroup_load(a1, tg_A + (sg_m + 8) * 72 + ks, 72);

            simdgroup_half8x8 bg0, bg1, bu0, bu1;
            simdgroup_load(bg0, tg_Bg + ks * 40 + (sg_n + 0), 40);
            simdgroup_load(bg1, tg_Bg + ks * 40 + (sg_n + 8), 40);
            simdgroup_load(bu0, tg_Bu + ks * 40 + (sg_n + 0), 40);
            simdgroup_load(bu1, tg_Bu + ks * 40 + (sg_n + 8), 40);

            simdgroup_multiply_accumulate(acc_g00, a0, bg0, acc_g00);
            simdgroup_multiply_accumulate(acc_g01, a0, bg1, acc_g01);
            simdgroup_multiply_accumulate(acc_g10, a1, bg0, acc_g10);
            simdgroup_multiply_accumulate(acc_g11, a1, bg1, acc_g11);

            simdgroup_multiply_accumulate(acc_u00, a0, bu0, acc_u00);
            simdgroup_multiply_accumulate(acc_u01, a0, bu1, acc_u01);
            simdgroup_multiply_accumulate(acc_u10, a1, bu0, acc_u10);
            simdgroup_multiply_accumulate(acc_u11, a1, bu1, acc_u11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * tg_out_g = (threadgroup float *)tg_Bg;
    threadgroup float * tg_out_u = (threadgroup float *)tg_Bu;

    simdgroup_store(acc_g00, tg_out_g + (sg_m + 0) * 32 + (sg_n + 0), 32);
    simdgroup_store(acc_g01, tg_out_g + (sg_m + 0) * 32 + (sg_n + 8), 32);
    simdgroup_store(acc_g10, tg_out_g + (sg_m + 8) * 32 + (sg_n + 0), 32);
    simdgroup_store(acc_g11, tg_out_g + (sg_m + 8) * 32 + (sg_n + 8), 32);

    simdgroup_store(acc_u00, tg_out_u + (sg_m + 0) * 32 + (sg_n + 0), 32);
    simdgroup_store(acc_u01, tg_out_u + (sg_m + 0) * 32 + (sg_n + 8), 32);
    simdgroup_store(acc_u10, tg_out_u + (sg_m + 8) * 32 + (sg_n + 0), 32);
    simdgroup_store(acc_u11, tg_out_u + (sg_m + 8) * 32 + (sg_n + 8), 32);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0; i < 8; ++i) {
        uint elem = i * 128 + tid;
        uint rm = elem >> 5;
        uint cn = elem & 31;
        if ((int)rm < m_len) {
            float g = tg_out_g[elem];
            float u = tg_out_u[elem];
            float sg = 1.0f / (1.0f + metal::exp(-g));
            float act = (4.0f * metal::precise::tanh(g * 0.25f)) * sg * (25.0f * metal::precise::tanh(u * 0.04f));
            Act[(uint)(m_beg + (int)rm) * 1152 + n_base + cn] = (half)act;
        }
    }
"""

_DN_SGMM_3BIT_SOURCE = r"""
    uint tid = thread_position_in_threadgroup.x; // 0..127
    uint sgid = tid >> 5;                         // 0..3
    uint m_tile = threadgroup_position_in_grid.x;
    uint n_tile = threadgroup_position_in_grid.y; // 0..35 (2304 / 64 = 36)

    if ((int)m_tile >= total_tiles[0]) return;

    int e = tile_exp[m_tile];
    int m_beg = tile_beg[m_tile];
    int m_len = tile_len[m_tile];
    uint n_base = n_tile * 64;

    threadgroup half tg_A[32 * 72];
    threadgroup half tg_B[64 * 72];

    uint sg_m = (sgid >> 1) * 16;
    uint sg_n = (sgid & 1) * 32;

    simdgroup_float8x8 acc[2][4];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 3-bit packed: 18 groups * 6 uint32/group = 108 uint32 per row
    uint e_wq = ((uint)e * 2304 + n_base) * 108;
    uint e_sb = ((uint)e * 2304 + n_base) * 18;

    uint a_row = tid >> 2;
    uint a_col4 = (tid & 3) * 16;
    bool a_valid = ((int)a_row < m_len);

    // 128 threads = 64 rows * 2 halves (32 elems each)
    uint br = tid >> 1;
    uint half_grp = tid & 1;
    uint bk = half_grp * 32;

    for (uint grp = 0; grp < 18; ++grp) {
        uint k_base = grp * 64;

        if (a_valid) {
            uint x_off = (uint)(m_beg + (int)a_row) * 1152 + k_base + a_col4;
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 0)  = *(const device half4 *)(Act + x_off + 0);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 4)  = *(const device half4 *)(Act + x_off + 4);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 8)  = *(const device half4 *)(Act + x_off + 8);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 12) = *(const device half4 *)(Act + x_off + 12);
        } else {
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 0)  = half4(0);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 4)  = half4(0);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 8)  = half4(0);
            *(threadgroup half4 *)(tg_A + a_row * 72 + a_col4 + 12) = half4(0);
        }

        uint w_base = e_wq + br * 108 + grp * 6 + half_grp * 3;
        uint sb_idx = e_sb + br * 18 + grp;
        unpack32_3bit(W_q + w_base, W_s[sb_idx], W_b[sb_idx], tg_B + bk * 72 + br, 72);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < 64; ks += 8) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, tg_A + (sg_m + 0) * 72 + ks, 72);
            simdgroup_load(a1, tg_A + (sg_m + 8) * 72 + ks, 72);

            simdgroup_half8x8 b0, b1, b2, b3;
            simdgroup_load(b0, tg_B + ks * 72 + (sg_n + 0), 72);
            simdgroup_load(b1, tg_B + ks * 72 + (sg_n + 8), 72);
            simdgroup_load(b2, tg_B + ks * 72 + (sg_n + 16), 72);
            simdgroup_load(b3, tg_B + ks * 72 + (sg_n + 24), 72);

            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);

            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * tg_out = (threadgroup float *)tg_B;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(acc[i][j], tg_out + (sg_m + i * 8) * 64 + (sg_n + j * 8), 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0; i < 16; ++i) {
        uint elem = i * 128 + tid;
        uint rm = elem >> 6;
        uint cn = elem & 63;
        if ((int)rm < m_len) {
            uint sorted_m = (uint)(m_beg + (int)rm);
            uint orig_slot = (uint)order[sorted_m];
            float wt = Top_w_flat[orig_slot];
            Out_slots[orig_slot * 2304 + n_base + cn] = tg_out[elem] * wt;
        }
    }
"""

_PLAN_KERNEL = None
_KERNELS: dict[int, tuple] = {}
_BM_32 = None


def _get_kernels(bits: int = 4):
    global _PLAN_KERNEL, _BM_32
    if _PLAN_KERNEL is None:
        _PLAN_KERNEL = mx.fast.metal_kernel(
            name="inkling_moe_plan_tiles",
            input_names=["sorted_exp", "bm_arr"],
            output_names=["tile_exp", "tile_beg", "tile_len", "total_tiles"],
            header=_HEADER,
            source=_PLAN_SOURCE,
            ensure_row_contiguous=True,
        )
        _BM_32 = mx.array([32], dtype=mx.int32)
    pair = _KERNELS.get(bits)
    if pair is None:
        gu_src = _GU_SGMM_SOURCE if bits == 4 else _GU_SGMM_3BIT_SOURCE
        dn_src = _DN_SGMM_SOURCE if bits == 4 else _DN_SGMM_3BIT_SOURCE
        gu_k = mx.fast.metal_kernel(
            name=f"inkling_moe_prefill_gu_situ_{bits}b",
            input_names=["X", "W_q", "W_s", "W_b", "tok_idx", "tile_exp", "tile_beg", "tile_len", "total_tiles"],
            output_names=["Act"],
            header=_HEADER,
            source=gu_src,
            ensure_row_contiguous=True,
        )
        dn_k = mx.fast.metal_kernel(
            name=f"inkling_moe_prefill_dn_{bits}b",
            input_names=["Act", "W_q", "W_s", "W_b", "order", "Top_w_flat", "tile_exp", "tile_beg", "tile_len", "total_tiles"],
            output_names=["Out_slots"],
            header=_HEADER,
            source=dn_src,
            ensure_row_contiguous=True,
        )
        pair = (gu_k, dn_k)
        _KERNELS[bits] = pair
    return _PLAN_KERNEL, pair[0], pair[1]


def inkling_moe_prefill(
    x: mx.array,         # [T, 2304] float32 or float16
    top_idx: mx.array,   # [T, 8] int32
    top_w: mx.array,     # [T, 8] float32
    gu_wq: mx.array,     # [128, 2304, 288|216] uint32
    gu_s: mx.array,      # [128, 2304, 36] float16
    gu_b: mx.array,      # [128, 2304, 36] float16
    dn_wq: mx.array,     # [128, 2304, 144|108] uint32
    dn_s: mx.array,      # [128, 2304, 18] float16
    dn_b: mx.array,      # [128, 2304, 18] float16
    bits: int = 4,
) -> mx.array:
    """High-throughput simdgroup_matrix 3-bit/4-bit grouped MoE for prefill."""
    t_len = x.shape[0]
    m_tot = t_len * 8
    xh = x.astype(mx.float16) if x.dtype != mx.float16 else x

    flat_idx = top_idx.reshape(-1)
    order = mx.argsort(flat_idx).astype(mx.int32)
    sorted_exp = flat_idx[order].astype(mx.int32)
    tok_idx = (order // 8).astype(mx.int32)
    top_w_flat = top_w.reshape(-1).astype(mx.float32)

    bm = 32
    max_tiles = (m_tot + bm - 1) // bm + 128

    plan_k, gu_k, dn_k = _get_kernels(bits)
    tile_exp, tile_beg, tile_len, total_tiles = plan_k(
        inputs=[sorted_exp, _BM_32],
        grid=(128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(max_tiles,), (max_tiles,), (max_tiles,), (1,)],
        output_dtypes=[mx.int32, mx.int32, mx.int32, mx.int32],
    )
    (act,) = gu_k(
        inputs=[xh, gu_wq, gu_s, gu_b, tok_idx, tile_exp, tile_beg, tile_len, total_tiles],
        grid=(128 * max_tiles, 1152 // 32, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_tot, 1152)],
        output_dtypes=[mx.float16],
    )
    (out_slots,) = dn_k(
        inputs=[act, dn_wq, dn_s, dn_b, order, top_w_flat, tile_exp, tile_beg, tile_len, total_tiles],
        grid=(128 * max_tiles, 2304 // 64, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(t_len, 8, 2304)],
        output_dtypes=[mx.float32],
    )
    return mx.sum(out_slots, axis=1)
