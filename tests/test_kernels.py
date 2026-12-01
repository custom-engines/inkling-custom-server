"""Unit tests for custom Metal kernels against reference MLX math."""

from __future__ import annotations

import math

import mlx.core as mx

from inkling_mlx.kernels.attention import inkling_flash_attn, inkling_flash_attn_prefill
from inkling_mlx.kernels.dflash2_attn import dflash2_noncausal_attn
from inkling_mlx.kernels.dflash2_conv import fused_dflash2_conv
from inkling_mlx.kernels.glue import (
    fused_block_mix,
    fused_control_apply,
    fused_control_pair_norm,
    fused_control_prefill,
    fused_shortconv_l4,
    fused_shortconv_l4_prefill,
)
from inkling_mlx.kernels.moe import inkling_moe_fused
from inkling_mlx.kernels.moe_prefill import inkling_moe_prefill


def test_inkling_flash_attn() -> None:
    for t_len, kv_len, is_swa in [(1, 1024, True), (6, 1024, True), (1, 2048, False), (6, 2048, False)]:
        q = mx.random.normal((t_len, 24, 128), dtype=mx.float32)
        k = mx.random.normal((8, kv_len, 128), dtype=mx.float16)
        v = mx.random.normal((8, kv_len, 128), dtype=mx.float16)
        k_pos = mx.arange(0, kv_len, dtype=mx.int32)
        q_pos = mx.arange(kv_len - t_len, kv_len, dtype=mx.int32)
        extent = 1024
        bias_table = mx.random.normal((t_len, 24, extent + 1), dtype=mx.float32) * 0.2

        k_rep = mx.repeat(k, 3, axis=0).astype(mx.float32)
        v_rep = mx.repeat(v, 3, axis=0).astype(mx.float32)
        dist = q_pos[:, None] - k_pos[None, :]
        valid = (k_pos[None, :] >= 0) & (dist >= 0)
        if is_swa:
            valid = valid & (dist < extent)
        b_idx = mx.where(valid & (dist < extent), dist, extent)
        b_g = mx.take_along_axis(bias_table.transpose(1, 0, 2), b_idx[None, :, :], axis=-1)
        scores = mx.matmul(q.transpose(1, 0, 2), k_rep.transpose(0, 2, 1)) / math.sqrt(128.0) + b_g
        scores = mx.where(valid[None, :, :], scores, -1e9)
        m = mx.maximum(mx.max(scores, axis=-1, keepdims=True), 0.0)
        es = mx.where(valid[None, :, :], mx.exp(scores - m), 0.0)
        denom = mx.sum(es, axis=-1, keepdims=True) + mx.exp(-m)
        o_ref = mx.matmul(es / denom, v_rep).transpose(1, 0, 2)

        o_ker = inkling_flash_attn(q, k, v, k_pos, q_pos, bias_table, kv_len, extent, is_swa)
        mx.eval(o_ref, o_ker)
        diff = float(mx.max(mx.abs(o_ref - o_ker)).item())
        assert diff < 1e-4, f"inkling_flash_attn diff={diff}"

    # Verify prefill flash attention (SWA ring-wrapped + FULL causal with dist >= extent)
    for t_len, kv_len, is_swa in [(67, 1152, True), (160, 1536, False)]:
        q = mx.random.normal((t_len, 24, 128), dtype=mx.float32)
        k = mx.random.normal((8, kv_len, 128), dtype=mx.float16) * 0.3
        v = mx.random.normal((8, kv_len, 128), dtype=mx.float16) * 0.3
        r = mx.random.normal((t_len, 24, 16), dtype=mx.float32) * 0.5
        sinks = mx.random.normal((t_len, 24), dtype=mx.float32) * 0.5
        rel_bias = mx.random.normal((1024, 16), dtype=mx.float32) * 0.2
        rel_bias_pad = mx.pad(rel_bias, [(0, 1), (0, 0)])
        rel_bias_h16 = rel_bias.astype(mx.float16)
        if is_swa:
            k_pos = mx.concatenate([mx.arange(1024, 1152, dtype=mx.int32), mx.arange(0, 1024, dtype=mx.int32)])
            q_pos = mx.arange(1152 - t_len, 1152, dtype=mx.int32)
        else:
            k_pos = mx.arange(kv_len, dtype=mx.int32)
            q_pos = mx.arange(kv_len - t_len, kv_len, dtype=mx.int32)
        bt = mx.matmul(r, rel_bias_pad.T) - sinks[:, :, None]
        o_ref = inkling_flash_attn(q, k, v, k_pos, q_pos, bt, kv_len, 1024, is_swa, n_splits=1)
        o_pf = inkling_flash_attn_prefill(q, k, v, k_pos, q_pos, r, rel_bias_h16, sinks, kv_len, 1024, is_swa)
        mx.eval(o_ref, o_pf)
        diff = float(mx.max(mx.abs(o_pf - o_ref)).item())
        assert diff < 1e-3, f"prefill fa t={t_len} swa={is_swa} diff={diff}"


def test_dflash2_attn_and_conv() -> None:
    b_len = 6
    cap = 2112
    pos0 = 128
    q = mx.random.normal((b_len, 32, 128), dtype=mx.float32)
    k_ctx = mx.random.normal((8, cap, 128), dtype=mx.float16)
    v_ctx = mx.random.normal((8, cap, 128), dtype=mx.float16)
    k_cur = mx.random.normal((8, b_len, 128), dtype=mx.float16)
    v_cur = mx.random.normal((8, b_len, 128), dtype=mx.float16)
    k_pos = mx.concatenate([mx.arange(0, pos0, dtype=mx.int32), mx.full((cap - pos0,), -1, dtype=mx.int32)])
    q_pos = mx.arange(pos0, pos0 + b_len, dtype=mx.int32)

    o_ker = dflash2_noncausal_attn(q, k_ctx, v_ctx, k_cur, v_cur, k_pos, q_pos, mx.array([pos0], dtype=mx.int32))
    k_all = mx.concatenate([k_ctx[:, :pos0, :], k_cur], axis=1)
    v_all = mx.concatenate([v_ctx[:, :pos0, :], v_cur], axis=1)
    o_ref = mx.fast.scaled_dot_product_attention(
        q.transpose(1, 0, 2)[None].astype(mx.float16), k_all[None], v_all[None], scale=1.0 / math.sqrt(128.0)
    )[0].transpose(1, 0, 2).astype(mx.float32)
    mx.eval(o_ker, o_ref)
    diff = float(mx.max(mx.abs(o_ker - o_ref)).item())
    assert diff < 2e-3, f"dflash2_noncausal_attn diff={diff}"

    hidden = mx.random.normal((b_len, 2304), dtype=mx.float32)
    dyn = mx.random.normal((b_len, 576), dtype=mx.float32)
    base = mx.random.normal((2, 2, 2304), dtype=mx.float32)
    for side in (0, 1):
        c_ker = fused_dflash2_conv(hidden, dyn, base, side)
        dyn_s = dyn.reshape(b_len, 2, 2, 144)[:, side, :, :]
        w = mx.repeat(dyn_s[:, :, :, None], 16, axis=-1).reshape(b_len, 2, 2304) + base[side][None]
        shifted = mx.concatenate([mx.zeros((1, 2304), dtype=mx.float32), hidden[:-1]], axis=0)
        c_ref = w[:, 0, :] * hidden + w[:, 1, :] * shifted
        mx.eval(c_ker, c_ref)
        assert float(mx.max(mx.abs(c_ker - c_ref)).item()) < 1e-5


def test_glue_and_moe() -> None:
    cur = mx.random.normal((6, 2304), dtype=mx.float32)
    hist = mx.random.normal((3, 2304), dtype=mx.float32)
    w = mx.random.normal((2304, 4), dtype=mx.float32)
    o_k, xf_k = fused_shortconv_l4(cur, hist, w, None)
    x_r = mx.concatenate([hist, cur], axis=0)
    o_r = (cur + x_r[0:6] * w.T[0:1] + x_r[1:7] * w.T[1:2] + x_r[2:8] * w.T[2:3] + x_r[3:9] * w.T[3:4]) / math.sqrt(5.0)
    mx.eval(o_k, xf_k, o_r, x_r)
    assert float(mx.max(mx.abs(o_k - o_r)).item()) < 1e-5

    x = mx.random.normal((2, 2304), dtype=mx.float32)
    idx = mx.stack([mx.random.permutation(128)[:8] for _ in range(2)], axis=0)
    wt = mx.softmax(mx.random.normal((2, 8)), axis=-1) * 8.0
    w1, s1, b1 = mx.quantize(mx.random.normal((128, 2304, 2304), dtype=mx.float16) * 0.02, group_size=64, bits=4)
    w2, s2, b2 = mx.quantize(mx.random.normal((128, 2304, 1152), dtype=mx.float16) * 0.02, group_size=64, bits=4)
    y_k = inkling_moe_fused(x, idx, wt, w1, s1, b1, w2, s2, b2)
    h = mx.gather_qmm(x[:, None, None, :].astype(mx.float16), w1, scales=s1, biases=b1, rhs_indices=idx, transpose=True, group_size=64, bits=4)
    g, u = mx.split(h.astype(mx.float32), 2, axis=-1)
    act = (4.0 * mx.tanh(g / 4.0)) * mx.sigmoid(g) * (25.0 * mx.tanh(u / 25.0))
    y = mx.gather_qmm(act.astype(mx.float16), w2, scales=s2, biases=b2, rhs_indices=idx, transpose=True, group_size=64, bits=4)[:, :, 0, :].astype(mx.float32)
    y_r = mx.sum(y * wt[:, :, None], axis=1)
    mx.eval(y_k, y_r)
    assert float(mx.max(mx.abs(y_k - y_r)).item()) < 5e-3

    # Also verify prefill MoE kernel (T=128, non-multiple-of-32 rows per expert)
    t_len = 128
    xp = mx.random.normal((t_len, 2304), dtype=mx.float32)
    idxp = mx.stack([mx.random.permutation(128)[:8] for _ in range(t_len)], axis=0)
    wtp = mx.softmax(mx.random.normal((t_len, 8)), axis=-1) * 8.0
    yp_k = inkling_moe_prefill(xp, idxp, wtp, w1, s1, b1, w2, s2, b2)
    hp = mx.gather_qmm(xp[:, None, None, :].astype(mx.float16), w1, scales=s1, biases=b1, rhs_indices=idxp, transpose=True, group_size=64, bits=4)
    gp, up = mx.split(hp.astype(mx.float32), 2, axis=-1)
    actp = (4.0 * mx.tanh(gp / 4.0)) * mx.sigmoid(gp) * (25.0 * mx.tanh(up / 25.0))
    yp = mx.gather_qmm(actp.astype(mx.float16), w2, scales=s2, biases=b2, rhs_indices=idxp, transpose=True, group_size=64, bits=4)[:, :, 0, :].astype(mx.float32)
    yp_r = mx.sum(yp * wtp[:, :, None], axis=1)
    mx.eval(yp_k, yp_r)
    assert float(mx.max(mx.abs(yp_k - yp_r)).item()) / float(mx.max(mx.abs(yp_r)).item()) < 3e-3

    # Verify prefill glue kernels (shortconv static+dyn, block_mix, control_prefill)
    cur_p = mx.random.normal((48, 2304), dtype=mx.float32) * 0.2
    hist_p = mx.random.normal((3, 2304), dtype=mx.float32) * 0.2
    op_ref, xfp_ref = fused_shortconv_l4(cur_p, hist_p, w, None)
    op_pf, xtp_pf = fused_shortconv_l4_prefill(cur_p, hist_p, w, None)
    mx.eval(op_ref, xfp_ref, op_pf, xtp_pf)
    assert float(mx.max(mx.abs(op_pf - op_ref)).item()) < 1e-5
    assert float(mx.max(mx.abs(xtp_pf - xfp_ref[-3:])).item()) < 1e-5

    cur_k = mx.random.normal((48, 1024), dtype=mx.float32) * 0.2
    hist_k = mx.random.normal((3, 1024), dtype=mx.float32) * 0.2
    w_k = mx.random.normal((1024, 4), dtype=mx.float32) * 0.2
    dyn_k = mx.random.normal((48, 8, 4), dtype=mx.float32) * 0.2
    ok_ref, xfk_ref = fused_shortconv_l4(cur_k, hist_k, w_k, dyn_k)
    ok_pf, xtk_pf = fused_shortconv_l4_prefill(cur_k, hist_k, w_k, dyn_k)
    mx.eval(ok_ref, xfk_ref, ok_pf, xtk_pf)
    assert float(mx.max(mx.abs(ok_pf - ok_ref)).item()) < 1e-5
    assert float(mx.max(mx.abs(xtk_pf - xfk_ref[-3:])).item()) < 1e-5

    bns = [mx.random.normal((48, 2304), dtype=mx.float32) * 0.2 for _ in range(4)]
    mq = mx.random.normal((4, 2304), dtype=mx.float32) * 0.2
    cn = mx.fast.rms_norm(cur_p, None, 1e-6)
    st = mx.stack(bns + [cn], axis=1)
    m_ref = mx.matmul(mx.softmax(mx.matmul(mq[None], st.transpose(0, 2, 1)) / math.sqrt(2304.0), axis=-1), st)
    m_ker = fused_block_mix(bns, cur_p, mq)
    mx.eval(m_ref, m_ker)
    assert float(mx.max(mx.abs(m_ker - m_ref)).item()) < 1e-5

    msg_p = mx.random.normal((48, 2304), dtype=mx.float32) * 0.2
    wd = mx.random.normal((4608, 64), dtype=mx.float32) * 0.02
    wg = mx.random.normal((64, 2304), dtype=mx.float32) * 0.02
    wf = mx.random.normal((64, 2304), dtype=mx.float32) * 0.02
    gi = fused_control_pair_norm(cur_p, msg_p)
    c_ref = fused_control_apply(cur_p, msg_p, (gi @ wd) @ wg, (gi @ wd) @ wf)
    c_pf = fused_control_prefill(cur_p, msg_p, wd.astype(mx.float16), mx.concatenate([wg, wf], axis=1).astype(mx.float16))
    mx.eval(c_ref, c_pf)
    assert float(mx.max(mx.abs(c_pf - c_ref)).item()) < 1e-3


def test_moe_prefill_3bit_and_4bit() -> None:
    from inkling_mlx.kernels.moe import inkling_moe_fused
    from inkling_mlx.kernels.moe_prefill import inkling_moe_prefill

    mx.random.seed(123)
    t_len = 136
    x = mx.random.normal((t_len, 2304), dtype=mx.float16) * 0.2
    top_idx = mx.random.randint(0, 128, (t_len, 8)).astype(mx.int32)
    top_w = mx.softmax(mx.random.normal((t_len, 8), dtype=mx.float32), axis=-1)
    gu_fp = mx.random.normal((128, 2304, 2304), dtype=mx.float16) * 0.05
    dn_fp = mx.random.normal((128, 2304, 1152), dtype=mx.float16) * 0.05

    for bits in (3, 4):
        gu_q, gu_s, gu_b = mx.quantize(gu_fp, group_size=64, bits=bits, mode="affine")
        dn_q, dn_s, dn_b = mx.quantize(dn_fp, group_size=64, bits=bits, mode="affine")
        ref = inkling_moe_fused(x, top_idx, top_w, gu_q, gu_s, gu_b, dn_q, dn_s, dn_b, bits=bits, group_size=64)
        ker = inkling_moe_prefill(x, top_idx, top_w, gu_q, gu_s, gu_b, dn_q, dn_s, dn_b, bits=bits)
        mx.eval(ref, ker)
        max_err = float(mx.max(mx.abs(ker - ref)).item())
        assert max_err < 1e-2, f"bits={bits} max_err={max_err}"


if __name__ == "__main__":
    test_inkling_flash_attn()
    test_dflash2_attn_and_conv()
    test_glue_and_moe()
    test_moe_prefill_3bit_and_4bit()
    print("ALL KERNEL TESTS PASSED")
