# Model architecture

Reference: `inkling2_loop` in `llama.cpp` (`src/models/inkling2-loop.cpp`) and the
DFlash2 drafter in `src/models/dflash.cpp`. This document records the shapes and
semantics the kernels assume.

## Target model

| Property | Value |
|---|---|
| Embedding width `n_embd` | 2304 |
| Attention heads `n_head` / KV heads `n_head_kv` | 24 / 8 (GQA 3x) |
| Head dim | 128 |
| Physical layers | 24 |
| Layer visits per forward | **48** |
| Vocabulary (unpadded / padded) | 200058 / 201024 |
| RMS norm epsilon | 1e-6 |
| Final logit softcap | 30.0 |
| Positional encoding | **none** (no RoPE) |

### Looped layers

Layers `6..17` run three times. Each visit has its own KV slots and ShortConv
state, so the cache is laid out by *visit*, not by physical layer:

```
visits 0..5     -> physical layers 0..5
visits 6..17    -> physical layers 6..17        (pass 1)
visits 18..29   -> physical layers 6..17        (pass 2)
visits 30..41   -> physical layers 6..17        (pass 3)
visits 42..47   -> physical layers 18..23
```

Between passes the hidden state is combined by depth-wise **Block Attention
Residuals** (`attn_res.block_size = 6`) and cross-pass **control** gates
(`loop.gate_rank = 64`, `ctrl_down`, `ctrl_gain`, `ctrl_forget`).

### Attention

- No rotary embedding. Instead each query carries a learned relative vector
  `r_cur` (`relative_length = 16`) that is projected against an
  `attn_rel_bias` table to produce an additive bias for every key, indexed by
  distance and clipped to `relative_extent`.
- A learned **attention sink** projection (`attn_sink_proj`) subtracts a
  per-head constant from the bias.
- Half the layers are sliding-window (`sliding_window = 1024`); the other half
  attend the full context and apply a `log_scale` correction
  (`floor = 8192`, `alpha = 0.1`).
- Q and K are clipped at `qk_clip = 22.6274`; the relative vector is clipped at
  `relative_clip = 8.0`. V is RMS-normalized per head.

Because the bias is indexed by distance, the prefill kernel computes it inside
the attention loop. This removes a `[T, 24, 1025]` fp32 table and its matmul.

### ShortConv

`K`, `V`, and both residual branches pass through a causal 1D convolution with
`l_cache = 4`. Full-attention layers add dynamic taps projected from the hidden
state. The kernel keeps the last three inputs per channel and writes them back
to the cache in the same call.

### Mixture of experts

| Property | Value |
|---|---|
| Experts | 128 |
| Active experts (`top_k`) | 8 |
| Expert FFN width | 1152 |
| Router | fp32 sigmoid + bias, top-8, normalized, scaled by 8.0 |
| Activation | `situ` with `beta = 4.0`, `linear_beta = 25.0` |

```
situ(g, u) = beta * tanh(g / beta) * sigmoid(g) * lb * tanh(u / lb)
```

Only the 8 selected experts run per token. That is why prefill needs a grouped
GEMM and why decode needs a dedicated fused MoE matvec.

## DFlash2 drafter

| Property | Value |
|---|---|
| Block size | 8 |
| Draft tokens per step (`n_max`) | 5 |
| Layers extracted from the target (`n_extract`) | 4 |
| Mask token id | 200056 |

The drafter is non-causal inside the noise block (`dflash2_noncausal_attn`) and
consumes hidden states from four target layers. The target then verifies the
whole block in one forward pass with `return_all_logits=True`. Under greedy
sampling this is exact: the accepted prefix is the same prefix the target would
have produced alone.

## Numerics

Weights are quantized per group (`group_size = 64`):

| Tensor group | Bits |
|---|---|
| MoE experts (`ffn_gate_up_exps`, `ffn_down_exps`) | 4 |
| Attention projections | 8 |
| Embedding and output | 8 |
| Norms, router, conv, relative bias, control | fp32 (some fp16) |

The 4-bit MoE path is what the custom kernels specialize for. Other
quantizations fall back to `mx.gather_qmm`.
