"""Convert Inkling-2-Mini target and DFlash2 draft GGUFs to MLX safetensors."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from safetensors.numpy import save_file as save_safetensors_np

from inkling_mlx.gguf_reader import GGUFReader

# GPT-4o pre-tokenizer regex used by llama.cpp for tokenizer.ggml.pre == "inkling2"
INKLING2_PRE_REGEX = (
    r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+"
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?"
    r"|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*"
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def export_tokenizer(meta: dict[str, Any], out_dir: Path) -> None:
    """Export HuggingFace tokenizers JSON and chat_template from GGUF metadata."""
    tokens: list[str] = meta["tokenizer.ggml.tokens"]
    token_types: list[int] = meta.get("tokenizer.ggml.token_type", [1] * len(tokens))
    merges: list[str] = meta.get("tokenizer.ggml.merges", [])

    vocab: dict[str, int] = {}
    added_tokens: list[dict[str, Any]] = []
    for idx, (tok, ttype) in enumerate(zip(tokens, token_types)):
        vocab[tok] = idx
        # GGUF token_type: 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED
        if ttype != 1:
            added_tokens.append(
                {
                    "id": idx,
                    "content": tok,
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": ttype in (2, 3),
                }
            )

    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": INKLING2_PRE_REGEX},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": False,
            "use_regex": True,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": vocab,
            "merges": merges,
        },
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False))

    chat_template = meta.get("tokenizer.chat_template", "")
    if chat_template:
        (out_dir / "chat_template.jinja").write_text(chat_template)

    eos_id = int(meta.get("tokenizer.ggml.eos_token_id", 200006))
    pad_id = int(meta.get("tokenizer.ggml.padding_token_id", 199999))
    eot_id = int(meta.get("tokenizer.ggml.eot_token_id", eos_id))
    mask_id = int(meta.get("tokenizer.ggml.mask_token_id", 200056))
    tok_cfg = {
        "eos_token": tokens[eos_id] if 0 <= eos_id < len(tokens) else "<|end_message|>",
        "eos_token_id": eos_id,
        "pad_token": tokens[pad_id] if 0 <= pad_id < len(tokens) else "<|pad|>",
        "pad_token_id": pad_id,
        "eot_token_id": eot_id,
        "mask_token_id": mask_id,
        "add_bos_token": bool(meta.get("tokenizer.ggml.add_bos_token", False)),
        "add_eos_token": bool(meta.get("tokenizer.ggml.add_eos_token", False)),
        "chat_template": chat_template,
    }
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(tok_cfg, indent=2, ensure_ascii=False)
    )


def _mx_to_np_raw(arr: mx.array) -> np.ndarray:
    """Convert an MLX array (including bfloat16/uint32/float16/float32) to numpy."""
    mx.eval(arr)
    if arr.dtype == mx.bfloat16:
        return np.array(arr.astype(mx.float32), copy=False)
    return np.array(arr, copy=False)


def _quantize_to_dict(
    out: dict[str, np.ndarray],
    prefix: str,
    arr_f32: np.ndarray,
    bits: int,
    group_size: int = 64,
    dtype: mx.Dtype = mx.float16,
) -> None:
    w = mx.array(arr_f32, dtype=dtype)
    wq, scales, biases = mx.quantize(w, group_size=group_size, bits=bits, mode="affine")
    mx.eval(wq, scales, biases)
    out[f"{prefix}.weight"] = np.array(wq, copy=True)
    out[f"{prefix}.scales"] = np.array(scales, copy=True)
    out[f"{prefix}.biases"] = np.array(biases, copy=True)


def convert_target(
    gguf_path: Path,
    out_dir: Path,
    moe_bits: int = 4,
    attn_bits: int = 8,
    embed_bits: int = 8,
    group_size: int = 64,
    globals_only: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Converting target GGUF: {gguf_path} -> {out_dir}")
    print(
        f"  moe_bits={moe_bits}, attn_bits={attn_bits}, embed_bits={embed_bits}, group_size={group_size}"
    )

    with GGUFReader(gguf_path) as r:
        m = r.metadata
        arch = m["general.architecture"]
        assert arch == "inkling2_loop", f"Unexpected arch {arch}"

        export_tokenizer(m, out_dir)

        n_phys = int(m[f"{arch}.block_count"])
        n_vocab_padded = int(m[f"{arch}.vocab_size"])
        n_vocab_unpadded = int(m[f"{arch}.vocab_size_unpadded"])

        cfg = {
            "architecture": arch,
            "block_count": n_phys,
            "context_length": int(m[f"{arch}.context_length"]),
            "embedding_length": int(m[f"{arch}.embedding_length"]),
            "feed_forward_length": int(m[f"{arch}.feed_forward_length"]),
            "expert_feed_forward_length": int(m[f"{arch}.expert_feed_forward_length"]),
            "head_count": [int(x) for x in m[f"{arch}.attention.head_count"]],
            "head_count_kv": [int(x) for x in m[f"{arch}.attention.head_count_kv"]],
            "key_length": int(m[f"{arch}.attention.key_length"]),
            "value_length": int(m[f"{arch}.attention.value_length"]),
            "rms_norm_eps": float(m[f"{arch}.attention.layer_norm_rms_epsilon"]),
            "expert_count": int(m[f"{arch}.expert_count"]),
            "expert_used_count": int(m[f"{arch}.expert_used_count"]),
            "expert_weights_scale": float(m[f"{arch}.expert_weights_scale"]),
            "vocab_size": n_vocab_unpadded,
            "vocab_size_padded": n_vocab_padded,
            "sliding_window": int(m[f"{arch}.attention.sliding_window"]),
            "sliding_window_pattern": [
                int(x) for x in m[f"{arch}.attention.sliding_window_pattern"]
            ],
            "shortconv_l_cache": int(m[f"{arch}.shortconv.l_cache"]),
            "situ_beta": float(m[f"{arch}.activation.situ_beta"]),
            "situ_linear_beta": float(m[f"{arch}.activation.situ_linear_beta"]),
            "attn_res_block_size": int(m[f"{arch}.attn_res.block_size"]),
            "final_logit_softcapping": float(m[f"{arch}.final_logit_softcapping"]),
            "relative_length": int(m[f"{arch}.attention.relative_length"]),
            "relative_extent": int(m[f"{arch}.attention.relative_extent"]),
            "qk_clip": float(m[f"{arch}.attention.qk_clip"]),
            "relative_clip": float(m[f"{arch}.attention.relative_clip"]),
            "log_scale_floor": int(m[f"{arch}.attention.log_scale_floor"]),
            "log_scale_alpha": float(m[f"{arch}.attention.log_scale_alpha"]),
            "loop_start": int(m[f"{arch}.loop.start"]),
            "loop_end": int(m[f"{arch}.loop.end"]),
            "loop_count": int(m[f"{arch}.loop.count"]),
            "loop_gate_rank": int(m[f"{arch}.loop.gate_rank"]),
            "loop_varying": int(m[f"{arch}.loop.varying"]),
            "quantization": {
                "group_size": group_size,
                "moe_bits": moe_bits,
                "attn_bits": attn_bits,
                "embed_bits": embed_bits,
            },
        }
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

        # Group tensors into shards: shard 0 = globals, shards 1..n_phys = one per physical layer
        weight_map: dict[str, str] = {}

        def save_shard(shard_name: str, tensors: dict[str, np.ndarray]) -> None:
            save_safetensors_np(tensors, str(out_dir / shard_name))
            for k in tensors:
                weight_map[k] = shard_name

        # Shard 0: non-block tensors (token_embd, token_embd_norm, output_norm, output_res_query, output)
        global_tensors: dict[str, np.ndarray] = {}
        tok_embd = r.read_tensor_f32("token_embd.weight")[:n_vocab_unpadded]
        _quantize_to_dict(
            global_tensors,
            "token_embd",
            tok_embd,
            bits=embed_bits,
            group_size=group_size,
        )
        del tok_embd

        output_w = r.read_tensor_f32("output.weight")[:n_vocab_unpadded]
        _quantize_to_dict(
            global_tensors, "output", output_w, bits=embed_bits, group_size=group_size
        )
        del output_w

        for gname in (
            "token_embd_norm.weight",
            "output_norm.weight",
            "output_res_query.weight",
        ):
            global_tensors[gname] = r.read_tensor_f32(gname)

        save_shard("model-00000-of-00024.safetensors", global_tensors)
        print("  Saved global tensors shard")

        if globals_only:
            index_path = out_dir / "model.safetensors.index.json"
            if index_path.exists():
                existing = json.loads(index_path.read_text())
                existing["weight_map"].update(weight_map)
                index_path.write_text(json.dumps(existing, indent=2))
            print("Target globals conversion complete.")
            return

        attn_quant_names = {
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "attn_gate",
            "attn_rel",
        }
        moe_names = {"ffn_gate_up_exps", "ffn_down_exps"}

        # Group blk.i.* tensors
        by_layer: dict[int, list[str]] = {i: [] for i in range(n_phys)}
        for tname in r.tensors:
            match = re.match(r"^blk\.(\d+)\.(.+)$", tname)
            if match:
                by_layer[int(match.group(1))].append(tname)

        for i in range(n_phys):
            ltensors: dict[str, np.ndarray] = {}
            for tname in sorted(by_layer[i]):
                if tname.endswith(".scale"):
                    continue  # applied when reading corresponding .weight
                short = tname.split(".", 2)[2]  # e.g. attn_q.weight
                stem = short[:-7] if short.endswith(".weight") else short
                arr = r.read_tensor_f32(tname)

                # Apply GGML per-expert weight scale if present (e.g. NVFP4 experts)
                scale_name = f"blk.{i}.{stem}.scale"
                if scale_name in r.tensors:
                    scale = r.read_tensor_f32(scale_name)
                    arr = arr * scale[:, None, None]

                if stem in moe_names:
                    _quantize_to_dict(
                        ltensors,
                        f"blk.{i}.{stem}",
                        arr,
                        bits=moe_bits,
                        group_size=group_size,
                    )
                elif stem in attn_quant_names:
                    _quantize_to_dict(
                        ltensors,
                        f"blk.{i}.{stem}",
                        arr,
                        bits=attn_bits,
                        group_size=group_size,
                    )
                elif (
                    stem in ("attn_sink_proj", "attn_k_conv_proj", "attn_v_conv_proj")
                    or "loop_" in stem
                    and "ctrl_" in stem
                ):
                    ltensors[tname] = arr.astype(np.float16)
                else:
                    # norms, router (ffn_gate_inp, exp_probs_b), convs, clips, rel_bias, res_query, msg_query -> fp32
                    ltensors[tname] = arr.astype(np.float32)

            shard_name = f"model-{i + 1:05d}-of-{n_phys:05d}.safetensors"
            save_shard(shard_name, ltensors)
            print(f"  Saved layer {i:2d}/{n_phys} -> {shard_name}")

        index = {"metadata": {"total_size": 0}, "weight_map": weight_map}
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2)
        )
    print("Target conversion complete.")


def convert_draft(
    gguf_path: Path,
    out_dir: Path,
    bits: int = 8,
    group_size: int = 64,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Converting DFlash2 draft GGUF: {gguf_path} -> {out_dir}")

    with GGUFReader(gguf_path) as r:
        m = r.metadata
        assert m["general.architecture"] == "dflash"

        n_vocab = len(m["tokenizer.ggml.tokens"])
        cfg = {
            "architecture": "dflash2",
            "block_count": int(m["dflash.block_count"]),
            "context_length": int(m["dflash.context_length"]),
            "embedding_length": int(m["dflash.embedding_length"]),
            "feed_forward_length": int(m["dflash.feed_forward_length"]),
            "head_count": int(m["dflash.attention.head_count"]),
            "head_count_kv": int(m["dflash.attention.head_count_kv"]),
            "key_length": int(m["dflash.attention.key_length"]),
            "value_length": int(m["dflash.attention.value_length"]),
            "causal": bool(m.get("dflash.attention.causal", False)),
            "rope_freq_base": float(m.get("dflash.rope.freq_base", 10000.0)),
            "rms_norm_eps": float(m["dflash.attention.layer_norm_rms_epsilon"]),
            "block_size": int(m["dflash.block_size"]),
            "conv_kernel_size": int(m["dflash.conv_kernel_size"]),
            "conv_group_size": int(m["dflash.conv_group_size"]),
            "selector_rank": int(m["dflash.selector_rank"]),
            "selector_top_k": int(m["dflash.selector_top_k"]),
            "selector_softcap_after_correction": bool(
                m.get("dflash.selector_softcap_after_correction", False)
            ),
            "final_logit_softcapping": float(
                m.get("dflash.final_logit_softcapping", 30.0)
            ),
            "target_layers": [int(x) for x in m["dflash.target_layers"]],
            "sliding_window": int(m.get("dflash.attention.sliding_window", 2048)),
            "sliding_window_pattern": [
                int(x)
                for x in m.get(
                    "dflash.attention.sliding_window_pattern",
                    [1] * int(m["dflash.block_count"]),
                )
            ],
            "mask_token_id": int(m.get("tokenizer.ggml.mask_token_id", 200056)),
            "vocab_size": n_vocab,
            "quantization": {"bits": bits, "group_size": group_size},
        }
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

        tensors: dict[str, np.ndarray] = {}
        # Selector prev/next are embedding-table lookups (gather), so keep them fp16 for direct indexing!
        fp16_keep = {"selector_predecessor.weight", "selector_successor.weight"}
        quant_stems = {
            "fc",
            "selector_hidden",
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "attn_conv_proj",
            "ffn_conv_proj",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        }
        for tname in sorted(r.tensors):
            arr = r.read_tensor_f32(tname)
            if tname in fp16_keep:
                tensors[tname] = arr.astype(np.float16)
                continue
            parts = tname.split(".")
            stem = parts[-2] if tname.endswith(".weight") else parts[-1]
            prefix = tname[:-7] if tname.endswith(".weight") else tname
            if stem in quant_stems and arr.ndim == 2:
                _quantize_to_dict(
                    tensors, prefix, arr, bits=bits, group_size=group_size
                )
            else:
                tensors[tname] = arr.astype(np.float32)

        save_safetensors_np(tensors, str(out_dir / "model.safetensors"))
    print("Draft conversion complete.")


def _env_path(name: str, fallback: str) -> Path:
    """Read a source or output path from the environment, with a repo-relative fallback."""
    return Path(os.environ.get(name, fallback)).expanduser()


def main() -> None:
    p = argparse.ArgumentParser(
        description="Convert Inkling-2 GGUFs to MLX safetensors"
    )
    p.add_argument(
        "--target-gguf",
        type=Path,
        default=_env_path(
            "INKLING_TARGET_GGUF", "models/gguf/Inkling-2-Mini-Ora-2.6bpw.gguf"
        ),
        help="Source target GGUF (env: INKLING_TARGET_GGUF)",
    )
    p.add_argument(
        "--target-out",
        type=Path,
        default=_env_path("INKLING_MODEL_DIR", "models/inkling2-mlx-4bit"),
        help="Output MLX target directory (env: INKLING_MODEL_DIR)",
    )
    p.add_argument(
        "--draft-gguf",
        type=Path,
        default=_env_path(
            "INKLING_DRAFT_GGUF", "models/gguf/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf"
        ),
        help="Source DFlash2 draft GGUF (env: INKLING_DRAFT_GGUF)",
    )
    p.add_argument(
        "--draft-out",
        type=Path,
        default=_env_path("INKLING_DRAFT_DIR", "models/inkling2-dflash2-q8"),
        help="Output MLX draft directory (env: INKLING_DRAFT_DIR)",
    )
    p.add_argument("--moe-bits", type=int, default=4)
    p.add_argument("--attn-bits", type=int, default=8)
    p.add_argument("--embed-bits", type=int, default=8)
    p.add_argument("--draft-bits", type=int, default=8)
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--skip-target", action="store_true")
    p.add_argument("--skip-draft", action="store_true")
    p.add_argument("--globals-only", action="store_true")
    args = p.parse_args()

    if not args.skip_draft:
        convert_draft(
            args.draft_gguf, args.draft_out, bits=args.draft_bits, group_size=args.group_size
        )
    if not args.skip_target:
        convert_target(
            args.target_gguf,
            args.target_out,
            moe_bits=args.moe_bits,
            attn_bits=args.attn_bits,
            embed_bits=args.embed_bits,
            group_size=args.group_size,
            globals_only=args.globals_only,
        )


if __name__ == "__main__":
    main()
