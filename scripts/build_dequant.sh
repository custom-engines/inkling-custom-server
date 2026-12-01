#!/usr/bin/env bash
# Build inkling_mlx/_ggml_dequant.dylib, a tiny C ABI shim over llama.cpp's
# ggml dequantization traits. Only needed by inkling_mlx.convert / gguf_reader.
#
# Requires a llama.cpp checkout with built libraries. Point LLAMA_CPP_DIR at it.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
OUT="${1:-$REPO_DIR/inkling_mlx/_ggml_dequant.dylib}"

CXX="${CXX:-clang++}"

if [[ ! -f "$LLAMA_CPP_DIR/ggml/include/ggml.h" ]]; then
  echo "[build_dequant] ggml.h not found under $LLAMA_CPP_DIR" >&2
  echo "[build_dequant] clone llama.cpp and build it, then set LLAMA_CPP_DIR" >&2
  exit 1
fi

# Find the directory that holds libggml-base.dylib.
LIB_DIR=""
for candidate in "$LLAMA_CPP_DIR/build/bin" "$LLAMA_CPP_DIR/build/ggml/src" "$LLAMA_CPP_DIR/build"; do
  if [[ -e "$candidate/libggml-base.dylib" ]]; then
    LIB_DIR="$candidate"
    break
  fi
done
if [[ -z "$LIB_DIR" ]]; then
  echo "[build_dequant] libggml-base.dylib not found; build llama.cpp first" >&2
  exit 1
fi

echo "[build_dequant] compiling dequant.cpp against $LIB_DIR"
"$CXX" -std=c++17 -O2 -shared -fPIC \
  "$REPO_DIR/inkling_mlx/dequant.cpp" \
  -I "$LLAMA_CPP_DIR/ggml/include" \
  -L "$LIB_DIR" -lggml-base \
  -Wl,-rpath,"$LIB_DIR" \
  -o "$OUT"

echo "[build_dequant] wrote $OUT"
