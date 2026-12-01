#!/usr/bin/env bash
# Start the Inkling-2-Mini custom MLX + Metal kernel server.
#
#   ./serve.sh auto       adaptive DFlash2 + plain fallback (fastest overall, default)
#   ./serve.sh dflash2    pure DFlash2 speculative decoding (n_max=5)
#   ./serve.sh plain      plain B=1 decode (no drafter)
#
# Environment overrides:
#   INKLING_MODEL_DIR   converted target model directory
#   INKLING_DRAFT_DIR   converted DFlash2 drafter directory
#   INKLING_PYTHON      Python interpreter that has mlx installed
#   HOST / PORT / REASONING_EFFORT
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODE="${1:-auto}"
shift || true

PYTHON="${INKLING_PYTHON:-${PYTHON_BIN:-python3}}"
MODEL_DIR="${INKLING_MODEL_DIR:-$SCRIPT_DIR/models/inkling2-mlx-4bit}"
DRAFT_DIR="${INKLING_DRAFT_DIR:-$SCRIPT_DIR/models/inkling2-dflash2-q8}"

if [[ ! -f "$SCRIPT_DIR/inkling_mlx/_ggml_dequant.dylib" ]]; then
  echo "[serve] missing inkling_mlx/_ggml_dequant.dylib, building it"
  "$SCRIPT_DIR/scripts/build_dequant.sh"
fi

if [[ ! -d "$MODEL_DIR" ]]; then
  echo "[serve] target model directory not found: $MODEL_DIR" >&2
  echo "[serve] convert the GGUF first:  $PYTHON -m inkling_mlx.convert --help" >&2
  exit 1
fi

export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON" -m inkling_mlx.server \
  --model "$MODEL_DIR" \
  --draft "$DRAFT_DIR" \
  --mode "$MODE" \
  --port "${PORT:-8080}" \
  --host "${HOST:-127.0.0.1}" \
  --reasoning-effort "${REASONING_EFFORT:-none}" \
  "$@"
