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
#   INKLING_MAX_CTX     context tokens, or "auto" (default) for the largest value
#                       that fits model context_length and this machine's RAM
#   INKLING_PYTHON      Python interpreter that has mlx installed
#   HOST / PORT / REASONING_EFFORT
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODE="${1:-auto}"
shift || true

PYTHON="${INKLING_PYTHON:-${PYTHON_BIN:-}}"
if [[ -z "$PYTHON" ]]; then
  if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    PYTHON="$SCRIPT_DIR/.venv/bin/python"
  else
    PYTHON="python3"
  fi
fi
if [[ -n "${INKLING_MODEL_DIR:-}" ]]; then
  MODEL_DIR="$INKLING_MODEL_DIR"
elif [[ -d "$SCRIPT_DIR/models/inkling2-mlx-3bit" ]]; then
  MODEL_DIR="$SCRIPT_DIR/models/inkling2-mlx-3bit"
else
  MODEL_DIR="$SCRIPT_DIR/models/inkling2-mlx-4bit"
fi

if [[ -n "${INKLING_DRAFT_DIR:-}" ]]; then
  DRAFT_DIR="$INKLING_DRAFT_DIR"
elif [[ -d "$SCRIPT_DIR/models/inkling2-dflash2-q4" ]]; then
  DRAFT_DIR="$SCRIPT_DIR/models/inkling2-dflash2-q4"
else
  DRAFT_DIR="$SCRIPT_DIR/models/inkling2-dflash2-q8"
fi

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
  --max-ctx "${INKLING_MAX_CTX:-auto}" \
  --port "${PORT:-8080}" \
  --host "${HOST:-127.0.0.1}" \
  --reasoning-effort "${REASONING_EFFORT:-medium}" \
  "$@"
