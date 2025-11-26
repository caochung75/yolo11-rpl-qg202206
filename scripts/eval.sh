#!/usr/bin/env bash
set -e
if [ -d ".venv" ]; then source .venv/bin/activate; fi

WEIGHTS="$1"
MODE="${2:-base}"
OUT="${3:-outputs/metrics_${MODE}.csv}"

if [ -z "$WEIGHTS" ]; then
  echo "Usage: ./scripts/eval.sh <weights_path> [mode] [out_csv]"
  exit 1
fi

python eval_qg_yolo11.py --weights "$WEIGHTS" --mode "$MODE" --out-csv "$OUT"
