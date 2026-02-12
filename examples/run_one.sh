#!/usr/bin/env bash
set -euo pipefail

TECH=${1:-pv_utility}
ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)

INPUT_DIR="$ROOT_DIR/data/$TECH"
ART_DIR="$ROOT_DIR/artifacts/$TECH"
RES_DIR="$ROOT_DIR/results/$TECH"
REP_DIR="$ROOT_DIR/reports/$TECH"

python "$ROOT_DIR/prerun.py" --tech "$TECH" --input_dir "$INPUT_DIR" --out_dir "$ART_DIR"
python "$ROOT_DIR/run.py" --tech "$TECH" --artifacts_dir "$ART_DIR" --out_dir "$RES_DIR" --n_samples 2000 --seed 123
python "$ROOT_DIR/postrun.py" --tech "$TECH" --results_dir "$RES_DIR" --out_dir "$REP_DIR"

echo "Done. Report: $REP_DIR/${TECH}_forecast_report.pdf"
