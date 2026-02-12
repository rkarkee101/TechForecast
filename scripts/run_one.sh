#!/usr/bin/env bash
set -euo pipefail

TECH=${1:-pv_utility}
N=${2:-2000}
SEED=${3:-123}

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)

INPUT_DIR="$ROOT_DIR/data/$TECH"
ART_DIR="$ROOT_DIR/artifacts/$TECH"
RES_DIR="$ROOT_DIR/results/$TECH"
REP_DIR="$ROOT_DIR/reports/$TECH"

# Optional: if a config template exists and no override file is present, copy one in.
TEMPLATE="$ROOT_DIR/configs/${TECH}_config_override.yaml"
if [[ -f "$TEMPLATE" && ! -f "$INPUT_DIR/config_override.yaml" ]]; then
  echo "[scripts] No config_override.yaml found; copying template from configs/"
  cp "$TEMPLATE" "$INPUT_DIR/config_override.yaml"
fi

python "$ROOT_DIR/prerun.py" --tech "$TECH" --input_dir "$INPUT_DIR" --out_dir "$ART_DIR"
python "$ROOT_DIR/run.py" --tech "$TECH" --artifacts_dir "$ART_DIR" --out_dir "$RES_DIR" --n_samples "$N" --seed "$SEED"
python "$ROOT_DIR/postrun.py" --tech "$TECH" --results_dir "$RES_DIR" --out_dir "$REP_DIR"

echo "Done. Report: $REP_DIR/${TECH}_forecast_report.pdf"
