#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)

TECHS=(pv_utility battery_ev electrolyzer_ammonia ccs_cement ai_inference quantum_ft hts_magnet)

for TECH in "${TECHS[@]}"; do
  echo "=============================="
  echo "Running: $TECH"
  echo "=============================="
  bash "$ROOT_DIR/scripts/run_one.sh" "$TECH" "${1:-2000}" "${2:-123}"
  echo
done
