#!/usr/bin/env bash
# Section 8.2: controlled FP32 Hessian accumulation-order experiment (FR / FC, allocation seed 0).
# Process 1: references (normal pipeline; routing R_O and act-order P_O saved), original-order regression through the
# controlled pathway, five orders per strategy. Process 2: the repeatability control in a fresh process.
#   CACHE=cache/c4 OUT=runs_hessian_order bash scripts/run_hessian_order.sh
set -euo pipefail
cd "$(dirname "$0")/.."
CACHE=${CACHE:-$PWD/cache/c4}
OUT=${OUT:-runs_hessian_order}
python diagnostics/hessian_order.py --cache-dir "$CACHE" --out "$OUT" --configs \
    FR_OO_check FR_20261121 FR_20261122 FR_20261123 FR_20261124 FR_20261125 \
    FC_OO_check FC_20261121 FC_20261122 FC_20261123 FC_20261124 FC_20261125
python diagnostics/hessian_order.py --cache-dir "$CACHE" --out "$OUT" --configs FR_repeat_20261121
