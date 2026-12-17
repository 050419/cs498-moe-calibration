#!/usr/bin/env bash
# Run from a fresh checkout. Keep large outputs separate from archived measurements.
set -euo pipefail
cd "$(dirname "$0")/.."
export CACHE=${CACHE:-"$PWD/cache/c4"}
unset MOE_LOAD_LAYERS
export PAR=1
mkdir -p runs
cfg=configs/frozen_b4.json
if [[ ! -f "$CACHE/meta.json" ]]; then python cache_inputs.py --cache-dir "$CACHE"; fi
for seed in 0 1 2; do
  python e1_label_sufficiency.py --cache-dir "$CACHE" --bits 4 --n0 16 32 64 128 \
    --char-seed "$seed" --percdamp 1.0 --frozen-config "$cfg" --outdir runs
done
python e1_gate.py --bits 4 --percdamp 1.0 --frozen-config "$cfg" --outdir runs
python e2_signals.py --cache-dir "$CACHE" --bits 4 --min-char-seeds 3 --percdamp 1.0 --frozen-config "$cfg" --outdir runs
python diagnostics/p2c_layer_exposure.py --permutations 1000
python diagnostics/export_allocation_models.py
bash scripts/run_minimal_allocation.sh
python diagnostics/typicality_pools.py
bash scripts/run_typicality_matched.sh
