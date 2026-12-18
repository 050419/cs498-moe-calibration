#!/usr/bin/env bash
# Reduced-scale GPU smoke test with the real Qwen1.5-MoE-A2.7B checkpoint and real C4 / WikiText-2 data.
# It is NOT an experiment: pool 96, holdout 32, layers 1 and 8, one seed, small budgets.
#
#   bash scripts/gpu_smoke.sh [WORK_DIR]
#   REF_CACHE=cache/c4 bash scripts/gpu_smoke.sh       # also compare the new cache with a full C4 cache
#
# Every output goes to WORK_DIR (default smoke/). Nothing in results/, runs*/ or REF_CACHE is written.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
WORK=$(realpath -m "${1:-smoke}")
mkdir -p "$WORK"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset MOE_LOAD_LAYERS MOE_DEVICE
C=$WORK/cache R=$WORK/runs L="1 8" CFG=$WORK/frozen_smoke.json
mkdir -p "$R"
t0=$SECONDS
step() { echo; echo "=== [$((SECONDS - t0))s] $*"; }

# Smoke config: frozen GPTQ settings unchanged; only the scale (split, layers, E1 design) is reduced.
python - "$CFG" <<'PY'
import json, sys
c = json.load(open("configs/frozen_b4.json"))
c.update(name="frozen_b4_smoke", layers=[1, 8])
c["e1"] = dict(n0=[8, 16], char_seeds=[0], reps=1, K=2)
c["split"] = dict(pool=[0, 96], tune=[96, 112], test=[112, 128], data_seed=0, seqlen=512)
json.dump(c, open(sys.argv[1], "w"), indent=2)
PY

step "1. activation caching (full model, C4 shard 00000)"
[ -f "$C/meta.json" ] || python cache_inputs.py --cache-dir "$C" --layers $L --pool-size 96 \
    --holdout-size 32 --tune-size 16

export MOE_LOAD_LAYERS=1,8
step "2. E1 benefit characterization"
python e1_label_sufficiency.py --cache-dir "$C" --layers $L --n0 8 16 --reps 1 --K 2 --char-seed 0 \
    --min-paired-seqs 4 --frozen-config "$CFG" --outdir "$R"
python e1_gate.py --bits 4 --frozen-config "$CFG" --outdir "$R"

step "3. E2 signal prediction"
python e2_signals.py --cache-dir "$C" --bits 4 --min-char-seeds 1 --frozen-config "$CFG" --outdir "$R"
# Not run here: the exposure-model fit (p2c_layer_exposure.py, export_allocation_models.py) and the
# global_exposure / layer_budget / layer_aware strategies require the frozen 3-seed, 4-layer E1 design.

step "4. E3 routing profile + random / coverage / coverage_lp allocation (B = 24)"
for s in random coverage coverage_lp; do
    python e3_allocation.py --strategy "$s" --seed 0 --B 24 --K 2 --bits 4 --group-size 128 --percdamp 1.0 \
        --layers $L --cache-dir "$C" --outdir "$R/e3" --frozen-config "$CFG" --routing-cache > "$R/e3_$s.log" 2>&1 \
        || { tail -30 "$R/e3_$s.log"; exit 1; }
    tail -2 "$R/e3_$s.log"
done

unset MOE_LOAD_LAYERS
step "5. evaluate.py components (SC, GPTQ install, recon, B2, PPL, grouping, domain)"
python scripts/gpu_smoke_eval.py --cache "$C" --runs "$R" ${REF_CACHE:+--ref-cache "$REF_CACHE"} \
    --out "$WORK/smoke_eval.json"
step "done; results in $WORK"
