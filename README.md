# Calibration Data Selection for Mixture-of-Experts Post-Training Quantization

CS 498 · University of Illinois Urbana-Champaign · Fall 2026  
Kaixuan Zhang, Chenhao Li, Yushan Li

## Overview

Can we improve on random sampling when selecting 128 of 2,000 C4 sequences for 4-bit GPTQ?
We quantize 240 routed experts in layers 1, 8, 16 and 23 of Qwen1.5-MoE-A2.7B and keep all other weights in BF16.
We compare selection methods using expert reconstruction error, routed output error and WikiText-2 perplexity.

**To check the report, run Section 1 only.** No compilation, package installation, GPU or network access is required.
Run all commands from the directory containing this README.

## 1. Offline reproduction

With Python 3.10 or later, run the following command.

```bash
python3 -I -S reproduce.py
```

The script recomputes the report statistics from the original GPU measurements in [results/](results/README.md).
It reads recorded timings and memory use directly and labels extrapolated estimates separately.
A successful run ends with the following line.

```text
234 of 234 reported values reproduced exactly at the report's precision.
```

To skip the bootstrap intervals, run `python3 -I -S reproduce.py --quick`. This checks 229 values.

## Repository structure

| Path | Purpose |
|---|---|
| `configs/frozen_b4.json` | Model, data splits and GPTQ settings |
| `moe_calib/` | Routing, calibration selection, quantization and evaluation |
| `cache_inputs.py`, `e1_*.py`, `e2_*.py`, `e3_allocation.py` | Activation caching, benefit estimation and sequence allocation |
| `evaluate.py` | Reconstruction, routed output error and language model evaluation |
| `diagnostics/`, `scripts/` | Experiment drivers, smoke tests and packaging |
| `tests/` | CPU tests using a small randomly initialized model |
| `results/`, `reproduce.py` | Archived measurements and offline analysis |

## 2. Environment setup

Sections 3–5 use Linux x86_64, Bash and CPython 3.13. Create a virtual environment, then choose one installation method.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

### Offline installation

Use this option if your ZIP includes `wheelhouse/` and `DEPENDENCIES.md`. The bundled PyTorch build supports CPU tests and CUDA 12.8.

```bash
(cd wheelhouse && sha256sum -c SHA256SUMS)
python -m pip install --no-index --find-links wheelhouse -r requirements.txt
python -m pip check
```

### Online installation

For a Git checkout or the source ZIP, install PyTorch first. For CPU tests only, replace `cu128` with `cpu` in the first command.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
python -m pip install -r requirements.txt
python -m pip check
```

## 3. CPU tests

```bash
OMP_NUM_THREADS=1 MOE_DEVICE=cpu python -m pytest -q -rs tests
```

The tests require no model or dataset downloads. On a clean checkout, expect 165 passed and 6 skipped.
The skipped tests use intermediate files from full experiments. The `-rs` flag lists each reason.

## 4. GPU smoke tests

Use the CUDA environment from Section 2 and the [GPU resources](#gpu-resources) below.
The first test creates a small cache under `smoke/` and runs selection, quantization and evaluation on layers 1 and 8.

```bash
unset MOE_LOAD_LAYERS MOE_DEVICE HF_DATASETS_OFFLINE
bash scripts/gpu_smoke.sh smoke
```

After [data preparation](#data-preparation), run the additional checks for confirmation scoring,
shared covariance (SC) and Hessian accumulation order. Both scripts print `PASS` or `FAIL`.

```bash
python scripts/gpu_smoke_extra.py --cache cache/c4 --confirm-cache cache/confirmation --out smoke/extra.json
```

If only the full C4 cache is available, omit `--confirm-cache cache/confirmation` to exercise scoring on C4.

## 5. Full GPU experiments

### GPU resources

The reference runs used a 20 GB A100 MIG partition, a CUDA 12.8-compatible driver and about 72 GB of host RAM.
Allow about 29 GB for the model, 19 GB for the C4 cache and 8 GB for SC sketches, plus space for datasets and outputs.

GPU runs download the following resources from Hugging Face. Keep Hub access enabled for C4.
The ZIP excludes model weights and datasets.

| Resource | Identifier | Reference revision or file |
|---|---|---|
| Model | `Qwen/Qwen1.5-MoE-A2.7B` | `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9` |
| C4 | `allenai/c4` | `en/c4-train.00000-of-01024.json.gz` |
| WikiText-2 | `wikitext`, `wikitext-2-raw-v1` | `b08601e04326c79dfdd32d625aee71d232d685c3` |

### Data preparation

Use a project path without spaces. Run the setup and experiments in the same Bash session.
The C4 training shard supplies 2,000 candidate windows, 128 tuning windows, 128 test windows and 256 disjoint confirmation windows.

```bash
source .venv/bin/activate
unset MOE_LOAD_LAYERS MOE_DEVICE HF_DATASETS_OFFLINE
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
export CACHE="$PWD/cache/c4" CONF="$PWD/cache/confirmation"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python cache_inputs.py --cache-dir "$CACHE"
bash scripts/run_aggregate_constraint.sh split
```

### Experiment commands

After data preparation, run the rows in order. The low-budget and aggregate studies reuse the matched selections from `run_selection.sh`.

| Report | Experiment | Command |
|---|---|---|
| §3.1 | Damping sweep | `python diagnostics/damping_threshold.py run --cache-dir "$CACHE" --damps 0.01 0.1 0.2 0.3 0.5 1.0 1.5 2.0 3.0 5.0 && python diagnostics/damping_threshold.py report` |
| §§3.2–4.2 | Benefit models, allocation and matched pools | `bash scripts/run_selection.sh` |
| §3.4 | Within-layer ranking | `python e1_label_sufficiency.py --cache-dir "$CACHE" --bits 4 --n0 16 32 64 128 --reps 2 --K 1 --char-seed 0 --percdamp 1.0 --outdir runs_ranking && python diagnostics/within_layer_ranking.py --outdir runs_ranking` |
| §4.2 | Low-budget sweep | `bash scripts/run_low_budget_sweep.sh` |
| §5.1 | Aggregate constraints and confirmation | `bash scripts/run_aggregate_constraint.sh all` |
| §5.1 | Source diversity | `MOE_LOAD_LAYERS=1,8,16,23 python diagnostics/exposure_diversity.py run --cache-dir "$CACHE" --out runs_diversity && python diagnostics/exposure_diversity.py report --out runs_diversity` |
| §5.2 | Rebuild SC selections | `for s in 0 1 2; do python evaluate.py sc --seed "$s" --reselect; done` |
| §5.2 | SC mismatch | `MOE_LOAD_LAYERS=1,8,16,23 python diagnostics/sc_mismatch.py --cache-dir "$CACHE" --out runs_sc_mismatch` |
| §6.1 | Reconstruction and perplexity | `for s in 0 1 2; do python evaluate.py sc --seed "$s" --confirm-cache "$CONF"; done` |
| §6.2 | Fixed-input output error | `python evaluate.py sc --seed 0 --methods FR SC FC --out runs_loss_alignment` |
| §6.3 | SC grouping robustness | `for s in 0 1 2; do python evaluate.py sc-grouping --seed "$s"; done` |
| §6.3 | Coverage grouping robustness | `for s in 0 1 2; do python evaluate.py grouping --seed "$s"; done` |
| §7.1 | Calibration domain | `python evaluate.py domain --seed 0` |
| §8.2 | Hessian accumulation order with fixed routing and column permutations | `bash scripts/run_hessian_order.sh` |

By default, `evaluate.py` uses the selections in `results/selections.json`. The `--reselect` flag rebuilds SC for that invocation only.
Compare new outputs in `runs*/` with the [archived measurements](results/README.md). Section 7.2 uses the timings in [cost.json](results/cost.json).
