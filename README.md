# Calibration Data Selection for Mixture-of-Experts Post-Training Quantization

CS 498 · University of Illinois Urbana-Champaign

Kaixuan Zhang, Chenhao Li, Yushan Li

Can we choose 128 of 2,000 calibration sequences more effectively than random sampling for 4-bit GPTQ? We study 240 routed experts in layers 1, 8, 16 and 23 of Qwen1.5-MoE-A2.7B. All remaining weights stay in BF16. The experiments separate expert reconstruction, fixed-input MoE output error and model perplexity.

## 1. Run the analysis offline

1. Extract the ZIP and open a terminal in the directory containing this README.
2. Use Python 3.12. All source is Python and Bash. No compilation is needed.
3. Run the following command. It uses the standard library only, with site packages disabled. No GPU, internet connection, package installation or model download is required.

```bash
python3 -I -S reproduce.py
```

The script recomputes routing typicality from 2,000 recorded count vectors, reconstructs the three matched random sets, checks ordered warm starts and aggregates measured expert errors, layer sums, paired PPL and domain results. It reports the MSE change from stored cross-validation summaries. Run without Python optimization flags so the consistency checks remain enabled.

| Check | Expected output |
|---|---|
| Eligible sequences for matched warm starts | 479 |
| Layer-aware vs global exposure, prediction MSE | −30.3% |
| Five count-based strategies vs Random, expert error | +1.09% to +1.82% |
| Coverage-LP penalty in full / typical / random-half pools | +2.48% / +0.17% / +1.78% |
| Shared covariance (SC) vs matched Full Random (FR) | −0.68% expert error, 229 / 234 / 227 experts improved |
| Fixed-input MoE output error, SC vs FR, seed 0 | −0.68% |
| Coverage-LP (FC) minus FR, 3 seeds × 5 groupings | Mean −0.00125 PPL, pooled within-seed SD 0.00687 |
| WikiText-2 train vs C4 calibration, random, seed 0 | −19.23% pooled MoE output error over 3 groupings |

The grouping comparison above concerns FC and FR. It cannot establish an SC perplexity gain. Timing values come from the original hardware. The analysis reads archived measurements and does not rerun GPTQ or refit benefit predictors.

## 2. Run the implementation tests

Use Linux, Bash 5 and Python 3.12 for the commands below. The optional model experiments and tests use third-party packages. This source archive contains their version specifications. The CUDA runtime, third-party wheels, pretrained weights, text corpora and generated caches are external to the small ZIP.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
# CPU-only tests. For the GPU experiments use the CUDA installation below instead.
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
python -m pip install -r requirements.txt
python -m pip check
OMP_NUM_THREADS=1 MOE_DEVICE=cpu python -m pytest -q -rs tests
```

Tests build a tiny, randomly initialized Qwen2-MoE locally. The integration test in `tests/test_evaluate.py` checks SC selection, regrouping, GPTQ, held-out evaluation and restoration of the original weights. One additional test checks the real fitted predictor against the E2 table when both files have been generated in step 3. It skips on a clean checkout.

## 3. Regenerate the calibration experiments on a GPU

Use a fresh virtual environment with a compatible NVIDIA driver. The reference environment used PyTorch 2.11.0 with CUDA 12.8 and a 20 GB A100 MIG slice. Allow about 72 GB host RAM and substantial free storage for weights, datasets, activations and temporary files. The model alone is about 29 GB and the C4 activation cache about 19 GB. The following commands use the Hugging Face cache and need network access on first use.

```bash
python3.12 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
python -m pip install -r requirements.txt
python -m pip check
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
unset MOE_LOAD_LAYERS MOE_DEVICE
export CACHE="$PWD/cache/c4"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
bash scripts/run_selection.sh
```

Run in a fresh directory without spaces. The driver first runs `cache_inputs.py` if the cache is absent. It then generates tuning labels for three seeds, checks them, computes signals, fits exposure models, scores six strategies, creates the typicality pools and runs matched selection. Outputs are written to `runs/`, `runs_allocation_minimal/`, `runs_typicality/` and `runs_typicality_matched/`. Inspect the allocation and matched directories' summary files. Rerun the tests from step 2 after fitting for the additional predictor check.

The frozen settings are in `configs/frozen_b4.json`. C4 shard 00000 supplies 2,000 pool, 128 tuning and 128 test sequences of length 512. GPTQ uses group size 128, act-order and damping 1.0. For the optional tuning-only damping diagnostic, run the following after caching.

```bash
python diagnostics/damping_threshold.py run --cache-dir "$CACHE" --damps 0.01 0.1 0.2 0.3 0.5 1.0 1.5 2.0
python diagnostics/damping_threshold.py report
```

## 4. Evaluate selection, grouping and calibration domain

Keep the GPU environment from step 3. Only the original C4 cache is required from that step. For evaluation alone, create it with `python cache_inputs.py --cache-dir cache/c4`. These commands use the supplied selection IDs to keep the calibration sets fixed. To recompute SC from the same 32 warm-start examples, add `--reselect` to the sc or domain command. This builds the 64-dimensional sketches in memory and runs greedy selection plus swaps. Reselection can change the exact IDs across machines.

```bash
for seed in 0 1 2; do
  python evaluate.py sc --seed "$seed"
  python evaluate.py grouping --seed "$seed"
done
python evaluate.py domain --seed 0
# Optional re-selection from activations
python evaluate.py sc --seed 0 --reselect
```

- **sc** evaluates FR and SC with original extraction. Both share the same ordered warm start.
- **grouping** compares FR and FC under five deterministic calibration batch permutations per selection seed. Test windows remain fixed.
- **domain** compares C4 and WikiText-2 train calibration under FR and SC with three groupings and one allocation seed. The C4 batches preserve the original four-method union. WikiText-2 test data are reserved for evaluation.

Each run writes new metrics under `runs_evaluation/`. Repeating the same command replaces its output files. The offline script always uses the archived `results/` tables. The full model uses the Hugging Face identifier in the config. Reference model snapshot was `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`. The evaluation driver checks hashes of input token IDs. Floating-point variation can change the weights and PPL. The consolidated GPU driver has been exercised on a tiny CPU fixture only. The recorded full-model measurements predate this packaging.

## 5. Package Python wheels if needed

To include third-party Python installers for the full experiment environment, run `bash scripts/bundle_wheels.sh` on a networked Linux machine matching the target architecture and Python version. It uses the configured pip index, checks dependency resolution and creates a separate, potentially multi-GB ZIP alongside this directory. For offline installation from that larger archive, activate a clean environment and run the command below.

```bash
python -m pip install --no-index --find-links wheelhouse -r requirements.txt
```

The wheel bundle excludes operating-system drivers, the checkpoint and corpora. Full offline GPU experiments also require those resources to be present. The standard-library analysis in step 1 is self-contained.

## Source and measurement guide

The team's source snapshot is `shan927150/498` at `69f8eb3e721c96a0800a2d88aa226332b873e1f3`. The course edition retains the shared model, profiling, allocation, GPTQ and evaluation modules under `moe_calib/`, the E1–E3 entry points, supporting diagnostics and tests. It consolidates the original shared-covariance, partial-PPL, loss-alignment, cross-seed and domain procedures into `evaluate.py` and `moe_calib/ppl.py`. The original repository is unnecessary to run this edition.

| Archived file in results/ | Original measurements and units |
|---|---|
| routing.csv | Routing matrix from runs_allocation_minimal/routing_profile_v2.npz, row number is the zero-based sequence ID |
| selections.json | Ordered matched, SC and WikiText-2 selection IDs from the corresponding runs |
| experts.csv | Per-expert mean test errors from runs_allocation_minimal, runs_typicality_matched and the SC Stage A results, 39 conditions × 240 experts |
| groupings.csv | PPL from runs_cross_seed_grouping/ppl_results.json, 30 configurations |
| output.csv | FP32 per-layer error and reference energy sums from runs_loss_alignment/mvp_b/raw_sums.json |
| domain.csv | Grouped rows of runs_calibration_domain_ablation/per_configuration.csv, 12 configurations |
| study.json | LOSO MSE values transcribed from update_10.29.md and update_11.06.md, cost fields from runs_shared_covariance_e3/summary.json |

For matched experiments, F, T and H indicate full, typical-half and random-half pools. R and C indicate random and Coverage-LP selection. SC denotes one shared covariance-selected set across experts. Relative changes are paired within selection seed. Lower error, NLL and PPL are better.
