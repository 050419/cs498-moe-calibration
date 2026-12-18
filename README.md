# Calibration Data Selection for Mixture-of-Experts Post-Training Quantization

CS 498 · University of Illinois Urbana-Champaign

Kaixuan Zhang, Chenhao Li, Yushan Li

## Objective

Can we choose 128 of 2,000 calibration sequences better than random sampling for 4-bit GPTQ of a
mixture-of-experts model?

We quantize the 240 routed experts in layers 1, 8, 16 and 23 of Qwen1.5-MoE-A2.7B, and keep every other weight in
BF16. We compare count-based allocation, routing-typicality pools, aggregate routing constraints and shared
covariance (SC) selection against Random. The experiments separate three outcomes:

- expert reconstruction error on held-out C4;
- fixed-input expert and MoE output error;
- WikiText-2 perplexity.

They also test robustness to calibration batching, calibration domain and FP32 Hessian accumulation order.

## Repository layout

| Path | Contents |
|---|---|
| `reproduce.py` | Offline reproduction of every quantitative result in the report, using only the Python standard library |
| `results/` | Recorded measurements: per expert, window, configuration and seed. See [`results/README.md`](results/README.md) |
| `configs/frozen_b4.json` | Frozen protocol: model, layers, data splits, GPTQ settings and E1 design |
| `moe_calib/` | Library: model access, caching, Hessian profiling, GPTQ, allocation, typicality, aggregate constraints, SC objective, loss alignment, calibration domain, and `offline.py` (standard-library statistics for `reproduce.py`) |
| `cache_inputs.py`, `e1_*.py`, `e2_*.py`, `e3_allocation.py` | Activation caching, benefit labels (E1), state signals (E2), allocation and reconstruction scoring (E3) |
| `evaluate.py` | Full-model runner: SC study, SC and coverage grouping studies, loss alignment, calibration domain |
| `diagnostics/` | Experiment drivers and reports: damping, exposure models, within-layer ranking, typicality, low budget, aggregate constraint, confirmation split, source diversity, SC mismatch, Hessian order |
| `scripts/` | End-to-end shell drivers, GPU smoke tests and the wheel bundler |
| `tests/` | CPU test suite (a tiny random Qwen2-MoE, no downloads) |
| `requirements.txt` | Pinned third-party packages for the GPU experiments and tests |

## Requirements

| Task | Needs |
|---|---|
| Offline reproduction (`reproduce.py`) | Python ≥ 3.10. Standard library only: no packages, GPU, network or downloads. A few seconds. |
| CPU tests | Python 3.12 or 3.13 and the pinned packages (CPU torch). A few minutes. |
| GPU experiments | Linux, an NVIDIA GPU with BF16 and at least 20 GB memory (reference: a 20 GB A100 MIG slice, CUDA 12.8). About 72 GB host RAM. Disk: about 29 GB for the model, 19 GB for the C4 activation cache, a 256-window confirmation cache, and 8 GB of temporary space for the SC sketches. Network access to the Hugging Face Hub on first use. |

External resources are downloaded through the Hugging Face cache:

| Resource | Identifier | Notes |
|---|---|---|
| Model | `Qwen/Qwen1.5-MoE-A2.7B` | Reference snapshot `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9` |
| Calibration pool, tuning and test splits, confirmation split | `allenai/c4`, shard `en/c4-train.00000-of-01024` | `datasets` 3.6.0 cannot match a cached C4 shard to its `data_files` configuration when `HF_DATASETS_OFFLINE=1` is set, so keep Hub access on |
| Evaluation text and alternative calibration pool | `wikitext`, `wikitext-2-raw-v1`, revision `b08601e04326c79dfdd32d625aee71d232d685c3` | `evaluate.py` checks the token hashes of both |

## 1. Reproduce the results offline

Open a terminal in the directory that contains this README and run:

```bash
python3 -I -S reproduce.py            # a few seconds
python3 -I -S reproduce.py --quick    # skips the bootstrap intervals
```

`-I -S` isolates the interpreter and disables site packages, which shows that only the standard library is used.

The script reads `results/` and recomputes the report section by section. Section 2 covers data roles. Section 3
covers damping, benefit labels, state signals, exposure models and within-layer ranking. Section 4 covers count
policies, typicality and the low-budget sweep. Section 5 covers aggregate constraints, source diversity and SC
mismatch. Section 6 covers SC reconstruction, loss alignment and grouping robustness. Section 7 covers calibration
domain and cost. Section 8 covers the Hessian-order control. The reproduction includes:

- the 479-sequence matched-eligible set, rebuilt from the 2,000 recorded routing vectors;
- every random calibration set and nested warm start;
- all least-squares cross-validation;
- all paired statistics;
- every bootstrap interval, using a standard-library port of NumPy's PCG64 generator with the original seeds.

Values marked `[recorded]` are wall-clock times, memory or protocol constants, and are read directly from the
logs. Values marked `[extrapolated]` are the report's log-linear budget estimate.

The script ends with a table that compares each reproduced value, rounded as in the report, with the printed
value. Current output:

```
233 of 234 reported values reproduced exactly at the report's precision; 1 differs only in the report's rounding (see notes).
```

The exception is the upper bound of the coverage grouping interval. It is 0.0021549581, which matches the
original NumPy output exactly. The report prints it as 0.00216 instead of 0.00215. The exit status is non-zero if
any value differs.

A few headline values:

| Check | Output |
|---|---|
| Eligible sequences for matched warm starts | 479 |
| Layer-aware exposure model (M4) vs exposure-only (M1), held-out-seed MSE | −30.3% (95% CI 18.4–40.5% reduction) |
| Count-based strategies vs Random, expert error | +1.09% to +1.82% |
| Coverage-LP penalty, full / typical / random-half pool | +2.48% / +0.17% / +1.78% |
| Coverage-LP penalty, full pool, B = 16 / 32 / 64 / 128 | +1.41% / +2.57% / +2.56% / +2.48% |
| Aggregate-constrained LP vs Full Coverage-LP / Typical Random (confirmation) | −1.67% / +1.53% |
| SC vs Full Random, expert error | −0.68% (seeds −0.67 / −0.89 / −0.49%); 229 / 234 / 227 of 240 experts improved |
| SC vs Full Random across 15 seed × grouping pairs | Reconstruction −0.686% (15/15, CI 0.504–0.888%); PPL −0.0041, but within-seed SD 0.0049, so no PPL claim is made |
| Fixed-input MoE output error, SC vs FR, seed 0 | −0.68% (CI −1.03 to −0.32%) |
| WikiText-2 vs C4 calibration, Random | −19.23% routed output error, +15.39% C4 test error |
| FC − FR PPL gap over 5 Hessian accumulation orders | SD 0.00287, all positive |

## 2. Run the CPU tests

Run these commands on Linux with Bash 5 and Python 3.12 or 3.13:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
python -m pip install -r requirements.txt
python -m pip check
OMP_NUM_THREADS=1 MOE_DEVICE=cpu python -m pytest -q -rs tests
```

The tests build a tiny random Qwen2-MoE in memory, so no model, data or GPU is needed. They cover:

- E1 to E3 and the allocation strategies;
- typicality pools and warm starts;
- the aggregate-constraint controller and the low-budget preparation;
- SC selection;
- `evaluate.py` on the tiny model: regrouping, GPTQ installation, reconstruction, installation checks,
  loss-alignment sums, confirmation scoring and weight restoration;
- the SC mismatch and Hessian-order drivers;
- `moe_calib/offline.py` against NumPy and SciPy;
- a full `reproduce.py` run.

Tests that need generated run artifacts skip on a clean checkout. In the reference environment (Python 3.13,
torch 2.11.0) the suite gives 159 passed, 6 skipped.

## 3. GPU smoke tests (reduced scale)

These check the GPU code paths with the real checkpoint and real C4 and WikiText-2 data. They are not experiments,
and their numbers are not comparable to `results/`. Use the GPU environment from step 4.

```bash
unset MOE_LOAD_LAYERS MOE_DEVICE
bash scripts/gpu_smoke.sh smoke                                   # 32 min on the reference GPU
python scripts/gpu_smoke_extra.py --cache cache/c4 \
    [--confirm-cache cache/confirmation] --out smoke/extra.json    # 16 min; needs the C4 cache from step 4
```

`gpu_smoke.sh` builds a cache with a 96-sequence pool and 32 held-out sequences for layers 1 and 8. It then runs:

- E1 (one seed), the E1 gate, E2 signals;
- E3 random, coverage and Coverage-LP allocation at B = 24;
- `scripts/gpu_smoke_eval.py`, which checks the WikiText-2 hashes and that BF16 NLL matches the recorded value,
  plus SC and FR selection, GPTQ installation, reconstruction, MoE output error, NLL, a bitwise repeat, one
  calibration grouping, a WikiText-2 calibration arm and weight restoration.

`gpu_smoke_extra.py` checks the paths added for Sections 5.2–8.2:

- the frozen installation tolerance on the eight prespecified experts;
- that the loss-alignment sums add up;
- confirmation scoring;
- that the original Hessian accumulation order reproduces the plain pipeline bitwise, and that a shuffled order
  only perturbs the result;
- that the SC mismatch is zero for the pool itself.

Both scripts read caches without writing to them and print `PASS` or `FAIL`. Their results are listed under
*Verification* below.

## 4. Regenerate the experiments on a GPU

Create the GPU environment:

```bash
python3 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
python -m pip install -r requirements.txt
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
unset MOE_LOAD_LAYERS MOE_DEVICE
export CACHE="$PWD/cache/c4" CONF="$PWD/cache/confirmation" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
```

Run everything from this directory, in a path without spaces. Outputs go to `runs*/` and `cache/`, both ignored by
git. Drivers resume where they stopped and never overwrite completed runs, except the `evaluate.py` outputs, which
are rewritten when a command is repeated. After a run, compare its outputs with `results/`. The table gives the
command for each report section. The order matters: later steps read the earlier `runs_*` directories.

| Report | Experiment | Command | Recorded time (reference GPU) |
|---|---|---|---|
| §2, Table 1 | C4 activation cache (2,000 pool, 128 tuning, 128 test windows) | `python cache_inputs.py --cache-dir "$CACHE"` | 386 s |
| §3.1, Table 2 | Damping on the tuning split | `python diagnostics/damping_threshold.py run --cache-dir "$CACHE" --damps 0.01 0.1 0.2 0.3 0.5 1.0 1.5 2.0 3.0 5.0` then `... report` | not recorded |
| §3.2–3.4, Table 3 | E1 labels (3 seeds), E2 signals, exposure models | `bash scripts/run_selection.sh` (first part; it also runs the next two rows) | not recorded |
| §4.1, Table 4 | Six count-based policies, B = 128 | included in `run_selection.sh` (`scripts/run_minimal_allocation.sh`) | 18 runs; Hessian + GPTQ 283 s each, plus a 357-s routing profile |
| §4.2, Table 5 | Typicality pools, matched warm starts, 18 runs | included in `run_selection.sh` (`diagnostics/typicality_pools.py`, `scripts/run_typicality_matched.sh`) | 18 runs; Hessian + GPTQ 347 s each |
| §3.4 | Within-layer ranking check (single-seed E1, K = 1, 2 replicates) | `python e1_label_sufficiency.py --cache-dir "$CACHE" --bits 4 --n0 16 32 64 128 --reps 2 --K 1 --char-seed 0 --percdamp 1.0 --outdir runs_ranking` then `python diagnostics/within_layer_ranking.py --outdir runs_ranking` | not recorded |
| §4.2, Fig. 1 | Low-budget sweep B = 16/32/64 × FR/FC/TR/TC × 3 seeds, nested warm starts | `bash scripts/run_low_budget_sweep.sh` | 36 runs; Hessian + GPTQ 297–325 s each |
| Table 1, §5.1 | Confirmation split (replay, exclusion checks, cache) | `bash scripts/run_aggregate_constraint.sh split` | not recorded |
| §5.1, Table 6 | Aggregate constraints: ε_L, locked protocol, 15 confirmation runs | `bash scripts/run_aggregate_constraint.sh all` | 15 confirmation runs, not timed separately |
| §5.1 | Source-diversity diagnostic (violates the shared budget) | `MOE_LOAD_LAYERS=1,8,16,23 python diagnostics/exposure_diversity.py run --cache-dir "$CACHE" --out runs_diversity` then `... report --out runs_diversity` | not recorded |
| §5.2, Table 7 | SC selection (recomputed from the warm starts) | `python evaluate.py sc --seed S --reselect` | sketch pass 617 s, selection 14–15 s per seed |
| §5.2, Table 7 | Sketch and full-dimensional mismatch of FR, TR, TC, SC | `MOE_LOAD_LAYERS=1,8,16,23 python diagnostics/sc_mismatch.py --cache-dir "$CACHE" --out runs_sc_mismatch` | sketch pass 617 s plus 12 set profiles per layer |
| §6.1, Table 8 | FR, TR, TC, SC with original extraction, test and confirmation reconstruction, PPL | `for s in 0 1 2; do python evaluate.py sc --seed $s --confirm-cache "$CONF"; done` | 12 configs; Hessian 30 s + GPTQ 211 s + PPL 23 s each, plus confirmation scoring |
| §6.2 | Fixed-input expert and MoE output error, FR / SC / FC, seed 0 | `python evaluate.py sc --seed 0 --methods FR SC FC` (field `loss_alignment` of each output) | 3 configs, as above |
| §6.3 | SC grouping robustness: FR/TR/TC/SC × 3 seeds × 5 groupings of the four-strategy union | `for s in 0 1 2; do python evaluate.py sc-grouping --seed $s; done` | 60 configs; 274 s each (Hessian + GPTQ + PPL) plus the grouped cache |
| §6.3, Fig. 3 | Coverage grouping study: FR/FC × 3 seeds × 5 groupings of their own union | `for s in 0 1 2; do python evaluate.py grouping --seed $s; done` | 30 configs, as above |
| §7.1, Fig. 4, Table 9 | Calibration domain: C4 / WikiText-2 train × FR / SC × original + 3 groupings, installation checks | `python evaluate.py domain --seed 0` | 16 configs, as above |
| §8.2 | FP32 Hessian accumulation order (FR / FC × original + 5 orders, plus a repeat) | `python diagnostics/hessian_order.py --cache-dir "$CACHE" --out runs_hessian_order` | 13 configs, as above |
| §7.2, Table 10 | Cost | timings recorded by the commands above (`cost.json` lists the sources) | — |

Notes:

- **Selections are fixed.** `evaluate.py` and the analysis drivers use the calibration sets stored in
  `results/selections.json`, so model-level results can be regenerated without first rerunning selection. Add
  `--reselect` to the `sc` or `domain` commands to rebuild SC from the recorded warm start. Floating-point
  differences across machines can change individual SC choices.
- **The two grouping studies are separate.** The SC study batches the union of FR, TR, TC and SC for each seed.
  The coverage study batches only FR and FC. Their FR measurements therefore come from different calibration
  batchings and are never mixed.
- **Installation tolerance.** Each quantized model checks eight prespecified experts (layers 1/8/16/23 ×
  experts 0/30). For each, the deviation of the installed BF16 module from the solver's FP32 output must not
  exceed the BF16 weight-rounding effect plus 1.5 × the BF16 compute noise. One recorded configuration exceeds it:
  WT-SC grouping 20261111, layer 1, expert 0 (0.00557 against a tolerance of 0.00510). The report keeps this
  configuration and discloses it, and `reproduce.py` prints it. No Random-calibration source comparison uses it.
- **The low-budget sweep and the aggregate experiment** reuse the matched routing profile and warm starts from
  `runs_typicality_matched/`. Their B = 128 anchors are the matched runs.
- **Budget extrapolation.** The cost comparison in §7.2 extrapolates FR error log-linearly from B = 64 to B = 128.
  It is an estimate, not an equal-compute experiment.

## 5. Package Python wheels (optional)

The source archive does not include third-party installers. To build a separate archive that also contains them,
run the following on a networked Linux machine with the same architecture and Python version as the target:

```bash
bash scripts/bundle_wheels.sh
```

It downloads the pinned wheels, checks that they resolve, and writes `<directory>-with-wheels.zip` next to this
directory; the archive can be several GB. To install from it without network access:

```bash
python -m pip install --no-index --find-links wheelhouse -r requirements.txt
```

The wheel archive does not contain the GPU driver, CUDA, the model checkpoint or the corpora, so GPU experiments
still need those. Offline reproduction (step 1) needs none of them.

## Verification

- **Offline reproduction.** `python3 -I -S reproduce.py` reproduces 233 of 234 reported values exactly and the
  last up to the report's rounding. It also runs from a fresh extraction of the source archive.
- **CPU tests.** In the reference environment the suite gives 159 passed, 6 skipped.
- **`gpu_smoke.sh`** previously passed in 32 minutes on a 20 GB A100 MIG slice (Python 3.13, torch 2.11.0+cu128,
  transformers 4.51.3, datasets 3.6.0). Its new cache rows matched a full C4 cache bitwise, and two separate runs
  gave bitwise-identical metrics.
- **Confirmation split.** Replaying `diagnostics/build_confirmation_split.py --replay` reproduced the stored C4
  pool and test token ids, and the same 256 confirmation windows (fingerprint `da4ff9fb5b29e90a…`), with no
  document, text or 32-token-shingle overlap.
- **`gpu_smoke_extra.py`** passed all 11 checks in 16 minutes on the same GPU, reading the full C4 and
  confirmation caches without writing to them. All eight installation checks were within tolerance, the
  original Hessian order reproduced the plain pipeline bitwise, a shuffled order changed the mean reconstruction
  error by 2e-6 (relative), and the pool's own mismatch was exactly zero.
- **Not rerun.** The full GPU experiments in step 4 were not rerun for this edition. The recorded measurements in
  `results/` come from the original runs of these drivers.
