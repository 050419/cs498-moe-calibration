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

## How to use this code

This is a Python project. **No compilation step is required**: every program is run with `python`. There are four
levels of use, and each needs more than the one before:

| Level | What it does | Needs | Time |
|---|---|---|---|
| 1. Offline reproduction | Recomputes every number in the report from the archived measurements in `results/` | Python ≥ 3.10, standard library only. No packages, GPU, network or downloads | seconds |
| 2. CPU unit tests | Tests the code on a tiny random model | The pinned Python packages, installed from `wheelhouse/` or from the internet | minutes |
| 3. Reduced-scale GPU smoke tests | Runs the GPU code paths with the real model and data at small scale | Level 2 environment on a CUDA GPU, the model checkpoint, the datasets, and for one script the full C4 cache | about 1 hour |
| 4. Full GPU regeneration | Reruns the experiments of the report | As level 3, plus many GPU hours | days |

Levels 1 and 2 need no external research resources. Levels 3 and 4 need the pretrained model and datasets listed
under [External resources](#external-resources); they are not included in the archive.

## Repository layout

| Path | Contents |
|---|---|
| `reproduce.py` | Level 1: offline reproduction of every quantitative result in the report, standard library only |
| `results/` | Archived measurements: per expert, window, configuration and seed. See [`results/README.md`](results/README.md) |
| `configs/frozen_b4.json` | Frozen protocol: model, layers, data splits, GPTQ settings and E1 design |
| `moe_calib/` | Library: model access, caching, Hessian profiling, GPTQ, allocation, typicality, aggregate constraints, SC objective, loss alignment, calibration domain, the controlled Hessian-order pathway (`hessian_order.py`) and `offline.py` (standard-library statistics for `reproduce.py`) |
| `cache_inputs.py`, `e1_*.py`, `e2_*.py`, `e3_allocation.py` | Activation caching, benefit labels (E1), state signals (E2), allocation and reconstruction scoring (E3) |
| `evaluate.py` | Full-model runner: SC study, SC and coverage grouping studies, loss alignment, calibration domain |
| `diagnostics/` | Experiment drivers and reports: damping, exposure models, within-layer ranking, typicality, low budget, aggregate constraint, confirmation split, source diversity, SC mismatch, Hessian order |
| `scripts/` | End-to-end shell drivers, GPU smoke tests and the wheel bundler |
| `tests/` | CPU test suite (a tiny random Qwen2-MoE, no downloads) |
| `requirements.txt` | Pinned Python packages for the tests and GPU experiments |
| `wheelhouse/`, `DEPENDENCIES.md` | Only in the `-with-dependencies` archive: every wheel for the documented platform, with its manifest and checksums |

Run every command below from the directory that contains this README.

## 1. Offline reproduction (archived measurements)

```bash
python3 -I -S reproduce.py            # all sections
python3 -I -S reproduce.py --quick    # skips the bootstrap intervals
```

`-I -S` isolates the interpreter and disables site packages, which shows that only the standard library is used.

The script reads `results/` and recomputes the report section by section: data roles (§2); damping, benefit
labels, state signals, exposure models and within-layer ranking (§3); count policies, typicality and the low-budget
sweep (§4); aggregate constraints, source diversity and SC mismatch (§5); SC reconstruction, loss alignment and
grouping robustness (§6); calibration domain and cost (§7); and the Hessian-order control (§8). This includes:

- the 479-sequence matched-eligible set, rebuilt from the 2,000 recorded routing vectors;
- every random calibration set and nested warm start;
- all least-squares cross-validation and all paired statistics;
- every bootstrap interval, using a standard-library port of NumPy's PCG64 generator with the original seeds.

Values marked `[recorded]` are wall-clock times, memory or protocol constants, read directly from the logs. Values
marked `[extrapolated]` are the report's log-linear budget estimate.

The script ends with a table that compares each reproduced value, rounded as in the report, with the printed value.
The exit status is 1 if any value differs. Expected last line:

```
234 of 234 reported values reproduced exactly at the report's precision.
```

## 2. CPU unit tests

### Install the Python packages

The reference platform is Linux x86_64 with CPython 3.13 (see `DEPENDENCIES.md` in the dependency archive).

**Offline, from the `-with-dependencies` archive** (no network):

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --find-links wheelhouse -r requirements.txt
python -m pip check
```

The wheelhouse holds the CUDA 12.8 build of PyTorch with its NVIDIA runtime wheels. The same environment runs the
CPU tests and, on a machine with an NVIDIA driver for CUDA 12.8 or newer, the GPU experiments.

**Online, from the source archive:**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
python -m pip install -r requirements.txt
python -m pip check
```

For CPU-only use you can install the smaller CPU build of PyTorch instead
(`--index-url https://download.pytorch.org/whl/cpu torch==2.11.0`).

### Run the tests

```bash
OMP_NUM_THREADS=1 MOE_DEVICE=cpu python -m pytest -q -rs tests
```

The tests build a tiny random Qwen2-MoE in memory, so they need no model, data or GPU. They cover E1 to E3 and the
allocation strategies; typicality pools and warm starts; the aggregate-constraint controller; the low-budget
preparation; SC selection; `evaluate.py` on the tiny model (regrouping, GPTQ installation, reconstruction,
installation checks, loss-alignment sums, confirmation scoring and weight restoration); the SC mismatch driver; the
controlled Hessian-order pathway; `moe_calib/offline.py` against NumPy and SciPy; and two `reproduce.py` runs
(`--quick`, and the full run that must match all 234 values).

A few tests skip on a clean checkout because they check artifacts that only the full GPU runs write (for example
`runs_typicality_matched/`). `-rs` prints the reason for each skip.

## 3. Reduced-scale GPU smoke tests

These run the GPU code paths with the real checkpoint and real C4 and WikiText-2 data. They are **not
experiments**, and their numbers are not comparable to `results/`. They need the level 2 environment on a CUDA GPU
and the [external resources](#external-resources).

```bash
unset MOE_LOAD_LAYERS MOE_DEVICE
bash scripts/gpu_smoke.sh smoke
```

`gpu_smoke.sh` builds its own small cache under `smoke/` (a 96-sequence pool and 32 held-out sequences, layers 1 and
8). It then runs E1 (one seed), the E1 gate and E2 signals, E3 random, coverage and Coverage-LP allocation at
B = 24, and `scripts/gpu_smoke_eval.py`. That script checks the WikiText-2 token hashes and that the BF16 NLL
matches the recorded value, then runs SC and FR selection, GPTQ installation, reconstruction, MoE output error,
NLL, a bitwise repeat, one calibration grouping, a WikiText-2 calibration arm and weight restoration.

`scripts/gpu_smoke_extra.py` reads the full C4 activation cache `cache/c4` (built by `cache_inputs.py`, see
level 4, or a link to an existing copy). Run one of:

```bash
# confirmation scoring on the C4 cache itself
python scripts/gpu_smoke_extra.py --cache cache/c4 --out smoke/extra.json

# confirmation scoring on the 256-window confirmation cache (built by run_aggregate_constraint.sh split)
python scripts/gpu_smoke_extra.py --cache cache/c4 --confirm-cache cache/confirmation --out smoke/extra.json
```

It uses layers 1 and 8 only, the first 96 pool rows, a budget of 24 and 32 PPL windows. It checks:

- the frozen installation tolerance on the **four** prespecified check experts in those two layers (layers 1 and
  8 × experts 0 and 30). The full experiments check eight experts (layers 1/8/16/23 × experts 0/30);
- that the loss-alignment sums add up, and confirmation scoring;
- the controlled Hessian-order pathway: the recording reference equals the plain pipeline; the original order
  through the controlled pathway reproduces it bitwise; a shuffled order keeps routing, token counts, block
  membership and the applied GPTQ permutations, adds the contributions in the prespecified order, and repeats
  bitwise;
- that the SC mismatch is zero for the pool itself, and that all weights are restored.

Both scripts only read caches and print `PASS` or `FAIL`.

## 4. Full GPU regeneration

### External resources

The archive does not contain the model or the corpora. They are downloaded through the Hugging Face cache on first
use (set `HF_HOME` to choose its location):

| Resource | Identifier | Revision | Used for |
|---|---|---|---|
| Model and tokenizer | `Qwen/Qwen1.5-MoE-A2.7B` | reference snapshot `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9` | levels 3–4 |
| C4 | `allenai/c4`, file `en/c4-train.00000-of-01024.json.gz` | — | calibration pool, tuning, test and confirmation splits |
| WikiText-2 | `wikitext`, config `wikitext-2-raw-v1` | `b08601e04326c79dfdd32d625aee71d232d685c3` (pinned in `evaluate.py`) | PPL windows and the alternative calibration pool |

To fetch the model in advance:
`huggingface-cli download Qwen/Qwen1.5-MoE-A2.7B --revision 1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`.
Keep Hub access on: `datasets` 3.6.0 cannot match a cached C4 shard to its `data_files` configuration when
`HF_DATASETS_OFFLINE=1` is set. `evaluate.py` verifies the WikiText-2 token hashes.

Hardware used for the recorded runs: Linux, a 20 GB A100 MIG slice (any NVIDIA GPU with BF16 and at least 20 GB
works), CUDA 12.8 driver, about 72 GB host RAM. Disk: about 29 GB for the model, 19 GB for the C4 activation cache,
the 256-window confirmation cache, and 8 GB of temporary space for the SC sketches.

### Data splits

All C4 text comes from one training shard. `cache_inputs.py` makes one shuffled pass (data seed 0) and takes one
512-token window per document, so no document appears twice. The windows are split by position:

| Split | Rows | Use |
|---|---|---|
| Candidate pool | 0–1999 (2,000 windows) | calibration sequences are selected from it |
| Tuning split | 2000–2127 (128 windows) | damping selection, E1 labels, the source-diversity diagnostic |
| Original test split | 2128–2255 (128 windows) | expert reconstruction error |
| Confirmation split | 256 later windows of the same pass | locked confirmation of Sections 5–6 |

The tuning and test splits are a held-out partition of this sampled training shard, not the official C4
validation split. The confirmation windows are the first 256 later windows of the same pass that share no
document, text or 32-token shingle with any earlier window (`results/confirmation_split.json`).

### Setup

```bash
source .venv/bin/activate                    # the level 2 environment
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
unset MOE_LOAD_LAYERS MOE_DEVICE
export CACHE="$PWD/cache/c4" CONF="$PWD/cache/confirmation" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python cache_inputs.py --cache-dir "$CACHE"                        # C4 activation cache, 386 s
bash scripts/run_aggregate_constraint.sh split                     # confirmation split and its cache
```

If these caches already exist elsewhere, link them instead (`mkdir -p cache && ln -s /path/to/c4_cache cache/c4`).
Run from a path without spaces. Outputs go to `runs*/` and `cache/`, both ignored by git. Drivers resume where they
stopped and never overwrite completed runs, except the `evaluate.py` outputs, which are rewritten when a command is
repeated. The order of the table matters: later rows read the `runs_*` directories of earlier rows.

### Commands

| Report | Experiment | Command | Recorded time |
|---|---|---|---|
| §3.1, Table 2 | Damping on the tuning split | `python diagnostics/damping_threshold.py run --cache-dir "$CACHE" --damps 0.01 0.1 0.2 0.3 0.5 1.0 1.5 2.0 3.0 5.0`, then the same command with `report` in place of `run` | not recorded |
| §3.2–3.4, Table 3; §4.1, Table 4; §4.2, Table 5 | E1 labels (3 seeds), E2 signals, exposure models, six count-based policies, typicality pools and matched warm starts | `bash scripts/run_selection.sh` | count policies: 18 runs, Hessian + GPTQ 283 s each plus a 357 s routing profile; typicality: 18 runs, 347 s each |
| §3.4 | Within-layer ranking check (single-seed E1, K = 1, 2 replicates) | `python e1_label_sufficiency.py --cache-dir "$CACHE" --bits 4 --n0 16 32 64 128 --reps 2 --K 1 --char-seed 0 --percdamp 1.0 --outdir runs_ranking && python diagnostics/within_layer_ranking.py --outdir runs_ranking` | not recorded |
| §4.2, Fig. 1 | Low-budget sweep B = 16/32/64 × FR/FC/TR/TC × 3 seeds | `bash scripts/run_low_budget_sweep.sh` | 36 runs, 297–325 s each |
| §5.1, Table 6 | Aggregate constraints: ε_L, locked protocol, 15 confirmation runs | `bash scripts/run_aggregate_constraint.sh all` | not timed separately |
| §5.1 | Source-diversity diagnostic | `MOE_LOAD_LAYERS=1,8,16,23 python diagnostics/exposure_diversity.py run --cache-dir "$CACHE" --out runs_diversity && python diagnostics/exposure_diversity.py report --out runs_diversity` | not recorded |
| §5.2, Table 7 | SC selection, rebuilt from the recorded warm starts | `for s in 0 1 2; do python evaluate.py sc --seed "$s" --reselect; done` | sketch pass 617 s; selection 14–15 s per seed |
| §5.2, Table 7 | Sketch and full-dimensional mismatch of FR, TR, TC, SC | `MOE_LOAD_LAYERS=1,8,16,23 python diagnostics/sc_mismatch.py --cache-dir "$CACHE" --out runs_sc_mismatch` | sketch pass 617 s plus 12 set profiles per layer |
| §6.1, Table 8 | FR, TR, TC, SC: test and confirmation reconstruction, PPL | `for s in 0 1 2; do python evaluate.py sc --seed "$s" --confirm-cache "$CONF"; done` | 12 configs; Hessian 30 s + GPTQ 211 s + PPL 23 s each |
| §6.2 | Fixed-input expert and MoE output error, FR / SC / FC, seed 0 | `python evaluate.py sc --seed 0 --methods FR SC FC` (field `loss_alignment` of each output) | 3 configs |
| §6.3 | SC grouping robustness: FR/TR/TC/SC × 3 seeds × 5 groupings | `for s in 0 1 2; do python evaluate.py sc-grouping --seed "$s"; done` | 60 configs, 274 s each |
| §6.3, Fig. 3 | Coverage grouping study: FR/FC × 3 seeds × 5 groupings | `for s in 0 1 2; do python evaluate.py grouping --seed "$s"; done` | 30 configs |
| §7.1, Fig. 4, Table 9 | Calibration domain: C4 / WikiText-2 × FR / SC × original + 3 groupings | `python evaluate.py domain --seed 0` | 16 configs |
| §8.2 | Controlled FP32 Hessian accumulation order (see below) | `bash scripts/run_hessian_order.sh` | 15 quantizations |
| §7.2, Table 10 | Cost | timings recorded by the commands above (`results/cost.json` lists the sources) | — |

Each `evaluate.py` configuration writes `runs_evaluation/<tag>.json`; [`results/README.md`](results/README.md) maps
the stored fields to the archived files. After a run, compare its outputs with `results/`.

### Notes

- **Selections are fixed.** `evaluate.py` and the analysis drivers use the calibration sets in
  `results/selections.json`, so model-level results can be regenerated without rerunning selection. `--reselect`
  (with `sc` or `domain`) rebuilds SC from the recorded warm start; floating-point differences across machines can
  change individual SC choices.
- **The two grouping studies are separate.** The SC study batches the union of FR, TR, TC and SC for each seed. The
  coverage study batches only FR and FC. Their FR measurements come from different batchings and are never mixed.
- **Installation tolerance.** Each quantized model checks eight prespecified experts (layers 1/8/16/23 ×
  experts 0/30): the deviation of the installed BF16 module from the solver's FP32 output must not exceed the BF16
  weight-rounding effect plus 1.5 × the BF16 compute noise. One recorded configuration exceeds it: WT-SC grouping
  20261111, layer 1, expert 0 (0.00557 against 0.00510). The report keeps and discloses it, and `reproduce.py`
  prints it. No Random-calibration source comparison uses it.
- **The low-budget sweep and the aggregate experiment** reuse the matched routing profile and warm starts from
  `runs_typicality_matched/`; their B = 128 anchors are the matched runs.
- **Budget extrapolation.** §7.2 extrapolates FR error log-linearly from B = 64 to B = 128. It is an estimate, not
  an equal-compute experiment.

### Hessian accumulation-order protocol (§8.2)

`diagnostics/hessian_order.py` (helpers in `moe_calib/hessian_order.py`) implements the controlled intervention of
the original study for FR and FC of allocation seed 0:

1. **Reference.** Each strategy runs once through the normal pipeline with read-only recording. The routing R_O
   (ordered top-4 experts of every calibration token), every Hessian digest, the contributing sequences and token
   counts of every (expert, Hessian block), and the act-order permutation P_O that GPTQ applied to each of the 720
   projections are saved under `runs_hessian_order/reference/` with SHA-256 manifests. This run gives the `OO` row.
2. **Original-order regression.** The original order goes through the controlled pathway (routing replayed from
   R_O, permutations forced to P_O through the solver's `actorder_override`). Hessians, permutations, weights,
   reconstruction, PPL and per-window NLL must equal the reference bitwise.
3. **Five orders** (seeds 20261121–20261125): the replay order of the 128 sequences is
   `numpy.random.default_rng(seed).permutation(128)`. Every sequence keeps the Hessian block (K = 4) of its original
   position, so each block receives the same per-sequence FP32 contributions and only the order of the additions
   inside a block changes. Routing must equal R_O for every token (asserted). P_O is applied to every projection;
   otherwise a one-ULP change of the Hessian diagonal could reorder GPTQ's columns.
4. **Repeatability control.** FR with order 20261121 is quantized again in a fresh process and must give identical
   weights and per-window NLL.

GPTQ settings are unchanged: 4-bit, group size 128, damping 1.0, act-order, layers 1/8/16/23, 240 routed experts.
Every configuration also checks per-expert and per-block token counts, block membership, the accumulation order
inside each block, the applied permutations, finite Hessians and NLL, the frozen installation tolerance, and weight
restoration. Non-target parameters are hashed at the start and end of each process. The run writes
`runs_hessian_order/hessian_order.csv` (schema of `results/hessian_order.csv`) and `checks.json`, which compares
the new values with the archived ones. It never writes to `results/`.

## Provenance of the archived results

The files in `results/` were extracted from the original research runs that produced the report. They were not
regenerated in this repository. For this submission the experiment drivers were collected into one repository and
some were adapted: default paths, a shared evaluation runner, and the controlled Hessian-order driver above, which
re-implements the original study's protocol. The CPU tests and the reduced-scale smoke tests exercise these
drivers. Full numerical regeneration was performed only where *Verification* says so.

## Verification

Checks run on the submission repository (Linux x86_64, CPython 3.13, PyTorch 2.11.0+cu128, a 20 GB A100 MIG
slice):

| Level | Check | Result |
|---|---|---|
| 1 | `python3 -I -S reproduce.py` (full and `--quick`), in the repository and in freshly extracted archives | 234 of 234 reported values reproduced exactly at the report's precision |
| 2 | `OMP_NUM_THREADS=1 MOE_DEVICE=cpu python -m pytest -q -rs tests`, environment installed offline from `wheelhouse/` with `--no-index`; `pip check` | all pass; the only skips are tests of GPU-run artifacts (`runs_*`, `cache/`) that a clean copy does not contain |
| 3 | `bash scripts/gpu_smoke.sh` and `scripts/gpu_smoke_extra.py` with `--confirm-cache` | PASS (30 of 30 and 15 of 15 checks) |
| 4 | `bash scripts/run_hessian_order.sh` (§8.2), all 13 configurations | every integrity check passed; see below |

**§8.2 regeneration.** This is the only full experiment rerun in this repository. For all 13 configurations PPL,
mean NLL and per-window NLL equal `results/hessian_order.csv` bitwise. Expert reconstruction error agrees to within
one unit in the last place (the per-expert values are identical; only the order of the final average differs). In
every shuffled order:

- routing equals R_O for all tokens;
- per-expert and per-block token counts and block membership are unchanged;
- the applied permutations equal P_O for all 720 projections, although the natural act-order of 103–118 of the
  480 Hessians changed;
- the installed weights equal the original study's bitwise.

The FC − FR PPL gap has standard deviation 0.00287 over the five orders, and all five gaps are positive. The
fresh-process repeat reproduced its configuration bitwise.
