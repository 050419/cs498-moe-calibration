# Recorded measurements

These files were extracted from the original research runs reported in the paper; they were not regenerated in
this repository. The drivers listed in the *Produced by* column are this repository's versions of the original
drivers, some adapted for the submission (paths, a shared evaluation runner, the controlled Hessian-order driver).
`reproduce.py` recomputes the report's tables, figures and statistics from these files using only the Python
standard library. Values are stored at full precision; nothing is rounded.

Conventions used in all files:

- **Layers** are 1, 8, 16 and 23 of Qwen1.5-MoE-A2.7B. **Experts** are 0–59, the routed experts in each layer.
- **Allocation seeds** are 0, 1 and 2. **Grouping seeds** are 20261111–20261115.
- **Expert error** is the relative output-reconstruction error of one expert. For each held-out sequence it is the
  sum over the expert's gate, up and down projections of `||X (W − Ŵ)ᵀ||² / ||X Wᵀ||²`. The value stored is the
  mean over the held-out sequences that route at least one token to the expert. It is a dimensionless ratio.
- **C4 splits.** All C4 windows come from one shuffled pass over the training shard
  `en/c4-train.00000-of-01024` (one 512-token window per document). Rows 0–1999 are the candidate pool, rows
  2000–2127 the **tuning split** and rows 2128–2255 the **original test split**; tuning and test are a held-out
  partition of this sampled training shard, not the official C4 validation split. The **confirmation split** is
  256 later windows of the same pass with no document, text or 32-token-shingle overlap with earlier windows,
  described by `confirmation_split.json`.
- **PPL** and **NLL** are measured on the 128 protocol windows of WikiText-2 test (512 tokens each, 65,408 scored
  next-token targets). NLL is in nats per token, and PPL = exp(NLL).
- **Strategy codes:**
  - FR: Full Random
  - FC: Full Coverage-LP
  - TR / TC: Random / Coverage-LP restricted to the typical half
  - HR / HC: Random / Coverage-LP restricted to the random half
  - SC: shared covariance
  - AG: aggregate-constrained LP
  - The count-based policies of Table 4 keep their long names: `random`, `coverage`, `coverage_lp`,
    `global_exposure`, `layer_budget` and `layer_aware`.

"Raw" below means per-unit measurements: one row per expert, window, configuration or seed. "Summary" means
values that were already aggregated when they were recorded.

| File | Contents | Produced by | Report | Units / aggregation | Kind |
|---|---|---|---|---|---|
| `routing.csv` | Routed-token counts of the 2,000 pool sequences: one row per sequence, columns `L{layer}_E{expert}`. Each row sums to 2,048 per layer. | `e3_allocation.py --routing-cache` | §2, §4–5 | Token-assignment counts | raw |
| `selections.json` | Every calibration set used. Each set is an ordered list of pool row ids, with the warm start first. Keys: `{FR,FC,TR,TC,HR,HC,SC,AG}_{seed}`; `{FR,FC,TR,TC}_B{16,32,64}_{seed}`; `{random,coverage,coverage_lp,global_exposure,layer_budget,layer_aware}_{seed}`; `WT_FR` and `WT_SC` are rows of the WikiText-2 train pool. | the selection drivers | §4–7 | Row ids | raw |
| `benefit_labels.csv` | 2,880 averaged benefit labels (layer × expert × characterization seed × starting budget). Includes the routed count and the state signals drift, relse, margin and entropy. | `e2_signals.py` | §3.2–3.4, Table 3 | `future_rel_delta` = relative error reduction from doubling the budget | raw |
| `ranking_labels.csv` | Single-seed E1 labels (K = 1, two replicates) for the within-layer ranking check. | `e1_label_sufficiency.py` | §3.4 | `rel_delta` per replicate; `tokens_n0` = routed tokens at the starting budget | raw |
| `damping.csv` | Tuning-split expert errors for the damping study: seeds 0–1 × layers × prefixes 16, 32, 64, 128 and 256 × 10 damping values × 60 experts. | `diagnostics/damping_selection.py`, `damping_threshold.py` | Table 2 | Expert error (tuning split) | raw |
| `experts.csv` | Test-split expert errors at B = 128. `study=counts` holds the six count-based policies (Table 4). `study=matched` holds FR, FC, TR, TC, HR, HC and SC with the matched warm starts (Tables 5 and 8). | `e3_allocation.py`; SC from `evaluate.py sc` | Tables 4, 5, 8; Fig. 2 | Expert error (test split) | raw |
| `low_budget_experts.csv` | Test-split expert errors for FR, FC, TR and TC at B = 16, 32 and 64 (B = 128 is in `experts.csv`). | `scripts/run_low_budget_sweep.sh` | Fig. 1, §7.2 | Expert error (test split) | raw |
| `allocation_runs.csv` | Per-run bookkeeping: selection, routing-profile, Hessian and GPTQ seconds; zero-exposure experts; fallbacks; experts scored. | `e3_allocation.py` | §4.1, Table 10 | Seconds, counts | raw |
| `confirmation_experts.csv` | Confirmation-split expert errors for FR, TR, TC, FC, AG and SC, all three seeds. | `diagnostics/aggregate_constraint.py --evaluate`; `evaluate.py sc --confirm-cache` | Tables 6–8 | Expert error (confirmation split) | raw |
| `confirmation_split.json` | Provenance of the 256 confirmation windows: shard, document index, start, text hash and fingerprint for each window; the rejected window and its reason; overlap checks against every earlier window. | `diagnostics/build_confirmation_split.py` | Table 1, §5.1 | — | raw |
| `aggregate_constraint.json` | Locked tolerances ε_L, the selection rule and the decision rule, plus the controller's integer-repair statistics per seed and round. | `diagnostics/aggregate_constraint.py --prepare/--lock` | §5.1 | ε_L in L1 units of the routing share | summary (protocol) |
| `exposure_diversity.csv` | Equal-token diagnostic: seeds 0–1 × layers × m ∈ {32, 128} × 60 experts × 5 conditions, with routed tokens and distinct source sequences. | `diagnostics/exposure_diversity.py` | §5.1 | Expert error (tuning split) | raw |
| `sc_selection.json` | SC settings (sketch dimension, projection seed, greedy fraction, swap passes, tolerance), the objective and decision rule, and the optimizer trace per seed (J after warm start, greedy and swaps; accepted swaps; selection seconds). | SC selection (`evaluate.select_sc`) | §5.2, Table 10 | J is dimensionless | summary (trace) |
| `sc_mismatch_experts.csv`, `sc_mismatch_layers.csv` | Second-moment mismatch of every FR, TR, TC and SC set against the full pool. Per expert: sketch J and full-dimensional value. Per layer: sketch J and full gate/up and down values. | `diagnostics/sc_mismatch.py` | Table 7 | Relative Frobenius mismatch | raw |
| `sc_original.csv` | Original-extraction runs of FR, TR, TC and SC: mean test error, mean confirmation error and PPL. | `evaluate.py sc --confirm-cache` | Table 8, §6.3 | Means over the 240 experts of `experts.csv` / `confirmation_experts.csv` | summary of raw rows |
| `grouping_sc.csv` | SC grouping study: FR, TR, TC and SC × 3 seeds × 5 groupings of each seed's four-strategy union. Includes test error, NLL, PPL, a weight digest and timings. `SC_repeat` is the repeat of seed 0, grouping 20261111. | `evaluate.py sc-grouping` | §6.3 | One row per quantized model | raw |
| `grouping_sc_unions.json` | The calibration union batched for each seed (sorted FR ∪ TR ∪ TC ∪ SC). | `evaluate.py sc-grouping` | §6.3 | Row ids | raw |
| `grouping_fc.csv` | Coverage grouping study: FR and FC × 3 seeds × 5 groupings of their own union. These FR runs are separate from the FR runs in `grouping_sc.csv`. | `evaluate.py grouping` | Fig. 3 | PPL per quantized model | raw |
| `loss_alignment_experts.csv` | Allocation seed 0, original extraction, FR, SC and FC. Per-expert sums on 32 WikiText-2 windows, captured on the BF16 model: output-error numerator/denominator (B0); projection error, both pooled and per-window mean (P_seq); router-weighted variants. | `evaluate.py sc --methods FR SC FC` (`loss_alignment`) | §6.2 | Sums of squared norms (FP32 compute) | raw |
| `loss_alignment_windows.csv` | Per window and layer: D = Σ‖Σ_e w δ_e‖², M = Σ‖Σ_e w f_e‖², U = Σ_e w²‖δ_e‖². | same | §6.2 bootstrap | Sums of squared norms | raw |
| `loss_alignment_layers.csv` | Per-layer totals of D, M and U in FP32 and BF16 compute, including the BF16-weights control (D = 0). | same | §6.2 | Sums of squared norms | raw |
| `domain_configs.csv` | Calibration-domain study: {C4, WikiText-2 train} × {FR, SC} × {original extraction and groupings 20261111–13}. Records NLL, PPL, NLL − BF16, C4 test error, B2 and its sums, and installation status. | `evaluate.py domain` | Fig. 4, Table 9 | One row per quantized model | raw |
| `domain_layers.csv` | Per-layer B2 for the 16 domain configurations. | same | §7.1 | Ratio of sums | raw |
| `domain_validation.json` | BF16 reference NLL/PPL; WikiText-2 train pool statistics and leakage checks; the installation tolerance rule; per-configuration installation checks, including the WT-SC G20261111 exception. | `evaluate.py domain` | §7.1 | — | raw |
| `hessian_order.csv` | Controlled FP32 Hessian accumulation-order study, FR and FC of seed 0: original order (`OO`, normal pipeline) and order seeds 20261121–25, plus the repeat of FR with order 20261121. In the shuffled orders every sequence kept its Hessian block, routing was fixed to the original assignment and GPTQ applied the original act-order permutation. | original study; re-implemented by `diagnostics/hessian_order.py` | §8.2 | PPL, NLL, mean test error | raw |
| `cost.json` | Measured wall-clock costs: activation cache, routing profile, SC sketch pass per layer, SC selection per seed, peak memory, sketch storage. `raw` keeps the original timing records. | the drivers' timing logs | §7.2, Table 10 | Seconds, GB | measured |

## What reproduce.py recomputes and what it reads directly

`reproduce.py` computes every reported statistic from the raw files above. This covers:

- means, medians, percentiles and standard deviations;
- paired differences and win counts;
- the routing distance d(i), the 479-sequence matched-eligible set and every random completion (rebuilt exactly
  from `routing.csv` and Python's `random`);
- set routing L1 and Gini;
- the cross-validated benefit models (least squares);
- all bootstrap intervals, using a standard-library port of NumPy's PCG64 generator with the original seeds;
- the tolerance checks;
- the log-linear budget extrapolation.

It prints the following values as **recorded**, because they are measurements of time or memory and cannot be
recomputed offline: wall-clock times, peak memory, storage, and the routing-profile cost (2,000 × measured seconds
per sequence). The optimizer traces in `sc_selection.json` and the ε_L tolerances are protocol records and are
printed as such.
