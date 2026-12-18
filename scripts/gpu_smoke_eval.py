"""Reduced-scale GPU check of the evaluate.py components with the real model and data.

Run by scripts/gpu_smoke.sh after it has built a small C4 cache (layers 1 and 8). One full-model process:
WikiText-2 window and hash checks, BF16 baseline on all 128 test windows, SC selection, FR selection, GPTQ
quantization and installation, expert reconstruction, fixed-input MoE output error (B2), WikiText-2 NLL/PPL,
restoration checks, one calibration grouping and one WikiText-2-train calibration arm. Scale is reduced
(layers 1/8, pool 96, budget 24, 32 PPL windows); the GPTQ settings are the frozen ones.
"""

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as ev  # noqa: E402
from moe_calib import calibration_domain as domain  # noqa: E402
from moe_calib import model_utils as mu  # noqa: E402
from moe_calib import partial_model_quant as quant  # noqa: E402
from moe_calib.data_utils import load_layer_cache, load_meta, split_ids  # noqa: E402

WT_TEST_SHA = "e646cf7ce463f3de40a75d149ea489099fac23568ce50128cba317233b9ccb8f"


def recorded_bf16_nll():
    """BF16 mean NLL on the 128 protocol windows, from the archived domain tables."""
    import csv

    rows = list(csv.DictReader(open(ev.ROOT / "results/domain_configs.csv")))
    vals = {float(r["mean_nll"]) - float(r["nll_minus_bf16"]) for r in rows}
    vals.add(json.loads((ev.ROOT / "results/domain_validation.json").read_text())["bf16"]["mean_nll"])
    return min(vals), max(vals)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--ref-cache", type=Path, default=None, help="full C4 cache to compare rows against")
    ap.add_argument("--budget", type=int, default=24)
    ap.add_argument("--warm", type=int, default=8)
    ap.add_argument("--windows", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t0 = time.time()
    out, ok = {}, {}

    def log(k, v):
        out[k] = v
        print(f"[{time.time() - t0:6.0f}s] {k}: {v}", flush=True)

    meta = load_meta(str(a.cache))
    layers = meta["layers"]
    ev.LAYERS[:] = layers  # reduced scale: the evaluation helpers read this module-level list
    sp = split_ids(meta)
    pool, test_ids = sp["pool"], sp["test"]
    tokens = torch.load(a.cache / "ids.pt", weights_only=True)["pool"]

    # ---------------------------------------------------------------- data provenance
    if a.ref_cache:
        ref = torch.load(a.ref_cache / "ids.pt", weights_only=True)
        n = len(pool)
        ok["c4_pool_tokens_equal_reference"] = bool(torch.equal(tokens, ref["pool"][:n]))
        ok["c4_reference_pool_hash"] = domain.token_sha(ref["pool"]) == ev.HASHES["C4"]
        for L in layers:
            x, y = load_layer_cache(str(a.cache), L)[:n], load_layer_cache(str(a.ref_cache), L)[:n]
            ok[f"L{L}_cache_rows_bitwise_equal_reference"] = bool(torch.equal(x, y))
        log("reference_cache", {k: v for k, v in ok.items()})

    model, tok = mu.load_model()
    log("model_load_s", round(time.time() - t0, 1))
    windows = ev.wiki(tok, "test")
    ok["wikitext_test_windows_hash"] = domain.token_sha(windows) == WT_TEST_SHA
    wt_train = ev.wiki(tok, "train")
    ok["wikitext_train_pool_hash"] = domain.token_sha(wt_train) == ev.HASHES["WT"]
    log("data_hashes", {k: ok[k] for k in ("wikitext_test_windows_hash", "wikitext_train_pool_hash")})

    # ---------------------------------------------------------------- BF16 PPL, full 128 windows
    t = time.time()
    nll, cnt = ev.layerwise_nll(model, windows)
    bf16 = float(nll.sum() / cnt.sum())
    lo, hi = recorded_bf16_nll()
    ok["bf16_nll_matches_recorded"] = max(abs(bf16 - lo), abs(bf16 - hi)) <= 1e-6 * bf16
    ok["bf16_scored_tokens"] = int(cnt.sum()) == 128 * 511
    log("bf16_full", dict(nll=bf16, ppl=math.exp(bf16), recorded_nll=[lo, hi], tokens=int(cnt.sum()),
                          seconds=round(time.time() - t, 1)))

    # ---------------------------------------------------------------- reduced evaluation set
    win = windows[: a.windows]
    base, caps = ev.baseline(model, win, n_capture=8)
    snap = quant.snapshot_experts(model, layers)
    untouched0 = quant.untouched_digests(model, layers)
    ok["b2_zero_for_pristine_weights"] = ev.local_error(model, snap, caps) == 0
    log("baseline_reduced", dict(nll=base, windows=a.windows, captured_tokens={L: int(c[0].shape[0]) for L, c in caps.items()}))

    # ---------------------------------------------------------------- selections
    fr = domain.fr_selection(pool, pool[: a.warm], a.budget, 0)
    t = time.time()
    sc = ev.select_sc(model, a.cache, fr[: a.warm], 0, n=len(pool), budget=a.budget)
    ok["sc_valid_and_warm_prefix"] = sc[: a.warm] == fr[: a.warm] and len(set(sc)) == a.budget
    log("selection", dict(FR=fr, SC=sc, overlap=len(set(fr) & set(sc)), sc_seconds=round(time.time() - t, 1)))

    def run(cache, chosen, tag, test_cache=a.cache):
        t = time.time()
        r = ev.score(model, snap, cache, chosen, test_cache, win, base, caps, test_ids)
        r["seconds"] = round(time.time() - t, 1)
        ok[f"{tag}_finite"] = all(math.isfinite(v) for k, v in r.items() if k != "seconds")
        ok[f"{tag}_quantization_hurts"] = r["recon"] > 0 and r["B2"] > 0
        eq, tot = quant.experts_match(model, snap)
        ok[f"{tag}_restored"] = eq == tot
        log(tag, r)
        return r

    # original extraction (cache rows as cached)
    r_fr = run(a.cache, fr, "C4_FR_original")
    r_fr2 = run(a.cache, fr, "C4_FR_original_repeat")
    ok["repeat_bitwise"] = all(r_fr[k] == r_fr2[k] for k in ("recon", "B2", "nll"))
    run(a.cache, sc, "C4_SC_original")

    # one calibration grouping of the FR u SC union
    with tempfile.TemporaryDirectory(dir=a.runs) as tmp:
        union = sorted(set(fr) | set(sc))
        batches = ev.grouping_batches(union, 20261111)
        remap = ev.cache_batches(model, tokens, batches, Path(tmp))
        rows = torch.tensor(sorted(union))
        for L in layers:
            g, o = torch.load(Path(tmp) / f"L{L}.pt"), load_layer_cache(str(a.cache), L)[rows]
            log(f"grouping_L{L}_rel_l2_vs_original", float((g.float() - o.float()).norm() / o.float().norm()))
        for c, ids in (("FR", fr), ("SC", sc)):
            run(Path(tmp), [remap[i] for i in ids], f"C4_{c}_G20261111")

    # WikiText-2 train calibration (first 96 pool windows, consecutive batches of 8), C4 test reconstruction
    with tempfile.TemporaryDirectory(dir=a.runs) as tmp:
        wt = wt_train[: len(pool)]
        ev.cache_batches(model, wt, [list(range(i, i + 8)) for i in range(0, len(pool), 8)], Path(tmp))
        wfr = domain.fr_selection(pool, pool[: a.warm], a.budget, 0)
        wsc = ev.select_sc(model, Path(tmp), wfr[: a.warm], 0, n=len(pool), budget=a.budget)
        run(Path(tmp), wfr, "WT_FR_original")
        run(Path(tmp), wsc, "WT_SC_original")

    ok["untouched_parameters_unchanged"] = quant.untouched_digests(model, layers) == untouched0
    nll2, _ = ev.layerwise_nll(model, win)
    ok["bf16_after_all_runs_bitwise"] = float(nll2.sum() / cnt[: a.windows].sum()) == base
    out["checks"] = ok
    out["passed"] = all(ok.values())
    out["seconds"] = round(time.time() - t0, 1)
    a.out.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(ok, indent=1))
    print("SMOKE", "PASS" if out["passed"] else "FAIL", f"({out['seconds']} s)")
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
