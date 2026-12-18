"""Controlled FP32 Hessian accumulation-order experiment (Section 8.2).

For seed 0 the calibration activations, the routing and the GPTQ act-order permutation are held fixed and only the
order of the FP32 Hessian additions changes (moe_calib/hessian_order.py documents the mechanism).

Stages, all in one process unless --configs restricts them:
  reference   FR and FC of allocation seed 0 (results/selections.json) through the normal pipeline, unmodified
              Profiler and solver, with read-only recording of: the routing R_O of every calibration token, every
              Hessian digest, per-(expert, block) contributing sequences and token counts, and the act-order
              permutation P_O the solver applied to every projection (720 per strategy). These are saved under
              <out>/reference/ with SHA-256 manifests. This is the "OO" row of the table.
  OO_check    the original order through the controlled pathway (ControlledProfiler with R_O, actorder_override =
              P_O): Hessians, permutations, weights, reconstruction, PPL and per-window NLL must equal the
              reference bitwise (regression against the normal pipeline).
  orders      order seeds 20261121-20261125 for FR and FC: replay order permuted, every sequence keeps its original
              block, routing fixed to R_O (asserted for every token), P_O applied for every projection.
  repeat      FR with order 20261121 again (repeatability control). scripts/run_hessian_order.sh runs it in a fresh
              process, as in the original study.

Every configuration is checked for: routing == R_O for every token; per-expert and per-(expert, block) token counts
and contributing sequences == reference; accumulation order inside each block == the prespecified order; applied
permutation == P_O for all projections; finite Hessians and NLL; frozen installation check; weights restored after
scoring. Untouched (non-target) parameters are hashed at the start and end of the process.

    python diagnostics/hessian_order.py --cache-dir cache/c4 --out runs_hessian_order
    -> runs_hessian_order/hessian_order.csv (schema of results/hessian_order.csv), checks.json, one JSON per
       configuration, reference/ (routing, permutations, manifests)

The archived results/hessian_order.csv is never written; checks.json compares the new run with it.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import evaluate as ev  # noqa: E402
from moe_calib import hessian_order as HN  # noqa: E402
from moe_calib import model_utils as mu  # noqa: E402
from moe_calib import partial_model_quant as quant  # noqa: E402

# re-exported for callers of the earlier driver interface
ORDER_SEEDS, positional_blocks, order_spec, configurations = (HN.ORDER_SEEDS, HN.positional_blocks, HN.order_spec,
                                                              HN.configurations)
WINDOWS_SHA = "e646cf7ce463f3de40a75d149ea489099fac23568ce50128cba317233b9ccb8f"


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tag_of(c, seed):
    return f"{c}_{seed or 'OO'}"


class Context:
    """Everything a quantization pass needs: model, pristine snapshot, windows, BF16 baseline, splits."""

    def __init__(self, model, cache_dir, windows, test_ids, layers, n_capture=32):
        self.model, self.cache_dir, self.windows, self.test_ids = model, Path(cache_dir), windows, test_ids
        self.layers = list(layers)
        ev.LAYERS[:] = self.layers
        self.base, self.caps = ev.baseline(model, windows, n_capture=n_capture)
        self.snap = quant.snapshot_experts(model, self.layers)
        self.E = mu.num_experts(model)

    @classmethod
    def from_parts(cls, model, cache_dir, windows, test_ids, layers, base, caps, snap):
        """A context around an already loaded model, baseline and snapshot (reduced-scale GPU smoke test)."""
        self = cls.__new__(cls)
        self.model, self.cache_dir, self.windows, self.test_ids = model, Path(cache_dir), windows, test_ids
        self.layers, self.base, self.caps, self.snap = list(layers), base, caps, snap
        self.E = mu.num_experts(model)
        return self

    def score(self, chosen, details):
        return ev.score(self.model, self.snap, self.cache_dir, chosen, self.cache_dir, self.windows, self.base,
                        self.caps, self.test_ids, details)


# ---------------------------------------------------------------- reference (normal pipeline)
def run_reference(ctx, chosen):
    """Normal pipeline with read-only recording. Returns (result, routing tables, P_O)."""
    import e3_allocation as E3
    rec = HN.PassRecorder()
    details = {}

    def profiler(model, layer, K, **kw):
        return HN.RecordingProfiler(model, layer, rec.record, K=K, collect_hessian=True, collect_holdout=False, **kw)

    t = time.time()
    with HN.patched_e3(E3, profiler, perms=None, on_hessian=rec.on_hessian, on_quant=rec.on_quant):
        v = ctx.score(chosen, details)
    tables = {L: rec.routing(L) for L in ctx.layers}
    perms = dict(rec.applied)
    n_keys = len(ctx.layers) * ctx.E
    counts_ok = all(
        {e: int(n) for e, n in enumerate(HN.expert_token_counts(tables[L], [s], ctx.E).tolist()) if n}
        == rec.record["seq_counts"][L][int(s)] for L in ctx.layers for s in chosen)
    checks = dict(
        routing_recorded_all=all(sorted(tables[L]) == sorted(int(s) for s in chosen) for L in ctx.layers),
        routing_matches_profiler_counts=counts_ok,
        n_permutations=len(perms), all_permutations_valid=all(
            torch.equal(torch.sort(p).values, torch.arange(p.numel())) for p in perms.values()),
        gate_up_permutation_equal=all(torch.equal(perms[f"{L}.{e}.gate_proj"], perms[f"{L}.{e}.up_proj"])
                                      for L in ctx.layers for e in range(ctx.E) if f"{L}.{e}.gate_proj" in perms),
        applied_equals_natural=all(torch.equal(perms[f"{L}.{e}.{k}"], rec.natural[f"{L}.{e}.{HN.PROJ_H[k]}"])
                                   for L in ctx.layers for e in range(ctx.E) for k in HN.PROJ
                                   if f"{L}.{e}.{k}" in perms),
        no_override=not any(rec.overridden.values()),
        n_hessians=len(rec.hessian_sha), rtn_fallbacks=details["rtn_fallbacks"], install_ok=details["install_ok"],
        finite=math.isfinite(v["ppl"]) and all(math.isfinite(x) for x in details["per_window_nll"]))
    checks["passed"] = bool(checks["routing_recorded_all"] and checks["routing_matches_profiler_counts"]
                            and checks["n_permutations"] == 3 * n_keys and checks["all_permutations_valid"]
                            and checks["gate_up_permutation_equal"] and checks["applied_equals_natural"]
                            and checks["no_override"] and checks["n_hessians"] == 2 * n_keys
                            and checks["rtn_fallbacks"] == 0 and checks["install_ok"] and checks["finite"])
    members = rec.members()
    out = dict(order=None, replay_order=[int(s) for s in chosen], ppl=v["ppl"], mean_nll=v["nll"],
               test_error=v["recon"], per_window_nll=details["per_window_nll"],
               per_expert_test=details["per_expert_test"],
               installed_weights_sha256=details["installed_weights_sha256"], hessian_sha=rec.hessian_sha,
               block_tokens=rec.block_tokens, members=members, members_sha256=HN.obj_sha(members),
               routing_sha256={str(L): HN.routing_sha(tables[L]) for L in ctx.layers},
               permutation_sha256={k: HN.perm_sha(p) for k, p in perms.items()},
               expert_checks=details["expert_checks"], checks=checks, seconds=time.time() - t)
    return out, tables, perms


# ---------------------------------------------------------------- controlled pass
def run_controlled(ctx, chosen, seed, ref, tables, perms, mode="assert"):
    """One accumulation order through the controlled pathway; returns the result with its integrity checks."""
    import e3_allocation as E3
    order, blocks = HN.order_spec(chosen, seed)
    rec = HN.PassRecorder()
    details = {}

    def profiler(model, layer, K, **kw):
        return HN.ControlledProfiler(model, layer, rec.record, chosen, order, blocks, tables[layer], mode=mode,
                                     K=K, collect_hessian=True, collect_holdout=False, **kw)

    t = time.time()
    with HN.patched_e3(E3, profiler, perms=perms, on_hessian=rec.on_hessian, on_quant=rec.on_quant):
        v = ctx.score(chosen, details)
    HN.assert_no_override(ctx.model)
    n_keys = len(ctx.layers) * ctx.E
    members = rec.members()
    wb = HN.within_block_orders(order, blocks)
    exp_tok = {L: HN.expert_token_counts(tables[L], chosen, ctx.E).tolist() for L in ctx.layers}
    stats = rec.record.get("stats", {})
    hess_equal = sum(rec.hessian_sha.get(k) == h for k, h in ref["hessian_sha"].items())
    natural_identical = sum(torch.equal(rec.natural[f"{L}.{e}.{HN.PROJ_H[k]}"], perms[f"{L}.{e}.{k}"])
                            for L in ctx.layers for e in range(ctx.E) for k in ("gate_proj", "down_proj")
                            if f"{L}.{e}.{HN.PROJ_H[k]}" in rec.natural)
    eq, tot = quant.experts_match(ctx.model, ctx.snap)
    checks = dict(
        routing_equal_reference_all_tokens=all(stats.get(L, {}).get("n_seq") == len(chosen)
                                               and stats[L]["n_ordered_diff"] == 0 for L in ctx.layers),
        routing_sha_equal_reference=all(HN.routing_sha(rec.routing(L)) == ref["routing_sha256"][str(L)]
                                        for L in ctx.layers),
        expert_token_counts_equal=all(sum(rec.block_tokens[f"{L}.{e}.{pj}"]) == exp_tok[L][e]
                                      for L in ctx.layers for e in range(ctx.E) for pj in ("gu", "down")),
        block_token_counts_equal=rec.block_tokens == ref["block_tokens"],
        block_members_equal=sorted(members) == sorted(ref["members"])
        and all(sorted(members[k]) == sorted(ref["members"][k]) for k in members),
        within_block_order_as_specified=all(v_ == [s for s in wb[int(k.rsplit(".b", 1)[1])] if s in set(v_)]
                                            for k, v_ in members.items()),
        within_block_order_changed=sum(members[k] != ref["members"][k] for k in members if k in ref["members"]),
        replay_order_is_permutation=sorted(order) == sorted(int(s) for s in chosen),
        blocks_equal_original=all(dict(zip(chosen, HN.positional_blocks(len(chosen))))[s] == b
                                  for s, b in zip(order, blocks)),
        applied_permutation_equal_P_O=f"{sum(torch.equal(rec.applied.get(k, torch.empty(0)), p) for k, p in perms.items())}"
                                      f"/{len(perms)}",
        override_used_all_experts=len(rec.overridden) == n_keys and all(rec.overridden.values()),
        hessians_equal_reference=f"{hess_equal}/{len(ref['hessian_sha'])}",
        natural_actorder_equal_P_O=f"{natural_identical}/{2 * n_keys}",
        n_hessians=len(rec.hessian_sha), rtn_fallbacks=details["rtn_fallbacks"], install_ok=details["install_ok"],
        finite=math.isfinite(v["ppl"]) and all(math.isfinite(x) for x in details["per_window_nll"]),
        weights_restored=eq == tot)
    ok = (checks["routing_equal_reference_all_tokens"] and checks["routing_sha_equal_reference"]
          and checks["expert_token_counts_equal"] and checks["block_token_counts_equal"]
          and checks["block_members_equal"] and checks["within_block_order_as_specified"]
          and checks["replay_order_is_permutation"] and checks["blocks_equal_original"]
          and checks["applied_permutation_equal_P_O"] == f"{len(perms)}/{len(perms)}" and len(perms) == 3 * n_keys
          and checks["override_used_all_experts"] and checks["n_hessians"] == 2 * n_keys
          and checks["rtn_fallbacks"] == 0 and checks["install_ok"] and checks["finite"] and checks["weights_restored"])
    if seed is None:                                     # regression against the normal pipeline
        checks["regression"] = dict(
            hessians_all_equal=hess_equal == len(ref["hessian_sha"]),
            natural_actorder_all_equal_P_O=natural_identical == 2 * n_keys,
            within_block_order_identical=checks["within_block_order_changed"] == 0,
            weights_equal=details["installed_weights_sha256"] == ref["installed_weights_sha256"],
            recon_equal=v["recon"] == ref["test_error"],
            per_expert_equal=details["per_expert_test"] == ref["per_expert_test"],
            ppl_equal=v["ppl"] == ref["ppl"], per_window_nll_equal=details["per_window_nll"] == ref["per_window_nll"])
        ok = ok and all(checks["regression"].values())
    else:
        ok = ok and checks["within_block_order_changed"] > 0
    checks["passed"] = bool(ok)
    return dict(order=seed, replay_order=order, blocks=blocks, ppl=v["ppl"], mean_nll=v["nll"], test_error=v["recon"],
                per_window_nll=details["per_window_nll"], per_expert_test=details["per_expert_test"],
                installed_weights_sha256=details["installed_weights_sha256"],
                weights_equal_reference=details["installed_weights_sha256"] == ref["installed_weights_sha256"],
                hessian_sha=rec.hessian_sha, members_sha256=HN.obj_sha(members), routing_stats=stats,
                expert_checks=details["expert_checks"], checks=checks, seconds=time.time() - t)


# ---------------------------------------------------------------- persistence
def save_reference(out, c, res, tables, perms):
    d = out / "reference"
    d.mkdir(parents=True, exist_ok=True)
    tp, pp = d / f"{c}_routing.pt", d / f"{c}_perms.pt"
    torch.save({L: {int(s): t.to(torch.int16) for s, t in tab.items()} for L, tab in tables.items()}, tp)
    torch.save({k: p.to(torch.int64) for k, p in perms.items()}, pp)
    res = dict(res, routing_file=tp.name, routing_file_sha256=sha256_file(tp), perms_file=pp.name,
               perms_file_sha256=sha256_file(pp))
    (d / f"{c}.json").write_text(json.dumps(res, indent=1))
    return res


def load_reference(out, c):
    d = out / "reference"
    path = d / f"{c}.json"
    if not path.exists():
        return None
    res = json.loads(path.read_text())
    tp, pp = d / res["routing_file"], d / res["perms_file"]
    assert sha256_file(tp) == res["routing_file_sha256"], f"{tp} modified"
    assert sha256_file(pp) == res["perms_file_sha256"], f"{pp} modified"
    tables = {int(L): {int(s): t.long() for s, t in tab.items()} for L, tab in torch.load(tp).items()}
    perms = {k: p.long() for k, p in torch.load(pp).items()}
    for k, p in perms.items():
        assert HN.perm_sha(p) == res["permutation_sha256"][k], k
    for L, tab in tables.items():
        assert HN.routing_sha(tab) == res["routing_sha256"][str(L)], L
    return res, tables, perms


def slim(r):
    return {k: v for k, v in r.items() if k not in ("members", "block_tokens")}


def archived():
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "hessian_order.csv"))))
    return {(r["method"], None if r["order"] == "OO" else int(r["order"])): float(r["ppl"]) for r in rows}


# ---------------------------------------------------------------- driver
@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", type=Path, default=Path(os.getenv("CACHE", "cache/c4")))
    ap.add_argument("--out", type=Path, default=Path("runs_hessian_order"))
    ap.add_argument("--seed", type=int, default=0, help="allocation seed of the FR / FC selections")
    ap.add_argument("--configs", nargs="+", default=None,
                    help="restrict to tags such as FR_OO_check FR_20261121 FR_repeat_20261121 (default: all)")
    a = ap.parse_args(argv)
    if os.getenv("MOE_LOAD_LAYERS"):
        ap.error("Unset MOE_LOAD_LAYERS: PPL needs the full model")
    a.out.mkdir(parents=True, exist_ok=True)
    saved = json.load(open(os.path.join(ROOT, "results", "selections.json")))
    t0 = time.time()
    model, tok = mu.load_model()
    windows = ev.wiki(tok, "test")
    from moe_calib import calibration_domain as domain
    assert domain.token_sha(windows) == WINDOWS_SHA
    ctx = Context(model, a.cache_dir, windows, list(range(*ev.CFG["split"]["test"])), ev.LAYERS)
    untouched0 = quant.untouched_digests(model, ctx.layers)
    want = None if a.configs is None else set(a.configs)
    results = {}
    for c in HN.STRATEGIES:
        chosen = saved[f"{c}_{a.seed}"]
        loaded = load_reference(a.out, c)
        if loaded is None and (want is None or any(w.startswith(c + "_") for w in want)):
            res, tables, perms = run_reference(ctx, chosen)
            res = save_reference(a.out, c, res, tables, perms)
            print(f"[hessian_order] {c} reference: PPL {res['ppl']:.12f} checks {res['checks']}", flush=True)
            if not res["checks"]["passed"]:
                raise SystemExit(f"{c} reference failed its checks")
            loaded = load_reference(a.out, c)
        if loaded is not None:
            results[(c, None)] = loaded[0]
    for c, seed in HN.configurations():
        tag = tag_of(c, seed) + ("_check" if seed is None else "")
        if want is not None and tag not in want:
            continue
        path = a.out / f"{tag}.json"
        base_c = c.split("_")[0]
        if path.exists():
            r = json.loads(path.read_text())
        else:
            ref, tables, perms = load_reference(a.out, base_c)
            r = run_controlled(ctx, saved[f"{base_c}_{a.seed}"], seed, ref, tables, perms)
            r["method"] = c
            if c.endswith("_repeat"):
                prim = json.loads((a.out / f"{tag_of(base_c, seed)}.json").read_text())
                r["checks"]["repeat_weights_equal"] = r["installed_weights_sha256"] == prim["installed_weights_sha256"]
                r["checks"]["repeat_per_window_nll_equal"] = r["per_window_nll"] == prim["per_window_nll"]
                r["checks"]["fresh_process"] = want is not None and all(w.endswith("_repeat_" + str(seed)) for w in want)
                r["checks"]["passed"] = bool(r["checks"]["passed"] and r["checks"]["repeat_weights_equal"]
                                             and r["checks"]["repeat_per_window_nll_equal"])
            path.write_text(json.dumps(slim(r), indent=1))
        print(f"[hessian_order] {tag}: PPL {r['ppl']:.12f} recon {r['test_error']:.12f} "
              f"weights==OO {r['weights_equal_reference']} passed {r['checks']['passed']}", flush=True)
        if not r["checks"]["passed"]:
            raise SystemExit(f"{tag} failed its integrity checks: {r['checks']}")
        if seed is not None:
            results[(c, seed)] = r
    for c, seed in HN.configurations():                  # configurations finished by earlier processes
        path = a.out / f"{tag_of(c, seed)}.json"
        if seed is not None and (c, seed) not in results and path.exists():
            results[(c, seed)] = json.loads(path.read_text())
    report = dict(untouched_parameters_unchanged=quant.untouched_digests(model, ctx.layers) == untouched0,
                  seconds=time.time() - t0)
    if not report["untouched_parameters_unchanged"]:
        raise SystemExit("non-target parameters changed")
    have = all((c, s) in results for c, s in HN.configurations())
    if have:
        rows = [[c, s or "OO", results[(c, s)]["ppl"], results[(c, s)]["mean_nll"], results[(c, s)]["test_error"]]
                for c, s in HN.configurations()]
        with open(a.out / "hessian_order.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["method", "order", "ppl", "mean_nll", "test_error"])
            w.writerows(rows)
        ppl = {(c, s): results[(c, s)]["ppl"] for c, s in HN.configurations()}
        arch = archived()
        report["gap"] = HN.gap_summary(ppl)
        report["archived_gap"] = HN.gap_summary(arch)
        report["vs_archived"] = {tag_of(c, s): dict(ppl=ppl[(c, s)], archived=arch[(c, s)],
                                                    abs_diff=abs(ppl[(c, s)] - arch[(c, s)]),
                                                    bitwise_equal=ppl[(c, s)] == arch[(c, s)])
                                 for c, s in HN.configurations()}
        print(f"[hessian_order] FC - FR gap over five orders: SD {report['gap']['sd']:.5f} (archived "
              f"{report['archived_gap']['sd']:.5f}), all positive {report['gap']['all_positive']}", flush=True)
    prev = json.loads((a.out / "checks.json").read_text()) if (a.out / "checks.json").exists() else {}
    prev.setdefault("processes", []).append(report)
    prev.update({k: v for k, v in report.items() if k in ("gap", "archived_gap", "vs_archived")})
    (a.out / "checks.json").write_text(json.dumps(prev, indent=1))


if __name__ == "__main__":
    main()
