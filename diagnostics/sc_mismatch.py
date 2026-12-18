"""Second-moment mismatch of calibration sets against the full candidate pool (Table 7).

For each layer, one replay of the 2,000 pool sequences records (i) the 64-dimensional Gaussian sketch of every
sequence's routed-input outer products per (expert, projection), exactly as SC selection builds it, and (ii) the
full-dimensional pool second moments per (expert, projection). Each calibration set S is then scored with
  sketch J   D_t(S) = ||A_t(S)/n_t(S) - R_t|| / ||R_t||  on the svech sketches (SC's objective, term weight 1/480)
  full       ||H_t(S)/n_t(S) - H_t(pool)/n_t(pool)||_F / ||H_t(pool)/n_t(pool)||_F  (diagnostic reference)
per (layer, expert, projection); expert values average gate/up and down. The selections come from
results/selections.json (FR, TR, TC, SC; seeds 0-2). Output CSVs use the schema of results/sc_mismatch_*.csv.

    MOE_LOAD_LAYERS=1,8,16,23 python diagnostics/sc_mismatch.py --cache-dir cache/c4 --out runs_sc_mismatch
GPU: about 10 minutes per layer for the sketch pass on an A100 slice; about 8 GB of host memory per layer.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from moe_calib import expertwise_calibration as EW  # noqa: E402
from moe_calib import model_utils as MU  # noqa: E402
from moe_calib import shared_covariance_selection as SCS  # noqa: E402
from moe_calib.data_utils import load_layer_cache  # noqa: E402
from moe_calib.profiler import Profiler  # noqa: E402

CFG = json.load(open(os.path.join(ROOT, "configs", "frozen_b4.json")))
SKETCH_DIM, PROJECTION_SEED = 64, 20261116
STRATEGIES, SEEDS = ("FR", "TR", "TC", "SC"), (0, 1, 2)


@torch.no_grad()
def layer_pool_statistics(model, L, cache, n_pool, k=SKETCH_DIM, seed=PROJECTION_SEED):
    """Per-sequence svech sketches M [E, 2, N, V], token counts n [E, N] and full pool sums H[(e, proj)]."""
    E = MU.num_experts(model)
    dims = {"gu": model.config.hidden_size, "down": model.config.moe_intermediate_size}
    R = {q: r.to(MU.GPU) for q, r in EW.projection_matrices(dims, k, seed).items()}
    iu, w = EW.svech_index(k, MU.GPU)
    M = torch.zeros(E, 2, n_pool, len(w), dtype=torch.float32)
    n = torch.zeros(E, n_pool, dtype=torch.float64)
    H = {(e, q): torch.zeros(dims[q], dims[q], dtype=torch.float32, device=MU.GPU) for e in range(E) for q in EW.PROJS}

    def capture(sid, e, xg, xd):
        n[e, sid] = xg.shape[0]
        if xg.shape[0]:
            for j, (q, x) in enumerate((("gu", xg), ("down", xd))):
                M[e, j, sid] = EW.svech(EW.sketch_outer(x, R[q]), iu, w).float().cpu()
                xf = x.float()
                H[(e, q)] += xf.T @ xf

    with MU.layer_on_gpu(model, L):
        EW.replay(model, L, cache, range(n_pool), list(range(E)), capture)
    return M, n, H


@torch.no_grad()
def score_sets(model, L, cache, sets, M, n, H):
    """{name: (sketch [E, 2], full [E, 2])} for every set."""
    E = MU.num_experts(model)
    obj = SCS.StackedObjective(M.reshape(E * 2, M.shape[2], -1).to(MU.GPU), n.repeat_interleave(2, dim=0),
                               torch.full((E * 2,), 1.0 / (E * 2), dtype=torch.float64))
    Npool = n.sum(1)
    out = {}
    for name, ids in sets.items():
        sk = obj.per_term(ids).cpu().reshape(E, 2)
        pr = Profiler(model, L, K=1).run(cache, ids)
        full = torch.tensor([[EW.rel_frob(pr.acc.H[(L, e, q)][0], pr.acc.tokens((L, e, q)), H[(e, q)], float(Npool[e]))
                              for q in EW.PROJS] for e in range(E)])
        pr.free()
        out[name] = (sk, full)
    del obj
    torch.cuda.empty_cache()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", default=os.getenv("CACHE", "cache/c4"))
    ap.add_argument("--out", default="runs_sc_mismatch")
    ap.add_argument("--layers", type=int, nargs="+", default=CFG["layers"])
    ap.add_argument("--pool", type=int, default=CFG["split"]["pool"][1])
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    saved = json.load(open(os.path.join(ROOT, "results", "selections.json")))
    sets = {(c, s): saved[f"{c}_{s}"] for c in STRATEGIES for s in SEEDS}
    assert all(max(v) < a.pool for v in sets.values())
    model, _ = MU.load_model()
    E = MU.num_experts(model)
    rows, lrows, timing = [], [], {}
    for L in a.layers:
        cache = load_layer_cache(a.cache_dir, L)
        t = time.time()
        M, n, H = layer_pool_statistics(model, L, cache, a.pool)
        timing[f"sketch_L{L}_s"] = time.time() - t
        res = score_sets(model, L, cache, {f"{c}_{s}": ids for (c, s), ids in sets.items()}, M, n, H)
        for (c, s) in sets:
            sk, full = res[f"{c}_{s}"]
            for e in range(E):
                rows.append([c, s, L, e, float(sk[e].mean()), float(full[e].mean())])
            lrows.append([c, s, L, float(sk.mean()), float(full[:, 0].mean()), float(full[:, 1].mean())])
        print(f"[sc_mismatch] L{L}: " + " ".join(f"{c}{s} J={float(res[f'{c}_{s}'][0].mean()):.4f}"
                                                for c, s in sets), flush=True)
        del M, n, H, cache
        torch.cuda.empty_cache()
    for name, header, data in (("sc_mismatch_experts.csv", ["method", "seed", "layer", "expert", "sketch", "full"], rows),
                               ("sc_mismatch_layers.csv", ["method", "seed", "layer", "sketch", "full_gu", "full_down"],
                                lrows)):
        with open(os.path.join(a.out, name), "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(header)
            wr.writerows(data)
    json.dump(timing, open(os.path.join(a.out, "timing.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
