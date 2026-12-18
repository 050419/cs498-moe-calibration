"""FP32 Hessian accumulation-order control (Section 8.2).

Each calibration sequence adds X^T X (FP32) to one of four Hessian blocks, in replay order; GPTQ receives the sum
of the blocks. This driver permutes the replay order with numpy.random.default_rng(order_seed).permutation(128)
while every sequence keeps the block of its ORIGINAL position, so each (expert, block) receives exactly the same
per-sequence contributions and only the order of the FP32 additions inside each block changes. Everything else is
the frozen pipeline: FR and Full Coverage-LP of allocation seed 0 (results/selections.json), original extraction,
4-bit GPTQ, WikiText-2 PPL on the 128 protocol windows.

Configurations: OO (original order) and order seeds 20261121-20261125 for FR and FC, plus a repeat of FR with
order 20261121 as the repeatability control (13 quantizations, about 5 minutes each).

    python diagnostics/hessian_order.py --cache-dir cache/c4 --out runs_hessian_order
    -> runs_hessian_order/hessian_order.csv (schema of results/hessian_order.csv) and one JSON per configuration
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import evaluate as ev  # noqa: E402
from moe_calib import calibration_domain as domain  # noqa: E402
from moe_calib import model_utils as mu  # noqa: E402
from moe_calib import partial_model_quant as quant  # noqa: E402
from moe_calib.profiler import Profiler  # noqa: E402

ORDER_SEEDS = (20261121, 20261122, 20261123, 20261124, 20261125)
K = 4


def positional_blocks(n, k=K):
    """The Profiler's default block rule: contiguous k-way split of the replay positions."""
    return [(i * k) // max(n, 1) for i in range(n)]


def order_spec(chosen, seed, k=K):
    """(replay order, blocks) for one accumulation order; seed None is the original order. Every sequence keeps
    the block of its original replay position."""
    chosen = [int(s) for s in chosen]
    n = len(chosen)
    block_of = dict(zip(chosen, positional_blocks(n, k)))
    perm = list(range(n)) if seed is None else [int(x) for x in np.random.default_rng(seed).permutation(n)]
    order = [chosen[j] for j in perm]
    return order, [block_of[s] for s in order]


class OrderedProfiler(Profiler):
    """Hessian-building Profiler that replays `order` with `blocks` in place of the caller's chosen order."""

    def __init__(self, model, layer, chosen, order, blocks, **kw):
        super().__init__(model, layer, **kw)
        self.chosen, self.order, self.blocks = list(chosen), list(order), list(blocks)
        assert sorted(self.order) == sorted(self.chosen) and len(set(self.order)) == len(self.order)

    def run(self, cache, seq_ids, blocks=None, weights=None, routing_only=False):
        assert [int(s) for s in seq_ids] == self.chosen, "caller did not pass the original replay order"
        assert blocks is None and (weights is None or all(w == 1.0 for w in weights))
        return super().run(cache, self.order, blocks=self.blocks, weights=[1.0] * len(self.order),
                           routing_only=routing_only)


@contextmanager
def ordered_hessians(chosen, order, blocks):
    """Route only the calibration (Hessian) Profiler of e3_allocation through OrderedProfiler; the held-out
    reconstruction Profiler is unchanged."""
    import e3_allocation as E3
    original = E3.Profiler

    def factory(model, layer, K=K, collect_hessian=True, collect_holdout=False, **kw):
        if collect_hessian and not collect_holdout:
            return OrderedProfiler(model, layer, chosen, order, blocks, K=K, collect_hessian=True,
                                   collect_holdout=False, **kw)
        return original(model, layer, K=K, collect_hessian=collect_hessian, collect_holdout=collect_holdout, **kw)

    E3.Profiler = factory
    try:
        yield
    finally:
        E3.Profiler = original


def configurations():
    cfgs = [(c, o) for c in ("FR", "FC") for o in (None,) + ORDER_SEEDS]
    return cfgs + [("FR_repeat", ORDER_SEEDS[0])]


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", type=Path, default=Path(os.getenv("CACHE", "cache/c4")))
    ap.add_argument("--out", type=Path, default=Path("runs_hessian_order"))
    ap.add_argument("--seed", type=int, default=0, help="allocation seed of the FR / FC selections")
    a = ap.parse_args(argv)
    if os.getenv("MOE_LOAD_LAYERS"):
        ap.error("Unset MOE_LOAD_LAYERS: PPL needs the full model")
    a.out.mkdir(parents=True, exist_ok=True)
    saved = json.load(open(os.path.join(ROOT, "results", "selections.json")))
    model, tok = mu.load_model()
    windows = ev.wiki(tok, "test")
    assert domain.token_sha(windows) == "e646cf7ce463f3de40a75d149ea489099fac23568ce50128cba317233b9ccb8f"
    base, caps = ev.baseline(model, windows)
    snap = quant.snapshot_experts(model, ev.LAYERS)
    test_ids = list(range(*ev.CFG["split"]["test"]))
    rows = []
    for c, seed in configurations():
        tag = f"{c}_{seed or 'OO'}"
        path = a.out / f"{tag}.json"
        if path.exists():
            r = json.loads(path.read_text())
        else:
            chosen = saved[f"{c.split('_')[0]}_{a.seed}"]
            order, blocks = order_spec(chosen, seed)
            details = {}
            with ordered_hessians(chosen, order, blocks):
                v = ev.score(model, snap, a.cache_dir, chosen, a.cache_dir, windows, base, caps, test_ids, details)
            r = dict(method=c, order=seed or "OO", ppl=v["ppl"], mean_nll=v["nll"], test_error=v["recon"],
                     installed_weights_sha256=details["installed_weights_sha256"], install_ok=details["install_ok"],
                     replay_order=order, blocks=blocks)
            path.write_text(json.dumps(r, indent=1))
        print(f"[hessian_order] {tag}: PPL {r['ppl']:.6f} recon {r['test_error']:.9f}", flush=True)
        rows.append([r["method"], r["order"], r["ppl"], r["mean_nll"], r["test_error"]])
    with open(a.out / "hessian_order.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "order", "ppl", "mean_nll", "test_error"])
        w.writerows(rows)
    ppl = {(m, str(o)): p for m, o, p, *_ in rows}
    gaps = [ppl["FC", str(s)] - ppl["FR", str(s)] for s in ORDER_SEEDS]
    print(f"[hessian_order] FC - FR PPL gap over five orders: SD {np.std(gaps, ddof=1):.5f}, "
          f"all positive {all(g > 0 for g in gaps)}")


if __name__ == "__main__":
    main()
