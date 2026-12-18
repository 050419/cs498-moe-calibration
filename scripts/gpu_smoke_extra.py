"""Reduced-scale GPU check of the evaluation paths added for Sections 5.2, 6, 7.1 and 8.2.

One full-model process with the real checkpoint and data, at reduced scale: layers 1 and 8, the first POOL rows of
an existing C4 cache, budget 24, 32 PPL windows. It exercises
  * evaluate.score details: installation checks with the frozen tolerance, loss-alignment sums, weight digest;
  * evaluate.confirmation (reconstruction on a separate cache);
  * diagnostics/hessian_order: the original order reproduces the plain pipeline bitwise; a shuffled order keeps
    block membership and changes only FP32 summation;
  * diagnostics/sc_mismatch: sketch and full-dimensional mismatch, zero for the pool itself.
Caches are only read. Every output goes to --out.

    python scripts/gpu_smoke_extra.py --cache cache/c4 [--confirm-cache cache/confirmation] --out smoke/extra.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnostics"))
import evaluate as ev  # noqa: E402
import hessian_order as HO  # noqa: E402
import sc_mismatch as SM  # noqa: E402
from moe_calib import calibration_domain as domain  # noqa: E402
from moe_calib import model_utils as mu  # noqa: E402
from moe_calib import partial_model_quant as quant  # noqa: E402
from moe_calib.data_utils import load_layer_cache, load_meta, split_ids  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--confirm-cache", type=Path, default=None)
    ap.add_argument("--pool", type=int, default=96)
    ap.add_argument("--budget", type=int, default=24)
    ap.add_argument("--windows", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t0 = time.time()
    out, ok = {}, {}

    def log(k, v):
        out[k] = v
        print(f"[{time.time() - t0:6.0f}s] {k}: {v}", flush=True)

    layers = [1, 8]
    assert set(layers) <= set(load_meta(str(a.cache))["layers"])
    ev.LAYERS[:] = layers
    test_ids = split_ids(load_meta(str(a.cache)))["test"]
    pool = list(range(a.pool))
    model, tok = mu.load_model()
    windows = ev.wiki(tok, "test")[: a.windows]
    base, caps = ev.baseline(model, windows, n_capture=8)
    snap = quant.snapshot_experts(model, layers)
    fr = domain.fr_selection(pool, pool[:8], a.budget, 0)
    fc = domain.fr_selection(pool, pool[:8], a.budget, 1)

    # ---------------------------------------------------------------- evaluate.score details + confirmation
    details = {}
    r = ev.score(model, snap, a.cache, fr, a.cache, windows, base, caps, test_ids, details)
    ok["score_finite"] = all(math.isfinite(v) for v in r.values())
    ok["install_checks_ran"] = len(details["expert_checks"]) == 4
    ok["install_checks_pass"] = all(c["pass"] for c in details["expert_checks"])
    la = details["loss_alignment"]
    ok["b2_equals_layer_sums"] = math.isclose(
        sum(v["D_sum"] for v in la.values()) / sum(v["M_sum"] for v in la.values()), r["B2"], rel_tol=1e-12)
    ok["window_sums_add_up"] = all(math.isclose(sum(v["windows"]["D"]), v["D_sum"], rel_tol=1e-6) for v in la.values())
    log("score_FR", dict(r, install=[(c["layer"], c["expert"], round(c["installed_vs_e3_rel"], 6),
                                      round(c["tolerance"], 6)) for c in details["expert_checks"]]))
    conf_cache = a.confirm_cache or a.cache
    conf = ev.confirmation(model, snap, a.cache, fr, conf_cache, n=16)
    ok["confirmation_scored"] = len(conf) > 0 and all(math.isfinite(c["mean"]) for c in conf)
    log("confirmation", dict(cache=str(conf_cache), experts=len(conf), mean=sum(c["mean"] for c in conf) / len(conf)))

    # ---------------------------------------------------------------- Hessian accumulation order
    d_oo, d_sh = {}, {}
    with HO.ordered_hessians(fr, *HO.order_spec(fr, None, 4)):
        r_oo = ev.score(model, snap, a.cache, fr, a.cache, windows, base, caps, test_ids, d_oo)
    ok["original_order_bitwise"] = (d_oo["installed_weights_sha256"] == details["installed_weights_sha256"]
                                    and r_oo["nll"] == r["nll"])
    order, blocks = HO.order_spec(fr, HO.ORDER_SEEDS[0], 4)
    with HO.ordered_hessians(fr, order, blocks):
        r_sh = ev.score(model, snap, a.cache, fr, a.cache, windows, base, caps, test_ids, d_sh)
    ok["shuffled_order_small_change"] = abs(r_sh["recon"] / r["recon"] - 1) < 1e-3
    log("hessian_order", dict(oo_nll=r_oo["nll"], shuffled_nll=r_sh["nll"], recon_rel_change=r_sh["recon"] / r["recon"] - 1,
                              weights_changed=d_sh["installed_weights_sha256"] != details["installed_weights_sha256"]))

    # ---------------------------------------------------------------- SC mismatch (layer 1)
    t = time.time()
    cache = load_layer_cache(str(a.cache), 1)
    M, n, H = SM.layer_pool_statistics(model, 1, cache, a.pool)
    res = SM.score_sets(model, 1, cache, {"pool": pool, "FR": fr, "FC": fc}, M, n, H)
    ok["pool_mismatch_zero"] = float(res["pool"][0].max()) < 1e-5 and float(res["pool"][1].max()) < 1e-4
    ok["subset_mismatch_positive"] = all(float(res[k][0].mean()) > 0 and float(res[k][1].mean()) > 0 for k in ("FR", "FC"))
    log("sc_mismatch_L1", {k: dict(sketch=float(v[0].mean()), full=float(v[1].mean())) for k, v in res.items()}
        | dict(seconds=round(time.time() - t, 1)))

    eq, tot = quant.experts_match(model, snap)
    ok["restored"] = eq == tot
    out["checks"] = ok
    out["passed"] = all(ok.values())
    out["seconds"] = round(time.time() - t0, 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(ok, indent=1))
    print("SMOKE-EXTRA", "PASS" if out["passed"] else "FAIL", f"({out['seconds']} s)")
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
