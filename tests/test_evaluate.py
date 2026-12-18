"""CPU integration test for the course evaluation runner."""

import math

import torch
import evaluate as ev
from conftest import LAYERS, POOL, T, tiny_model


@torch.no_grad()
def test_sc_grouped_evaluation(monkeypatch, tmp_path, cache_dir):
    monkeypatch.setattr(ev, "LAYERS", LAYERS)
    model, _ = tiny_model()
    ids = torch.randint(0, 64, (POOL, T))
    chosen = ev.select_sc(model, cache_dir, [1, 4, 5, 7], 0, n=POOL, budget=16, k=8)
    batches = ev.grouping_batches(chosen, 20261111)
    remap = ev.cache_batches(model, ids, batches, tmp_path)
    assert sorted(remap) == sorted(chosen)
    base, caps = ev.baseline(model, ids[:10], n_capture=4)
    snap = ev.quant.snapshot_experts(model, LAYERS)
    assert ev.local_error(model, snap, caps) == 0
    result = ev.score(
        model,
        snap,
        tmp_path,
        [remap[i] for i in chosen],
        cache_dir,
        ids[:10],
        base,
        caps,
        list(range(40, 52)),
    )
    assert result["B2"] > 0 and result["recon"] > 0 and math.isfinite(result["ppl"])
    assert ev.local_error(model, snap, caps) == 0


@torch.no_grad()
def test_score_details_and_confirmation(monkeypatch, cache_dir):
    """Per-configuration records: installation checks, loss-alignment sums that add up per window, confirmation
    reconstruction from a separate cache, and restoration of the pristine weights."""
    monkeypatch.setattr(ev, "LAYERS", LAYERS)
    monkeypatch.setattr(ev, "CHECK_EXPERTS", [(LAYERS[0], 0), (LAYERS[1], 3)])
    model, _ = tiny_model()
    ids = torch.randint(0, 64, (12, T))
    base, caps = ev.baseline(model, ids, n_capture=4)
    for x, idx, w, sid in caps.values():
        assert sid.tolist() == [i for i in range(4) for _ in range(T)] and x.shape[0] == 4 * T
    snap = ev.quant.snapshot_experts(model, LAYERS)
    chosen = list(range(16))
    details = {}
    r = ev.score(model, snap, cache_dir, chosen, cache_dir, ids, base, caps, list(range(40, 52)), details)
    assert len(details["per_expert_test"]) > 0 and len(details["expert_checks"]) == 2
    for ck in details["expert_checks"]:
        assert ck["tolerance"] == ck["weight_rounding_only_rel"] + 1.5 * ck["bf16_compute_noise_rel"]
    la = details["loss_alignment"]
    D = sum(v["D_sum"] for v in la.values())
    M = sum(v["M_sum"] for v in la.values())
    assert math.isclose(D / M, r["B2"], rel_tol=1e-12)
    for v in la.values():
        assert math.isclose(sum(v["windows"]["D"]), v["D_sum"], rel_tol=1e-9)
        assert len(v["P_seq"]) == len(v["experts"]["out_num"])
    conf = ev.confirmation(model, snap, cache_dir, chosen, cache_dir, n=8)
    assert len(conf) > 0 and all(c["mean"] > 0 for c in conf)
    eq, tot = ev.quant.experts_match(model, snap)
    assert eq == tot
