"""CPU regression tests of the controlled accumulation-order experiment (Section 8.2).

They check that block membership is preserved, that the original order through the controlled pathway reproduces
the normal pipeline bitwise, and that a shuffled order changes only the FP32 summation order. They also make sure
the two controls cannot be removed silently:
  * fixed routing: a drifted router makes the controlled pass fail (mode "assert") or is overridden by the frozen
    table (mode "force");
  * fixed act-order: a perturbed Hessian whose natural permutation changes still gets the frozen permutation, and a
    driver whose override is disabled fails the applied-permutation check.
"""
import os
import sys

import numpy as np
import pytest
import torch
from conftest import LAYERS, tiny_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "diagnostics"))
import e3_allocation as E3  # noqa: E402
import evaluate as ev  # noqa: E402
import hessian_order as HO  # noqa: E402
from moe_calib import hessian_order as HN  # noqa: E402
from moe_calib.data_utils import load_layer_cache  # noqa: E402
from moe_calib.gptq import gptq_quantize  # noqa: E402
from moe_calib.profiler import Profiler  # noqa: E402

CHOSEN = [3, 17, 5, 9, 30, 1, 22, 12, 7, 25, 14, 0, 33, 19, 28, 10]


def test_order_spec_keeps_blocks():
    chosen = list(range(100, 228))
    order, blocks = HN.order_spec(chosen, 20261121)
    assert sorted(order) == chosen and order != chosen
    assert order == [chosen[j] for j in np.random.default_rng(20261121).permutation(128)]
    original = dict(zip(chosen, HN.positional_blocks(128)))
    assert all(original[s] == b for s, b in zip(order, blocks))
    assert HN.order_spec(chosen, None) == (chosen, HN.positional_blocks(128))
    wb, ob = HN.within_block_orders(order, blocks), HN.within_block_orders(chosen, HN.positional_blocks(128))
    assert all(sorted(wb[k]) == sorted(ob[k]) and wb[k] != ob[k] for k in range(4))
    cfg = HN.configurations()
    assert len(cfg) == 13 and cfg[-1] == ("FR_repeat", 20261121)
    assert HO.order_spec is HN.order_spec          # the driver re-exports the helpers


def reference(model, L, cache):
    rec = {}
    prof = HN.RecordingProfiler(model, L, rec, K=4).run(cache, CHOSEN)
    return prof, rec, {sid: t.long() for (_, sid), t in rec["routing"].items()}


@torch.no_grad()
def test_controlled_profiler_original_order_is_bitwise(cache_dir):
    model, _ = tiny_model()
    L = LAYERS[0]
    cache = load_layer_cache(cache_dir, L)
    plain = Profiler(model, L, K=4).run(cache, CHOSEN).acc.H
    prof, rec, table = reference(model, L, cache)
    assert all(torch.equal(plain[k], prof.acc.H[k]) for k in plain)        # recording is read-only
    assert sorted(table) == sorted(CHOSEN)
    for sid in CHOSEN:                                                     # recorded routing == profiler counts
        c = HN.expert_token_counts(table, [sid], 8)
        assert {e: int(n) for e, n in enumerate(c.tolist()) if n} == rec["seq_counts"][L][sid]
    r2 = {}
    same = HN.ControlledProfiler(model, L, r2, CHOSEN, *HN.order_spec(CHOSEN, None), table, K=4).run(cache, CHOSEN)
    assert all(torch.equal(plain[k], same.acc.H[k]) for k in plain)
    assert r2["stats"][L]["n_ordered_diff"] == 0 and r2["stats"][L]["n_seq"] == len(CHOSEN)
    assert r2["members"] == rec["members"]
    HN.assert_no_override(model)
    order, blocks = HN.order_spec(CHOSEN, 20261122)
    r3 = {}
    shuf = HN.ControlledProfiler(model, L, r3, CHOSEN, order, blocks, table, K=4).run(cache, CHOSEN)
    wb = HN.within_block_orders(order, blocks)
    for (key, b), members in r3["members"].items():
        assert sorted(members) == sorted(rec["members"][(key, b)])        # same contributions per block
        assert members == [s for s in wb[b] if s in set(members)]          # added in the prespecified order
    assert any(r3["members"][k] != rec["members"][k] for k in rec["members"])
    for k in plain:
        assert torch.equal(prof.acc.raw_n[k], shuf.acc.raw_n[k])
        assert torch.allclose(plain[k].sum(0), shuf.acc.H[k].sum(0), rtol=1e-5, atol=1e-4)
    with pytest.raises(AssertionError):                                    # the caller must pass the original order
        HN.ControlledProfiler(model, L, {}, CHOSEN, order, blocks, table, K=4).run(cache, order)


@torch.no_grad()
def test_routing_control_detects_router_drift(cache_dir):
    model, _ = tiny_model()
    L = LAYERS[0]
    cache = load_layer_cache(cache_dir, L)
    _, rec, table = reference(model, L, cache)
    gate = HN.MU.moe_block(model, L).gate.weight
    gate.add_(0.05 * torch.randn_like(gate))                               # natural routing now differs from R_O
    drift = {}
    Profiler.run(HN.RecordingProfiler(model, L, drift, K=4), cache, CHOSEN)
    natural = {sid: t.long() for (_, sid), t in drift["routing"].items()}
    assert any(not torch.equal(natural[s], table[s]) for s in CHOSEN)
    with pytest.raises(AssertionError, match="frozen original routing"):
        HN.ControlledProfiler(model, L, {}, CHOSEN, CHOSEN, HN.positional_blocks(len(CHOSEN)), table,
                              K=4).run(cache, CHOSEN)
    HN.assert_no_override(model)                                           # override removed after the failure
    forced = {}
    prof = HN.ControlledProfiler(model, L, forced, CHOSEN, CHOSEN, HN.positional_blocks(len(CHOSEN)), table,
                                 mode="force", K=4).run(cache, CHOSEN)
    want = HN.expert_token_counts(table, CHOSEN, 8)
    got_natural = HN.expert_token_counts(natural, CHOSEN, 8)
    assert not torch.equal(want, got_natural)
    for e in range(8):
        assert prof.acc.tokens((L, e, "gu")) == float(want[e]) == prof.acc.tokens((L, e, "down"))
    assert forced["stats"][L]["n_ordered_diff"] > 0


@torch.no_grad()
def test_fixed_permutation_survives_hessian_perturbation():
    """Synthetic case: a one-ULP-scale change of the Hessian diagonal reorders the natural act-order; the applied
    permutation must stay the frozen P_O, and without the override it would not."""
    g = torch.Generator().manual_seed(0)
    X = torch.randn(512, 256, generator=g)
    W = torch.randn(64, 256, generator=g)
    H = X.T @ X
    P_O = HN.natural_perm(H)
    d = torch.diag(H)
    i, j = int(P_O[10]), int(P_O[11])                                      # adjacent in the natural order
    H2 = H.clone()
    H2[j, j] = d[i] * (1 + 1e-6)                                           # j now sorts before i
    assert not torch.equal(HN.natural_perm(H2), P_O)
    info_fixed, info_free = {}, {}
    Q_fixed = gptq_quantize(W, H2, 4, 128, 1.0, actorder_override=P_O, info=info_fixed)
    Q_free = gptq_quantize(W, H2, 4, 128, 1.0, info=info_free)
    assert torch.equal(info_fixed["perm"], P_O)
    assert torch.equal(info_free["perm"], HN.natural_perm(H2)) and not torch.equal(info_free["perm"], P_O)
    assert not torch.equal(Q_fixed, Q_free)
    info_ref = {}
    Q_ref = gptq_quantize(W, H, 4, 128, 1.0, info=info_ref)                 # override with the natural perm is a no-op
    assert torch.equal(gptq_quantize(W, H, 4, 128, 1.0, actorder_override=info_ref["perm"]), Q_ref)


@torch.no_grad()
def test_patched_e3_applies_frozen_permutations(cache_dir):
    model, _ = tiny_model()
    eval_ids = list(range(40, 52))
    ref = HN.PassRecorder()
    with HN.patched_e3(E3, lambda m, l, K, **kw: HN.RecordingProfiler(m, l, ref.record, K=K, **kw),
                       on_hessian=ref.on_hessian, on_quant=ref.on_quant):
        res0 = E3.quantize_and_score(model, cache_dir, LAYERS, CHOSEN, {}, eval_ids, 4, 4, 128, percdamp=1.0)
    plain = E3.quantize_and_score(model, cache_dir, LAYERS, CHOSEN, {}, eval_ids, 4, 4, 128, percdamp=1.0)
    assert [r["mean"] for r in res0[0]] == [r["mean"] for r in plain[0]]   # the recording pass is the normal one
    P_O = dict(ref.applied)
    assert len(P_O) == 3 * 8 * len(LAYERS)
    assert all(torch.equal(P_O[f"{L}.{e}.{k}"], ref.natural[f"{L}.{e}.{HN.PROJ_H[k]}"])
               for L in LAYERS for e in range(8) for k in HN.PROJ)
    # a deliberately different permutation for every projection: only an active override can produce it
    P_X = {k: p.flip(0) for k, p in P_O.items()}
    tables = {L: ref.routing(L) for L in LAYERS}
    order, blocks = HN.order_spec(CHOSEN, 20261121)
    rec = HN.PassRecorder()
    with HN.patched_e3(E3, lambda m, l, K, **kw: HN.ControlledProfiler(m, l, rec.record, CHOSEN, order, blocks,
                                                                       {s: t.long() for s, t in tables[l].items()},
                                                                       K=K, **kw),
                       perms=P_X, on_hessian=rec.on_hessian, on_quant=rec.on_quant):
        E3.quantize_and_score(model, cache_dir, LAYERS, CHOSEN, {}, eval_ids, 4, 4, 128, percdamp=1.0)
    assert all(torch.equal(rec.applied[k], P_X[k]) for k in P_X)
    assert all(rec.overridden.values())
    assert E3.Profiler is Profiler                                         # patch removed


def tiny_context(monkeypatch, cache_dir):
    monkeypatch.setattr(ev, "LAYERS", list(LAYERS))
    monkeypatch.setattr(ev, "CHECK_EXPERTS", [(LAYERS[0], 0), (LAYERS[1], 3)])
    monkeypatch.setattr(ev, "CFG", dict(ev.CFG, gptq=dict(ev.CFG["gptq"], percdamp=1.0)))
    model, _ = tiny_model()
    ids = torch.randint(0, 64, (12, 16), generator=torch.Generator().manual_seed(2))
    return HO.Context(model, cache_dir, ids, list(range(40, 52)), LAYERS, n_capture=4)


@torch.no_grad()
def test_driver_reference_regression_and_orders(monkeypatch, cache_dir, tmp_path):
    ctx = tiny_context(monkeypatch, cache_dir)
    res, tables, perms = HO.run_reference(ctx, CHOSEN)
    c = res["checks"]
    assert c["routing_recorded_all"] and c["routing_matches_profiler_counts"] and c["applied_equals_natural"]
    assert c["n_permutations"] == 48 and c["n_hessians"] == 32 and c["no_override"]
    res = HO.save_reference(tmp_path, "FR", res, tables, perms)
    ref, tables, perms = HO.load_reference(tmp_path, "FR")
    oo = HO.run_controlled(ctx, CHOSEN, None, ref, tables, perms)
    assert all(oo["checks"]["regression"].values()), oo["checks"]["regression"]
    sh = HO.run_controlled(ctx, CHOSEN, 20261121, ref, tables, perms)
    k = sh["checks"]
    assert k["routing_equal_reference_all_tokens"] and k["routing_sha_equal_reference"]
    assert k["expert_token_counts_equal"] and k["block_token_counts_equal"] and k["block_members_equal"]
    assert k["within_block_order_as_specified"] and k["within_block_order_changed"] > 0
    assert k["applied_permutation_equal_P_O"] == "48/48" and k["override_used_all_experts"]
    assert k["finite"] and k["weights_restored"]
    rep = HO.run_controlled(ctx, CHOSEN, 20261121, ref, tables, perms)
    assert rep["installed_weights_sha256"] == sh["installed_weights_sha256"]
    assert rep["per_window_nll"] == sh["per_window_nll"]
    # tampering with the saved reference is detected
    (tmp_path / "reference" / "FR_perms.pt").write_bytes(b"x")
    with pytest.raises(Exception):
        HO.load_reference(tmp_path, "FR")


@torch.no_grad()
def test_driver_fails_without_the_controls(monkeypatch, cache_dir):
    ctx = tiny_context(monkeypatch, cache_dir)
    ref, tables, perms = HO.run_reference(ctx, CHOSEN)
    P_X = {k: p.flip(0) for k, p in perms.items()}                       # differs from every natural permutation
    with_override = HO.run_controlled(ctx, CHOSEN, 20261121, ref, tables, P_X)
    assert with_override["checks"]["applied_permutation_equal_P_O"] == "48/48"
    real = HN.patched_e3

    def no_override(E3_, prof, perms=None, **kw):                        # fixed-permutation control removed
        return real(E3_, prof, perms=None, **kw)
    monkeypatch.setattr(HN, "patched_e3", no_override)
    broken = HO.run_controlled(ctx, CHOSEN, 20261121, ref, tables, P_X)
    assert broken["checks"]["applied_permutation_equal_P_O"] == "0/48" and not broken["checks"]["passed"]
    monkeypatch.setattr(HN, "patched_e3", real)
    monkeypatch.setattr(HN, "ControlledProfiler", lambda m, l, rec, chosen, order, blocks, table, mode="assert", **kw:
                        HN.RecordingProfiler(m, l, rec, **kw))           # fixed-routing control removed
    broken = HO.run_controlled(ctx, CHOSEN, 20261121, ref, tables, perms)
    assert not broken["checks"]["routing_equal_reference_all_tokens"] and not broken["checks"]["passed"]
