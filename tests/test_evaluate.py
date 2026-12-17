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
