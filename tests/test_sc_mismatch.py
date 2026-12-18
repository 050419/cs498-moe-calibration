"""CPU checks of the Table 7 mismatch driver on the tiny model."""
import os
import sys

import torch
from conftest import LAYERS, POOL, tiny_model

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "diagnostics"))
import sc_mismatch as SM  # noqa: E402
from moe_calib.data_utils import load_layer_cache  # noqa: E402


@torch.no_grad()
def test_pool_has_zero_mismatch_and_subsets_do_not(cache_dir):
    model, _ = tiny_model()
    L = LAYERS[0]
    cache = load_layer_cache(cache_dir, L)
    M, n, H = SM.layer_pool_statistics(model, L, cache, POOL, k=8)
    E = n.shape[0]
    # pooled sketches are the sketch of the pooled second moment: their sum matches the direct accumulation
    assert M.shape[:3] == (E, 2, POOL) and float(n.sum()) > 0
    res = SM.score_sets(model, L, cache, {"pool": list(range(POOL)), "half": list(range(0, POOL, 2))}, M, n, H)
    sk, full = res["pool"]
    assert float(sk.max()) < 1e-6 and float(full.max()) < 1e-5
    sk, full = res["half"]
    assert float(sk.mean()) > 1e-3 and float(full.mean()) > 1e-3
