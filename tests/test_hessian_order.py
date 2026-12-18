"""CPU checks of the accumulation-order driver: block membership is preserved, the original order reproduces the
default Profiler bitwise, and a shuffled order changes only the FP32 summation order."""
import os
import sys

import numpy as np
import torch
from conftest import LAYERS, tiny_model

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "diagnostics"))
import hessian_order as HO  # noqa: E402
from moe_calib.data_utils import load_layer_cache  # noqa: E402
from moe_calib.profiler import Profiler  # noqa: E402


def test_order_spec_keeps_blocks():
    chosen = list(range(100, 228))
    order, blocks = HO.order_spec(chosen, 20261121)
    assert sorted(order) == chosen and order != chosen
    assert order == [chosen[j] for j in np.random.default_rng(20261121).permutation(128)]
    original = dict(zip(chosen, HO.positional_blocks(128)))
    assert all(original[s] == b for s, b in zip(order, blocks))
    assert HO.order_spec(chosen, None) == (chosen, HO.positional_blocks(128))


@torch.no_grad()
def test_ordered_profiler(cache_dir):
    model, _ = tiny_model()
    L = LAYERS[0]
    cache = load_layer_cache(cache_dir, L)
    chosen = [3, 17, 5, 9, 30, 1, 22, 12]
    ref = Profiler(model, L, K=4).run(cache, chosen).acc.H
    same = HO.OrderedProfiler(model, L, chosen, *HO.order_spec(chosen, None), K=4).run(cache, chosen).acc.H
    assert all(torch.equal(ref[k], same[k]) for k in ref)
    order, blocks = HO.order_spec(chosen, 20261122)
    shuf = HO.OrderedProfiler(model, L, chosen, order, blocks, K=4).run(cache, chosen).acc.H
    for k in ref:
        assert torch.allclose(ref[k].sum(0), shuf[k].sum(0), rtol=1e-5, atol=1e-4)
