"""Standalone SC selection, grouping and domain experiments using the course implementation."""

import argparse
import json
import math
import os
import random
import tempfile
from pathlib import Path
from statistics import mean

import torch
from datasets import load_dataset
from moe_calib import calibration_domain as domain
from moe_calib import expertwise_calibration as sketch
from moe_calib import loss_alignment as loss
from moe_calib import model_utils as mu
from moe_calib import partial_model_quant as quant
from moe_calib import shared_covariance_selection as sc
from moe_calib.data_utils import load_layer_cache
from moe_calib.multigroup_robustness import grouping_batches
from moe_calib.ppl import layerwise_nll

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "configs/frozen_b4.json").read_text())
LAYERS = CFG["layers"]
HASHES = {
    "C4": "82ac987d2da3b34d64952ba4237ffd531a4796f7128063656da8bf70a87d1d7a",
    "WT": "70819f9c598aeec4e4def18afdce8c101bc74c68cbbc9dce67b48d8172455c18",
}


def wiki(tokenizer, split):
    ds = load_dataset(
        "wikitext",
        "wikitext-2-raw-v1",
        split=split,
        revision="b08601e04326c79dfdd32d625aee71d232d685c3",
    )
    tokens = tokenizer("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]
    count, seed = (128, 20261108) if split == "test" else (2000, 20261117)
    ids = domain.sample_pool(len(tokens) // 512, count, seed)
    return domain.windows_from_ids(tokens, ids, 512)


def cache_batches(model, tokens, batches, path):
    """Keep the BF16 batch composition, restoring the sorted row order before scoring."""
    order = [i for b in batches for i in b]
    assert len(order) == len(set(order))
    idx = torch.argsort(torch.tensor(order))
    hs = [mu.embed(model, tokens[b]).cpu() for b in batches]
    for layer in range(max(LAYERS) + 1):
        if layer in LAYERS:
            torch.save(torch.cat(hs)[idx], path / f"L{layer}.pt")
        if layer != max(LAYERS):
            with mu.layer_on_gpu(model, layer):
                hs = [mu.run_layer(model, layer, h.to(mu.GPU)).cpu() for h in hs]
    return {i: j for j, i in enumerate(sorted(order))}


def select_sc(model, path, warm, seed, n=2000, budget=128, k=64):
    """Construct equally weighted gate/up and down terms, then select one shared set."""
    experts = list(range(mu.num_experts(model)))
    dims = dict(zip(("gu", "down"), mu.expert_dims(model)))
    projections = [
        r.to(mu.GPU) for r in sketch.projection_matrices(dims, k, 20261116).values()
    ]
    ix, weights = sketch.svech_index(k, mu.GPU)
    terms = len(LAYERS) * len(experts) * 2
    M = torch.zeros(terms, n, len(weights), device=mu.GPU)
    counts = torch.zeros(terms, n, device=mu.GPU, dtype=torch.float64)
    for li, layer in enumerate(LAYERS):

        def capture(sid, expert, xg, xd):
            offset = (li * len(experts) + expert) * 2
            for j, x in enumerate((xg, xd)):
                counts[offset + j, sid] = x.shape[0]
                if x.shape[0]:
                    h = sketch.sketch_outer(x, projections[j])
                    M[offset + j, sid] = sketch.svech(h, ix, weights)

        with mu.layer_on_gpu(model, layer):
            cache = load_layer_cache(path, layer)
            sketch.replay(model, layer, cache, range(n), experts, capture)
    obj = sc.StackedObjective(
        M, counts, torch.full((terms,), 1 / terms, dtype=torch.float64)
    )
    selected, _ = sc.select_shared(obj, warm, budget, seed, 0.1, 5, 1e-9)
    sc.validate_shared(selected, warm, budget, n)
    return list(map(int, selected))


def baseline(model, windows, n_capture=32):
    """Capture pristine model inputs and top-k weights on a fixed subset of test windows."""
    keep = set(random.Random(20261116).sample(range(len(windows)), n_capture))
    caps = {l: [] for l in LAYERS}
    handles = []

    def recorder(layer):
        offset = 0

        def hook(module, args, result):
            nonlocal offset
            x = args[0]
            rows = [i for i in range(len(x)) if offset + i in keep]
            offset += len(x)
            if rows:
                idx, _, w = loss.router_topk(
                    result[1], mu.top_k(model), model.config.norm_topk_prob, x.dtype
                )

                def take(t):
                    return t.reshape(*x.shape[:2], -1)[rows].flatten(0, 1).cpu()

                caps[layer].append((take(x), take(idx), take(w)))

        return hook

    try:
        for l in LAYERS:
            handles.append(mu.moe_block(model, l).register_forward_hook(recorder(l)))
        scores, sizes = layerwise_nll(model, windows)
    finally:
        for handle in handles:
            handle.remove()
    return float(scores.sum() / sizes.sum()), {
        l: tuple(map(torch.cat, zip(*rows))) for l, rows in caps.items()
    }


def local_error(model, snap, caps):
    num = den = 0.0
    for layer, (x, idx, w) in caps.items():

        def fp32(state):
            return {k: v.detach().to(mu.GPU, torch.float32) for k, v in state.items()}

        experts = range(mu.num_experts(model))
        ref = [fp32(snap[layer, e]) for e in experts]
        cur = [fp32(mu.get_expert_weights(model, layer, e)) for e in experts]
        sums = loss.layer_output_errors(
            x.to(mu.GPU).float(), idx.to(mu.GPU), w.to(mu.GPU).float(), ref, cur
        )
        num += sums["D_sum"]
        den += sums["M_sum"]
    return num / den


def score(model, snap, cache, chosen, test_cache, windows, base, caps, test_ids):
    params = CFG["gptq"]
    try:
        q = quant.quantize_install(
            model,
            str(cache),
            LAYERS,
            chosen,
            test_ids,
            4,
            params["bits"],
            params["group_size"],
            params["percdamp"],
            eval_cache_dir=str(test_cache),
        )
        scores, sizes = layerwise_nll(model, windows)
        nll = float(scores.sum() / sizes.sum())
        return dict(
            recon=mean(r["mean"] for r in q["results"]),
            B2=local_error(model, snap, caps),
            nll=nll,
            nll_minus_bf16=nll - base,
            ppl=math.exp(nll),
        )
    finally:
        quant.restore_experts(model, snap)
        matched, total = quant.experts_match(model, snap)
        assert matched == total


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["sc", "grouping", "domain"])
    parser.add_argument("--seed", type=int, choices=range(3), default=0)
    parser.add_argument(
        "--reselect",
        action="store_true",
        help="Rebuild SC from the recorded warm start",
    )
    parser.add_argument(
        "--cache", type=Path, default=Path(os.getenv("CACHE", "cache/c4"))
    )
    a = parser.parse_args()
    if a.study == "domain" and a.seed != 0:
        parser.error("The domain experiment uses allocation seed 0")
    if a.study == "grouping" and a.reselect:
        parser.error("The grouping experiment uses fixed FR and FC selections")
    if os.getenv("MOE_LOAD_LAYERS"):
        parser.error("Unset MOE_LOAD_LAYERS for full-model evaluation")
    saved = json.loads((ROOT / "results/selections.json").read_text())
    tokens = torch.load(a.cache / "ids.pt", weights_only=True)["pool"]
    assert domain.token_sha(tokens) == HASHES["C4"], (
        "C4 pool differs from the recorded protocol"
    )
    model, tokenizer = mu.load_model()
    windows = wiki(tokenizer, "test")
    assert (
        domain.token_sha(windows)
        == "e646cf7ce463f3de40a75d149ea489099fac23568ce50128cba317233b9ccb8f"
    )
    base, caps = baseline(model, windows)
    snap = quant.snapshot_experts(model, LAYERS)
    out = Path("runs_evaluation")
    out.mkdir(exist_ok=True)
    for src in ["C4", "WT"] if a.study == "domain" else ["C4"]:
        if src == "WT":
            tokens = wiki(tokenizer, "train")
            assert domain.token_sha(tokens) == HASHES["WT"]
        methods = ["FR", "FC"] if a.study == "grouping" else ["FR", "SC"]
        # The recorded C4 domain batches used the full four-way SC study union.
        union_methods = (
            ["FR", "TR", "TC", "SC"] if src == "C4" and a.study == "domain" else methods
        )
        ids = {
            c: saved[f"{c}_{a.seed}" if src == "C4" else f"WT_{c}"]
            for c in union_methods
        }
        if a.reselect:
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                if src == "WT":
                    cache_batches(
                        model,
                        tokens,
                        [list(range(i, i + 8)) for i in range(0, 2000, 8)],
                        Path(tmp),
                    )
                ids["SC"] = select_sc(
                    model, a.cache if src == "C4" else Path(tmp), ids["FR"][:32], a.seed
                )
                torch.cuda.empty_cache()
        union = sorted(set().union(*ids.values()))
        groups = (
            [None]
            if a.study == "sc"
            else range(20261111, 20261114 if a.study == "domain" else 20261116)
        )
        for g in groups:
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                cache = a.cache if g is None else Path(tmp)
                remap = (
                    dict(enumerate(range(2000)))
                    if g is None
                    else cache_batches(model, tokens, grouping_batches(union, g), cache)
                )
                for c in methods:
                    values = score(
                        model,
                        snap,
                        cache,
                        [remap[i] for i in ids[c]],
                        a.cache,
                        windows,
                        base,
                        caps,
                        list(range(*CFG["split"]["test"])),
                    )
                    tag = f"{a.study}_{src}_{c}_s{a.seed}_{g or 'original'}"
                    if a.reselect:
                        tag += "_reselected"
                    print(tag, values, flush=True)
                    (out / f"{tag}.json").write_text(
                        json.dumps(
                            dict(**values, chosen=ids[c], bf16_nll=base), indent=2
                        )
                    )


if __name__ == "__main__":
    main()
