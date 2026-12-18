"""Full-model evaluation runner for the SC, grouping, loss-alignment and calibration-domain experiments.

Studies (all with frozen 4-bit GPTQ, layers 1/8/16/23, B = 128):
  sc           original extraction; FR, TR, TC and SC of one allocation seed (Table 8). With --confirm-cache
               also the 256-window confirmation reconstruction (Tables 6-8). Every configuration also records
               the fixed-input expert / MoE output sums on 32 WikiText-2 windows (Section 6.2); run
               `sc --methods FR SC FC --seed 0` for the loss-alignment comparison.
  sc-grouping  FR, TR, TC and SC on five calibration batchings of the seed's four-strategy union (Section 6.3).
  grouping     FR and Full Coverage-LP on five batchings of their own union (Figure 3, coverage study).
  domain       C4 and WikiText-2 train calibration, FR and SC, original extraction and three batchings (Section 7.1).
Each configuration writes runs_evaluation/<tag>.json; results/README.md maps the stored fields to results/.
"""

import argparse
import json
import math
import os
import random
import tempfile
import time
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


CHECK_EXPERTS = [(L, e) for L in (1, 8, 16, 23) for e in (0, 30)]  # prespecified installation checks
N_CHECK_SEQS = 4
GROUPINGS = {"sc": [None], "sc-grouping": list(range(20261111, 20261116)),
             "grouping": list(range(20261111, 20261116)), "domain": [None, 20261111, 20261112, 20261113]}
METHODS = {"sc": ["FR", "TR", "TC", "SC"], "sc-grouping": ["FR", "TR", "TC", "SC"], "grouping": ["FR", "FC"],
           "domain": ["FR", "SC"]}


def install_tolerance(check):
    """Installed BF16 module vs the solver's FP32 output: at most BF16 weight storage plus 1.5x BF16 compute noise."""
    return check["weight_rounding_only_rel"] + 1.5 * check["bf16_compute_noise_rel"]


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

                # captured-window index of every token row (windows keep their evaluation order)
                win = torch.tensor([sorted(keep).index(offset - len(x) + i) for i in rows])
                caps[layer].append((take(x), take(idx), take(w), win.repeat_interleave(x.shape[1])))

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


def layer_sums(model, snap, caps):
    """Raw fixed-input sums per layer (Section 6.2): router-weighted MoE output error D / M, per-expert output and
    projection errors and per-window totals. Nothing is normalized here."""
    out = {}
    for layer, (x, idx, w, sid) in caps.items():

        def fp32(state):
            return {k: v.detach().to(mu.GPU, torch.float32) for k, v in state.items()}

        experts = range(mu.num_experts(model))
        ref = [fp32(snap[layer, e]) for e in experts]
        cur = [fp32(mu.get_expert_weights(model, layer, e)) for e in experts]
        out[layer] = loss.layer_output_errors(
            x.to(mu.GPU).float(), idx.to(mu.GPU), w.to(mu.GPU).float(), ref, cur, seq_id=sid.to(mu.GPU),
            n_seq=int(sid.max()) + 1
        )
    return out


def local_error(model, snap, caps):
    sums = layer_sums(model, snap, caps)
    return sum(r["D_sum"] for r in sums.values()) / sum(r["M_sum"] for r in sums.values())


def loss_record(sums):
    """JSON-ready version of layer_sums (per-expert P_seq is E3's per-window mean projection error)."""
    rec = {}
    for layer, r in sums.items():
        ex = r["experts"]
        rec[str(layer)] = dict(
            D_sum=r["D_sum"], M_sum=r["M_sum"], U_sum=r["U_sum"], V_sum=r["V_sum"], n_tokens=r["n_tokens"],
            experts={k: v.tolist() for k, v in ex.items()},
            P_seq=[None if math.isnan(v) else v for v in loss.per_seq_projection_mean(r["experts_seq"]).tolist()],
            windows=dict(D=r["seq_D"].tolist(), M=r["seq_M"].tolist(), U=r["seq_U"].tolist()),
        )
    return rec


def install_checks(model, snap, captured, check_cache, check_ids):
    checks = []
    for L, e in CHECK_EXPERTS:
        if L not in LAYERS:
            continue
        X = quant.expert_inputs(model, L, e, load_layer_cache(str(check_cache), L)[check_ids[:N_CHECK_SEQS]])
        ck = quant.expert_output_check(model, L, e, captured[(L, e)], snap[(L, e)], X)
        ck["tolerance"] = install_tolerance(ck)
        ck["pass"] = bool(ck["installed_equals_bf16_of_e3_wq"] and ck["installed_differs_from_bf16_original"]
                          and ck["installed_vs_e3_rel"] <= ck["tolerance"])
        checks.append(ck)
    return checks


def confirmation(model, snap, cache, chosen, confirm_cache, n=256):
    """Reconstruction on the confirmation windows with weights quantized from `cache` (not installed)."""
    import e3_allocation as E3

    params = CFG["gptq"]
    eq, tot = quant.experts_match(model, snap)
    assert eq == tot
    results, counts, *_ = E3.quantize_and_score(
        model, str(cache), LAYERS, chosen, {}, list(range(n)), 4, params["bits"], params["group_size"], p=None,
        write_back=False, percdamp=params["percdamp"], eval_cache_dir=str(confirm_cache))
    assert counts["n_experts_quantized_total"] == len(LAYERS) * mu.num_experts(model)
    return [dict(layer=r["layer"], expert=r["expert"], mean=r["mean"]) for r in results]


def score(model, snap, cache, chosen, test_cache, windows, base, caps, test_ids, details=None):
    """Quantize from `cache`, install, score, restore. Returns scalars; if `details` is a dict it also receives
    per-expert reconstruction, installation checks, loss-alignment sums, the weight digest and timings."""
    params = CFG["gptq"]
    capture = [(L, e) for L, e in CHECK_EXPERTS if L in LAYERS] if details is not None else ()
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
            capture=capture,
            eval_cache_dir=str(test_cache),
        )
        sums = layer_sums(model, snap, caps)
        t = time.time()
        scores, sizes = layerwise_nll(model, windows)
        eval_s = time.time() - t
        nll = float(scores.sum() / sizes.sum())
        if details is not None:
            details.update(
                per_expert_test=[dict(layer=r["layer"], expert=r["expert"], tokens=r["tokens"], mean=r["mean"])
                                 for r in q["results"]],
                rtn_fallbacks=q["counts"]["n_zero_token_quantization_fallback"],
                installed_weights_sha256=quant.installed_digest(model, LAYERS),
                expert_checks=install_checks(model, snap, q["captured"], test_cache, test_ids),
                loss_alignment=loss_record(sums),
                per_window_nll=(scores / sizes).tolist(),
                hessian_s=q["hessian_s"], gptq_s=q["gptq_s"], eval_s=eval_s,
            )
            details["install_ok"] = all(c["pass"] for c in details["expert_checks"]) and details["rtn_fallbacks"] == 0
        return dict(
            recon=mean(r["mean"] for r in q["results"]),
            B2=sum(r["D_sum"] for r in sums.values()) / sum(r["M_sum"] for r in sums.values()),
            nll=nll,
            nll_minus_bf16=nll - base,
            ppl=math.exp(nll),
        )
    finally:
        quant.restore_experts(model, snap)
        matched, total = quant.experts_match(model, snap)
        assert matched == total


def selection_key(src, c, seed):
    return f"{c}_{seed}" if src == "C4" else f"WT_{c}"


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", choices=list(METHODS))
    parser.add_argument("--seed", type=int, choices=range(3), default=0)
    parser.add_argument("--methods", nargs="+", default=None,
                        help="strategies to quantize (default per study; e.g. FR SC FC for loss alignment)")
    parser.add_argument("--groupings", nargs="+", default=None,
                        help="subset of the study's extractions: ORIG or grouping seeds such as 20261111")
    parser.add_argument("--sources", nargs="+", choices=["C4", "WT"], default=None, help="domain study only")
    parser.add_argument(
        "--reselect",
        action="store_true",
        help="Rebuild SC from the recorded warm start",
    )
    parser.add_argument(
        "--cache", type=Path, default=Path(os.getenv("CACHE", "cache/c4"))
    )
    parser.add_argument("--confirm-cache", type=Path, default=os.getenv("CONF") or None,
                        help="confirmation cache (diagnostics/build_confirmation_split.py); adds confirmation scores")
    parser.add_argument("--out", type=Path, default=Path("runs_evaluation"))
    a = parser.parse_args()
    if a.study == "domain" and a.seed != 0:
        parser.error("The domain experiment uses allocation seed 0")
    if a.study in ("grouping", "sc-grouping") and a.reselect:
        parser.error("The grouping experiments use fixed selections")
    if os.getenv("MOE_LOAD_LAYERS"):
        parser.error("Unset MOE_LOAD_LAYERS for full-model evaluation")
    saved = json.loads((ROOT / "results/selections.json").read_text())
    methods = a.methods or METHODS[a.study]
    groups = GROUPINGS[a.study]
    if a.groupings:
        groups = [None if g == "ORIG" else int(g) for g in a.groupings]
        assert set(groups) <= set(GROUPINGS[a.study]), "grouping not in this study's protocol"
    c4_tokens = torch.load(a.cache / "ids.pt", weights_only=True)["pool"]
    assert domain.token_sha(c4_tokens) == HASHES["C4"], (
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
    untouched0 = quant.untouched_digests(model, LAYERS)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    test_ids = list(range(*CFG["split"]["test"]))
    sources = a.sources or (["C4", "WT"] if a.study == "domain" else ["C4"])
    for src in sources:
        tokens = c4_tokens
        if src == "WT":
            tokens = wiki(tokenizer, "train")
            assert domain.token_sha(tokens) == HASHES["WT"]
        # The recorded C4 domain batches used the full four-way SC study union; the coverage grouping study
        # batches only FR and FC (its FR measurements are therefore separate from the SC study's).
        union_methods = {"grouping": ["FR", "FC"], "sc-grouping": ["FR", "TR", "TC", "SC"],
                         "sc": methods, "domain": ["FR", "TR", "TC", "SC"] if src == "C4" else ["FR", "SC"]}[a.study]
        ids = {c: saved[selection_key(src, c, a.seed)] for c in set(union_methods) | set(methods)}
        with tempfile.TemporaryDirectory(dir=out) as wt_tmp:
            wt_cache = None
            if src == "WT" and (None in groups or a.reselect):
                # Original extraction of the WikiText-2 pool: consecutive batches of 8 rows.
                wt_cache = Path(wt_tmp)
                cache_batches(model, tokens, [list(range(i, i + 8)) for i in range(0, 2000, 8)], wt_cache)
            if a.reselect:
                ids["SC"] = select_sc(model, a.cache if src == "C4" else wt_cache, ids["FR"][:32], a.seed)
                torch.cuda.empty_cache()
            union = sorted(set().union(*(ids[c] for c in union_methods)))
            for g in groups:
                with tempfile.TemporaryDirectory(dir=out) as tmp:
                    if g is None:
                        cache = a.cache if src == "C4" else wt_cache
                        remap = dict(enumerate(range(2000)))
                    else:
                        cache = Path(tmp)
                        remap = cache_batches(model, tokens, grouping_batches(union, g), cache)
                    for c in methods:
                        tag = f"{a.study}_{src}_{c}_s{a.seed}_{g or 'original'}"
                        if a.reselect:
                            tag += "_reselected"
                        chosen = [remap[i] for i in ids[c]]
                        details = {}
                        t = time.time()
                        values = score(model, snap, cache, chosen, a.cache, windows, base, caps, test_ids, details)
                        if a.confirm_cache and g is None:
                            details["per_expert_confirmation"] = confirmation(model, snap, cache, chosen,
                                                                              a.confirm_cache)
                            values["confirmation"] = mean(r["mean"] for r in details["per_expert_confirmation"])
                        details["untouched_params_unchanged"] = quant.untouched_digests(model, LAYERS) == untouched0
                        details["install_ok"] = details["install_ok"] and details["untouched_params_unchanged"]
                        print(tag, values, "install_ok", details["install_ok"], flush=True)
                        (out / f"{tag}.json").write_text(
                            json.dumps(
                                dict(**values, **details, chosen=ids[c], bf16_nll=base, source=src, strategy=c,
                                     seed=a.seed, grouping=g, wall_s=time.time() - t), indent=1
                            )
                        )


if __name__ == "__main__":
    main()
