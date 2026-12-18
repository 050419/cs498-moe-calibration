"""Offline reproduction of the quantitative results in the CS 498 final report.

    python3 -I -S reproduce.py            # all sections
    python3 -I -S reproduce.py --quick    # skip the bootstrap intervals (a few seconds faster)

Standard library only: no GPU, network, third-party package or model download. Every number is computed
from the measurements stored in results/ (see results/README.md). Values marked [recorded] are measured
quantities read directly from the experiment logs (timings, memory, protocol constants); everything else
is recomputed here. Bootstrap intervals use a pure-Python port of NumPy's PCG64 stream with the original
seeds, so they match the original NumPy code exactly.

The last table compares each reproduced value, rounded as in the report, with the value printed in the
report. The exit status is 1 if any comparison fails.
"""
from __future__ import annotations

import csv
import json
import math
import os
import random
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from moe_calib import offline as O  # noqa: E402

DATA = os.path.join(ROOT, "results")
LAYERS = (1, 8, 16, 23)
E = 60
SEEDS = (0, 1, 2)
GROUPINGS = tuple(range(20261111, 20261116))
UNITS = [(L, e) for L in LAYERS for e in range(E)]
QUICK = "--quick" in sys.argv
CHECKS = []


# ====================================================================== I/O and bookkeeping
def table(name):
    with open(os.path.join(DATA, name + ".csv"), newline="") as f:
        return list(csv.DictReader(f))


def read(name):
    with open(os.path.join(DATA, name + ".json")) as f:
        return json.load(f)


def section(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def check(where, what, value, fmt, reported, kind="computed", note=None):
    """Print a reproduced value. `reported` is the string printed in the report (None if not quoted).
    `note` explains a known difference in the report's rounding; such rows are listed but do not fail."""
    shown = fmt(value) if callable(fmt) else format(value, fmt)
    tag = "" if kind == "computed" else f" [{kind}]"
    print(f"  {what:<72} {shown}{tag}")
    if reported is not None:
        status = "ok" if shown == reported else ("note" if note else "DIFF")
        CHECKS.append((where, what, shown, reported, status, kind, note))
    return value


def pct(v, digits=2, sign=True):
    return f"{100 * v:{'+' if sign else ''}.{digits}f}%"


def P(digits=2, sign=True):
    return lambda v: pct(v, digits, sign)


def rel(a, b):
    return a / b - 1


mean, sd, quantile, median = O.mean, O.sd, O.quantile, O.median


# ====================================================================== shared measurements
ROUTING = [list(map(int, r.values())) for r in table("routing")]
SEL = read("selections")
TOTALS = [sum(c) for c in zip(*ROUTING)]
REF = [[TOTALS[li * E + e] / sum(TOTALS[li * E:(li + 1) * E]) for e in range(E)] for li in range(4)]


def seq_distance(i):
    """d(i): mean over layers of the L1 distance between a sequence's routing shares and the pool's."""
    r = ROUTING[i]
    out = 0.0
    for li in range(4):
        blk = r[li * E:(li + 1) * E]
        t = sum(blk)
        out += sum(abs(x / t - p) for x, p in zip(blk, REF[li]))
    return out / 4


D = [seq_distance(i) for i in range(len(ROUTING))]


def expert_tokens(ids):
    """Routed tokens per (layer, expert) for a selected set, in UNITS order."""
    tot = [0] * (4 * E)
    for i in ids:
        for j, x in enumerate(ROUTING[i]):
            tot[j] += x
    return tot


def set_l1(ids):
    tot = expert_tokens(ids)
    out = []
    for li in range(4):
        blk = tot[li * E:(li + 1) * E]
        s = sum(blk)
        out.append(sum(abs(x / s - p) for x, p in zip(blk, REF[li])))
    return out


def set_gini(ids):
    tot = expert_tokens(ids)
    return mean(O.gini(tot[li * E:(li + 1) * E]) for li in range(4))


def expert_errors(rows, keys):
    """{key: {(layer, expert): error}} from a per-expert table."""
    out = defaultdict(dict)
    for r in rows:
        k = tuple(r[x] for x in keys)
        u = (int(r["layer"]), int(r["expert"]))
        assert u not in out[k]
        out[k][u] = float(r["error"])
    for k, v in out.items():
        assert set(v) == set(UNITS), k
    return out


def mean_err(d):
    return mean(d[u] for u in UNITS)


def layer_mean(d, L):
    return mean(d[(L, e)] for e in range(E))


def paired(errs, a, b):
    """Mean over seeds of the per-seed relative change of a vs b (negative favours a)."""
    return mean(rel(mean_err(errs[a, s]), mean_err(errs[b, s])) for s in SEEDS)


TEST = expert_errors(table("experts"), ("method", "seed"))
TEST = {(m, int(s)): v for (m, s), v in TEST.items()}
CONF = expert_errors(table("confirmation_experts"), ("method", "seed"))
CONF = {(m, int(s)): v for (m, s), v in CONF.items()}


def hierarchical_bootstrap(deltas, n_boot=20000, seed=20261120):
    """deltas[s][g]; resample seeds, then groupings within each sampled seed (NumPy stream, original seed)."""
    A = [deltas[s] for s in sorted(deltas)]
    n, k = len(A), len(A[0])
    g = O.Generator(seed)
    si = g.integers(n, n_boot * n)
    gi = g.integers(k, n_boot * n * k)
    stat = []
    for b in range(n_boot):
        tot = 0.0
        for j in range(n):
            row = A[si[b * n + j]]
            base = (b * n + j) * k
            tot += sum(row[gi[base + t]] for t in range(k)) / k
        stat.append(tot / n)
    return quantile(stat, 0.025), quantile(stat, 0.975)


def pooled_within_sd(deltas):
    return math.sqrt(mean(sd(deltas[s]) ** 2 for s in sorted(deltas)))


# ====================================================================== Section 2
def design_and_measurement():
    section("Section 2  Experimental design and measurement")
    cfg = json.load(open(os.path.join(ROOT, "configs", "frozen_b4.json")))
    sp = cfg["split"]
    conf = read("confirmation_split")
    dom = read("domain_validation")
    print("  Table 1 data roles:")
    check("Table 1", "C4 selection pool windows", sp["pool"][1] - sp["pool"][0], ",", "2,000")
    check("Table 1", "C4 tuning windows", sp["tune"][1] - sp["tune"][0], "d", "128")
    check("Table 1", "C4 original test windows", sp["test"][1] - sp["test"][0], "d", "128")
    check("Table 1", "C4 confirmation windows", len(conf["windows"]), "d", "256")
    check("Table 1", "WikiText-2 train alternative pool", dom["wikitext_train"]["pool_size"], ",", "2,000")
    check("Table 1", "WikiText-2 test windows (scored tokens / 511)", dom["bf16"]["total_tokens"] // 511, "d", "128")
    check("Sec 2.3", "WikiText-2 next-token targets", dom["bf16"]["total_tokens"], ",", "65,408")
    per_seq = {sum(r[li * E:(li + 1) * E]) for r in ROUTING for li in range(4)}
    check("Sec 8.1", "token assignments per sequence and layer (all 2,000 rows)", per_seq.pop() if len(per_seq) == 1
          else float("nan"), ",", "2,048")
    tot = expert_tokens(SEL["FR_0"])
    per_layer = {sum(tot[li * E:(li + 1) * E]) for li in range(4)}
    check("Sec 2.1", "assignments per layer at B = 128", per_layer.pop() if len(per_layer) == 1 else -1, ",", "262,144")
    check("Sec 2.1", "average assignments per expert at B = 128", 128 * 2048 / E, ",.0f", "4,369")
    print("  Confirmation split exclusions: rejected", len(conf["rejected_windows"]), "window(s) for",
          sorted({r for w in conf["rejected_windows"] for r in w["reasons"]}), "; overlaps with earlier windows:",
          {k: len(v) if isinstance(v, list) else v for k, v in conf["checks"].items()})


# ====================================================================== Section 3
def damping():
    section("Section 3.1  Damping selection on the tuning split (Table 2)")
    err = defaultdict(dict)
    for r in table("damping"):
        err[float(r["percdamp"])][(int(r["seed"]), int(r["layer"]), int(r["prefix"]), int(r["expert"]))] = float(r["error"])
    report = {0.01: ("0.00775", "10%"), 0.1: ("0.00576", "93%"), 0.5: ("0.00497", "100%"), 1.0: ("0.00487", "100%"),
              1.5: ("0.00487", "100%"), 2.0: ("0.00490", "100%")}
    best = None
    for damp in sorted(err):
        v = err[damp]
        m = mean(v.values())
        keys = {(s, L, e) for (s, L, n, e) in v}
        imp = mean(1.0 if v[(s, L, 32, e)] < v[(s, L, 16, e)] else 0.0 for (s, L, e) in keys)
        exp = report.get(damp, (None, None))
        check("Table 2", f"percdamp {damp:<4}: mean tuning error over 5 prefixes", m, ".5f", exp[0])
        check("Table 2", f"percdamp {damp:<4}: experts improved 16 -> 32", imp, lambda x: f"{100 * x:.0f}%", exp[1])
        if best is None or m < best[1]:
            best = (damp, m)
    check("Sec 3.1", "damping with the lowest mean tuning error", best[0], ".2f", "1.00")
    v = err[0.01]
    keys = {(s, L, e) for (s, L, n, e) in v}
    check("Sec 3.1", "experts worse after 16 -> 32 at percdamp 0.01", mean(1.0 if v[(s, L, 32, e)] > v[(s, L, 16, e)]
                                                                          else 0.0 for (s, L, e) in keys),
          lambda x: f"{100 * x:.0f}%", "90%")


def load_benefit():
    rows = [r for r in table("benefit_labels") if float(r["routed_count"]) > 0]
    d = {k: [float(r[c]) for r in rows] for k, c in
         dict(seed="characterization_seed", layer="layer", budget="starting_budget", expert="expert",
              count="routed_count", y="future_rel_delta", drift="drift", relse="relse", margin="margin",
              entropy="entropy").items()}
    return d


def exposure_design(name, lc, budget, layer, budgets, layers):
    """The exposure-model ladder (M1, M2, Dlb, M4), identical columns to moe_calib.alloc_models.design."""
    rows = []
    for x, b, L in zip(lc, budget, layer):
        B = [1.0 if b == v else 0.0 for v in budgets[1:]]
        row = [1.0, x, x * x, x ** 3] + B + [z * x for z in B]
        if name != "M1":
            Ld = [1.0 if L == v else 0.0 for v in layers[1:]]
            row += Ld
            if name == "Dlb":
                row += [a * z for a in Ld for z in B]
            if name == "M4":
                row += [a * x for a in Ld] + [a * x * x for a in Ld]
        rows.append(row)
    return rows


def cv_squared_errors(d, name, train_of, test_of, groups):
    se = [0.0] * len(d["y"])
    for g in groups:
        tr = [i for i in range(len(se)) if train_of(i, g)]
        te = [i for i in range(len(se)) if test_of(i, g)]
        lc = [math.log(d["count"][i]) for i in tr]
        mu = mean(lc)
        sdv = math.sqrt(mean((x - mu) ** 2 for x in lc)) + 1e-12
        budgets = sorted({d["budget"][i] for i in tr})
        layers = sorted({d["layer"][i] for i in tr})

        def X(idx):
            return exposure_design(name, [(math.log(d["count"][i]) - mu) / sdv for i in idx],
                                   [d["budget"][i] for i in idx], [d["layer"][i] for i in idx], budgets, layers)
        beta = O.lstsq(X(tr), [d["y"][i] for i in tr])
        for i, row in zip(te, X(te)):
            se[i] = (d["y"][i] - O.dot(row, beta)) ** 2
    return se


def benefit_prediction():
    section("Sections 3.2-3.4  Benefit labels, state signals and exposure models")
    d = load_benefit()
    n = len(d["y"])
    check("Sec 3.2", "averaged benefit labels (240 experts x 4 budgets x 3 seeds)", n, ",", "2,880")
    rep = {16: "5.69%", 32: "5.67%", 64: "4.47%", 128: "3.10%"}
    for b in (16, 32, 64, 128):
        check("Sec 3.2", f"median benefit of doubling from {b}", median([y for y, x in zip(d["y"], d["budget"]) if x == b]),
              P(2, False), rep[b])

    # ---- state signals (Section 3.3): flexible exposure baseline vs + signal x budget
    def signal_se(sig, groups_key):
        G = sorted(set(d[groups_key]))
        se_base, se_sig = [0.0] * n, [0.0] * n
        for g in G:
            tr = [i for i in range(n) if d[groups_key][i] != g]
            te = [i for i in range(n) if d[groups_key][i] == g]
            lc = [math.log(d["count"][i]) for i in tr]
            mu = mean(lc)
            sdv = math.sqrt(mean((x - mu) ** 2 for x in lc)) + 1e-12
            budgets = sorted({d["budget"][i] for i in tr})
            sv = [d[sig][i] for i in tr]
            smu = mean(sv)
            ssd = math.sqrt(mean((x - smu) ** 2 for x in sv)) + 1e-12

            def X(idx, with_signal):
                rows = []
                for i in idx:
                    x = (math.log(d["count"][i]) - mu) / sdv
                    B = [1.0 if d["budget"][i] == v else 0.0 for v in budgets[1:]]
                    row = [1.0, x, x * x, x ** 3] + B + [z * x for z in B]
                    if with_signal:
                        z = (d[sig][i] - smu) / ssd
                        row += [(1.0 if d["budget"][i] == v else 0.0) * z for v in budgets]
                    rows.append(row)
                return rows
            for flag, se in ((False, se_base), (True, se_sig)):
                beta = O.lstsq(X(tr, flag), [d["y"][i] for i in tr])
                for i, row in zip(te, X(te, flag)):
                    se[i] = (d["y"][i] - O.dot(row, beta)) ** 2
        pooled = 1 - math.fsum(se_sig) / math.fsum(se_base)
        folds = {g: 1 - mean(se_sig[i] for i in range(n) if d[groups_key][i] == g) /
                 mean(se_base[i] for i in range(n) if d[groups_key][i] == g) for g in G}
        return pooled, folds

    print("  MSE reduction relative to the flexible exposure model (positive = signal helps):")
    p, f = signal_se("drift", "seed")
    check("Sec 3.3", "drift x budget, leave-one-seed-out, pooled", p, P(1), "+8.6%")
    check("Sec 3.3", "drift x budget, held-out seed 0 (negative = worse)", f[0.0], P(1), "-5.4%")
    p, f = signal_se("drift", "layer")
    check("Sec 3.3", "drift x budget, held-out layer 16", f[16.0], P(1), "-15.1%")
    check("Sec 3.3", "drift x budget, held-out layer 23", f[23.0], P(1), "-19.1%")
    p, f = signal_se("entropy", "seed")
    check("Sec 3.3", "entropy x budget, leave-one-seed-out, pooled", p, P(1), "+12.9%")
    p, f = signal_se("entropy", "layer")
    check("Sec 3.3", "entropy x budget, leave-one-layer-out, pooled", p, P(1), "-42.8%")

    # ---- exposure models, leave-one-seed-out (Table 3)
    seeds = sorted(set(d["seed"]))
    se = {m: cv_squared_errors(d, m, lambda i, s: d["seed"][i] != s, lambda i, s: d["seed"][i] == s, seeds)
          for m in ("M1", "M2", "Dlb", "M4")}
    mse = {m: mean(v) for m, v in se.items()}
    rep = {"M1": ("7.001", None), "M2": ("6.295", "10.1%"), "Dlb": ("4.917", "29.8%"), "M4": ("4.877", "30.3%")}
    for m in ("M1", "M2", "Dlb", "M4"):
        check("Table 3", f"{m}: held-out-seed MSE (1e-5)", mse[m] * 1e5, ".3f", rep[m][0])
        if m != "M1":
            check("Table 3", f"{m}: MSE reduction vs M1", 1 - math.fsum(se[m]) / math.fsum(se["M1"]), P(1, False), rep[m][1])
    check("Sec 3.4", "M4 MSE reduction vs M2", 1 - math.fsum(se["M4"]) / math.fsum(se["M2"]), P(1, False), "22.5%")
    for s, r in zip(seeds, ("26.4%", "20.1%", "21.7%")):
        idx = [i for i in range(n) if d["seed"][i] == s]
        check("Sec 3.4", f"M4 vs M2, held-out seed {int(s)}",
              1 - mean(se["M4"][i] for i in idx) / mean(se["M2"][i] for i in idx), P(1, False), r)
    if not QUICK:
        # Cluster bootstrap over (layer, expert): one NumPy stream (seed 0) shared by the models in the original
        # order M0, M2, M3, M4, ...; the draws for M0, M2 and M3 are generated and discarded.
        cl = sorted({(d["layer"][i], d["expert"][i]) for i in range(n)})
        cid = {c: j for j, c in enumerate(cl)}
        A, Bv = [0.0] * len(cl), [0.0] * len(cl)
        for i in range(n):
            A[cid[(d["layer"][i], d["expert"][i])]] += se["M4"][i]
            Bv[cid[(d["layer"][i], d["expert"][i])]] += se["M1"][i]
        g = O.Generator(0)
        nb, k = 2000, len(cl)
        g.integers(k, 3 * nb * k)
        idx = g.integers(k, nb * k)
        gains = [1 - math.fsum(A[j] for j in idx[b * k:(b + 1) * k]) / math.fsum(Bv[j] for j in idx[b * k:(b + 1) * k])
                 for b in range(nb)]
        lo, hi = quantile(gains, 0.025), quantile(gains, 0.975)
        check("Sec 3.4", "M4 vs M1, 95% bootstrap interval over layer-expert pairs",
              (lo, hi), lambda v: f"{100 * v[0]:.1f}-{100 * v[1]:.1f}%", "18.4-40.5%")
    within_layer_ranking()


def within_layer_ranking():
    """Expert-grouped 5-fold check (single-seed E1 run): within each layer, does the layer-aware utility rank
    experts differently from inverse-count coverage?"""
    print("\n  Within-layer ranking check (Section 3.4, expert-grouped 5-fold validation):")
    acc = defaultdict(list)
    cnt = {}
    for r in table("ranking_labels"):
        k = (int(r["layer"]), int(r["expert"]), int(r["n0"]))
        acc[k].append(float(r["rel_delta"]))
        cnt[k] = float(r["tokens_n0"])
    keys = sorted(acc)
    layer = [k[0] for k in keys]
    expert = [k[1] for k in keys]
    budget = [k[2] for k in keys]
    count = [cnt[k] for k in keys]
    y = [mean(acc[k]) for k in keys]
    budgets = sorted(set(budget))
    fold = [e % 5 for e in expert]

    def X(idx, mu, sdv):
        rows = []
        for i in idx:
            x = (math.log(count[i]) - mu) / sdv
            row = [1.0, x, x * x]
            for b in budgets[1:]:
                D = 1.0 if budget[i] == b else 0.0
                row += [D, D * x]
            rows.append(row)
        return rows

    def capture(u, real, groups=None):
        out = []
        for q in (0.10, 0.25, 0.50):
            got = best = 0.0
            for g in (sorted(set(groups)) if groups else [None]):
                m = [i for i in range(len(real)) if groups is None or groups[i] == g]
                k = max(1, int(round(q * len(m))))
                order = sorted(m, key=lambda i: -u[i])
                got += sum(real[i] for i in order[:k])
                best += sum(sorted((real[i] for i in m), reverse=True)[:k])
            out.append(got / best)
        return mean(out)

    res = defaultdict(lambda: defaultdict(list))
    for f in range(5):
        tr = [i for i in range(len(y)) if fold[i] != f]
        lc = [math.log(count[i]) for i in tr]
        mu = mean(lc)
        sdv = math.sqrt(mean((x - mu) ** 2 for x in lc)) + 1e-12
        bG = O.lstsq(X(tr, mu, sdv), [y[i] for i in tr])
        bL = {L: O.lstsq(X([i for i in tr if layer[i] == L], mu, sdv), [y[i] for i in tr if layer[i] == L])
              for L in LAYERS}
        for b in budgets:
            te = [i for i in range(len(y)) if fold[i] == f and budget[i] == b]
            Xt = X(te, mu, sdv)
            n_ = [count[i] for i in te]
            real = [y[i] / count[i] for i in te]
            lay = [layer[i] for i in te]
            utils = dict(coverage=[1 / x for x in n_],
                         layer_aware=[max(O.dot(r, bL[L]), 0) / x for r, L, x in zip(Xt, lay, n_)],
                         global_=[max(O.dot(r, bG), 0) / x for r, x in zip(Xt, n_)])
            for name, u in utils.items():
                res[name]["pooled"].append(capture(u, real))
                res[name]["within"].append(capture(u, real, lay))
                res[name]["agree"].append(mean(O.spearman([u[i] for i in range(len(u)) if lay[i] == L],
                                                          [1 / n_[i] for i in range(len(u)) if lay[i] == L])
                                               for L in LAYERS))
    dp = mean(res["layer_aware"]["pooled"]) - mean(res["coverage"]["pooled"])
    dw = mean(res["layer_aware"]["within"]) - mean(res["coverage"]["within"])
    print(f"    folds: 5 (expert id mod 5), cells: {len(res['coverage']['pooled'])}")
    check("Sec 3.4", "layer-aware minus coverage capture, all 240 experts pooled", dp, lambda v: f"{100 * v:+.2f} pp", None)
    check("Sec 3.4", "layer-aware minus coverage capture, within layers", dw, lambda v: f"{100 * v:+.2f} pp", None)
    check("Sec 3.4", "within-layer rank agreement of layer-aware with coverage", mean(res["layer_aware"]["agree"]),
          ".3f", None)


# ====================================================================== Section 4
def initial_allocation():
    section("Section 4.1  Count-based allocation at B = 128 (Table 4)")
    names = [("random", "Random", "0.004616", None), ("coverage", "Greedy coverage", "0.004683", "+1.45%"),
             ("coverage_lp", "Coverage-LP", "0.004677", "+1.32%"),
             ("global_exposure", "Global exposure", "0.004666", "+1.09%"),
             ("layer_budget", "Layer x budget", "0.004700", "+1.82%"),
             ("layer_aware", "Layer-aware exposure", "0.004678", "+1.35%")]
    for m, label, r1, r2 in names:
        check("Table 4", f"{label}: mean expert error", mean(mean_err(TEST[m, s]) for s in SEEDS), ".6f", r1)
        if m != "random":
            check("Table 4", f"{label}: vs Random", paired(TEST, m, "random"), P(2), r2)
    worse = all(mean_err(TEST[m, s]) > mean_err(TEST["random", s]) for m, *_ in names[1:] for s in SEEDS)
    check("Table 4", "all five alternatives worse than Random on every seed", worse, str, "True")
    ov = [len(set(SEL[f"{m}_{s}"][32:]) & set(SEL[f"coverage_lp_{s}"][32:])) / 96
          for m in ("global_exposure", "layer_budget", "layer_aware") for s in SEEDS]
    check("Sec 4.1", "learned policies' adaptive picks shared with Coverage-LP", (min(ov), max(ov)),
          lambda v: f"{100 * v[0]:.0f}-{100 * v[1]:.0f}%", "18-32%")
    per = [rel(mean_err(TEST["layer_aware", s]), mean_err(TEST["coverage_lp", s])) for s in SEEDS]
    check("Sec 4.1", "layer-aware vs Coverage-LP per seed", per, lambda v: ", ".join(pct(x) for x in v),
          "-0.32%, -0.28%, +0.67%")
    check("Sec 4.1", "layer-aware vs Coverage-LP, mean", mean(per), P(2), "+0.02%")
    runs = [r for r in table("allocation_runs") if r["study"] == "counts" and r["method"] != "random"]
    check("Sec 4.1", "experts needing a zero-count fallback (max over runs)",
          max(int(r["max_zero_exposure_experts"]) + int(r["random_utility_fallback"]) for r in runs), "d", "0")


def typicality():
    section("Section 4.2  Routing typicality and matched pools (Table 5, Figure 1)")
    ids = list(range(len(ROUTING)))
    typical = sorted(sorted(ids, key=lambda i: (D[i], i))[:1000])
    half = sorted(random.Random(20261106).sample(ids, 1000))
    elig = sorted(set(typical) & set(half))
    check("Sec 4.2", "sequences in typical half and random half", len(elig), "d", "479")
    pools = {"F": ids, "T": typical, "H": half}
    for s in SEEDS:
        warm = random.Random(s).sample(elig, 32)
        for p, pool in pools.items():
            for m in "RC":
                ch = SEL[f"{p}{m}_{s}"]
                assert ch[:32] == warm and set(ch) <= set(pool) and len(set(ch)) == 128
            rest = [i for i in pool if i not in set(warm)]
            assert SEL[f"{p}R_{s}"] == warm + random.Random(s).sample(rest, 96), (p, s)
        assert SEL[f"SC_{s}"][:32] == warm
    print("  Matched warm starts and all random completions (FR, TR, HR) recomputed exactly from the stored routing.")
    rep = {"F": ("Full", "0.004615", "0.004730", "+2.48%"), "T": ("Typical half", "0.004606", "0.004613", "+0.17%"),
           "H": ("Random half", "0.004615", "0.004697", "+1.78%")}
    for p, (label, rr, rc, pen) in rep.items():
        check("Table 5", f"{label}: Random", mean(mean_err(TEST[p + "R", s]) for s in SEEDS), ".6f", rr)
        check("Table 5", f"{label}: Coverage-LP", mean(mean_err(TEST[p + "C", s]) for s in SEEDS), ".6f", rc)
        check("Table 5", f"{label}: penalty", paired(TEST, p + "C", p + "R"), P(2), pen)
    check("Sec 4.2", "Typical Coverage-LP vs Full Coverage-LP", paired(TEST, "TC", "FC"), P(2), "-2.47%")
    check("Sec 4.2", "Typical Random beats Typical Coverage-LP on every seed",
          all(mean_err(TEST["TR", s]) < mean_err(TEST["TC", s]) for s in SEEDS), str, "True")
    low_budget(elig)


def low_budget(elig):
    print("\n  Low-budget sweep (Figure 1). Nested warm starts W(s, B) = first B/4 of the matched W(s, 128):")
    lb = expert_errors(table("low_budget_experts"), ("B", "method", "seed"))
    errs = {(int(B), m, int(s)): v for (B, m, s), v in lb.items()}
    for s in SEEDS:
        errs.update({(128, m, s): TEST[m, s] for m in ("FR", "FC", "TR", "TC")})
    ids = list(range(len(ROUTING)))
    typical = sorted(sorted(ids, key=lambda i: (D[i], i))[:1000])
    for B in (16, 32, 64):
        for s in SEEDS:
            W = SEL[f"FR_{s}"][:B // 4]
            for m in ("FR", "FC", "TR", "TC"):
                ch = SEL[f"{m}_B{B}_{s}"]
                assert ch[:B // 4] == W and len(set(ch)) == B
                if m.startswith("T"):
                    assert set(ch) <= set(typical)
            for m, pool in (("FR", ids), ("TR", typical)):
                assert SEL[f"{m}_B{B}_{s}"] == W + random.Random(s).sample([i for i in pool if i not in set(W)],
                                                                            B - B // 4)
    print("  All nested warm starts and random completions recomputed exactly; schedule: warm B/4, two rounds of 3B/8.")
    rep_full = {16: "+1.41%", 32: "+2.57%", 64: "+2.56%", 128: "+2.48%"}
    rep_typ = {16: "+0.34%", 32: "+0.66%", 64: "+0.27%", 128: "+0.17%"}
    full_pairs = []
    for B in (16, 32, 64, 128):
        g_full = [rel(mean_err(errs[B, "FC", s]), mean_err(errs[B, "FR", s])) for s in SEEDS]
        g_typ = [rel(mean_err(errs[B, "TC", s]), mean_err(errs[B, "TR", s])) for s in SEEDS]
        full_pairs += g_full
        check("Figure 1", f"B = {B:<3}: Coverage-LP penalty, full pool (mean of 3 seeds)", mean(g_full), P(2), rep_full[B])
        check("Figure 1", f"B = {B:<3}: Coverage-LP penalty, typical half", mean(g_typ), P(2), rep_typ[B])
    check("Sec 4.2", "full-pool seed-budget pairs where Coverage-LP raises error",
          sum(x > 0 for x in full_pairs), lambda v: f"{v}/{len(full_pairs)}", "12/12")
    mins = [min(expert_tokens(SEL[f"{m}_B16_{s}"])) for m in ("FR", "FC", "TR", "TC") for s in SEEDS]
    check("Sec 4.2", "minimum routed tokens of any expert at B = 16", min(mins), "d", None)
    check("Sec 4.2", "every studied expert receives tokens at B = 16", min(mins) > 0, str, "True")
    fr64 = mean(mean_err(errs[64, "FR", s]) for s in SEEDS)
    return fr64


# ====================================================================== Section 5
def aggregate_constraint():
    section("Section 5.1  Aggregate routing constraints on the confirmation split (Table 6)")
    eps = read("aggregate_constraint")["epsilon"]
    print("  Tolerances eps_L [recorded protocol constants; median of 3,000 random completions]:",
          {L: round(v, 5) for L, v in eps["values"].items()})
    rows = [("FR", "Full Random", "0.0322", "0.3357", "0.004580"), ("TR", "Typical Random", "0.0455", "0.2888", "0.004559"),
            ("TC", "Typical Coverage-LP", "0.0348", "0.2972", "0.004562"),
            ("FC", "Full Coverage-LP", "0.0887", "0.4490", "0.004708"), ("AG", "Constrained LP", "0.0302", "0.3921", "0.004629")]
    for c, label, r1, r2, r3 in rows:
        check("Table 6", f"{label}: aggregate routing L1 of the set", mean(mean(set_l1(SEL[f"{c}_{s}"])) for s in SEEDS),
              ".4f", r1)
        check("Table 6", f"{label}: mean d(i) of the 96 additions", mean(mean(D[i] for i in SEL[f"{c}_{s}"][32:])
                                                                       for s in SEEDS), ".4f", r2)
        check("Table 6", f"{label}: confirmation error", mean(mean_err(CONF[c, s]) for s in SEEDS), ".6f", r3)
    ok = all(v <= eps["values"][str(L)] for s in SEEDS for L, v in zip(LAYERS, set_l1(SEL[f"AG_{s}"])))
    check("Sec 5.1", "constrained sets satisfy every layer tolerance", ok, str, "True")
    check("Sec 5.1", "Gini of expert counts, constrained LP", mean(set_gini(SEL[f"AG_{s}"]) for s in SEEDS), ".3f", "0.033")
    check("Sec 5.1", "Gini of expert counts, Typical Random", mean(set_gini(SEL[f"TR_{s}"]) for s in SEEDS), ".3f", "0.065")
    check("Sec 5.1", "constrained LP vs Full Coverage-LP (confirmation)", paired(CONF, "AG", "FC"), P(2), "-1.67%")
    check("Sec 5.1", "constrained LP vs Typical Random (confirmation)", paired(CONF, "AG", "TR"), P(2), "+1.53%")
    check("Sec 5.1", "both differences have the same sign on all three seeds",
          all(mean_err(CONF["AG", s]) < mean_err(CONF["FC", s]) and mean_err(CONF["AG", s]) > mean_err(CONF["TR", s])
              for s in SEEDS), str, "True")
    ctl = read("aggregate_constraint")["controller"]
    print("  Integer repair (second round) [recorded]:",
          {s: dict(swaps=v[1]["n_swaps"], loss=f"{100 * v[1]['objective_loss_rel']:.2f}%") for s, v in ctl.items()})


def exposure_diversity():
    section("Section 5.1  Equal-token source-diversity diagnostic (violates the shared sequence budget)")
    data = defaultdict(dict)
    for r in table("exposure_diversity"):
        data[int(r["m"]), r["condition"]][(int(r["seed"]), int(r["layer"]), int(r["expert"]))] = \
            (float(r["error"]), int(r["tokens"]), int(r["sources"]))
    for m, rep in ((32, dict(tok="1,092", spread="244", conc="16", s="-3.04%", c="+5.36%")),
                   (128, dict(tok=None, spread="255", conc=None, s="-1.22%", c=None))):
        nat, spr, con = data[m, "natural"], data[m, "spread"], data[m, "conc"]
        check("Sec 5.1", f"m = {m}: mean tokens per expert (natural)", mean(v[1] for v in nat.values()), ",.0f", rep["tok"])
        check("Sec 5.1", f"m = {m}: mean sources, spread", mean(v[2] for v in spr.values()), ".0f", rep["spread"])
        check("Sec 5.1", f"m = {m}: mean sources, concentrated", mean(v[2] for v in con.values()), ".0f", rep["conc"])
        for cond, key in ((spr, "s"), (con, "c")):
            ratio = mean(cond[k][0] / nat[k][0] for k in nat if k in cond)
            check("Sec 5.1", f"m = {m}: {'spread' if key == 's' else 'concentrated'} vs natural, mean paired error",
                  ratio - 1, P(2), rep[key])


def sc_mismatch():
    section("Section 5.2  Shared covariance selection: second-moment mismatch (Table 7)")
    ex = defaultdict(list)
    for r in table("sc_mismatch_experts"):
        ex[r["method"], int(r["seed"])].append((float(r["sketch"]), float(r["full"])))
    ly = defaultdict(list)
    for r in table("sc_mismatch_layers"):
        ly[r["method"], int(r["seed"])].append((float(r["full_gu"]), float(r["full_down"])))
    rep = {"FR": ("0.2001", "0.4432", "0.1960", "0.6905"), "TR": ("0.2038", "0.4224", "0.2166", "0.6283"),
           "TC": ("0.1921", "0.4225", "0.1965", "0.6485"), "SC": ("0.1542", "0.3642", "0.1548", "0.5737")}
    vals = {}
    for c, (r1, r2, r3, r4) in rep.items():
        vals[c] = [mean(mean(x[i] for x in ex[c, s]) for s in SEEDS) for i in (0, 1)] + \
                  [mean(mean(x[i] for x in ly[c, s]) for s in SEEDS) for i in (0, 1)]
        for v, r, what in zip(vals[c], (r1, r2, r3, r4), ("sketch J", "full-dimensional", "full gate/up", "full down")):
            check("Table 7", f"{c}: {what}", v, ".4f", r)
    check("Sec 5.2", "SC full-dimensional mismatch vs Full Random", rel(vals["SC"][1], vals["FR"][1]), P(1), "-17.8%")
    d_gu, d_down = vals["FR"][2] - vals["SC"][2], vals["FR"][3] - vals["SC"][3]
    check("Sec 5.2", "largest absolute reduction at the down projection", d_down > d_gu, str, "True")
    med = {c: mean(median(expert_tokens(SEL[f"{c}_{s}"])) for s in SEEDS) for c in ("FR", "SC")}
    check("Sec 5.2", "median expert exposure, Full Random", med["FR"], ",.0f", "4,323")
    check("Sec 5.2", "median expert exposure, SC", med["SC"], ",.0f", "4,326")
    opt = read("sc_selection")["seeds"]
    for s in SEEDS:
        o = opt[str(s)]
        print(f"  seed {s}: J warm {o['warm_objective']:.4f} -> greedy {o['greedy_objective']:.4f} -> swaps "
              f"{o['final_objective']:.4f} ({o['accepted_swaps']} accepted swaps) [recorded optimizer trace]")


# ====================================================================== Section 6
def sc_results():
    section("Section 6.1  SC reconstruction across seeds and layers (Table 8, Figure 2)")
    sa = {(r["method"], int(r["seed"])): r for r in table("sc_original")}
    for c in ("FR", "TR", "TC", "SC"):     # stage-A test means equal the per-expert tables
        for s in SEEDS:
            assert abs(float(sa[c, s]["test_error"]) - mean_err(TEST[c, s])) < 1e-15
            assert abs(float(sa[c, s]["confirmation_error"]) - mean_err(CONF[c, s])) < 1e-15
    rep = {"FR": ("0.004615", "0.004580", "9.2694"), "TR": ("0.004606", "0.004559", "9.2683"),
           "TC": ("0.004613", "0.004562", "9.2725"), "SC": ("0.004584", "0.004546", "9.2678")}
    for c, (r1, r2, r3) in rep.items():
        check("Table 8", f"{c}: C4 test error", mean(mean_err(TEST[c, s]) for s in SEEDS), ".6f", r1)
        check("Table 8", f"{c}: C4 confirmation error", mean(mean_err(CONF[c, s]) for s in SEEDS), ".6f", r2)
        check("Table 8", f"{c}: WikiText-2 PPL (original extraction)", mean(float(sa[c, s]["ppl"]) for s in SEEDS), ".4f", r3)
    check("Table 8", "unquantized (BF16) PPL", read("domain_validation")["bf16"]["ppl"], ".4f", "9.2371")
    red = [-rel(mean_err(TEST["SC", s]), mean_err(TEST["FR", s])) for s in SEEDS]
    check("Sec 6.1", "SC vs FR reduction per seed", red, lambda v: ", ".join(pct(x, 2, False) for x in v),
          "0.67%, 0.89%, 0.49%")
    check("Sec 6.1", "SC vs FR mean reduction", mean(red), P(2, False), "0.68%")
    check("Sec 6.1", "sample SD over seeds (percentage points)", 100 * sd(red), ".2f", "0.20")
    wins = [sum(TEST["SC", s][u] < TEST["FR", s][u] for u in UNITS) for s in SEEDS]
    check("Sec 6.1", "experts with lower error per seed (of 240)", wins, lambda v: ", ".join(map(str, v)), "229, 234, 227")
    lay = [mean(-rel(layer_mean(TEST["SC", s], L), layer_mean(TEST["FR", s], L)) for s in SEEDS) for L in LAYERS]
    check("Figure 2", "layer mean reductions (1, 8, 16, 23)", lay, lambda v: ", ".join(pct(x, 2, False) for x in v),
          "0.52%, 0.71%, 0.56%, 0.90%")
    p95 = {c: mean(quantile(list(TEST[c, s].values()), 0.95) for s in SEEDS) for c in ("FR", "SC")}
    check("Sec 6.1", "95th percentile of expert error, FR", p95["FR"], ".6f", "0.006216")
    check("Sec 6.1", "95th percentile of expert error, SC", p95["SC"], ".6f", "0.006168")
    check("Sec 6.1", "SC vs FR confirmation reduction", -paired(CONF, "SC", "FR"), P(2, False), "0.73%")
    check("Sec 6.1", "SC vs TR test reduction", -paired(TEST, "SC", "TR"), P(2, False), "0.47%")
    check("Sec 6.1", "SC vs TR confirmation reduction", -paired(CONF, "SC", "TR"), P(2, False), "0.28%")
    rule = read("sc_selection")["decision_rule"]
    sup = all(r > 0 for r in red) and sum(x > 0 for x in lay) >= 3 and mean(red) >= 0.005 and \
        -paired(CONF, "SC", "FR") > 0
    print("  Prespecified rule (SUPPORTED):", rule["SUPPORTED"])
    check("Sec 6.1", "SC vs FR meets the prespecified reconstruction criteria", sup, str, "True")
    dppl = [float(sa["SC", s]["ppl"]) - float(sa["FR", s]["ppl"]) for s in SEEDS]
    check("Sec 6.3", "original-cache PPL difference SC - FR per seed", dppl, lambda v: ", ".join(f"{x:+.4f}" for x in v),
          "+0.0082, -0.0103, -0.0026")


def loss_alignment():
    section("Section 6.2  Fixed-input expert and MoE output error, allocation seed 0")
    ex = {(r["method"], int(r["layer"]), int(r["expert"])): r for r in table("loss_alignment_experts")}

    def metric(c, f):
        return f([ex[c, L, e] for L, e in UNITS])
    pseq = {c: metric(c, lambda rs: mean(float(r["P_seq"]) for r in rs)) for c in ("FR", "SC", "FC")}
    b0 = {c: metric(c, lambda rs: mean(float(r["out_num"]) / float(r["out_den"]) for r in rs)) for c in ("FR", "SC", "FC")}
    b0p = {c: metric(c, lambda rs: math.fsum(float(r["out_num"]) for r in rs) / math.fsum(float(r["out_den"]) for r in rs))
           for c in ("FR", "SC", "FC")}
    lay = {(r["method"], r["precision"], int(r["layer"])): r for r in table("loss_alignment_layers")}
    b2 = {c: math.fsum(float(lay[c, "fp32", L]["D_sum"]) for L in LAYERS) /
          math.fsum(float(lay[c, "fp32", L]["M_sum"]) for L in LAYERS) for c in ("FR", "SC", "FC")}
    check("Sec 6.2", "SC vs FR projection error on the 32 WikiText-2 windows", rel(pseq["SC"], pseq["FR"]), P(2), "-0.51%")
    check("Sec 6.2", "SC vs FR mean nonlinear expert output error", rel(b0["SC"], b0["FR"]), P(2), "-0.50%")
    check("Sec 6.2", "SC vs FR router-weighted MoE output error", rel(b2["SC"], b2["FR"]), P(2), "-0.68%")
    check("Sec 6.2", "SC vs FR expert output error pooled before routing", rel(b0p["SC"], b0p["FR"]), P(2), "+0.01%")
    den = {(L, e): float(ex["FR", L, e]["out_den"]) for L, e in UNITS}
    top = max(den, key=den.get)
    check("Sec 6.2", f"largest share of expert output energy (layer {top[0]}, expert {top[1]})",
          den[top] / math.fsum(den.values()), P(0, False), "14%")
    check("Sec 6.2", "that expert is in layer 23", top[0] == 23, str, "True")
    bf = {r["precision"]: 0 for r in table("loss_alignment_layers")}
    assert all(float(r["D_sum"]) == 0 for r in table("loss_alignment_layers") if r["method"] == "BF16"), bf
    print("  BF16 control: every error numerator is exactly zero with the original weights.")
    if not QUICK:
        win = defaultdict(lambda: [0.0, 0.0])
        for r in table("loss_alignment_windows"):
            w = win[r["method"], int(r["window"])]
            w[0] += float(r["D"])
            w[1] += float(r["M"])
        n = 32
        A = [win["SC", w] for w in range(n)]
        B = [win["FR", w] for w in range(n)]
        g = O.Generator(0)
        ix = g.integers(n, 10000 * n)
        stat = []
        for b in range(10000):
            idx = ix[b * n:(b + 1) * n]
            a = math.fsum(A[i][0] for i in idx) / math.fsum(A[i][1] for i in idx)
            c = math.fsum(B[i][0] for i in idx) / math.fsum(B[i][1] for i in idx)
            stat.append(a / c - 1)
        check("Sec 6.2", "paired window bootstrap 95% interval (10,000 resamples)",
              (quantile(stat, 0.025), quantile(stat, 0.975)), lambda v: f"[{100 * v[0]:.2f}, {100 * v[1]:.2f}]%",
              "[-1.03, -0.32]%")


def grouping():
    section("Section 6.3  Robustness to calibration batching (Figure 3)")
    fc = {(r["method"], int(r["seed"]), int(r["grouping"])): float(r["ppl"]) for r in table("grouping_fc")}
    dfc = {s: [fc["FC", s, g] - fc["FR", s, g] for g in GROUPINGS] for s in SEEDS}
    print("  Coverage study: union of FR and Full Coverage-LP per seed, 5 batch groupings")
    fig3 = lambda v: ",".join(f"{1e3 * x:.3f}".replace("0.", ".", 1) if abs(x) < 1e-3 else f"{1e3 * x:.3f}"
                              for x in v)
    rep_fc = ("-4.069,7.601,-5.889,-8.394,1.091", "-.527,-3.677,2.961,8.505,-3.826", "9.934,.696,-13.549,-5.041,-4.531")
    for s in SEEDS:
        check("Figure 3", f"FC - FR PPL (1e-3), seed {s}, groupings 20261111-15", dfc[s], fig3, rep_fc[s])
    allfc = [x for s in SEEDS for x in dfc[s]]
    check("Sec 6.3", "FC: pairs with higher PPL than FR", sum(x > 0 for x in allfc), lambda v: f"{v} of 15", "6 of 15")
    check("Sec 6.3", "FC: mean paired PPL difference", mean(mean(dfc[s]) for s in SEEDS), "+.5f", "-0.00125")
    check("Sec 6.3", "FC: pooled within-seed SD W", pooled_within_sd(dfc), ".5f", "0.00687")
    if not QUICK:
        ci = hierarchical_bootstrap(dfc)
        check("Sec 6.3", "FC: 95% hierarchical bootstrap interval", ci,
              lambda v: f"[{v[0]:.5f}, {v[1]:.5f}]", "[-0.00478, 0.00216]",
              note=f"upper bound is {ci[1]:.10f}, identical to the original NumPy output; the report rounds it up")

    g = {(r["method"], int(r["seed"]), int(r["grouping"])): r for r in table("grouping_sc")}
    unions = read("grouping_sc_unions")
    for s in SEEDS:
        assert unions[str(s)] == sorted(set().union(*(SEL[f"{c}_{s}"] for c in ("FR", "TR", "TC", "SC"))))
    print("\n  SC study: union of FR, TR, TC and SC per seed (sizes "
          + ", ".join(str(len(unions[str(s)])) for s in SEEDS) + "), 5 batch groupings; FR runs differ from the FC study")
    rec = {s: [-rel(float(g["SC", s, x]["test_error"]), float(g["FR", s, x]["test_error"])) for x in GROUPINGS] for s in SEEDS}
    dsc = {s: [float(g["SC", s, x]["ppl"]) - float(g["FR", s, x]["ppl"]) for x in GROUPINGS] for s in SEEDS}
    rep_sc = ("4.472,-8.356,-2.617,.698,-3.309", "-11.624,-9.504,-2.856,-4.602,-4.319", ".380,-13.092,.448,-6.673,-1.075")
    for s in SEEDS:
        check("Figure 3", f"SC - FR PPL (1e-3), seed {s}, groupings 20261111-15", dsc[s], fig3, rep_sc[s])
    allr = [x for s in SEEDS for x in rec[s]]
    check("Sec 6.3", "SC: pairs with lower reconstruction error", sum(x > 0 for x in allr), lambda v: f"{v}/15", "15/15")
    check("Sec 6.3", "SC: mean reconstruction reduction", mean(mean(rec[s]) for s in SEEDS), P(3, False), "0.686%")
    check("Sec 6.3", "SC: pooled within-seed SD of the reduction (pp)", 100 * pooled_within_sd(rec), ".3f", "0.005")
    alld = [x for s in SEEDS for x in dsc[s]]
    M, W = mean(mean(dsc[s]) for s in SEEDS), pooled_within_sd(dsc)
    check("Sec 6.3", "SC: pairs with lower PPL", sum(x < 0 for x in alld), "d", "11")
    check("Sec 6.3", "SC: mean paired PPL difference", M, "+.4f", "-0.0041")
    check("Sec 6.3", "SC: pooled within-seed SD W", W, ".4f", "0.0049")
    if not QUICK:
        check("Sec 6.3", "SC: 95% hierarchical interval, reconstruction reduction", hierarchical_bootstrap(rec),
              lambda v: f"{100 * v[0]:.3f}-{100 * v[1]:.3f}%", "0.504-0.888%")
        check("Sec 6.3", "SC: 95% hierarchical interval, PPL difference", hierarchical_bootstrap(dsc),
              lambda v: f"[{v[0]:.4f}, {v[1]:.4f}]", "[-0.0072, -0.0011]")
    check("Sec 6.3", "W exceeds |mean|, so no PPL claim is made", W > abs(M), str, "True")
    rep = g["SC_repeat", 0, 20261111]
    orig = g["SC", 0, 20261111]
    same = all(rep[k] == orig[k] for k in ("test_error", "mean_nll", "ppl", "weights_sha256_16"))
    check("Sec 6.3", "repeated SC s0 G20261111 run reproduces weights, error and PPL", same, str, "True")
    dtr = {s: [float(g["SC", s, x]["ppl"]) - float(g["TR", s, x]["ppl"]) for x in GROUPINGS] for s in SEEDS}
    check("Sec 8.3", "SC minus TR PPL, grouping average", mean(mean(dtr[s]) for s in SEEDS), "+.4f", "-0.0001")


# ====================================================================== Section 7
def domain():
    section("Section 7.1  Calibration domain: C4 vs WikiText-2 training text (Figure 4, Table 9)")
    rows = {(r["source"], r["strategy"], r["extraction"]): r for r in table("domain_configs")}
    val = read("domain_validation")
    G = ("G20261111", "G20261112", "G20261113")
    wt = val["wikitext_train"]
    check("Sec 7.1", "complete 512-token WikiText-2 training windows", wt["n_complete_windows"], ",", "4,918")
    lk = wt["leakage"]["vs_frozen_test_windows"]
    check("Sec 7.1", "test windows / test 32-token segments found in the pool",
          (lk["exact_window_matches"], lk["test_ngrams_in_pool"]), lambda v: f"{v[0]} / {v[1]}", "0 / 0")
    check("Figure 4", "BF16 reference NLL (nats/token)", val["bf16"]["mean_nll"], ".6f", "2.223227")
    for (src, m), r in zip([("C4", "FR"), ("C4", "SC"), ("WT", "FR"), ("WT", "SC")], ("3.9154", "3.6817", "2.9905", "3.0417")):
        check("Figure 4", f"{src}-{m}: NLL above BF16 (1e-3), mean of 3 groupings",
              1e3 * mean(float(rows[src, m, g]["nll_minus_bf16"]) for g in G), ".4f", r)

    def eff(a, b, key, relative=False):
        out = []
        for g in G:
            x, y = float(rows[a + (g,)][key]), float(rows[b + (g,)][key])
            out.append(x / y - 1 if relative else x - y)
        return out
    fr = eff(("WT", "FR"), ("C4", "FR"), "mean_nll")
    check("Sec 7.1", "Random: WikiText-2 minus C4 NLL per grouping", fr, lambda v: ", ".join(f"{x:+.6f}" for x in v),
          "-0.000822, -0.000733, -0.001219")
    check("Sec 7.1", "Random: source effect on NLL, mean", mean(fr), "+.6f", "-0.000925")
    sc = eff(("WT", "SC"), ("C4", "SC"), "mean_nll")
    check("Sec 7.1", "SC: source effect on NLL, mean", mean(sc), "+.6f", "-0.000640")
    check("Sec 7.1", "SC: all three source differences negative", all(x < 0 for x in sc), str, "True")
    c4 = eff(("C4", "SC"), ("C4", "FR"), "mean_nll")
    w2 = eff(("WT", "SC"), ("WT", "FR"), "mean_nll")
    check("Sec 7.1", "C4: SC minus FR NLL, mean", mean(c4), "+.6f", "-0.000234")
    check("Sec 7.1", "WikiText-2: SC minus FR NLL, mean", mean(w2), "+.6f", "+0.000051")
    check("Sec 7.1", "both within-source differences change sign across groupings",
          min(c4) < 0 < max(c4) and min(w2) < 0 < max(w2), str, "True")
    b2 = eff(("WT", "FR"), ("C4", "FR"), "B2", True)
    rc = eff(("WT", "FR"), ("C4", "FR"), "recon_c4", True)
    check("Sec 7.1", "Random: WikiText-2 routed output error vs C4 calibration", mean(b2), P(2), "-19.23%")
    check("Sec 7.1", "Random: held-out C4 projection error vs C4 calibration", mean(rc), P(2), "+15.39%")
    check("Sec 7.1", "direction consistent across the three groupings (both metrics)",
          all(x < 0 for x in b2) and all(x > 0 for x in rc), str, "True")
    rep = {("C4", "FR"): ("0.004609", "0.014198"), ("C4", "SC"): ("0.004579", "0.014100"),
           ("WT", "FR"): ("0.005319", "0.011468"), ("WT", "SC"): ("0.005288", "0.011428")}
    for (src, m), (r1, r2) in rep.items():
        check("Table 9", f"{src}-{m}: C4 test error", mean(float(rows[src, m, g]["recon_c4"]) for g in G), ".6f", r1)
        check("Table 9", f"{src}-{m}: WikiText-2 routed output error", mean(float(rows[src, m, g]["B2"]) for g in G),
              ".6f", r2)
    check("Sec 7.1", "configurations (original extraction + 3 groupings, 4 cells)", len(rows), "d", "16")
    bad = [k for k, v in val["installation"].items() if not v["install_ok"]]
    check("Sec 7.1", "configurations exceeding the installation tolerance", bad, lambda v: ", ".join(v) or "none", None)
    f = val["installation"][bad[0]]["failed_expert_checks"][0] if bad else None
    if f:
        tol = f["weight_rounding_only_rel"] + 1.5 * f["bf16_compute_noise_rel"]
        check("Sec 7.1", f"flagged check: layer {f['layer']} expert {f['expert']}, observed vs tolerance",
              (f["installed_vs_e3_rel"], tol), lambda v: f"{v[0]:.5f} vs {v[1]:.5f}", "0.00557 vs 0.00510")
        check("Sec 7.1", "flagged run: installed weights equal the BF16 cast", f["installed_equals_bf16_of_e3_wq"], str, "True")
    check("Sec 7.1", "the Random source comparison does not use the flagged run",
          not any(k.startswith("WT_FR") or k.startswith("C4_FR") for k in bad), str, "True")


def cost(fr64):
    section("Section 7.2  Selection cost and budget extrapolation")
    c = read("cost")
    check("Sec 7.2", "shared activation cache (s)", c["activation_cache_s"], ".0f", "386", "recorded")
    sa = c["raw"]["sc_stage_a"]["0"]
    print("  Per-configuration costs below are from the seed-0 SC run with the original extraction:")
    check("Sec 7.2", "Hessian replay per configuration (s)", sa["hessian_s"], ".0f", "30", "recorded")
    check("Sec 7.2", "GPTQ per configuration (s)", sa["gptq_s"], ".0f", "211", "recorded")
    check("Sec 7.2", "PPL evaluation per configuration (s)", sa["eval_s"], ".0f", "23", "recorded")
    g = [r for r in table("grouping_sc") if not r["method"].endswith("repeat")]
    print("  (means over the 60 grouped SC-study runs: Hessian %.0f s, GPTQ %.0f s, PPL %.0f s)" % tuple(
        mean(float(r[k]) for r in g) for k in ("hessian_s", "gptq_s", "eval_s")))
    check("Table 10", "routing profile of the 2,000-sequence pool (s, forward-cost estimate)", c["routing_profile_s"],
          ".0f", "357", "recorded")
    lp = [float(r["selection_s"]) for r in table("allocation_runs") if r["study"] == "counts" and r["method"] == "coverage_lp"]
    check("Table 10", "Coverage-LP selection (s, mean of the three B = 128 runs)", mean(lp), ".1f", "1.2", "recorded")
    sk = math.fsum(c["sketch_s"].values())
    check("Table 10", "SC sketch pass (s, 4 layers)", sk, ".0f", "617", "recorded")
    sel = list(c["sc_selection_s"].values())
    check("Table 10", "SC selection (s, range over seeds)", (min(sel), max(sel)),
          lambda v: f"{v[0]:.0f}-{v[1]:.0f} s", "14-15 s", "recorded")
    check("Sec 7.2", "SC sketch storage (GB)", c["sketch_disk_gb"], ".1f", "8.0", "recorded")
    check("Sec 7.2", "SC peak GPU memory during selection (GB)", max(c["sc_selection_peak_gpu_gb"].values()), ".1f", "16.0",
          "recorded")
    check("Sec 7.2", "full-dimensional diagnostic reference (GB)", c["full_dim_reference_disk_gb"], ".1f", "5.9", "recorded")
    check("Sec 7.2", "first SC selection over a uniform draw (s) = sketch + mean selection", sk + mean(sel), ".0f", "632")
    fr128 = mean(mean_err(TEST["FR", s]) for s in SEEDS)
    scm = mean(mean_err(TEST["SC", s]) for s in SEEDS)
    check("Sec 7.2", "Full Random error at B = 64 (measured)", fr64, ".6f", "0.004816")
    check("Sec 7.2", "Full Random error at B = 128 (measured)", fr128, ".6f", "0.004615")
    b = 2 ** (6 + (scm - fr64) / (fr128 - fr64))
    print("  Extrapolation (estimate, not a measurement): error linear in log2 B through the two FR points.")
    check("Sec 7.2", "random budget matching SC's error (extrapolated)", b, ".0f", "143", "extrapolated")
    check("Sec 7.2", "implied budget increase (extrapolated)", b / 128 - 1, P(0, False), "12%", "extrapolated")
    check("Sec 7.2", "extra random sequences (extrapolated)", b - 128, ".0f", "15", "extrapolated")


# ====================================================================== Section 8
def hessian_order():
    section("Section 8.2  FP32 Hessian accumulation-order control (allocation seed 0)")
    r = {(x["method"], x["order"]): x for x in table("hessian_order")}
    orders = [str(o) for o in range(20261121, 20261126)]
    d = [float(r["FC", o]["ppl"]) - float(r["FR", o]["ppl"]) for o in orders]
    print("  PPL(FC) - PPL(FR) for five accumulation orders:", ", ".join(f"{x:+.6f}" for x in d))
    print(f"  original order: {float(r['FC', 'OO']['ppl']) - float(r['FR', 'OO']['ppl']):+.6f}")
    check("Sec 8.2", "SD of the FC - FR PPL gap over five orders", sd(d), ".5f", "0.00287")
    check("Sec 8.2", "all five gaps positive", all(x > 0 for x in d), str, "True")
    rp = r["FR_repeat", "20261121"]
    check("Sec 8.2", "repeat of FR order 20261121 reproduces the PPL exactly",
          rp["ppl"] == r["FR", "20261121"]["ppl"], str, None)
    ch = max(abs(rel(float(r[m, o]["test_error"]), float(r[m, "OO"]["test_error"]))) for m in ("FR", "FC") for o in orders)
    check("Sec 8.2", "largest change in mean reconstruction error across orders", ch, ".1e", None)


# ====================================================================== summary
def summary():
    section("Comparison with the values printed in the report")
    w = max(len(c[1]) for c in CHECKS)
    bad = notes = 0
    for where, what, shown, reported, status, kind, note in CHECKS:
        bad += status == "DIFF"
        notes += status == "note"
        tag = "" if kind == "computed" else f" ({kind})"
        print(f"  {status:<4} {where:<9} {what:<{w}}  reproduced {shown:<26} report {reported}{tag}")
        if note:
            print(f"  {'':<4} {'':<9} note: {note}")
    n = len(CHECKS)
    print(f"\n{n - bad - notes} of {n} reported values reproduced exactly at the report's precision"
          + (f"; {notes} {'differs' if notes == 1 else 'differ'} only in the report's rounding (see notes)" if notes else "")
          + (f"; {bad} DIFFER." if bad else "."))
    if QUICK:
        print("Bootstrap intervals were skipped (--quick).")
    return bad


def main():
    design_and_measurement()
    damping()
    benefit_prediction()
    initial_allocation()
    typicality()
    fr64 = mean(mean_err(expert_errors(table("low_budget_experts"), ("B", "method", "seed"))["64", "FR", str(s)])
                for s in SEEDS)
    aggregate_constraint()
    exposure_diversity()
    sc_mismatch()
    sc_results()
    loss_alignment()
    grouping()
    domain()
    cost(fr64)
    hessian_order()
    return 1 if summary() else 0


if __name__ == "__main__":
    sys.exit(main())
