"""Offline analysis of the recorded CS 498 measurements. Only Python 3 is required."""

import csv
import json
import random
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean, variance

DATA = Path(__file__).resolve().parent / "results"
SEEDS = range(3)


def table(name):
    with (DATA / (name + ".csv")).open() as handle:
        return list(csv.DictReader(handle))


def read(name):
    return json.loads((DATA / (name + ".json")).read_text())


def check_routing():
    """Compute mean layerwise L1 distances, then recover the matched random sets."""
    rows = [list(map(int, row.values())) for row in table("routing")]
    assert len(rows) == 2000 and all(len(row) == 240 for row in rows)
    assert all(
        sum(row[j : j + 60]) == 512 * 4 for row in rows for j in range(0, 240, 60)
    )
    totals = list(map(sum, zip(*rows)))

    # Every layer has 2048 assignments. A common denominator preserves L1 ranks.
    def distance(i):
        return sum(abs(len(rows) * x - y) for x, y in zip(rows[i], totals))

    ids = list(range(len(rows)))
    typical = set(sorted(ids, key=distance)[:1000])
    half = set(random.Random(20261106).sample(ids, 1000))
    sets = read("selections")
    assert all(
        len(x) == len(set(x)) == 128 and min(x) >= 0 and max(x) < 2000
        for x in sets.values()
    )
    for seed in SEEDS:
        warm = random.Random(seed).sample(sorted(typical & half), 32)
        for method in ("FR", "FC", "TR", "TC", "HR", "HC", "SC"):
            chosen = sets[f"{method}_{seed}"]
            assert chosen[:32] == warm
            if method.startswith("T"):
                assert set(chosen) <= typical
            if method.startswith("H"):
                assert set(chosen) <= half
        other = [i for i in ids if i not in warm]
        assert sets[f"FR_{seed}"] == warm + random.Random(seed).sample(other, 96)
    print(
        f"Routing: {len(typical & half)} eligible warm-start rows. All three random sets reproduced."
    )


def main():
    check_routing()
    study = read("study")
    mse = study["loso_mse"]
    print(f"Recorded LOSO MSE: M4 vs M1 {mse['M4'] / mse['M1'] - 1:+.1%}")
    data = defaultdict(dict)
    for r in table("experts"):
        key = r["method"], int(r["seed"])
        unit = int(r["layer"]), int(r["expert"])
        assert unit not in data[key]
        data[key][unit] = float(r["error"])
    units = {(l, e) for l in (1, 8, 16, 23) for e in range(60)}
    assert len(data) == 39 and all(set(d) == units for d in data.values())

    def err(method, seed):
        return mean(data[method, seed].values())

    def delta(method, ref):
        return mean(err(method, s) / err(ref, s) - 1 for s in SEEDS)

    print("\nExpert reconstruction, paired relative changes (lower is better)")
    for method in [
        "coverage",
        "coverage_lp",
        "global_exposure",
        "layer_budget",
        "layer_aware",
    ]:
        print(f"  {method:18} vs random {delta(method, 'random'):+.2%}")
    for method, ref in [
        ("FC", "FR"),
        ("TC", "TR"),
        ("HC", "HR"),
        ("TC", "FC"),
        ("SC", "FR"),
    ]:
        print(f"  {method} vs {ref} {delta(method, ref):+.2%}")
    wins = [sum(data["SC", s][u] < data["FR", s][u] for u in units) for s in SEEDS]
    print("  Experts improved by SC out of 240:", wins)
    assert wins == [229, 234, 227]
    local = table("output")

    def b2(method):
        rows = [r for r in local if r["method"] == method]
        return sum(float(r["D_sum"]) for r in rows) / sum(
            float(r["M_sum"]) for r in rows
        )

    print(f"Fixed-input MoE output (seed 0): SC vs FR {b2('SC') / b2('FR') - 1:+.2%}")
    ppl = {
        (r["method"], int(r["seed"]), int(r["grouping"])): float(r["ppl"])
        for r in table("groupings")
    }
    assert len(ppl) == 30
    gaps = [
        [ppl["FC", s, g] - ppl["FR", s, g] for g in range(20261111, 20261116)]
        for s in SEEDS
    ]
    avg = mean(map(mean, gaps))
    sd = sqrt(mean(map(variance, gaps)))
    print(
        f"Paired PPL (FC - FR): mean {avg:+.5f}, pooled within-seed SD {sd:.5f}, "
        f"FC worse {sum(x > 0 for row in gaps for x in row)}/15"
    )
    assert round(sd, 5) == 0.00687
    domain = table("domain")
    assert len(domain) == 12

    def metric(source, method, key):
        return [
            float(r[key])
            for r in sorted(domain, key=lambda r: r["extraction"])
            if (r["source"], r["strategy"]) == (source, method)
        ]

    print("\nDomain comparison (seed 0, three groupings)")
    for src in ["C4", "WT"]:
        for method in ["FR", "SC"]:
            print(
                f"  {src} {method} NLL minus BF16 {mean(metric(src, method, 'nll_minus_bf16')):+.5f}"
            )
    print(
        "  Random WT vs C4, pooled MoE error "
        f"{mean(a / b - 1 for a, b in zip(metric('WT', 'FR', 'B2'), metric('C4', 'FR', 'B2'))):+.2%}"
    )
    cost = study["cost"]
    print(
        f"Recorded routing {cost['routing_profile_s']:.0f}s, SC sketch + mean selection "
        f"{sum(cost['sketch_s'].values()) + mean(cost['selection_s'].values()):.1f}s, "
        f"sketch storage {cost['sketch_disk_gb']:.2f} GB"
    )


if __name__ == "__main__":
    main()
