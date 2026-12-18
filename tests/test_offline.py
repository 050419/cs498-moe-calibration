"""The stdlib statistics behind reproduce.py agree with NumPy / SciPy, and reproduce.py matches the report."""
import os
import random
import subprocess
import sys

import numpy as np
import pytest

from moe_calib import offline as O

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize("seed", [0, 1, 20261120, [5, 1], 2 ** 40 + 3])
def test_generator_matches_numpy(seed):
    ours, ref = O.Generator(seed), np.random.default_rng(seed)
    for high in (3, 32, 240, 2 ** 31 + 5):
        assert ours.integers(high, 500) == ref.integers(0, high, 500).tolist()


def test_quantile_median_and_correlations():
    rng = random.Random(0)
    for n in (1, 2, 5, 25, 101):
        x = [rng.gauss(0, 1) for _ in range(n)]
        for q in (0.0, 0.025, 0.2, 0.5, 0.95, 0.975, 1.0):
            assert O.quantile(x, q) == pytest.approx(float(np.quantile(x, q)), abs=1e-15)
        assert O.median(x) == pytest.approx(float(np.median(x)), abs=1e-15)
        if n > 1:
            assert O.sd(x) == pytest.approx(float(np.std(x, ddof=1)), rel=1e-12)
    a, b = [rng.random() for _ in range(50)], [rng.random() for _ in range(50)]
    b[3] = b[7]
    from scipy.stats import spearmanr
    assert O.spearman(a, b) == pytest.approx(spearmanr(a, b)[0], abs=1e-12)
    assert O.pearson(a, b) == pytest.approx(float(np.corrcoef(a, b)[0, 1]), abs=1e-12)


def test_lstsq_matches_numpy():
    rng = np.random.default_rng(3)
    X, y = rng.normal(size=(200, 9)), rng.normal(size=200)
    beta = O.lstsq(X.tolist(), y.tolist())
    assert np.allclose(beta, np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-12)


def test_reproduce_runs_stdlib_only():
    """`python3 -I -S reproduce.py --quick` needs nothing outside the standard library and matches the report."""
    r = subprocess.run([sys.executable, "-I", "-S", os.path.join(ROOT, "reproduce.py"), "--quick"],
                       capture_output=True, text=True, cwd="/")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "reported values reproduced exactly" in r.stdout and "DIFF" not in r.stdout


def test_reproduce_full_matches_all_reported_values():
    """The full offline reproduction, bootstrap intervals included, matches every value printed in the report."""
    r = subprocess.run([sys.executable, "-I", "-S", os.path.join(ROOT, "reproduce.py")],
                       capture_output=True, text=True, cwd="/")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "DIFF" not in r.stdout
    line = [x for x in r.stdout.splitlines() if "reported values reproduced exactly" in x][-1]
    n, _, total = line.split()[:3]
    assert n == total and int(total) >= 234, line
