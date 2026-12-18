"""Standard-library statistics used by reproduce.py (no NumPy required).

`Generator` reproduces the integer stream of ``numpy.random.default_rng(seed).integers(0, n, size)``
(SeedSequence -> PCG64 -> 32-bit Lemire bounded integers) for ranges below 2**32, which is what the
original bootstrap code used. `quantile` follows NumPy's default ("linear") method. Together they let
the offline script recompute the recorded bootstrap intervals from the stored measurements. The test
suite checks both against NumPy when it is installed.
"""
from __future__ import annotations

import math

M32 = 0xFFFFFFFF
M64 = (1 << 64) - 1
M128 = (1 << 128) - 1
PCG_MULT = (2549297995355413924 << 64) + 4865540595714422341


# ------------------------------------------------------------------ numpy.random.SeedSequence (pool size 4)
def _uint32_words(entropy):
    """numpy's _coerce_to_uint32_array for a non-negative int or a sequence of them."""
    if isinstance(entropy, int):
        entropy = [entropy]
    out = []
    for n in entropy:
        if n < 0:
            raise ValueError("negative entropy")
        if n == 0:
            out.append(0)
        while n > 0:
            out.append(n & M32)
            n >>= 32
    return out


def seed_sequence_state(entropy, n_words64=4):
    INIT_A, MULT_A, INIT_B, MULT_B = 0x43B0D7E5, 0x931E8875, 0x8B51F9DD, 0x58F38DED
    MIX_L, MIX_R = 0xCA01F9DD, 0x4973F715
    words = _uint32_words(entropy)
    hc = [INIT_A]

    def hashmix(v):
        v = (v ^ hc[0]) & M32
        hc[0] = (hc[0] * MULT_A) & M32
        v = (v * hc[0]) & M32
        return v ^ (v >> 16)

    def mix(x, y):
        r = (MIX_L * x - MIX_R * y) & M32
        return r ^ (r >> 16)

    pool = [hashmix(words[i] if i < len(words) else 0) for i in range(4)]
    for s in range(4):
        for d in range(4):
            if s != d:
                pool[d] = mix(pool[d], hashmix(pool[s]))
    for s in range(4, len(words)):
        for d in range(4):
            pool[d] = mix(pool[d], hashmix(words[s]))
    h = INIT_B
    out32 = []
    for i in range(2 * n_words64):
        v = (pool[i % 4] ^ h) & M32
        h = (h * MULT_B) & M32
        v = (v * h) & M32
        out32.append(v ^ (v >> 16))
    return [out32[2 * i] | (out32[2 * i + 1] << 32) for i in range(n_words64)]


# ------------------------------------------------------------------ PCG64 (XSL-RR 128/64) + bounded integers
class Generator:
    """Integer stream of numpy.random.default_rng(seed) (PCG64)."""

    def __init__(self, seed):
        s = seed_sequence_state(seed, 4)
        init_state, init_seq = (s[0] << 64) | s[1], (s[2] << 64) | s[3]
        self.inc = ((init_seq << 1) | 1) & M128
        self.state = 0
        self._step()
        self.state = (self.state + init_state) & M128
        self._step()
        self._buf = None

    def _step(self):
        self.state = (self.state * PCG_MULT + self.inc) & M128

    def next64(self):
        self._step()
        st = self.state
        x = ((st >> 64) ^ st) & M64
        r = st >> 122
        return ((x >> r) | (x << ((64 - r) & 63))) & M64

    def next32(self):
        if self._buf is not None:
            v, self._buf = self._buf, None
            return v
        v = self.next64()
        self._buf = v >> 32
        return v & M32

    def _bounded(self, rng):
        """Lemire's method on 32-bit draws for values in [0, rng]; rng < 2**32 - 1."""
        excl = rng + 1
        m = self.next32() * excl
        left = m & M32
        if left < excl:
            thr = (M32 - rng) % excl
            while left < thr:
                m = self.next32() * excl
                left = m & M32
        return m >> 32

    def integers(self, high, count):
        """`count` draws of default_rng(...).integers(0, high), in C order."""
        if not 1 <= high < M32:
            raise ValueError("range not supported")
        if high == 1:
            return [0] * count
        return [self._bounded(high - 1) for _ in range(count)]


# ------------------------------------------------------------------ descriptive statistics
def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs)


def sd(xs, ddof=1):
    xs = list(xs)
    m = mean(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / (len(xs) - ddof))


def quantile(xs, q):
    """numpy.quantile(xs, q) with the default linear method."""
    a = sorted(xs)
    n = len(a)
    v = (n - 1) * q
    lo = math.floor(v)
    g = v - lo
    lo = min(max(lo, 0), n - 1)
    hi = min(lo + 1, n - 1)
    d = a[hi] - a[lo]
    return a[hi] - d * (1 - g) if g >= 0.5 else a[lo] + d * g


def median(xs):
    return quantile(xs, 0.5)


def ranks(xs):
    """Average ranks (1-based), as scipy.stats.rankdata."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(x, y):
    mx, my = mean(x), mean(y)
    sxy = math.fsum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = math.fsum((a - mx) ** 2 for a in x)
    syy = math.fsum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy)


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def gini(x):
    x = sorted(float(v) for v in x)
    s = math.fsum(x)
    if s == 0:
        return 0.0
    n = len(x)
    return math.fsum((2 * (i + 1) - n - 1) * v for i, v in enumerate(x)) / (n * s)


# ------------------------------------------------------------------ least squares (Householder QR)
def lstsq(X, y):
    """Least-squares coefficients for a full-column-rank design (list of rows)."""
    m, n = len(X), len(X[0])
    A = [list(map(float, col)) for col in zip(*X)]          # column-major copy
    b = list(map(float, y))
    for k in range(n):
        col = A[k]
        norm = math.sqrt(math.fsum(col[i] * col[i] for i in range(k, m)))
        if norm == 0:
            raise ValueError("rank-deficient design")
        alpha = -norm if col[k] >= 0 else norm
        v = [0.0] * m
        v[k] = col[k] - alpha
        for i in range(k + 1, m):
            v[i] = col[i]
        vv = math.fsum(v[i] * v[i] for i in range(k, m))
        for j in range(k, n):
            cj = A[j]
            f = 2 * math.fsum(v[i] * cj[i] for i in range(k, m)) / vv
            for i in range(k, m):
                cj[i] -= f * v[i]
        f = 2 * math.fsum(v[i] * b[i] for i in range(k, m)) / vv
        for i in range(k, m):
            b[i] -= f * v[i]
    beta = [0.0] * n
    for k in range(n - 1, -1, -1):
        beta[k] = (b[k] - math.fsum(A[j][k] * beta[j] for j in range(k + 1, n))) / A[k][k]
    return beta


def dot(row, beta):
    return math.fsum(a * b for a, b in zip(row, beta))
