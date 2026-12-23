"""Spike: do NumPy's elementwise exp/log/pow/... equal the platform libm, bit for bit?

math.* calls the C library directly, so a zero mismatch count means the C++ core can
call the same libm functions and get NumPy's bits on this platform.
"""
import math
import sys

import numpy as np

rng = np.random.RandomState(0)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000


def bits(a):
    return np.asarray(a, dtype=np.float64).view(np.uint64)


def compare(name, npf, mf, x, chunked=True):
    got = npf(x)
    exp = np.array([mf(v) for v in x.tolist()])
    bad = bits(got) != bits(exp)
    bad &= ~(np.isnan(got) & np.isnan(exp))
    # also evaluate through odd strides and small lengths, which can pick other loops
    got2 = npf(x[::3])
    bad2 = (bits(got2) != bits(exp[::3])) & ~(np.isnan(got2) & np.isnan(exp[::3]))
    got3 = np.concatenate([npf(x[i:i + 5]) for i in range(0, 5000, 5)])
    bad3 = (bits(got3) != bits(exp[:5000])) & ~(np.isnan(got3) & np.isnan(exp[:5000]))
    print(f"{name:10s} n={len(x):8d} mismatches: contiguous={int(bad.sum())} strided={int(bad2.sum())} tiny={int(bad3.sum())}")
    if bad.any():
        i = np.flatnonzero(bad)[:3]
        for k in i:
            print("    x=%r numpy=%r libm=%r" % (x[k], got[k], exp[k]))
    return int(bad.sum() + bad2.sum() + bad3.sum())


def safe(f):
    def g(v):
        try:
            return f(v)
        except (OverflowError, ValueError):
            return float("nan")
    return g


total = 0
wide = np.concatenate([rng.uniform(-745, 709, N // 2), rng.randn(N // 4) * 3, rng.uniform(-1, 1, N // 4) * 1e-3])
pos = np.concatenate([np.exp(rng.uniform(-700, 700, N // 2)), rng.uniform(0.5, 1.5, N // 4), rng.uniform(0, 1e-300, N // 4)])
with np.errstate(all="ignore"):
    total += compare("exp", np.exp, safe(math.exp), wide)
    total += compare("log", np.log, safe(math.log), pos)
    total += compare("log1p", np.log1p, safe(math.log1p), np.concatenate([rng.uniform(-0.999, 5, N // 2), rng.randn(N // 2) * 1e-5]))
    total += compare("expm1", np.expm1, safe(math.expm1), np.concatenate([rng.uniform(-40, 40, N // 2), rng.randn(N // 2) * 1e-5]))
    total += compare("sqrt", np.sqrt, safe(math.sqrt), pos)
    total += compare("tanh", np.tanh, safe(math.tanh), rng.uniform(-20, 20, N))
    total += compare("arctan", np.arctan, safe(math.atan), rng.randn(N) * 100)
    total += compare("log2", np.log2, safe(math.log2), pos)
    total += compare("square", lambda a: a ** 2, lambda v: v * v, wide)
    yexp = rng.uniform(-4, 4, N)
    base = np.exp(rng.uniform(-20, 20, N))
    got = np.power(base, yexp)
    exp = np.array([math.pow(a, b) for a, b in zip(base.tolist(), yexp.tolist())])
    bad = int((bits(got) != bits(exp)).sum())
    print(f"{'pow':10s} n={N:8d} mismatches: contiguous={bad}")
    total += bad
    for e in (0.5, 1.5, 3.0, -1.0, 2.5):
        got = base ** e
        exp = np.array([math.pow(a, e) for a in base.tolist()])
        bad = int((bits(got) != bits(exp)).sum())
        print(f"{'x**%g' % e:10s} n={N:8d} mismatches vs libm pow: {bad}")
        total += bad
print("TOTAL MISMATCHES", total)
