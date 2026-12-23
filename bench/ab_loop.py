"""Seconds inside the boosting loop, CPU and device runs interleaved so that
other load on the machine hits both alike.  python bench/ab_loop.py cuda"""
import sys

import numpy as np

import ngboost_neo

device, n, p, iters = sys.argv[1], *(int(a) for a in (sys.argv[2:] or [1_000_000, 10, 5]))
rng = np.random.RandomState(0)
X = rng.randn(n, p)
y = X[:, 0] + (0.5 + np.abs(X[:, 1])) * rng.randn(n)
t = {"cpu": [], device: []}
for _ in range(4):
    for d in t:
        m = ngboost_neo.NGBRegressor(n_estimators=iters, verbose=False, tree_method="hist", device=d).fit(X, y)
        s = m._state().report["seconds"]
        t[d].append((sum(s.values()), s["trees"], s["line_search"]))
for d, v in t.items():
    print(f"{n}x{p} {d:5s} loop min {min(v)[0]:.2f} median {np.median([a[0] for a in v]):.2f}  (best: trees {min(v)[1]:.2f}, line search {min(v)[2]:.2f})")
