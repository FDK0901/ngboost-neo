"""Fit-time grid: n in {1e4, 1e5, 1e6} x p in {10, 100}, for every engine this
build and machine has. Prints one Markdown table row per configuration.

    PYTHONPATH=python python bench/bench_matrix.py [--devices cpu,mlx] [--reference]
"""
import argparse
import os
import platform
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")


def make(n, p, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, p)
    y = X[:, 0] * 2 + np.sin(X[:, 1] * 3) + (0.5 + np.abs(X[:, 2])) * rng.randn(n)
    return X, y


def timed(fn, repeat=1):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--devices", default="cpu")
    ap.add_argument("--reference", action="store_true", help="also time the Python reference (n <= 1e5)")
    ap.add_argument("--exact-max-n", type=int, default=100_000)
    ap.add_argument("--sizes", default="10000,100000,1000000")
    ap.add_argument("--features", default="10,100")
    args = ap.parse_args()

    import ngboost_neo
    from ngboost_neo import _core

    devices = [d for d in args.devices.split(",") if not _core.device_info(d)["problem"]]
    print(f"machine: {platform.node()} {platform.machine()}, {os.cpu_count()} threads; {args.iters} iterations; "
          f"Normal / LogScore; seconds (best of 2 for runs under 5 s)")
    header = ["n", "p"] + (["reference"] if args.reference else []) + ["exact 1 thread", "exact all threads"] + [f"hist {d}" for d in devices]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    kw = dict(n_estimators=args.iters, verbose=False, random_state=0)
    for n in [int(s) for s in args.sizes.split(",")]:
        for p in [int(s) for s in args.features.split(",")]:
            X, y = make(n, p)
            row = [f"{n:,}", str(p)]

            def run(factory):
                t = timed(lambda: factory().fit(X, y))
                if t < 5:
                    t = min(t, timed(lambda: factory().fit(X, y)))
                return f"{t:.2f}"

            if args.reference:
                if n <= 100_000:
                    import ngboost

                    row.append(run(lambda: ngboost.NGBRegressor(**kw)))
                else:
                    row.append("not run")
            if n <= args.exact_max_n:
                row.append(run(lambda: ngboost_neo.NGBRegressor(n_jobs=1, **kw)))
                row.append(run(lambda: ngboost_neo.NGBRegressor(**kw)))
            else:
                row += ["not run", "not run"]
            for d in devices:
                row.append(run(lambda d=d: ngboost_neo.NGBRegressor(tree_method="hist", device=d, **kw)))
            print("| " + " | ".join(row) + " |", flush=True)


if __name__ == "__main__":
    main()
