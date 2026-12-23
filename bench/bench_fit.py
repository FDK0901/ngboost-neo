"""Time ngboost_neo against the Python reference on synthetic regression data.

    PYTHONPATH=python tools/refenv/.venv/bin/python bench/bench_fit.py --n 100000 --p 20
"""
import argparse
import time

import numpy as np


def make(n, p, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, p)
    y = X[:, 0] * 2 + np.sin(X[:, 1] * 3) + (0.5 + np.abs(X[:, 2])) * rng.randn(n)
    return X, y


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return time.perf_counter() - t, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--p", type=int, default=20)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--minibatch", type=float, default=1.0)
    ap.add_argument("--no-reference", action="store_true")
    ap.add_argument("--jobs", type=str, default="1,all")
    ap.add_argument("--methods", type=str, default="exact,hist")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--breakdown", action="store_true", help="print seconds per phase of the loop")
    args = ap.parse_args()

    X, y = make(args.n, args.p)
    kw = dict(n_estimators=args.iters, verbose=False, random_state=0, minibatch_frac=args.minibatch)
    print(f"n={args.n} p={args.p} iterations={args.iters} minibatch_frac={args.minibatch}")

    ref_model = None
    if not args.no_reference:
        import ngboost

        t, ref_model = timed(lambda: ngboost.NGBRegressor(**kw).fit(X, y))
        print(f"  reference (Python)          fit {t:8.2f} s")
        tp, _ = timed(lambda: ref_model.predict(X))
        print(f"  reference (Python)      predict {tp:8.2f} s")

    import ngboost_neo

    Xt, yt = make(min(args.n, 200_000), args.p, seed=1)

    def nll(model):
        return float(-model.pred_dist(Xt).logpdf(yt).mean())

    if ref_model is not None:
        print(f"  reference held-out NLL {nll(ref_model):.4f}")
    for method in args.methods.split(","):
        for jobs in args.jobs.split(","):
            n_jobs = None if jobs == "all" else int(jobs)
            t, neo = timed(
                lambda: ngboost_neo.NGBRegressor(n_jobs=n_jobs, tree_method=method, device=args.device, **kw).fit(X, y)
            )
            tp, pred = timed(lambda: neo.predict(X))
            same = ""
            if ref_model is not None and method == "exact":
                same = "  identical to reference: %s" % (ref_model.predict(X).tobytes() == pred.tobytes())
            print(
                f"  ngboost_neo {method:5s} {args.device} n_jobs={jobs:>3s}  fit {t:8.2f} s  predict {tp:6.2f} s"
                f"  held-out NLL {nll(neo):.4f}{same}"
            )
            if args.breakdown:
                parts = neo._state().report["seconds"]
                print("      " + "  ".join(f"{k} {v:.2f}s" for k, v in parts.items()))


if __name__ == "__main__":
    main()
