"""Histogram-mode fit time on the CPU and on a GPU, for several distributions.

    PYTHONPATH=python python bench/bench_device.py --device cuda --n 1000000 --p 20

Prints one line per configuration: seconds on the CPU (all threads), seconds on
the device, and whether the device kept the scores, gradients and line search
(`on_device`) or only built the histograms.
"""
import argparse
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")


def data(n, p, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, p)
    f = X[:, 0] + 0.5 * np.sin(X[:, 1] * 2)
    noise = (0.4 + 0.3 * np.abs(X[:, 2])) * rng.randn(n)
    return X, f, noise, rng


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--p", type=int, default=20)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--device", type=str, default="gpu")
    ap.add_argument("--repeat", type=int, default=2, help="runs per cell; the best is reported")
    ap.add_argument("--only", type=str, default="", help="comma-separated configuration names")
    args = ap.parse_args()

    import ngboost_neo
    import ngboost_neo.distns as D
    import ngboost_neo.scores as S

    X, f, noise, rng = data(args.n, args.p)
    real = 2 * f + noise
    positive = np.exp(0.5 * f + 0.4 * noise)
    censor = np.exp(rng.randn(args.n) * 0.8 + 0.6)
    configs = [
        ("Normal, LogScore", ngboost_neo.NGBRegressor, {}, (X, real)),
        ("Normal, CRPScore", ngboost_neo.NGBRegressor, dict(Score=S.CRPScore), (X, real)),
        ("Normal, LogScore, minibatch 0.5", ngboost_neo.NGBRegressor, dict(minibatch_frac=0.5), (X, real)),
        ("Laplace, LogScore", ngboost_neo.NGBRegressor, dict(Dist=D.Laplace), (X, real)),
        ("T, LogScore", ngboost_neo.NGBRegressor, dict(Dist=D.T), (X, real)),
        ("LogNormal, LogScore", ngboost_neo.NGBRegressor, dict(Dist=D.LogNormal), (X, positive)),
        ("Gamma, LogScore", ngboost_neo.NGBRegressor, dict(Dist=D.Gamma), (X, positive)),
        ("Poisson, LogScore", ngboost_neo.NGBRegressor, dict(Dist=D.Poisson),
         (X, rng.poisson(np.exp(0.6 * f + 1.0)).astype(float))),
        ("Bernoulli", ngboost_neo.NGBClassifier, {}, (X, (f + noise > 0).astype(int))),
        ("5 classes", ngboost_neo.NGBClassifier, dict(Dist=D.k_categorical(5)),
         (X, np.digitize(f + noise, [-1.2, -0.4, 0.4, 1.2]))),
        ("MultivariateNormal(2)", ngboost_neo.NGBRegressor, dict(Dist=D.MultivariateNormal(2)),
         (X, np.column_stack([real, noise]))),
        ("MultivariateNormal(5)", ngboost_neo.NGBRegressor, dict(Dist=D.MultivariateNormal(5)),
         (X, np.column_stack([real] + [noise + j * rng.randn(args.n) for j in range(4)]))),
        ("LogNormal survival, 30% censored", ngboost_neo.NGBSurvival, {},
         (X, np.minimum(positive, censor), (positive <= censor).astype(int))),
    ]
    only = [s.strip() for s in args.only.split(",") if s.strip()]
    print(f"n={args.n} p={args.p} iterations={args.iters} device={args.device}")
    print(f"{'configuration':36s} {'cpu s':>8s} {'device s':>9s} {'speed-up':>9s}  on_device")
    for name, cls, kw, fit_args in configs:
        if only and not any(o.lower() in name.lower() for o in only):
            continue
        base = dict(n_estimators=args.iters, verbose=False, random_state=0, tree_method="hist", **kw)

        def best(device):
            times, model = [], None
            for _ in range(args.repeat):
                t = time.perf_counter()
                model = cls(device=device, **base).fit(*fit_args)
                times.append(time.perf_counter() - t)
            return min(times), model

        t_cpu, _ = best("cpu")
        t_dev, m = best(args.device)
        report = m._state().report
        print(f"{name:36s} {t_cpu:8.2f} {t_dev:9.2f} {t_cpu / t_dev:8.2f}x  {report['on_device']} ({report['device']})")


if __name__ == "__main__":
    main()
