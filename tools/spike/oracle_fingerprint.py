"""Fit the Python reference and print a SHA-256 over everything a fit produces.

Run twice in separate processes (and with different BLAS thread counts): equal
digests mean the oracle is reproducible on this machine, which the parity gate
depends on.
"""
import hashlib
import sys

import numpy as np
from sklearn.datasets import load_diabetes

from ngboost import NGBClassifier, NGBRegressor, NGBSurvival
from ngboost.distns import (Exponential, Gamma, Laplace, LogNormal, Normal, T,
                            Weibull, k_categorical)
from ngboost.scores import CRPScore, LogScore


def digest_model(m, X, h):
    h.update(np.asarray(m.init_params, dtype=np.float64).tobytes())
    h.update(np.asarray(m.scalings, dtype=np.float64).tobytes())
    for ci in m.col_idxs:
        h.update(np.asarray(ci, dtype=np.int64).tobytes())
    for models in m.base_models:
        for t in models:
            st = t.tree_.__getstate__()
            h.update(st["nodes"].tobytes())
            h.update(st["values"].tobytes())
    h.update(np.ascontiguousarray(m.pred_param(X)).tobytes())
    h.update(np.asarray(m.evals_result["train"]["LOGSCORE" if m.Score is LogScore else "CRPSCORE"]).tobytes())


def main():
    X, y = load_diabetes(return_X_y=True)
    rng = np.random.RandomState(0)
    ypos = np.abs(y) + 1.0
    ycls = (y > np.median(y)).astype(int)
    y3 = np.digitize(y, np.quantile(y, [0.33, 0.66]))
    E = rng.rand(len(y)) > 0.3
    out = {}
    cases = [
        ("normal_log", lambda: NGBRegressor(Dist=Normal, Score=LogScore, n_estimators=60, verbose=False, random_state=1).fit(X, y)),
        ("normal_crps", lambda: NGBRegressor(Dist=Normal, Score=CRPScore, n_estimators=60, verbose=False, random_state=1).fit(X, y)),
        ("normal_sub", lambda: NGBRegressor(n_estimators=60, minibatch_frac=0.5, col_sample=0.5, verbose=False, random_state=2).fit(X, y)),
        ("lognormal", lambda: NGBRegressor(Dist=LogNormal, n_estimators=60, verbose=False, random_state=1).fit(X, ypos)),
        ("laplace", lambda: NGBRegressor(Dist=Laplace, n_estimators=60, verbose=False, random_state=1).fit(X, y)),
        ("t", lambda: NGBRegressor(Dist=T, n_estimators=40, verbose=False, random_state=1).fit(X, y)),
        ("gamma", lambda: NGBRegressor(Dist=Gamma, n_estimators=40, verbose=False, random_state=1).fit(X, ypos)),
        ("weibull", lambda: NGBRegressor(Dist=Weibull, n_estimators=40, verbose=False, random_state=1).fit(X, ypos)),
        ("expon", lambda: NGBRegressor(Dist=Exponential, n_estimators=40, verbose=False, random_state=1).fit(X, ypos)),
        ("bernoulli", lambda: NGBClassifier(n_estimators=60, verbose=False, random_state=1).fit(X, ycls)),
        ("cat3", lambda: NGBClassifier(Dist=k_categorical(3), n_estimators=40, verbose=False, random_state=1).fit(X, y3)),
        ("surv_lognormal", lambda: NGBSurvival(Dist=LogNormal, n_estimators=40, verbose=False, random_state=1).fit(X, ypos, E)),
    ]
    for name, fn in cases:
        h = hashlib.sha256()
        m = fn()
        digest_model(m, X, h)
        out[name] = h.hexdigest()[:16]
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()
