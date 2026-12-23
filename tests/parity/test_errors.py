"""Fits the reference refuses must fail the same way here."""
import warnings

import numpy as np
import pytest
from sklearn.datasets import load_diabetes

import ngboost
import ngboost_neo

warnings.filterwarnings("ignore")


def outcome(module, X, y, fit_kwargs=None, **kw):
    try:
        with np.errstate(all="ignore"):
            m = module.NGBRegressor(verbose=False, random_state=0, n_estimators=3, **kw).fit(X, y, **(fit_kwargs or {}))
        return ("ok", len(m.base_models), m.pred_param(X).tobytes())
    except Exception as exc:  # noqa: BLE001
        return (type(exc).__name__, str(exc).replace("ngboost_neo", "ngboost"))


@pytest.mark.parametrize("kw", [
    dict(minibatch_frac=0.001),      # an empty row sample
    dict(minibatch_frac=1.5),        # more rows than there are
    dict(minibatch_frac=-0.2),
    dict(col_sample=0.0),            # no columns
    dict(col_sample=1.7),
    dict(col_sample=-1.0),
    dict(col_sample=0.01),           # rounds up to one column: valid
    dict(minibatch_frac=0.003),      # one row: valid
    dict(n_estimators=0),
    dict(learning_rate=1e6),         # diverges
    dict(tol=1e9),                   # stops after the first iteration
], ids=lambda d: ",".join(f"{k}={v}" for k, v in d.items()))
def test_degenerate_settings(kw):
    X, y = load_diabetes(return_X_y=True)
    kw = dict(kw)
    assert outcome(ngboost_neo, X, y, **kw) == outcome(ngboost, X, y, **kw)


@pytest.mark.parametrize("case", ["nan_y", "inf_y", "one_row", "constant_y", "zero_weights", "negative_weights",
                                  "wrong_weight_length", "y_2d", "empty"])
def test_degenerate_data(case):
    X, y = load_diabetes(return_X_y=True)
    X, y = X[:60].copy(), y[:60].copy()
    fit_kwargs = {}
    if case == "nan_y":
        y[3] = np.nan
    elif case == "inf_y":
        y[3] = np.inf
    elif case == "one_row":
        X, y = X[:1], y[:1]
    elif case == "constant_y":
        y[:] = 2.5
    elif case == "zero_weights":
        fit_kwargs["sample_weight"] = np.zeros(60)
    elif case == "negative_weights":
        fit_kwargs["sample_weight"] = np.linspace(-1, 1, 60)
    elif case == "wrong_weight_length":
        fit_kwargs["sample_weight"] = np.ones(59)
    elif case == "y_2d":
        y = y.reshape(-1, 1)
    elif case == "empty":
        X, y = X[:0], y[:0]
    assert outcome(ngboost_neo, X, y, fit_kwargs) == outcome(ngboost, X, y, fit_kwargs)
