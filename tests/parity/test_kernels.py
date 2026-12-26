"""Each native kernel must give the reference distribution's score, gradient,
metric and natural gradient, byte for byte."""
import warnings

import numpy as np
import pytest

from ngboost.distns import (Bernoulli, Beta, BetaBernoulli, Cauchy, Exponential, Gamma, HalfNormal, Laplace,
                            LogNormal, Normal, NormalFixedMean, NormalFixedVar, Poisson, T,
                            TFixedDf, TFixedDfFixedVar, Weibull, k_categorical)
from ngboost.distns.cauchy import CauchyFixedVar
from ngboost.distns.utils import SurvivalDistnClass
from ngboost.helpers import Y_from_censored
from ngboost.manifold import manifold
from ngboost.scores import CRPScore, LogScore

from ngboost_neo import _core, _native

from parity_utils import stable_seed

N = 4000

# name, reference class, kernel name, size, param, censored, scores, target kind
CASES = [
    ("Normal", Normal, "Normal", 0, 0.0, False, (LogScore, CRPScore), "real"),
    ("NormalFixedVar", NormalFixedVar, "NormalFixedVar", 0, 0.0, False, (LogScore, CRPScore), "real"),
    ("NormalFixedMean", NormalFixedMean, "NormalFixedMean", 0, 0.0, False, (LogScore, CRPScore), "real"),
    ("Laplace", Laplace, "Laplace", 0, 0.0, False, (LogScore, CRPScore), "real"),
    ("T", T, "T", 0, T.max_df, False, (LogScore,), "real"),
    ("TFixedDf", TFixedDf, "TFixedDf", 0, TFixedDf.fixed_df, False, (LogScore,), "real"),
    ("TFixedDfFixedVar", TFixedDfFixedVar, "TFixedDfFixedVar", 0, TFixedDfFixedVar.fixed_df, False, (LogScore,), "real"),
    ("Cauchy", Cauchy, "TFixedDf", 0, Cauchy.fixed_df, False, (LogScore,), "real"),
    ("CauchyFixedVar", CauchyFixedVar, "TFixedDfFixedVar", 0, CauchyFixedVar.fixed_df, False, (LogScore,), "real"),
    ("HalfNormal", HalfNormal, "HalfNormal", 0, 0.0, False, (LogScore,), "positive"),
    ("Gamma", Gamma, "Gamma", 0, 0.0, False, (LogScore,), "positive"),
    ("Weibull", Weibull, "Weibull", 0, 0.0, False, (LogScore,), "positive"),
    ("Poisson", Poisson, "Poisson", 0, 0.0, False, (LogScore,), "count"),
    ("LogNormal", LogNormal, "LogNormal", 0, 0.0, True, (LogScore, CRPScore), "survival"),
    ("Exponential", Exponential, "Exponential", 0, 0.0, True, (LogScore, CRPScore), "survival"),
    ("Beta", Beta, "Beta", 0, 0.0, False, (LogScore,), "unit"),
    ("BetaBernoulli", BetaBernoulli, "BetaBernoulli", 2, 0.0, False, (LogScore,), "class"),
    ("Bernoulli", Bernoulli, "Categorical", 2, 0.0, False, (LogScore,), "class"),
    ("Categorical3", k_categorical(3), "Categorical", 3, 0.0, False, (LogScore,), "class"),
    ("Categorical7", k_categorical(7), "Categorical", 7, 0.0, False, (LogScore,), "class"),
    ("Categorical12", k_categorical(12), "Categorical", 12, 0.0, False, (LogScore,), "class"),
]
IDS = [f"{c[0]}-{s.__name__}" for c in CASES for s in c[6]]
PAIRS = [(c, s) for c in CASES for s in c[6]]


def make_params(k, regime, rng, dist_name=""):
    if regime == "typical":
        return rng.randn(N, k) * 0.7
    if regime == "wide":
        return rng.randn(N, k) * 4.0
    if regime == "extreme":
        p = rng.randn(N, k) * 3.0
        rows = rng.rand(N) < 0.3
        p[rows] *= rng.choice([20.0, 120.0, 400.0], size=(rows.sum(), 1))
        p[rng.rand(N) < 0.01] = np.nan
        p[rng.rand(N) < 0.01, 0] = np.inf
        p[rng.rand(N) < 0.01, -1] = -np.inf
        return p
    raise ValueError(regime)


def make_targets(kind, regime, rng, n_classes=0):
    if kind == "class":
        y = rng.randint(0, n_classes, size=N)
        return y, {"label": y.astype(np.int64)}, None
    if kind == "real":
        y = rng.randn(N) * (3.0 if regime != "typical" else 1.0)
    elif kind == "unit":
        y = rng.rand(N)
    elif kind == "positive":
        y = np.exp(rng.randn(N))
    elif kind == "count":
        y = rng.poisson(3.0, size=N).astype(np.float64)
    elif kind == "survival":
        y = np.exp(rng.randn(N))
    if regime == "extreme":
        # values outside the support, zeros, huge and tiny magnitudes
        idx = rng.rand(N)
        y = y.copy()
        y[idx < 0.05] = 0.0
        y[(idx >= 0.05) & (idx < 0.10)] *= -1.0
        y[(idx >= 0.10) & (idx < 0.14)] *= 1e150
        y[(idx >= 0.14) & (idx < 0.18)] *= 1e-150
        if kind == "count":
            y[(idx >= 0.18) & (idx < 0.21)] += 0.5
    if kind == "survival":
        e = rng.rand(N) < 0.6
        return (y, e), {"y": np.ascontiguousarray(y), "event": e.astype(np.uint8)}, e
    return y, {"y": np.ascontiguousarray(y)}, None


def assert_same(name, got, expect, strict_nan=True):
    got = np.asarray(got, dtype=np.float64)
    expect = np.asarray(expect, dtype=np.float64)
    assert got.shape == expect.shape, f"{name}: shape {got.shape} vs {expect.shape}"
    gb, eb = got.view(np.uint64), expect.view(np.uint64)
    bad = gb != eb
    if not strict_nan:
        bad &= ~(np.isnan(got) & np.isnan(expect))
    if bad.any():
        i = tuple(np.argwhere(bad)[0])
        raise AssertionError(
            f"{name}: {int(bad.sum())} of {bad.size} values differ; first at {i}: "
            f"native={got[i]!r} ({gb[i]:#x}) reference={expect[i]!r} ({eb[i]:#x})"
        )


@pytest.mark.parametrize("case,score", PAIRS, ids=IDS)
@pytest.mark.parametrize("regime", ["typical", "wide", "extreme"])
def test_kernel_matches_reference(case, score, regime):
    name, ref_cls, kernel, size, param, censored, _, kind = case
    if kernel == "LogNormal" and score.__name__ == "LogScore" and not _native.log_ndtr_matches():
        pytest.skip("this build's log_ndtr differs from SciPy's in the last bit (GCC before 14 on arm64): LogNormal's log score is left to its Python class, which test_special checks")
    rng = np.random.RandomState(stable_seed(name, score.__name__, regime))
    k = ref_cls.n_params
    params = np.ascontiguousarray(make_params(k, regime, rng, name))
    y_raw, targets, event = make_targets(kind, regime, rng, n_classes=size)
    if kind == "survival":
        M = manifold(score, SurvivalDistnClass(ref_cls))
        Y = Y_from_censored(y_raw[0], y_raw[1])
    else:
        M = manifold(score, ref_cls)
        Y = y_raw
    sname = score.__name__

    def native(what):
        return _core.kernel_eval(kernel, sname, censored, size, float(param), params, targets, what)

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        D = M(params.T)
        ref_score = D.score(Y)
        ref_dscore = D.d_score(Y)
        ref_metric = D.metric()
    # NaN handling: the same elements must be NaN; their sign/payload is not compared
    assert_same("score", native("score"), ref_score, strict_nan=False)
    assert_same("d_score", native("d_score"), ref_dscore.reshape(N, k), strict_nan=False)
    assert_same("metric", native("metric"), np.broadcast_to(ref_metric, (N, k, k)), strict_nan=False)

    if regime != "extreme":
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            ref_nat = D.grad(Y, natural=True)
            ref_total = D.total_score(Y)
        assert_same("natural gradient", native("natural_grad"), ref_nat)
        got_total = _core.np_mean(np.ascontiguousarray(native("score")))
        assert_same("total_score", got_total, ref_total)


def test_uncensored_regression_uses_all_events():
    """NGBRegressor(Dist=LogNormal) scores with every row an observed event."""
    rng = np.random.RandomState(0)
    for ref_cls, kernel in ((LogNormal, "LogNormal"), (Exponential, "Exponential")):
        for score in (LogScore, CRPScore):
            k = ref_cls.n_params
            params = np.ascontiguousarray(rng.randn(N, k))
            y = np.exp(rng.randn(N))
            M = manifold(score, ref_cls.uncensor(score))
            D = M(params.T)
            targets = {"y": y, "event": np.ones(N, dtype=np.uint8)}
            for what, ref in (("score", D.score(y)), ("d_score", D.d_score(y).reshape(N, k)),
                              ("natural_grad", D.grad(y, natural=True))):
                got = _core.kernel_eval(kernel, score.__name__, True, 0, 0.0, params, targets, what)
                assert_same(f"{kernel} {score.__name__} {what}", got, ref)
