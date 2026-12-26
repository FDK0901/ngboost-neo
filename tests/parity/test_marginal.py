"""The starting fit of every distribution, natively, against the class's; and
float32 targets."""
import warnings

import numpy as np
import pytest
import scipy.stats as st

import ngboost
import ngboost.distns as RD
import ngboost_neo
import ngboost_neo.distns as ND
from ngboost_neo import _core, _native
from parity_utils import stable_seed

_native.ensure_numpy_backends()
LOCATION = ["Normal", "NormalFixedVar", "NormalFixedMean", "Laplace", "T", "TFixedDf", "TFixedDfFixedVar", "Cauchy"]
EXACT = LOCATION + ["LogNormal", "Exponential", "Gamma", "Weibull", "HalfNormal", "LogitNormal", "BetaBinomial",
                    "BetaBinomialEstN"]


def draw(name, n, rng):
    s, loc = np.exp(rng.randn()), 3 * rng.randn()
    if name in LOCATION:
        return loc + s * rng.standard_t(rng.choice([2, 4, 30]), n)
    if name in ("LogNormal", "Exponential", "Gamma"):
        return np.exp(loc + s * 0.5 * rng.randn(n))
    if name == "Weibull":
        return s * rng.weibull(rng.choice([0.5, 1, 3, 40]), n) + 1e-9
    if name == "HalfNormal":
        return np.abs(s * rng.randn(n))
    if name in ("Beta", "LogitNormal"):
        return np.clip(rng.beta(s, 1.5, n), 1e-9, 1 - 1e-9)
    if name == "BetaBinomial":
        return rng.randint(0, 2, n).astype(float)
    if name == "BetaBinomialEstN":
        return rng.binomial(9, rng.beta(2, s, n)).astype(float)
    return rng.negative_binomial(2, 0.3, n).astype(float)


def native(name, y):
    cls = getattr(ND, name)
    kernel, size, attr = cls._ngb_native
    param = 0.0 if attr is None else float(getattr(cls, attr))
    key = "y" if y.dtype == np.float64 else "label"
    return _core.fit_marginal(kernel, False, size, param, 3.0, {key: y}, 4)


@pytest.mark.parametrize("n", [2, 5, 9, 60, 333, 1500])
@pytest.mark.parametrize("name", EXACT)
def test_same_bits(name, n):
    rng = np.random.RandomState(stable_seed(name, n))
    for _ in range(4):
        y = draw(name, n, rng)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            want = np.atleast_1d(np.asarray(getattr(RD, name).fit(y), dtype=float)).ravel()
        got, _ = native(name, y)
        assert got.tobytes() == want.tobytes()


def test_classification():
    rng = np.random.RandomState(0)
    y = rng.randint(0, 4, 500)
    got, exact = _core.fit_marginal("Categorical", False, 4, 0.0, 3.0, {"label": y}, 1)
    assert exact and got.tobytes() == RD.k_categorical(4).fit(y).tobytes()
    for p in (0.02, 0.4, 1.0):
        y = (rng.rand(301) < p).astype(np.int64)
        got, exact = native("BetaBernoulli", y)
        assert exact and got.tobytes() == RD.BetaBernoulli.fit(y).tobytes()


@pytest.mark.parametrize("n", [5, 60, 1500])
def test_same_optimum(n):
    """Beta, Poisson, NegativeBinomial and the multivariate normal go another way
    to the same optimum."""
    rng = np.random.RandomState(n)
    y = draw("Beta", n, rng)
    np.testing.assert_allclose(native("Beta", y)[0], RD.Beta.fit(y), rtol=1e-6)
    y = draw("Poisson", n, rng)
    np.testing.assert_allclose(native("Poisson", y)[0], RD.Poisson.fit(y).ravel(), atol=1e-6)

    def nll(p):
        mu, size = np.exp(p)
        return -np.mean(st.nbinom.logpmf(y, size, size / (size + mu)))

    assert nll(native("NegativeBinomial", y)[0]) <= nll(RD.NegativeBinomial.fit(y)) + 1e-8
    Y = rng.randn(n + 5, 3) @ rng.randn(3, 3)
    got, _ = _core.fit_marginal("MVN", False, 3, 0.0, 3.0, {"y": Y}, 1)
    np.testing.assert_allclose(got, RD.MultivariateNormal(3).fit(Y), rtol=1e-6)


@pytest.mark.parametrize("name", ["T", "Weibull", "LogitNormal"])
def test_used_by_the_estimator(name, monkeypatch):
    rng = np.random.RandomState(3)
    X, y = rng.randn(200, 3), draw(name, 200, rng)
    called = []
    real = _core.fit_marginal
    monkeypatch.setattr(_core, "fit_marginal", lambda *a: called.append(1) or real(*a))
    neo = ngboost_neo.NGBRegressor(Dist=getattr(ND, name), n_estimators=1, verbose=False).fit(X, y)
    ref = ngboost.NGBRegressor(Dist=getattr(RD, name), n_estimators=1, verbose=False).fit(X, y)
    assert called and np.asarray(ref.init_params).tobytes() == np.asarray(neo.init_params).tobytes()

    class Mine(getattr(ND, name)):
        pass

    called.clear()
    monkeypatch.setattr(getattr(ND, name), "fit", staticmethod(getattr(ND, name).fit))
    ngboost_neo.NGBRegressor(Dist=getattr(ND, name), n_estimators=1, verbose=False).fit(X, y)
    ngboost_neo.NGBRegressor(Dist=Mine, n_estimators=1, verbose=False).fit(X, y)
    assert not called  # a replaced fit, a subclass


@pytest.mark.parametrize("score", ["LogScore", "CRPScore"])
@pytest.mark.parametrize("name", LOCATION + ["LogNormal", "Exponential", "Gamma", "Weibull", "HalfNormal", "Poisson",
                                             "Beta", "LogitNormal", "NegativeBinomial", "BetaBinomialEstN"])
def test_float32_targets(name, score):
    if score == "CRPScore" and name not in ("Normal", "NormalFixedVar", "NormalFixedMean", "Laplace", "LogNormal",
                                            "Exponential"):
        pytest.skip("no CRPS")
    rng = np.random.RandomState(4)
    X, y = rng.randn(300, 4), np.clip(draw(name, 300, rng), None, 1 - 1e-6 if name in ("Beta", "LogitNormal") else None)
    y = y.astype(np.float32)
    out = []
    for lib in (ngboost, ngboost_neo):
        np.random.seed(0)
        m = lib.NGBRegressor(Dist=getattr(lib.distns, name), Score=getattr(lib.scores, score), n_estimators=6,
                             verbose=False, random_state=0)
        out.append(m.fit(X[:250], y[:250], X_val=X[250:], Y_val=y[250:]))
    ref, neo = out
    assert ref.evals_result == neo.evals_result
    assert ref.pred_param(X).tobytes() == neo.pred_param(X).tobytes()
    # these take a logarithm (or a gamma function) of the float32 targets alone, which
    # NumPy computes in float32: the class does it
    by_class = name in ("Beta", "LogitNormal", "NegativeBinomial", "BetaBinomialEstN", "Gamma")
    # (and a build whose log_ndtr is not SciPy's leaves LogNormal's log score to its class)
    by_class = by_class or (name == "LogNormal" and score == "LogScore" and not _native.log_ndtr_matches())
    assert neo._state().report["distribution"] is not by_class


def test_halfnormal_mixed_precision():
    """The gradient squares the training targets, whatever the validation ones are."""
    rng = np.random.RandomState(5)
    X, y = rng.randn(300, 3), np.abs(rng.randn(300))
    for a, b in ((np.float32, np.float64), (np.float64, np.float32)):
        out = [lib.NGBRegressor(Dist=lib.distns.HalfNormal, n_estimators=6, verbose=False, random_state=0)
               .fit(X[:250], y[:250].astype(a), X_val=X[250:], Y_val=y[250:].astype(b)) for lib in (ngboost, ngboost_neo)]
        assert out[0].evals_result == out[1].evals_result
        assert out[0].pred_param(X).tobytes() == out[1].pred_param(X).tobytes()


def test_float32_multivariate():
    rng = np.random.RandomState(4)
    X, Y = rng.randn(200, 4), rng.randn(200, 2).astype(np.float32)
    out = [lib.NGBRegressor(Dist=lib.distns.MultivariateNormal(2), n_estimators=6, verbose=False, random_state=0).fit(X, Y)
           for lib in (ngboost, ngboost_neo)]
    assert out[0].pred_param(X).tobytes() == out[1].pred_param(X).tobytes()
