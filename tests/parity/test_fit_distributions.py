"""Whole fits for every distribution with a native kernel, byte for byte."""
import warnings

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes

import ngboost
import ngboost.distns as RD
import ngboost.scores as RS
import ngboost_neo
import ngboost_neo.distns as ND
import ngboost_neo.scores as NS
from ngboost.distns.cauchy import CauchyFixedVar as RefCauchyFixedVar
from ngboost_neo.distns.cauchy import CauchyFixedVar as NeoCauchyFixedVar

from ngboost_neo import _native
from parity_utils import assert_models_identical

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def data():
    X, y = load_diabetes(return_X_y=True)
    rng = np.random.RandomState(0)
    return {
        "X": X,
        "real": y,
        "standardised": (y - y.mean()) / y.std(),
        "positive": y / y.mean(),
        "count": rng.poisson(np.exp(0.5 + X[:, 2] * 5)).astype(float),
        "event": rng.rand(len(y)) > 0.3,
    }


def dist(module, name):
    if name == "CauchyFixedVar":
        return RefCauchyFixedVar if module is RD else NeoCauchyFixedVar
    return getattr(module, name)


REGRESSION = [
    ("Normal", "LogScore", "real"), ("Normal", "CRPScore", "real"),
    ("NormalFixedVar", "LogScore", "standardised"), ("NormalFixedVar", "CRPScore", "standardised"),
    ("NormalFixedMean", "LogScore", "standardised"), ("NormalFixedMean", "CRPScore", "standardised"),
    ("Laplace", "LogScore", "real"), ("Laplace", "CRPScore", "real"),
    ("T", "LogScore", "real"), ("TFixedDf", "LogScore", "real"),
    ("TFixedDfFixedVar", "LogScore", "standardised"),
    ("Cauchy", "LogScore", "real"), ("CauchyFixedVar", "LogScore", "standardised"),
    ("HalfNormal", "LogScore", "positive"), ("Gamma", "LogScore", "positive"),
    ("Weibull", "LogScore", "positive"), ("Poisson", "LogScore", "count"),
    ("LogNormal", "LogScore", "positive"), ("LogNormal", "CRPScore", "positive"),
    ("Exponential", "LogScore", "positive"), ("Exponential", "CRPScore", "positive"),
]


@pytest.mark.parametrize("name,score,target", REGRESSION, ids=[f"{d}-{s}" for d, s, _ in REGRESSION])
@pytest.mark.parametrize("kw", [dict(), dict(minibatch_frac=0.6, col_sample=0.7)], ids=["full", "subsampled"])
def test_regression_fit(data, name, score, target, kw):
    X, y = data["X"], data[target]
    common = dict(n_estimators=30, verbose=False, random_state=3, learning_rate=0.05, **kw)
    ref = ngboost.NGBRegressor(Dist=dist(RD, name), Score=getattr(RS, score), **common).fit(X, y)
    neo = ngboost_neo.NGBRegressor(Dist=dist(ND, name), Score=getattr(NS, score), **common)
    neo.fit(X, y)
    report = neo._state().report
    # (a build whose log_ndtr is not SciPy's leaves LogNormal's log score to its class)
    native = not (name == "LogNormal" and score == "LogScore" and not _native.log_ndtr_matches())
    assert report["distribution"] is native and report["trees"] == [True] * neo.Manifold.n_params
    assert report["tree_method"] == "exact"
    assert_models_identical(ref, neo, X)


@pytest.mark.parametrize("name,score", [("Normal", "LogScore"), ("Gamma", "LogScore"), ("Laplace", "CRPScore"), ("T", "LogScore")])
def test_regression_fit_with_weights_and_validation(data, name, score):
    X = data["X"]
    y = data["positive"] if name == "Gamma" else data["real"]
    w = np.random.RandomState(1).rand(len(y)) + 0.1
    Xt, Xv, yt, yv, wt, wv = X[:320], X[320:], y[:320], y[320:], w[:320], w[320:]
    common = dict(n_estimators=40, verbose=False, random_state=5, learning_rate=0.1)
    ref = ngboost.NGBRegressor(Dist=dist(RD, name), Score=getattr(RS, score), **common)
    neo = ngboost_neo.NGBRegressor(Dist=dist(ND, name), Score=getattr(NS, score), **common)
    ref.fit(Xt, yt, X_val=Xv, Y_val=yv, sample_weight=wt, val_sample_weight=wv, early_stopping_rounds=6)
    neo.fit(Xt, yt, X_val=Xv, Y_val=yv, sample_weight=wt, val_sample_weight=wv, early_stopping_rounds=6)
    assert_models_identical(ref, neo, X)


@pytest.mark.parametrize("name", ["LogNormal", "Exponential"])
@pytest.mark.parametrize("score", ["LogScore", "CRPScore"])
@pytest.mark.parametrize("kw", [dict(), dict(minibatch_frac=0.7)], ids=["full", "subsampled"])
def test_survival_fit(data, name, score, kw):
    X, T, E = data["X"], data["positive"], data["event"]
    common = dict(n_estimators=30, verbose=False, random_state=2, learning_rate=0.05, **kw)
    ref = ngboost.NGBSurvival(Dist=getattr(RD, name), Score=getattr(RS, score), **common).fit(X, T, E)
    neo = ngboost_neo.NGBSurvival(Dist=getattr(ND, name), Score=getattr(NS, score), **common).fit(X, T, E)
    assert_models_identical(ref, neo, X)
    ref.fit(X[:300], T[:300], E[:300], X_val=X[300:], T_val=T[300:], E_val=E[300:], early_stopping_rounds=5)
    neo.fit(X[:300], T[:300], E[:300], X_val=X[300:], T_val=T[300:], E_val=E[300:], early_stopping_rounds=5)
    assert_models_identical(ref, neo, X)


@pytest.mark.parametrize("kw", [dict(), dict(minibatch_frac=0.5, col_sample=0.5), dict(natural_gradient=False)])
def test_binary_classification_fit(kw):
    X, y = load_breast_cancer(return_X_y=True)
    X, y = X[:300], y[:300]
    common = dict(n_estimators=30, verbose=False, random_state=1, learning_rate=0.05, **kw)
    ref = ngboost.NGBClassifier(Dist=RD.Bernoulli, **common).fit(X, y)
    neo = ngboost_neo.NGBClassifier(Dist=ND.Bernoulli, **common).fit(X, y)
    assert_models_identical(ref, neo, X)
    assert ref.predict_proba(X).tobytes() == neo.predict_proba(X).tobytes()
    assert (ref.classes_ == neo.classes_).all()


@pytest.mark.parametrize("k", [3, 5])
def test_multiclass_fit(data, k):
    X = data["X"]
    y = np.digitize(data["real"], np.quantile(data["real"], np.linspace(0, 1, k + 1)[1:-1]))
    labels = np.array(["a", "b", "c", "d", "e"])[y]  # string labels go through the encoder
    common = dict(n_estimators=25, verbose=False, random_state=4, learning_rate=0.05)
    ref = ngboost.NGBClassifier(Dist=RD.k_categorical(k), **common).fit(X, labels)
    neo = ngboost_neo.NGBClassifier(Dist=ND.k_categorical(k), **common).fit(X, labels)
    assert_models_identical(ref, neo, X)
    assert ref.predict_proba(X).tobytes() == neo.predict_proba(X).tobytes()
    assert (ref.predict(X) == neo.predict(X)).all()


# ---------------------------------------------------------------------------
# Distributions evaluated by their Python classes (no native kernel yet): the
# loop and the trees are native, the scores are called back.
# ---------------------------------------------------------------------------


def _report(neo):
    return neo._state().report


@pytest.mark.parametrize("k", [1, 2, 3])
def test_multivariate_normal_fit(data, k):
    X = data["X"]
    rng = np.random.RandomState(k)
    Y = np.column_stack([data["standardised"] + 0.3 * rng.randn(len(X)) for _ in range(k)])
    common = dict(n_estimators=20, verbose=False, random_state=2, learning_rate=0.05)
    ref = ngboost.NGBRegressor(Dist=RD.MultivariateNormal(k), **common).fit(X, Y)
    neo = ngboost_neo.NGBRegressor(Dist=ND.MultivariateNormal(k), **common).fit(X, Y)
    assert_models_identical(ref, neo, X)
    assert _report(neo)["trees"] == [True] * neo.Manifold.n_params


@pytest.mark.parametrize("name", ["Beta", "BetaBernoulli"])
def test_closed_form_factory_distributions_fit(data, name):
    X = data["X"]
    common = dict(n_estimators=20, verbose=False, random_state=2, learning_rate=0.05)
    if name == "Beta":
        y = 1 / (1 + np.exp(-data["standardised"]))
        ref = ngboost.NGBRegressor(Dist=RD.Beta, **common).fit(X, y)
        neo = ngboost_neo.NGBRegressor(Dist=ND.Beta, **common).fit(X, y)
    else:
        y = (data["standardised"] > 0).astype(int)
        ref = ngboost.NGBClassifier(Dist=RD.BetaBernoulli, **common).fit(X, y)
        neo = ngboost_neo.NGBClassifier(Dist=ND.BetaBernoulli, **common).fit(X, y)
    assert_models_identical(ref, neo, X)
    # these run on the native kernels (transcribed from the factory's generated code)
    assert _report(neo)["distribution"] is True


@pytest.mark.parametrize("name", ["NegativeBinomial", "BetaBinomial", "LogitNormal"])
def test_monte_carlo_metric_distributions_fit_with_same_global_seed(data, name):
    """These draw their metric from NumPy's global random state. The port makes
    the same calls in the same order, so with that state seeded alike even these
    fits come out identical."""
    X = data["X"]
    if name == "NegativeBinomial":
        y = data["count"]
    elif name == "BetaBinomial":
        y = (data["standardised"] > 0).astype(float)
    else:
        y = 1 / (1 + np.exp(-data["standardised"]))
    common = dict(n_estimators=10, verbose=False, random_state=2, learning_rate=0.05)
    np.random.seed(123)
    ref = ngboost.NGBRegressor(Dist=getattr(RD, name), **common).fit(X, y)
    np.random.seed(123)
    neo = ngboost_neo.NGBRegressor(Dist=getattr(ND, name), **common).fit(X, y)
    assert_models_identical(ref, neo, X)
    assert _report(neo)["distribution"] is True
