"""What the reference changed in the six commits after its release 0.7.1 (up to
commit ad1293c of its master branch): each of those behaviours, against the
reference."""
import inspect
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor, ExtraTreeRegressor

import ngboost
import ngboost_neo
from test_reference_071 import both, same


def dist(lib, name):
    for module in ("", ".normal", ".cauchy", ".t"):
        found = getattr(__import__(lib.__name__ + ".distns" + module, fromlist=["x"]), name, None)
        if found is not None:
            return found
    raise KeyError(name)


def test_the_reference_has_the_unreleased_commits():
    assert ngboost.__version__ == "0.7.1" == ngboost_neo.__reference_version__
    for lib in (ngboost, ngboost_neo):
        assert "sample_weight" in inspect.signature(lib.distns.Normal.fit).parameters
        assert "sample_weight" in inspect.signature(lib.distns.Weibull.fit).parameters
        assert "sample_weight" not in inspect.signature(lib.distns.Gamma.fit).parameters
        assert hasattr(lib.distns.utils, "fit_marginal") and hasattr(lib.distns.utils, "weighted_mle")


# ---- sample weights in the starting fit (45ab11f) ------------------------------------


def targets(name, n, rng, X):
    s = np.exp(0.4 * X[:, 0])
    loc = X[:, 1]
    return {
        "LogNormal": lambda: np.exp(loc + 0.3 * rng.randn(n)), "Exponential": lambda: rng.exponential(s),
        "HalfNormal": lambda: np.abs(s * rng.randn(n)), "Poisson": lambda: rng.poisson(2 * s).astype(float),
        "Weibull": lambda: s * rng.weibull(1.5, n), "Gamma": lambda: rng.gamma(2, s),
        "Beta": lambda: rng.beta(2 * s, 2), "LogitNormal": lambda: 1 / (1 + np.exp(-loc - 0.3 * rng.randn(n))),
        "NegativeBinomial": lambda: rng.negative_binomial(2, 0.4, n).astype(float),
        "BetaBinomialEstN": lambda: rng.binomial(9, rng.beta(2, 2, n)).astype(float),
        "Laplace": lambda: np.round(loc + rng.laplace(size=n), 1),  # with equal targets
    }.get(name, lambda: loc + s * rng.standard_t(5, n))()


def weights(kind, n, rng):
    return {
        "random": lambda: rng.rand(n) + 0.05,
        "counts": lambda: rng.randint(0, 4, n).astype(float),
        "zeros": lambda: np.r_[rng.rand(n - n // 4) + 0.5, np.zeros(n // 4)],
        "equal": lambda: np.full(n, 2.5),
        "ones": lambda: np.ones(n),
        "one_row": lambda: np.r_[np.zeros(n - 1), 3.0],
    }[kind]()


KINDS = ["random", "counts", "zeros", "equal", "ones", "one_row"]
REGRESSION = ["Normal", "NormalFixedVar", "NormalFixedMean", "LogNormal", "Exponential", "HalfNormal", "Laplace", "Poisson",
              "Weibull", "Gamma", "T", "TFixedDf", "TFixedDfFixedVar", "Cauchy", "CauchyFixedVar", "Beta", "LogitNormal",
              "NegativeBinomial", "BetaBinomialEstN"]


def summary(model, X):
    return (np.shape(model.init_params), np.asarray(model.init_params, dtype=float).tobytes(), model.pred_param(X).tobytes(),
            repr(model.evals_result))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", REGRESSION)
def test_weighted_start_regression(name, kind):
    """The classes whose fit takes sample_weight use the weights; the others get the
    rows of positive weight. Whole fits, with the warnings each raises."""
    rng = np.random.RandomState(11)
    n = 160
    X = rng.randn(n, 3)
    y, w = targets(name, n, rng, X), weights(kind, n, rng)

    def fit(lib):
        np.random.seed(0)
        model = lib.NGBRegressor(Dist=dist(lib, name), n_estimators=3, verbose=False, random_state=1)
        return summary(model.fit(X, y, sample_weight=w), X)

    (r, r_warn), (m, m_warn) = both(fit)
    assert r == m
    assert r_warn == m_warn


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("case", ["Bernoulli", "k_categorical(3)", "MultivariateNormal(2)", "survival LogNormal",
                                  "survival Exponential"])
def test_weighted_start_other_targets(case, kind):
    rng = np.random.RandomState(12)
    n = 150
    X = rng.randn(n, 3)
    w = weights(kind, n, rng)

    def fit(lib):
        np.random.seed(0)
        kw = dict(n_estimators=3, verbose=False, random_state=1)
        if case == "Bernoulli":
            return summary(lib.NGBClassifier(**kw).fit(X, (X[:, 0] + rng_y > 0).astype(int), sample_weight=w), X)
        if case == "k_categorical(3)":
            y = np.digitize(X[:, 0] + rng_y, [-0.5, 0.5])
            return summary(lib.NGBClassifier(Dist=lib.distns.k_categorical(3), **kw).fit(X, y, sample_weight=w), X)
        if case == "MultivariateNormal(2)":
            Y = np.c_[X[:, 0] + rng_y, X[:, 1] - rng_y]
            return summary(lib.NGBRegressor(Dist=lib.distns.MultivariateNormal(2), **kw).fit(X, Y, sample_weight=w), X)
        T = np.exp(0.5 * X[:, 0] + 0.5 * rng_y)
        D = getattr(lib.distns, case.split()[1])
        return summary(lib.NGBSurvival(Dist=D, **kw).fit(X, T, events, sample_weight=w), X)

    rng_y, events = rng.randn(n), rng.rand(n) < 0.7
    (r, r_warn), (m, m_warn) = both(fit)
    assert r == m
    assert r_warn == m_warn


def test_laplace_weighted_median_with_equal_targets():
    """Half of the weight at the end of a group of equal targets, and inside one."""
    for y, w in (([1.0, 1.0, 2.0, 2.0, 3.0], [1.0, 1.0, 1.0, 1.0, 4.0]), ([1.0, 2.0, 2.0, 2.0, 5.0], [0.5, 0.25, 0.25, 0.5, 0.5]),
                 ([3.0, 1.0, 2.0, 2.0], [1.0, 1.0, 1.0, 1.0]), ([2.0, 2.0, 2.0], [0.1, 0.2, 0.3]),
                 ([4.0, 1.0, 9.0, 1.0, 4.0, 4.0], [0.3, 0.3, 0.7, 0.4, 0.2, 0.1])):
        y, w = np.array(y), np.array(w)
        assert same(ngboost.distns.Laplace.fit(y, sample_weight=w), ngboost_neo.distns.Laplace.fit(y, sample_weight=w))


def test_weights_need_a_positive_entry():
    rng = np.random.RandomState(4)
    X = rng.randn(30, 2)
    y = X[:, 0] + rng.randn(30)
    few = np.r_[np.zeros(29), 1.0]

    def run(**kw):
        def fit(lib):
            model = lib.NGBRegressor(n_estimators=2, verbose=False, random_state=0, **kw.pop("options", {}))
            return summary(model.fit(X, y, **kw), X)
        return fit

    for kw in (dict(sample_weight=np.zeros(30)), dict(sample_weight=-np.ones(30)),
               dict(sample_weight=np.ones(30), X_val=X, Y_val=y, val_sample_weight=np.zeros(30)),
               dict(sample_weight=few), dict(sample_weight=np.full(30, np.nan))):
        (r, r_warn), (m, m_warn) = both(run(**kw))
        assert r == m and r_warn == m_warn, kw
    # an automatic validation split can leave the training part without weight
    for seed in range(6):
        def fit(lib):
            model = lib.NGBRegressor(n_estimators=2, verbose=False, random_state=seed, early_stopping_rounds=2,
                                     validation_fraction=0.5)
            return summary(model.fit(X, y, sample_weight=few), X)
        (r, _), (m, _) = both(fit)
        assert r == m, seed
    (r, _), _ = both(run(sample_weight=np.zeros(30)))
    assert r == ("ValueError", "sample_weight must have at least one positive entry")


def test_a_fit_without_weights_gets_the_rows_of_positive_weight():
    rng = np.random.RandomState(1)
    X = rng.randn(100, 2)
    y = rng.randn(100)
    y[80:] = 1000.0
    w = np.r_[rng.rand(80) + 0.5, np.zeros(20)]

    def fit(lib):
        class Unweighted(lib.distns.Normal):
            def fit(Y):  # pylint: disable=no-self-argument,arguments-differ
                return lib.distns.Normal.fit(Y)

        model = lib.NGBRegressor(Dist=Unweighted, n_estimators=2, verbose=False, random_state=0)
        return summary(model.fit(X, y, sample_weight=w), X)

    (r, _), (m, _) = both(fit)
    assert r == m
    assert r[1] == np.asarray(ngboost.distns.Normal.fit(y[:80])).tobytes()


def test_poisson_start_has_one_dimension():
    rng = np.random.RandomState(2)
    y = rng.poisson(3.0, 50).astype(float)
    for kw in ({}, {"sample_weight": rng.rand(50) + 0.1}):
        a, b = ngboost.distns.Poisson.fit(y, **kw), ngboost_neo.distns.Poisson.fit(y, **kw)
        assert np.shape(a) == np.shape(b) == (1,) and same(a, b)


# ---- partial_fit keeps the starting parameters (6611bff) -----------------------------


@pytest.mark.parametrize("first", [0, 2])
@pytest.mark.parametrize("method", ["exact", "hist"])
def test_partial_fit_keeps_the_start(first, method):
    rng = np.random.RandomState(7)
    X = rng.randn(60, 3)
    y = X[:, 0] + rng.randn(60)
    w = rng.rand(60) + 0.1
    out = []
    for lib in (ngboost, ngboost_neo):
        kw = dict(tree_method=method) if lib is ngboost_neo else {}
        steps = []
        model = lib.NGBRegressor(n_estimators=first, verbose=False, random_state=1, **kw).fit(X, y)
        start = np.array(model.init_params, copy=True)
        steps.append(summary(model, X)[:3])
        model.set_params(n_estimators=0).partial_fit(X, y + 100)
        assert same(model.init_params, start)
        steps.append(summary(model, X)[:3])
        model.set_params(n_estimators=3).partial_fit(X, y + 2, sample_weight=w)
        assert same(model.init_params, start) and len(model.base_models) == first + 3
        steps.append(summary(model, X)[:3])
        # a new fit starts again, from the new targets and their weights
        model.fit(X, y + 100, sample_weight=w)
        assert not same(model.init_params, start)
        steps.append(summary(model, X)[:3])
        # and so does partial_fit on a model that was never fitted
        fresh = lib.NGBRegressor(n_estimators=2, verbose=False, random_state=1, **kw).partial_fit(X, y, sample_weight=w)
        steps.append(summary(fresh, X)[:3])
        out.append(steps)
    if method == "exact":
        assert out[0] == out[1]
    else:  # the same starting points, other trees
        assert [s[:2] for s in out[0]] == [s[:2] for s in out[1]]


# ---- predictions check their input once (87863c8) ------------------------------------


class SubclassedTree(DecisionTreeRegressor):
    """Not a plain tree for the reference's check, which goes by the exact type."""


BASES = {
    "default": lambda: None,
    "extra_tree": lambda: ExtraTreeRegressor(max_depth=3, random_state=0),
    "subclass": lambda: SubclassedTree(max_depth=3),
    "ridge": lambda: Ridge(),
    "monotonic": lambda: DecisionTreeRegressor(max_depth=3, monotonic_cst=[1, 0, 0, 0]),
}
INPUTS = ["plain", "inf", "beyond_float32", "nan", "dataframe", "sparse", "wide", "narrow", "float32", "integers", "list",
          "text", "one_dimension", "dataframe_with_nan", "dataframe_from_columns", "fortran", "fortran_float32", "strided",
          "reversed"]
_MODELS = {}


def fitted(base):
    if base not in _MODELS:
        rng = np.random.RandomState(0)
        X = rng.randn(120, 4)
        y = 1.5 * (X[:, 0] > 0.3) + rng.randn(120)
        made = []
        for lib in (ngboost, ngboost_neo):
            kw = {} if BASES[base]() is None else {"Base": BASES[base]()}
            made.append(lib.NGBRegressor(n_estimators=6, verbose=False, random_state=0, **kw).fit(X, y))
        _MODELS[base] = (made, X)
    return _MODELS[base]


def given(kind, X):
    X = X[:20].copy()
    if kind == "inf":
        X[3, 1] = np.inf
    elif kind == "beyond_float32":
        X[3, 1] = 1e300
    elif kind == "nan":
        X[::5, 2] = np.nan
    elif kind == "dataframe":
        return pd.DataFrame(X, columns=list("abcd"))
    elif kind == "sparse":
        return sparse.csr_matrix(X)
    elif kind == "wide":
        return np.hstack([X, X])
    elif kind == "narrow":
        return X[:, :2]
    elif kind == "float32":
        return X.astype(np.float32)
    elif kind == "integers":
        return np.round(X * 3).astype(np.int64)
    elif kind == "list":
        return X.tolist()
    elif kind == "text":
        return X.astype(str).astype(object)
    elif kind == "one_dimension":
        return X[:, 0]
    elif kind == "dataframe_with_nan":
        X[::5, 2] = np.nan
        return pd.DataFrame(X)
    elif kind == "dataframe_from_columns":  # (its values are stored column by column)
        return pd.DataFrame({f"c{j}": X[:, j] for j in range(X.shape[1])})
    elif kind == "fortran":
        return np.asfortranarray(X)
    elif kind == "fortran_float32":
        return np.asfortranarray(X.astype(np.float32))
    elif kind == "strided":
        return np.repeat(X, 2, axis=0)[::2]
    elif kind == "reversed":
        return X[::-1, ::-1][::-1, ::-1]
    return X


@pytest.mark.parametrize("kind", INPUTS)
@pytest.mark.parametrize("base", list(BASES))
def test_predictions_check_their_input_once(base, kind):
    """The values do not change; which error is raised, and when, does: with plain
    trees the input is checked before any tree, also when no tree is used. The
    check hands the trees a float32 copy in the layout of the input, which must
    not matter."""
    (ref, neo), X = fitted(base)
    for max_iter in (None, 0, 2):
        for method in ("pred_param", "predict"):
            def call(lib):
                model = ref if lib is ngboost else neo
                out = getattr(model, method)(given(kind, X), max_iter=max_iter)
                return np.asarray(out).tobytes(), np.shape(out)
            (r, r_warn), (m, m_warn) = both(call)
            assert r == m, (method, max_iter)
            assert r_warn == m_warn, (method, max_iter)


@pytest.mark.parametrize("base", list(BASES))
def test_the_layout_of_the_input_does_not_change_a_prediction(base):
    (ref, neo), X = fitted(base)
    for model in (ref, neo):
        want = model.pred_param(np.ascontiguousarray(X[:20]))
        for kind in ("fortran", "strided", "reversed"):
            assert same(model.pred_param(given(kind, X)), want), kind
        assert same(model.predict(given("dataframe_from_columns", X)), model.predict(X[:20]))


def test_a_model_without_trees_checks_its_input_too():
    rng = np.random.RandomState(3)
    X = rng.randn(30, 3)
    models = [lib.NGBRegressor(n_estimators=0, verbose=False).fit(X, X[:, 0]) for lib in (ngboost, ngboost_neo)]
    for kind in ("plain", "inf", "nan", "dataframe", "text"):
        (r, _), (m, _) = both(lambda lib: models[lib is ngboost_neo].pred_param(given(kind, np.c_[X, X[:, 0]])).tobytes())
        assert r == m, kind


# ---- survival times and events (26960cb) ---------------------------------------------


def test_survival_targets_as_lists_and_of_unequal_length():
    x = np.arange(12.0).reshape(6, 2)
    times, events = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [1, 0, 1, 0, 1, 1]
    for T, E in ((times, events), (np.array(times), np.array(events)), (times, [1]), (np.array(times), np.array([1, 0])),
                 (times, None), (np.array(times), np.ones(7)), (tuple(times), tuple(events))):
        (r, _), (m, _) = both(lambda lib: lib.helpers.Y_from_censored(T, E).tobytes())
        assert r == m, (T, E)

        def fit(lib):
            model = lib.NGBSurvival(Dist=lib.distns.Exponential, n_estimators=2, verbose=False, random_state=0)
            return summary(model.fit(x.tolist(), T, E), x)
        (r, _), (m, _) = both(fit)
        assert r == m, (T, E)
    def with_validation(lib):
        model = lib.NGBSurvival(n_estimators=1, verbose=False)
        return summary(model.fit(x, np.array(times), np.ones(6), X_val=x, T_val=np.array(times), E_val=np.array([1])), x)
    (r, _), (m, _) = both(with_validation)
    assert r == m and r[0] == "ValueError" and "inconsistent numbers of samples" in r[1]
