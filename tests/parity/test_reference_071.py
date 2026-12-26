"""What changed in the reference between the commit this port first followed
(bfd2e22) and its release 0.7.1: each of those behaviours, against the reference."""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import ngboost
import ngboost.distns as RD
import ngboost_neo
import ngboost_neo.distns as ND
from ngboost.helpers import Y_from_censored
from ngboost_neo import _core


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def both(make):
    """The reference's result and the port's, with the warnings each raised."""
    out = []
    for lib in (ngboost, ngboost_neo):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                value = make(lib)
            except Exception as e:  # pylint: disable=broad-except
                value = (type(e).__name__, str(e).replace("ngboost_neo", "ngboost"))
        out.append((value, sorted({(w.category.__name__, str(w.message)) for w in caught})))
    return out


def regression(lib, n_estimators=12, **kw):
    rng = np.random.RandomState(3)
    X = rng.randn(160, 4)
    y = X[:, 0] - X[:, 1] + rng.randn(160)
    return lib.NGBRegressor(n_estimators=n_estimators, verbose=False, random_state=1, **kw).fit(X, y), X


def test_the_reference_is_release_0_7_1():
    assert ngboost.__version__ == "0.7.1" == ngboost_neo.__reference_version__


def test_public_names():
    assert sorted(ngboost.__all__) == sorted(ngboost_neo.__all__)
    assert not hasattr(ngboost_neo, "load_ngboost_model") and not hasattr(ngboost_neo.helpers, "load_ngboost_model")
    public = lambda module: sorted(n for n in vars(module) if not n.startswith("_"))
    assert public(ngboost.helpers) == public(ngboost_neo.helpers)
    for name in ("NGBRegressor", "NGBClassifier", "NGBSurvival"):
        # the conversions of old pickles are gone from the reference
        assert ("__setstate__" in vars(getattr(ngboost, name))) is ("__setstate__" in vars(getattr(ngboost_neo, name))) is False


@pytest.mark.parametrize("max_iter", [None, 0, False, True, 1, 5, 11, 12, 13, 40, -1, -3, 2.0, 2.5, np.int64(3), np.float64(0.0)],
                         ids=repr)
def test_max_iter(max_iter):
    """0 is the starting distribution; None, and every number that is no iteration's
    index, all iterations."""
    (ref, X), (neo, _) = regression(ngboost), regression(ngboost_neo)
    assert same(ref.pred_param(X, max_iter), neo.pred_param(X, max_iter))
    assert same(ref.predict(X, max_iter=max_iter), neo.predict(X, max_iter=max_iter))
    assert same(ref.pred_dist(X, max_iter=max_iter).params["scale"], neo.pred_dist(X, max_iter=max_iter).params["scale"])
    a, b = ref.staged_predict(X, max_iter=max_iter), neo.staged_predict(X, max_iter=max_iter)
    assert len(a) == len(b) and all(same(u, v) for u, v in zip(a, b))
    a, b = ref.staged_pred_dist(X, max_iter=max_iter), neo.staged_pred_dist(X, max_iter=max_iter)
    assert len(a) == len(b) and all(same(u.params["loc"], v.params["loc"]) for u, v in zip(a, b))
    if max_iter is not None and max_iter == 0:
        assert len(b) == 0 and (neo.pred_param(X, max_iter) == neo.init_params).all()


def test_max_iter_zero_asks_no_base_learner():
    """With no iteration the reference never calls a tree, so the columns are not looked at."""
    (ref, X), (neo, _) = regression(ngboost), regression(ngboost_neo)
    narrow = np.zeros((5, 2))  # the model has 4 features
    assert same(ref.pred_param(narrow, 0), neo.pred_param(narrow, 0))
    assert same(ref.predict(narrow, max_iter=0), neo.predict(narrow, max_iter=0))
    (r, _), (n, _) = both(lambda lib: (ref if lib is ngboost else neo).pred_param(narrow, 1))
    assert isinstance(r, tuple) and isinstance(n, tuple) and r[0] == n[0] == "IndexError"


@pytest.mark.parametrize("classifier", [False, True])
@pytest.mark.parametrize("kind", ["list", "dataframe", "csr", "array", "float32", "with_nan"])
def test_staged_predictions_check_their_input(classifier, kind):
    rng = np.random.RandomState(12)
    X = rng.randn(40, 3)
    y = (X[:, 0] > 0).astype(int) if classifier else X[:, 0] + rng.randn(40)
    name = "NGBClassifier" if classifier else "NGBRegressor"
    models = [getattr(lib, name)(n_estimators=4, verbose=False, random_state=1).fit(X, y) for lib in (ngboost, ngboost_neo)]
    with_nan = X.copy()
    with_nan[::7, 1] = np.nan
    given = {"list": X.tolist(), "dataframe": pd.DataFrame(X), "csr": sparse.csr_matrix(X), "array": X,
             "float32": X.astype(np.float32), "with_nan": with_nan}[kind]
    for method in ("staged_predict",) + (("staged_predict_proba",) if classifier else ()):
        for max_iter in (None, 0, 2, 9):
            a, b = (getattr(m, method)(given, max_iter=max_iter) for m in models)
            assert len(a) == len(b) and all(same(u, v) for u, v in zip(a, b)), (method, max_iter)
    for bad in ([[1.0, np.inf, 0.0]], "text", [[1.0, 2.0]]):
        r, n = both(lambda lib: models[lib is ngboost_neo].staged_predict(bad))
        assert r[0][0] == n[0][0] and isinstance(r[0], tuple), bad


def test_feature_importances_of_trees_that_never_split():
    """A parameter whose trees are all single leaves has importances of zero, not NaN."""
    rng = np.random.RandomState(0)
    X = rng.randn(60, 3)
    y = X[:, 0] + rng.randn(60)
    out = []
    for lib, D in ((ngboost, RD), (ngboost_neo, ND)):
        from sklearn.tree import DecisionTreeRegressor
        stump = DecisionTreeRegressor(max_depth=3, min_samples_leaf=40)  # 60 rows: no split is allowed
        m = lib.NGBRegressor(Base=stump, n_estimators=5, verbose=False, random_state=0).fit(X, y)
        out.append(m.feature_importances_)
        m = lib.NGBRegressor(Dist=D.NormalFixedVar, n_estimators=5, verbose=False, random_state=0).fit(np.ones((60, 3)), y)
        out.append(m.feature_importances_)
    assert same(out[0], out[2]) and same(out[1], out[3])
    assert (out[2] == 0).all() and (out[3] == 0).all()


@pytest.mark.parametrize("small", [1e-3, 1e-10, 1e-12, 1e-200, 5e-324, 0.0])
def test_gamma_gradient_for_small_targets(small):
    """log(beta) + log(Y) in place of log(1e-10 + beta * Y): the kernel, and whole fits
    with their warnings."""
    rng = np.random.RandomState(1)
    params = np.ascontiguousarray(rng.randn(40, 2))
    y = np.exp(rng.randn(40))
    y[::4] = small
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        want = ngboost.manifold.manifold(ngboost.scores.LogScore, RD.Gamma)(params.T).d_score(y)
    got = _core.kernel_eval("Gamma", "LogScore", False, 0, 0.0, params, {"y": y}, "d_score")
    assert got.tobytes() == np.ascontiguousarray(want).tobytes()

    X = rng.randn(40, 3)

    def fit(lib):
        m = lib.NGBRegressor(Dist=lib.distns.Gamma, n_estimators=4, verbose=False, random_state=0).fit(X, y)
        return m.pred_param(X), m.evals_result["train"]["LOGSCORE"]

    (r, r_warn), (n, n_warn) = both(fit)
    if isinstance(r, tuple) and isinstance(r[0], str):
        assert r == n
    else:
        assert same(r[0], n[0]) and r[1] == n[1]
    assert r_warn == n_warn


@pytest.mark.parametrize("name", ["Exponential", "LogNormal"])
def test_censored_log_scores_in_the_tail(name):
    """logsf in place of log(1 - cdf + eps), and the hazard from logpdf - logsf: far
    beyond where the old forms stopped, with events and censored rows mixed."""
    from ngboost_neo import _native

    if name == "LogNormal" and not _native.log_ndtr_matches():
        pytest.skip("this build's log_ndtr differs from SciPy's in the last bit (GCC before 14 on arm64)")
    k = getattr(RD, name).n_params
    z = np.array([-40.0, -8.0, -1.0, -1e-9, 0.0, 0.2, 1.0, 5.0, 10.0, 30.0, 40.0, 200.0, 1000.0, 1e5])
    time = np.concatenate([1.7 * np.abs(z) + 1e-12, np.exp(0.3 + 1.7 * np.clip(z, -300, 300)), [0.0, 1e-300, 1e300]])
    n = len(time)
    rng = np.random.RandomState(5)
    for events in (np.zeros(n, bool), np.ones(n, bool), rng.rand(n) < 0.5):
        params = np.ascontiguousarray(np.tile([0.3, np.log(1.7)][:k] if k == 2 else [np.log(1.7)], (n, 1)))
        Y = Y_from_censored(time, events)
        M = ngboost.manifold.manifold(ngboost.scores.LogScore, ngboost.distns.utils.SurvivalDistnClass(getattr(RD, name)))
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            D = M(params.T)
            want_score, want_grad = D.score(Y), D.d_score(Y)
        targets = {"y": np.ascontiguousarray(time), "event": events.astype(np.uint8)}
        got_score = _core.kernel_eval(name, "LogScore", True, 0, 0.0, params, targets, "score")
        got_grad = _core.kernel_eval(name, "LogScore", True, 0, 0.0, params, targets, "d_score")
        for got, want in ((got_score, want_score), (got_grad, want_grad.reshape(n, k))):
            got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
            both_nan = np.isnan(got) & np.isnan(want)
            assert ((got.view(np.uint64) == want.view(np.uint64)) | both_nan).all()
    # the censored score keeps growing in the tail (the old one stopped at about 23 and 11.5)
    assert got_score[np.argmax(time[: len(z)])] > 50 or name == "LogNormal"


@pytest.mark.parametrize("name", ["Exponential", "LogNormal"])
def test_survival_fit_with_heavy_censoring(name):
    rng = np.random.RandomState(2)
    X = rng.randn(200, 3)
    T = np.exp(0.5 * X[:, 0] + 0.6 * rng.randn(200)) * np.where(rng.rand(200) < 0.1, 400.0, 1.0)
    E = rng.rand(200) < 0.4

    def fit(lib):
        m = lib.NGBSurvival(Dist=getattr(lib.distns, name), n_estimators=15, verbose=False, random_state=0)
        m.fit(X[:150], T[:150], E[:150], X_val=X[150:], T_val=T[150:], E_val=E[150:])
        return m.pred_param(X), m.evals_result

    (r, r_warn), (n, n_warn) = both(fit)
    assert same(r[0], n[0]) and r[1] == n[1] and r_warn == n_warn


@pytest.mark.parametrize("values", [[-2.0, -1.0, 1.0, 2.0], [1.0, 2.0, 3.0, 4.0], [3.0, 3.0, 3.0, 3.0], [0.0, 0.0]],
                         ids=["centered", "shifted", "constant", "zeros"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64])
def test_normal_fixed_mean_start(values, dtype):
    """The scale around 0, as its logarithm; with weights; in whole fits and in the library's start."""
    y = np.array(values, dtype=dtype)
    w = np.arange(1.0, len(y) + 1)
    for kw in ({}, {"sample_weight": w}):
        (r, r_warn), (n, n_warn) = both(lambda lib: lib.distns.NormalFixedMean.fit(y, **kw))
        assert same(r, n) and r_warn == n_warn
    X = np.arange(len(y), dtype=float).reshape(-1, 1)
    for score in ("LogScore", "CRPScore"):
        def fit(lib):
            m = lib.NGBRegressor(Dist=lib.distns.NormalFixedMean, Score=getattr(lib.scores, score), n_estimators=2,
                                 verbose=False, random_state=0).fit(X, y)
            return np.asarray(m.init_params), m.pred_param(X)
        (r, r_warn), (n, n_warn) = both(fit)
        if isinstance(r, tuple) and isinstance(r[0], str):
            assert r == n
        else:
            assert same(r[0], n[0]) and same(r[1], n[1])
        assert r_warn == n_warn
    if dtype is np.float64 and y.any():
        start, exact = _core.fit_marginal("NormalFixedMean", False, 0, 0.0, 3.0, {"y": np.ascontiguousarray(y)}, 1)
        assert same(np.asarray(start), np.asarray(RD.NormalFixedMean.fit(y)))


def test_best_val_loss_itr_is_an_index():
    """The model with the lowest validation loss has best_val_loss_itr + 1 trees."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 3))
    Y = X[:, 0] - X[:, 1] + rng.normal(size=200)
    models = [lib.NGBRegressor(n_estimators=500, learning_rate=0.1, verbose=False, random_state=0)
              .fit(X[:100], Y[:100], X_val=X[100:], Y_val=Y[100:], early_stopping_rounds=10) for lib in (ngboost, ngboost_neo)]
    ref, neo = models
    assert ref.best_val_loss_itr == neo.best_val_loss_itr and ref.evals_result == neo.evals_result
    best = neo.best_val_loss_itr
    assert same(ref.pred_param(X[100:], best + 1), neo.pred_param(X[100:], best + 1))
    loss = -neo.pred_dist(X[100:], max_iter=best + 1).logpdf(Y[100:]).mean()
    np.testing.assert_allclose(loss, neo.evals_result["val"]["LOGSCORE"][best])


TYPES = (bool, np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64, np.float16, np.float32)
TYPED = [(n, "LogScore") for n in ("Normal", "NormalFixedMean", "Laplace", "T", "Cauchy", "LogNormal", "Exponential", "Gamma",
                                   "Weibull", "HalfNormal", "Poisson", "NegativeBinomial")]
TYPED += [(n, "CRPScore") for n in ("Normal", "NormalFixedMean", "Laplace", "LogNormal", "Exponential")]


@pytest.mark.parametrize("name,score", TYPED, ids=[f"{n}-{s}" for n, s in TYPED])
def test_targets_of_every_number_type(name, score):
    """NumPy computes a function of the targets alone in a type that follows theirs:
    np.log(Y) of Gamma's gradient (since 0.7.1) is float16 for 8-bit integers and
    float32 for 16-bit ones, and HalfNormal's Y**2 wraps around in small integers.
    Whatever the type, the fit is the reference's."""
    rng = np.random.RandomState(0)
    X = rng.randn(160, 4)
    base = np.clip(np.round(np.exp(1.5 + 0.5 * X[:, 0] + 0.4 * rng.randn(160))), 1, 100)
    for t in TYPES:
        if t is bool and name in ("Gamma", "LogNormal", "Weibull", "Exponential"):
            continue  # these need targets above 0
        for factor in (1, 3) if t is not bool else (1,):
            y = (base * factor).astype(t) if t is not bool else base > 4

            def fit(lib):
                np.random.seed(0)
                m = lib.NGBRegressor(Dist=getattr(lib.distns, name), Score=getattr(lib.scores, score), n_estimators=4,
                                     verbose=False, random_state=1).fit(X[:120], y[:120], X_val=X[120:], Y_val=y[120:])
                return m.pred_param(X).tobytes(), repr(m.evals_result)

            (r, r_warn), (n, n_warn) = both(fit)
            assert r == n, (np.dtype(t), factor)
            assert r_warn == n_warn, (np.dtype(t), factor)
