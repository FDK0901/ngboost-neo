"""libngboost through its C interface, against the Python reference.

Build it first: cmake -S . -B build-lib -G Ninja -DNGB_BUILD_PYTHON=OFF -DNGB_BUILD_LIB=ON
(or point NGBOOST_LIB at the shared library)."""
import ctypes as C
import glob
import os

import numpy as np
import pytest
import scipy.stats as st
from scipy import sparse
from sklearn.tree import DecisionTreeRegressor

import ngboost
import ngboost.distns as RD
from ngboost.scores import CRPScore, LogScore

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
FOUND = [os.environ.get("NGBOOST_LIB", "")] + glob.glob(os.path.join(ROOT, "build-lib", "libngboost.*"))
FOUND = [f for f in FOUND if f.endswith((".so", ".dylib"))]
if not FOUND:
    pytest.skip("libngboost is not built", allow_module_level=True)
L = C.CDLL(FOUND[0])
I64, P = C.c_int64, C.c_void_p
L.ngb_last_error.restype = L.ngb_version.restype = L.ngb_distribution_names.restype = C.c_char_p
for _f in ("n_params", "n_iterations", "best_iteration", "train_loss", "val_loss", "target_dim"):
    getattr(L, "ngb_model_" + _f).restype = I64
L.ngb_dist_n_params.restype = I64
# The comparisons with the Python reference are bit for bit where NumPy computes
# exp and log with the C library, as this library does. On x86-64 with AVX-512
# NumPy has its own, whose last bits differ now and then; that can change which
# of two equally good splits is taken, so there the models are not comparable.
from ngboost_neo import _native  # noqa: E402

# The library computes exp, log, log1p and power with the C library. NumPy does too
# ("libm"; on x86-64 it also turns the sign of a NaN result, "libm+nan", which no fit
# here produces), except with AVX-512, where it has its own vector code ("numpy").
SAME_MATH = all(v in ("libm", "libm+nan") for v in _native.ensure_numpy_backends()["math"].values())
same_math = pytest.mark.skipif(not SAME_MATH, reason="NumPy uses its own AVX-512 exp and log here; the library uses the C library's")
LINUX_BLAS = os.name == "posix" and os.uname().sysname == "Linux"
if LINUX_BLAS:
    _libs = glob.glob(os.path.join(os.path.dirname(np.__file__), "..", "numpy.libs", "*openblas*"))
    assert L.ngb_use_blas(_libs[0].encode()) == 0, L.ngb_last_error()


class NgbError(Exception):
    pass


def ok(code):
    if code:
        raise NgbError(code, L.ngb_last_error().decode())


def ptr(a):
    return None if a is None else a.ctypes.data_as(P)


def options(**kw):
    o = P()
    ok(L.ngb_options_new(C.byref(o)))
    for k, v in kw.items():
        text = str(v).lower() if isinstance(v, bool) or v is None else str(v)
        ok(L.ngb_options_set(o, k.encode(), text.encode()))
    return o


def dataset(X, y=None, event=None, weight=None):
    d = P()
    if sparse.issparse(X):
        X = X.tocsr()
        a, b, c = X.indptr.astype(np.int64), X.indices.astype(np.int64), X.data.astype(np.float64)
        ok(L.ngb_dataset_csr(ptr(a), ptr(b), ptr(c), I64(X.shape[0]), I64(X.shape[1]), C.byref(d)))
    else:
        X = np.ascontiguousarray(X, dtype=np.float64)
        ok(L.ngb_dataset_dense(ptr(X), I64(X.shape[0]), I64(X.shape[1]), C.byref(d)))
    if y is not None:
        y = np.ascontiguousarray(y, dtype=np.float64)
        ok(L.ngb_dataset_set_target(d, ptr(y), I64(len(y)), I64(1 if y.ndim == 1 else y.shape[1])))
    if event is not None:
        event = np.ascontiguousarray(event, dtype=np.uint8)
        ok(L.ngb_dataset_set_event(d, ptr(event), I64(len(event))))
    if weight is not None:
        weight = np.ascontiguousarray(weight, dtype=np.float64)
        ok(L.ngb_dataset_set_weight(d, ptr(weight), I64(len(weight))))
    return d


def train(o, d, val=None, dist=None, learner=None, callbacks=None):
    m = P()
    ok(L.ngb_train(o, d, val, dist and C.byref(dist), learner and C.byref(learner),
                   callbacks and C.byref(callbacks), C.byref(m)))
    return m


def predict(m, X, max_iter=-1, what="predict_params", width=None):
    d = dataset(X)
    width = width or L.ngb_model_n_params(m)
    out = np.empty((X.shape[0], width))
    ok(getattr(L, "ngb_model_" + what)(m, d, I64(max_iter), ptr(out)))
    L.ngb_dataset_free(d)
    return out


def losses(m, which):
    f = getattr(L, f"ngb_model_{which}_loss")
    out = np.empty(f(m, None, I64(0)))
    f(m, ptr(out), I64(len(out)))
    return list(out)


SCALE = lambda X: np.exp(0.3 * X[:, 0])  # noqa: E731


def problem(name, n=260):
    rng = np.random.RandomState(6)
    X = rng.randn(n, 5)
    s, loc = SCALE(X), X[:, 1]
    p = 1 / (1 + np.exp(-X[:, 0]))
    y = {
        "Gamma": lambda: rng.gamma(2, s), "Weibull": lambda: s * rng.weibull(1.5, n), "Exponential": lambda: rng.exponential(s),
        "LogNormal": lambda: np.exp(loc + 0.3 * rng.randn(n)), "HalfNormal": lambda: np.abs(s * rng.randn(n)),
        "Poisson": lambda: rng.poisson(2 * s), "NegativeBinomial": lambda: rng.negative_binomial(2, 0.4, n),
        "Beta": lambda: rng.beta(2 * s, 2), "LogitNormal": lambda: 1 / (1 + np.exp(-loc - 0.3 * rng.randn(n))),
        "BetaBinomial": lambda: rng.binomial(1, p), "BetaBinomialEstN": lambda: rng.binomial(9, rng.beta(2 * p + 0.1, 2)),
        "Bernoulli": lambda: rng.binomial(1, p), "BetaBernoulli": lambda: rng.binomial(1, p),
        "Categorical": lambda: rng.randint(0, 4, n),
        "MultivariateNormal": lambda: np.c_[loc, loc + s] + rng.randn(n, 2),
    }.get(name, lambda: loc + s * rng.standard_t(5, n))()
    return X, np.asarray(y)


NAMES = L.ngb_distribution_names().decode().split(",")
CLASSES = ("Bernoulli", "Categorical", "BetaBernoulli")
# reached by another search than SciPy's: hand over the reference's starting point
OTHER_START = ("Beta", "Poisson", "NegativeBinomial", "MultivariateNormal")


def reference(name):
    if name == "Categorical":
        return RD.k_categorical(4)
    if name == "MultivariateNormal":
        return RD.MultivariateNormal(2)
    if name == "CauchyFixedVar":
        from ngboost.distns.cauchy import CauchyFixedVar

        return CauchyFixedVar
    return getattr(RD, name)


def fit_both(name, score="LogScore", base=None, lib_options=None, X=None, y=None, fit=None, **kw):
    if X is None:
        X, y = problem(name)
    n = 200
    Est = ngboost.NGBClassifier if name in CLASSES else ngboost.NGBRegressor
    kw = dict(dict(n_estimators=8, learning_rate=0.1), **kw)
    np.random.seed(9)
    base = dict(dict(max_depth=3), **(base or {}))
    ref = Est(Dist=reference(name), Score={"LogScore": LogScore, "CRPScore": CRPScore}[score], verbose=False,
              random_state=4, Base=DecisionTreeRegressor(**base), **kw)
    ref.fit(X[:n], y[:n], X_val=X[n:], Y_val=y[n:])
    o = dict(kw, distribution=name, score=score, random_state=4, sampling_seed=9, **base)
    o.update(lib_options or {})
    if name in OTHER_START:
        o["init_params"] = ",".join(repr(float(v)) for v in np.ravel(ref.init_params))
    m = train(options(**o), dataset(X[:n], y[:n]), dataset(X[n:], y[n:]))
    return ref, m, X, y


@same_math
@pytest.mark.parametrize("name", NAMES)
def test_same_model(name):
    """Every distribution: parameters, losses and predictions of the reference."""
    ref, m, X, y = fit_both(name)
    assert losses(m, "train") == list(ref.evals_result["train"]["LOGSCORE"])
    assert losses(m, "val") == list(ref.evals_result["val"]["LOGSCORE"])
    params = predict(m, X)
    assert params.tobytes() == np.ascontiguousarray(ref.pred_param(X)).tobytes()
    if name in CLASSES:
        prob = ref.predict_proba(X)
        np.testing.assert_allclose(predict(m, X, what="predict_proba", width=prob.shape[1]), prob, rtol=1e-12)
        np.testing.assert_array_equal(predict(m, X, what="predict", width=1).ravel(), ref.predict(X))
    else:
        want = np.asarray(ref.predict(X), dtype=float).reshape(len(X), -1)
        np.testing.assert_allclose(predict(m, X, what="predict", width=want.shape[1]), want, rtol=1e-10)
    imp = np.empty((params.shape[1], X.shape[1]))
    ok(L.ngb_model_feature_importances(m, ptr(imp)))
    np.testing.assert_allclose(imp, ref.feature_importances_, atol=1e-12)
    L.ngb_model_free(m)


@same_math
@pytest.mark.parametrize("name", ["Normal", "LogNormal", "Exponential", "Laplace", "NormalFixedVar", "NormalFixedMean"])
def test_crps(name):
    ref, m, X, _ = fit_both(name, "CRPScore")
    assert predict(m, X).tobytes() == np.ascontiguousarray(ref.pred_param(X)).tobytes()


@pytest.mark.parametrize("base,kw", [
    (dict(max_features="sqrt", splitter="random"), dict(minibatch_frac=0.6, col_sample=0.7)),
    (dict(max_leaf_nodes=6, max_depth=None, criterion="absolute_error"), dict(natural_gradient=False)),
    (dict(ccp_alpha=0.01, min_samples_leaf=0.05, min_samples_split=7), dict(tol=1e-2)),
    (dict(max_features=0.5, min_weight_fraction_leaf=0.1, min_impurity_decrease=1e-3), {}),
    (dict(monotonic_cst=[1, 0, -1, 0, 0]), {}),
])
@same_math
def test_options(base, kw):
    text = {"monotonic_cst": "1,0,-1,0,0"} if "monotonic_cst" in base else {}
    ref, m, X, _ = fit_both("Normal", base=base, lib_options=text, **kw)
    assert predict(m, X).tobytes() == np.ascontiguousarray(ref.pred_param(X)).tobytes()


@same_math
def test_sparse_input():
    X, y = problem("Normal")
    X = sparse.csr_matrix(X * (np.random.RandomState(1).rand(*X.shape) < 0.4))
    ref, m, X, _ = fit_both("Normal", X=X, y=y)
    assert predict(m, X).tobytes() == np.ascontiguousarray(ref.pred_param(X)).tobytes()
    assert predict(m, X.toarray()).tobytes() == predict(m, X).tobytes()
    a, b = (train(options(tree_method="hist", n_estimators=10), dataset(Z, y)) for Z in (X, X.toarray()))
    assert predict(a, X).tobytes() == predict(b, X).tobytes()


@same_math
def test_missing_weights_survival_and_early_stopping():
    X, y = problem("LogNormal", 400)
    w, event = np.random.RandomState(1).rand(400), np.random.RandomState(2).randint(0, 2, 400)
    ref = ngboost.NGBSurvival(Dist=RD.LogNormal, n_estimators=8, verbose=False, random_state=0).fit(X, y, event)
    m = train(options(distribution="LogNormal", n_estimators=8), dataset(X, y, event))
    assert predict(m, X).tobytes() == np.ascontiguousarray(ref.pred_param(X)).tobytes()
    X, y = problem("Normal", 400)
    X[np.random.RandomState(0).rand(*X.shape) < 0.1] = np.nan
    kw = dict(n_estimators=200, learning_rate=0.3, early_stopping_rounds=5, validation_fraction=0.25)
    ref = ngboost.NGBRegressor(verbose=False, random_state=0, **kw).fit(X, y, sample_weight=w)
    m = train(options(**kw), dataset(X, y, weight=w))
    assert L.ngb_model_n_iterations(m) == len(ref.scalings) < 200
    assert L.ngb_model_best_iteration(m) == ref.best_val_loss_itr
    assert predict(m, X).tobytes() == np.ascontiguousarray(ref.pred_param(X)).tobytes()
    assert predict(m, X, 7).tobytes() == np.ascontiguousarray(ref.pred_param(X, max_iter=7)).tobytes()
    # the reference's max_iter: 0 is the starting distribution, None and anything
    # that is no iteration's index all iterations
    for k in (0, 1, len(ref.scalings) - 1, len(ref.scalings), len(ref.scalings) + 3, -1, -7):
        assert predict(m, X, k).tobytes() == np.ascontiguousarray(ref.pred_param(X, max_iter=k)).tobytes(), k
    assert predict(m, X, 0, "predict", 1).tobytes() == np.ascontiguousarray(ref.predict(X, max_iter=0)).reshape(-1, 1).tobytes()
    s = C.c_double()
    ok(L.ngb_model_score(m, dataset(X, y), I64(-1), C.byref(s)))
    assert s.value == -ref.score(X, y)


def test_continue_and_files(tmp_path):
    """Training on after a round trip through a file equals training on."""
    X, y = problem("NegativeBinomial")
    o = options(distribution="NegativeBinomial", n_estimators=5, minibatch_frac=0.7, col_sample=0.6)
    d = dataset(X, y)
    a, path = train(o, d), str(tmp_path / "m.ngb").encode()
    ok(L.ngb_model_save(a, path))
    b = P()
    ok(L.ngb_model_load(path, None, None, C.byref(b)))
    assert predict(a, X).tobytes() == predict(b, X).tobytes()
    for m in (a, b):
        ok(L.ngb_model_continue(m, I64(4), d, None, None))
        assert L.ngb_model_n_iterations(m) == 9
    assert predict(a, X).tobytes() == predict(b, X).tobytes()


@pytest.mark.parametrize("name", NAMES)
def test_models_exported_from_python(name, tmp_path):
    """Trained in Python, served and trained further by the library."""
    import ngboost_neo
    import ngboost_neo.distns as ND
    from ngboost_neo.export import export_model

    X, y = problem(name)
    if name == "CauchyFixedVar":
        from ngboost_neo.distns.cauchy import CauchyFixedVar as dist
    else:
        dist = {"Categorical": lambda: ND.k_categorical(4), "MultivariateNormal": lambda: ND.MultivariateNormal(2)}.get(
            name, lambda: getattr(ND, name))()
    Est = ngboost_neo.NGBClassifier if name in CLASSES else ngboost_neo.NGBRegressor
    for kw in (dict(), dict(tree_method="hist", Base=DecisionTreeRegressor(max_depth=2, random_state=1), col_sample=0.5)):
        est = Est(Dist=dist, n_estimators=5, verbose=False, random_state=3, **kw).fit(X, y)
        export_model(est, tmp_path / "m")
        m = P()
        ok(L.ngb_model_load(str(tmp_path / "m").encode(), None, None, C.byref(m)))
        assert predict(m, X).tobytes() == np.ascontiguousarray(est.pred_param(X)).tobytes()
        ok(L.ngb_model_continue(m, I64(2), dataset(X, y), None, None))
        assert L.ngb_model_n_iterations(m) == 7


def test_export_refuses_what_the_library_lacks(tmp_path):
    from sklearn.linear_model import Ridge

    import ngboost_neo
    from ngboost_neo.export import export_model

    X, y = problem("Normal")

    class Mine(ngboost_neo.distns.Normal):
        pass

    for kw, text in ((dict(Dist=Mine), "built-in"), (dict(Base=Ridge()), "trees")):
        est = ngboost_neo.NGBRegressor(n_estimators=2, verbose=False, **kw).fit(X, y)
        with pytest.raises(ValueError, match=text):
            export_model(est, tmp_path / "m")
    with pytest.raises(ValueError, match="not fitted"):
        export_model(ngboost_neo.NGBRegressor(), tmp_path / "m")


def test_damaged_files():
    """Truncated or altered bytes give an error or a model, never a crash."""
    X, y = problem("Normal")
    m = train(options(n_estimators=2), dataset(X, y))
    size = I64()
    ok(L.ngb_model_to_bytes(m, None, I64(0), C.byref(size)))
    blob = (C.c_char * size.value)()
    ok(L.ngb_model_to_bytes(m, blob, size, C.byref(size)))
    raw = bytes(blob)
    rng = np.random.RandomState(0)
    refused = 0
    cases = [raw[: rng.randint(len(raw))] for _ in range(100)] + [raw + b"x", b""]
    for _ in range(400):
        b = bytearray(raw)
        for _ in range(rng.randint(1, 4)):
            b[rng.randint(8, len(b))] = rng.randint(256)
        cases.append(bytes(b))
    for b in cases:
        out = P()
        code = L.ngb_model_from_bytes(C.c_char_p(b) if b else C.c_char_p(b"\0"), I64(len(b)), None, None, C.byref(out))
        refused += code != 0
        if code == 0:
            q = np.empty((len(X), 2))
            L.ngb_model_predict_params(out, dataset(X), I64(-1), ptr(q))
            L.ngb_model_free(out)
    assert refused >= 102


def test_errors():
    X, y = problem("Normal")
    for kw, text in [(dict(distribution="Nope"), "unknown distribution"), (dict(n_estimators="x"), "not an integer"),
                     (dict(nope=1), "unknown option"), (dict(max_depth=0), "out of range"),
                     (dict(distribution="Gamma", score="CRPScore"), "has no CRPScore"),
                     (dict(distribution="Gamma"), "targets > 0"), (dict(tree_method="hist", criterion="absolute_error"), "exact"),
                     (dict(monotonic_cst="1,0"), "monotonic_cst"), (dict(init_params="1"), "init_params"),
                     (dict(device="tpu"), "device")]:
        with pytest.raises(NgbError, match=text):
            train(options(**kw), dataset(X, y))
    with pytest.raises(NgbError, match="no targets"):
        train(options(), dataset(X))
    with pytest.raises(NgbError, match="NULL"):
        ok(L.ngb_train(None, None, None, None, None, None, C.byref(P())))
    m = train(options(n_estimators=1), dataset(X, y))
    with pytest.raises(NgbError, match="features"):
        predict(m, X[:, :3])
    with pytest.raises(NgbError, match="infinite"):
        dataset(np.full((2, 2), np.inf))


@pytest.mark.parametrize("name", ["Normal", "Gamma", "Categorical", "NegativeBinomial", "LogitNormal"])
def test_devices(name):
    """On every device this build has: the trees of the CPU's histogram mode."""
    devices = [d for d in (b"cuda", b"rocm", b"mlx") if L.ngb_device_available(d)]
    if not devices:
        pytest.skip("no GPU in this build")
    X, y = problem(name, 3000)
    kw = dict(distribution=name, n_estimators=10, learning_rate=0.1)
    cpu = predict(train(options(tree_method="hist", **kw), dataset(X, y)), X)
    for d in devices:
        m = train(options(device=d.decode(), **kw), dataset(X, y))
        np.testing.assert_allclose(predict(m, X), cpu, rtol=1e-6, atol=1e-8)
        # (with MLX a metric that is a sum over counts is scored on the CPU)
        assert bool(L.ngb_model_on_device(m)) is (name != "NegativeBinomial" or d != b"mlx")


@pytest.mark.parametrize("name", ["NegativeBinomial", "BetaBinomial", "BetaBinomialEstN", "LogitNormal"])
def test_histogram_mode_draws_no_samples(name):
    """Histogram mode takes the metric these estimate from samples exactly: the
    seed of the samples does not matter there, and it does in exact mode."""
    X, y = problem(name, 600)
    kw = dict(distribution=name, n_estimators=8, size=1 if name == "BetaBinomial" else 0)

    def fit(method, seed):
        return predict(train(options(tree_method=method, sampling_seed=seed, **kw), dataset(X, y)), X)

    assert fit("hist", 1).tobytes() == fit("hist", 2).tobytes()
    assert fit("exact", 1).tobytes() != fit("exact", 2).tobytes()


def test_histogram_mode_samples_where_the_counts_cannot_be_summed():
    """A negative binomial with a mean of exp(25): more counts carry weight than the
    sum takes, so the metric is sampled as in the exact mode. On a GPU the device
    reports such rows and the CPU computes that step."""
    X, y = problem("NegativeBinomial", 600)
    kw = dict(distribution="NegativeBinomial", n_estimators=4, init_params="25,0", tree_method="hist")

    def fit(seed, **more):
        m = train(options(sampling_seed=seed, **kw, **more), dataset(X, y))
        return m, predict(m, X)

    one, other = fit(1)[1], fit(2)[1]
    assert np.isfinite(one).all() and one.tobytes() != other.tobytes()
    assert fit(1)[1].tobytes() == one.tobytes()
    for d in (b"cuda", b"rocm"):
        if L.ngb_device_available(d):
            m, got = fit(1, device=d.decode())
            assert L.ngb_model_on_device(m) and np.isfinite(got).all()
            assert np.abs(got - one).max() < 0.5  # the same start, four small steps with sampled metrics


def train_together(shards, **kw):
    """One library worker per shard (threads here), joined by a tracker."""
    import threading

    n, tracker = len(shards), P()
    ok(L.ngb_tracker_start(I64(n), 0, 60, C.byref(tracker)))
    models, errors = [None] * n, [None] * n

    def work(rank):
        try:
            o = options(n_workers=n, worker_rank=rank, tracker_port=L.ngb_tracker_port(tracker), n_threads=2, **kw)
            models[rank] = train(o, dataset(*shards[rank]))
        except NgbError as e:
            errors[rank] = e

    threads = [threading.Thread(target=work, args=(r,)) for r in range(n)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    if any(errors):
        L.ngb_tracker_free(tracker)
        raise next(e for e in errors if e)
    ok(L.ngb_tracker_wait(tracker))
    L.ngb_tracker_free(tracker)
    return models


@same_math
@pytest.mark.parametrize("name", ["Normal", "T", "Gamma", "Weibull", "LogNormal", "Categorical", "Laplace"])
def test_distributed_equals_the_python_model(name):
    """Library workers build the model that the Python package builds in one
    process with tree_method="hist": same starting point, trees and steps."""
    import ngboost_neo
    import ngboost_neo.distns as ND

    X, y = problem(name, 900)
    w = np.random.RandomState(3).rand(900) + 0.5
    cuts = [0, 200, 550, 900]
    shards = [(X[a:b], y[a:b], None, w[a:b]) for a, b in zip(cuts, cuts[1:])]
    kw = dict(n_estimators=12, learning_rate=0.1, col_sample=0.6, random_state=4)
    models = train_together(shards, distribution=name, **kw)
    Est = ngboost_neo.NGBClassifier if name in CLASSES else ngboost_neo.NGBRegressor
    dist = ND.k_categorical(4) if name == "Categorical" else getattr(ND, name)
    ref = Est(Dist=dist, tree_method="hist", verbose=False, **kw).fit(X, y, sample_weight=w)
    want = np.ascontiguousarray(ref.pred_param(X)).tobytes()
    for m in models:
        assert predict(m, X).tobytes() == want
    init = np.empty(L.ngb_model_n_params(models[0]))
    ok(L.ngb_model_init_params(models[0], ptr(init)))
    assert init.tobytes() == np.asarray(ref.init_params, dtype=float).ravel().tobytes()


@same_math
@pytest.mark.parametrize("base", [
    dict(max_leaf_nodes=8, max_depth=6, ccp_alpha=0.005),
    dict(max_depth=4, monotonic_cst=[1, 0, -1, 0, 0]),
    dict(max_depth=5, max_features=3, splitter="random"),
    dict(max_leaf_nodes=10, max_depth=None, max_features="sqrt"),
])
def test_histogram_options(base):
    """The tree options of histogram mode: the library and the Python package grow the same trees."""
    import ngboost_neo

    X, y = problem("Normal", 1500)
    kw = dict(n_estimators=10, learning_rate=0.1, col_sample=0.8, random_state=5)
    ref = ngboost_neo.NGBRegressor(Base=DecisionTreeRegressor(**base), tree_method="hist", verbose=False, **kw).fit(X, y)
    text = {k: (",".join(map(str, v)) if isinstance(v, list) else v) for k, v in base.items()}
    m = train(options(tree_method="hist", **text, **kw), dataset(X, y))
    assert predict(m, X).tobytes() == np.ascontiguousarray(ref.pred_param(X)).tobytes()
    Xs = sparse.csr_matrix(X * (np.abs(X) > 0.5))
    a, b = (predict(train(options(tree_method="hist", **text, **kw), dataset(Z, y)), Xs) for Z in (Xs, Xs.toarray()))
    assert a.tobytes() == b.tobytes()
    for bad in (dict(criterion="absolute_error"), dict(categorical_features="1"), dict(max_depth="none"), dict(monotonic_cst="1,0")):
        with pytest.raises(NgbError):
            train(options(tree_method="hist", **bad), dataset(X, y))


@pytest.mark.parametrize("name", ["Gamma", "NegativeBinomial", "LogitNormal", "BetaBinomialEstN"])
def test_distributed_equals_one_process(name):
    """Without Python in the comparison: workers against one process of the library.
    Also for the metrics the exact mode samples, which histogram mode takes exactly."""
    X, y = problem(name, 900)
    kw = dict(distribution=name, n_estimators=10, learning_rate=0.1, col_sample=0.6, tree_method="hist")
    models = train_together([(X[:400], y[:400]), (X[400:], y[400:])], **kw)
    single = predict(train(options(**kw), dataset(X, y)), X)
    assert all(predict(m, X).tobytes() == single.tobytes() for m in models)


@same_math
def test_categorical_features(tmp_path):
    """Trees that split on sets of categories: the reference's model, and files that carry it."""
    import ngboost_neo
    from ngboost_neo.export import export_model

    rng = np.random.RandomState(0)
    X = rng.randn(400, 5)
    X[:, 1] = rng.randint(0, 7, 400)
    X[:, 3] = rng.choice([10.0, 20.5, -3.0, 7.0], 400)
    y = X[:, 0] + np.where(np.isin(X[:, 1], [1, 4]), 2.0, -1.0) + (X[:, 3] == 20.5) + rng.randn(400) * 0.3
    X[rng.rand(400) < 0.1, 1] = np.nan
    X_new = X.copy()
    X_new[:30, 1], X_new[30:60, 3] = 99, 0.25
    for splitter in ("best", "random"):
        base = DecisionTreeRegressor(max_depth=4, categorical_features=[1, 3], splitter=splitter)
        kw = dict(n_estimators=6, learning_rate=0.2, minibatch_frac=0.7, random_state=3)
        ref = ngboost.NGBRegressor(Base=base, verbose=False, **kw).fit(X, y)
        m = train(options(categorical_features="1,3", max_depth=4, splitter=splitter, **kw), dataset(X, y))
        want = np.ascontiguousarray(ref.pred_param(X_new)).tobytes()
        assert predict(m, X_new).tobytes() == want
        path = str(tmp_path / "m.ngb").encode()
        ok(L.ngb_model_save(m, path))
        assert open(path, "rb").read(8) == b"NGBOOST2"
        back = P()
        ok(L.ngb_model_load(path, None, None, C.byref(back)))
        assert predict(back, X_new).tobytes() == want
        neo = ngboost_neo.NGBRegressor(Base=base, verbose=False, **kw).fit(X, y)
        export_model(neo, tmp_path / "e.ngb")
        ok(L.ngb_model_load(str(tmp_path / "e.ngb").encode(), None, None, C.byref(back)))
        assert predict(back, X_new).tobytes() == want
        ok(L.ngb_model_continue(back, I64(2), dataset(X, y), None, None))
    plain = train(options(n_estimators=2), dataset(X[:, [0, 2, 4]], y))
    ok(L.ngb_model_save(plain, path))
    assert open(path, "rb").read(8) == b"NGBOOST1"
    for kw, text in ((dict(tree_method="hist"), "exact"), (dict(categorical_features="7"), "does not have"),
                     (dict(categorical_features="1", criterion="absolute_error"), "absolute_error")):
        with pytest.raises(NgbError, match=text):
            train(options(**dict(dict(categorical_features="1,3", n_estimators=2), **kw)), dataset(X, y))


def test_distributed_survival_and_failures():
    import ngboost_neo
    import ngboost_neo.distns as ND

    X, y = problem("LogNormal", 600)
    event = np.random.RandomState(2).randint(0, 2, 600)
    # only the first worker has censored rows
    shards = [(X[:300], y[:300], event[:300]), (X[300:], y[300:])]
    models = train_together(shards, distribution="LogNormal", n_estimators=8)
    all_events = np.r_[event[:300], np.ones(300, dtype=int)]
    ref = ngboost_neo.NGBSurvival(Dist=ND.LogNormal, tree_method="hist", n_estimators=8, verbose=False, random_state=0)
    ref.fit(X, y, all_events)
    if SAME_MATH:
        assert predict(models[1], X).tobytes() == np.ascontiguousarray(ref.pred_param(X)).tobytes()
    with pytest.raises(NgbError, match="targets > 0|lost the connection|starting fit"):
        train_together([(X[:300], y[:300]), (X[300:], -y[300:])], distribution="Gamma", n_estimators=3)
    with pytest.raises(NgbError, match="exact"):
        train_together(shards[:1], tree_method="exact")


# ---- distribution functions ---------------------------------------------------

SCIPY = {
    "Normal": lambda p: st.norm(p[:, 0], np.exp(p[:, 1])), "NormalFixedVar": lambda p: st.norm(p[:, 0], 1),
    "NormalFixedMean": lambda p: st.norm(0, np.exp(p[:, 0])), "LogNormal": lambda p: st.lognorm(np.exp(p[:, 1]), scale=np.exp(p[:, 0])),
    "Exponential": lambda p: st.expon(scale=np.exp(p[:, 0])), "Laplace": lambda p: st.laplace(p[:, 0], np.exp(p[:, 1])),
    "HalfNormal": lambda p: st.halfnorm(scale=np.exp(p[:, 0])), "Gamma": lambda p: st.gamma(np.exp(p[:, 0]), scale=np.exp(-p[:, 1])),
    "Poisson": lambda p: st.poisson(np.exp(p[:, 0])), "Weibull": lambda p: st.weibull_min(np.exp(p[:, 0]), scale=np.exp(p[:, 1])),
    "T": lambda p: st.t(np.exp(p[:, 2]), p[:, 0], np.exp(p[:, 1])), "TFixedDf": lambda p: st.t(3, p[:, 0], np.exp(p[:, 1])),
    "TFixedDfFixedVar": lambda p: st.t(3, p[:, 0], 1), "Cauchy": lambda p: st.cauchy(p[:, 0], np.exp(p[:, 1])),
    "CauchyFixedVar": lambda p: st.cauchy(p[:, 0], 1), "Beta": lambda p: st.beta(np.exp(p[:, 0]), np.exp(p[:, 1])),
    "BetaBinomial": lambda p: st.betabinom(7, np.exp(p[:, 0]), np.exp(p[:, 1])),
    "BetaBinomialEstN": lambda p: st.betabinom(np.floor(np.exp(p[:, 2])), np.exp(p[:, 0]), np.exp(p[:, 1])),
    "NegativeBinomial": lambda p: st.nbinom(np.exp(p[:, 1]), np.exp(p[:, 1]) / (np.exp(p[:, 0]) + np.exp(p[:, 1]))),
}


def dist_handle(name):
    h = P()
    ok(L.ngb_dist_new(options(distribution=name, size={"BetaBinomial": 7, "Categorical": 4, "MultivariateNormal": 2}.get(name, 0)), C.byref(h)))
    return h


@pytest.mark.parametrize("name", SCIPY)
def test_cdf_quantile_sample(name):
    h = dist_handle(name)
    rng = np.random.RandomState(0)
    n, k = 400, L.ngb_dist_n_params(h)
    p = np.ascontiguousarray(rng.randn(n, k) * 0.7)
    if name == "BetaBinomialEstN":
        p[:, 2] = np.log(rng.randint(3, 30, n) + 0.5)
    ref = SCIPY[name](p)
    y, q, out = np.asarray(ref.rvs(random_state=rng), dtype=float) * np.ones(n), rng.rand(n), np.empty(n)
    ok(L.ngb_dist_cdf(h, ptr(p), ptr(y), I64(n), ptr(out)))
    np.testing.assert_allclose(out, ref.cdf(y), rtol=1e-9, atol=1e-12)
    ok(L.ngb_dist_quantile(h, ptr(p), ptr(q), I64(n), ptr(out)))
    np.testing.assert_allclose(out, ref.ppf(q), rtol=1e-8, atol=1e-10)
    r = P()
    ok(L.ngb_rng_new(3, C.byref(r)))
    one = np.repeat(p[:1], 20000, axis=0)
    draws = np.empty(20000)
    ok(L.ngb_dist_sample(h, ptr(one), I64(20000), r, ptr(draws)))
    dist = SCIPY[name](p[:1])
    for level in np.unique(np.asarray([dist.ppf(a) for a in (0.1, 0.5, 0.9)], dtype=float)):
        assert abs(np.mean(draws <= level) - dist.cdf(level)) < 0.02


def test_logitnormal_and_multivariate_functions():
    h, n = dist_handle("LogitNormal"), 200
    p = np.ascontiguousarray(np.random.RandomState(0).randn(n, 2) * [2, 1.5])
    out, d = np.empty(n), RD.LogitNormal(p.T)
    ok(L.ngb_dist_mean(h, ptr(p), I64(n), ptr(out)))
    np.testing.assert_allclose(out, d.mean(), rtol=1e-12)
    y = np.random.RandomState(1).rand(n)
    ok(L.ngb_dist_cdf(h, ptr(p), ptr(y), I64(n), ptr(out)))
    np.testing.assert_allclose(out, st.norm(p[:, 0], np.exp(p[:, 1])).cdf(np.log(y / (1 - y))), rtol=1e-11)
    h, one = dist_handle("MultivariateNormal"), np.array([[1.0, -2.0, 0.3, 0.8, -0.2]])
    r, draws = P(), np.empty((40000, 2))
    ok(L.ngb_rng_new(3, C.byref(r)))
    ok(L.ngb_dist_sample(h, ptr(np.repeat(one, 40000, axis=0)), I64(40000), r, ptr(draws)))
    cov = RD.MultivariateNormal(2)(one.T).cov[0]
    np.testing.assert_allclose(np.cov(draws.T), cov, atol=0.05 * np.abs(cov).max())
    with pytest.raises(NgbError, match="no univariate"):
        ok(L.ngb_dist_cdf(h, ptr(one), ptr(one), I64(1), ptr(draws)))


# ---- custom code ----------------------------------------------------------------


class Targets(C.Structure):
    _fields_ = [("y", C.POINTER(C.c_double)), ("y_dim", I64), ("event", P)]


D = C.POINTER(C.c_double)
FIT = C.CFUNCTYPE(C.c_int, P, C.POINTER(Targets), I64, D)
SCORE = C.CFUNCTYPE(C.c_int, P, D, C.POINTER(Targets), I64, D)
METRIC = C.CFUNCTYPE(C.c_int, P, D, I64, D)
SAMPLE = C.CFUNCTYPE(C.c_int, P, D, I64, P, D)


class Distribution(C.Structure):
    _fields_ = [("user", P), ("n_params", I64), ("fit", FIT), ("score", SCORE), ("d_score", SCORE), ("metric", METRIC),
                ("sample", SAMPLE), ("mean", METRIC)]


def arr(p, *shape):
    return np.ctypeslib.as_array(p, shape)


def custom_normal(metric=True, fail_at=None):
    calls = [0]

    def fit(_, t, n, out):
        y = arr(t[0].y, n)
        arr(out, 2)[:] = RD.Normal.fit(y)
        return 0

    def score(_, p, t, n, out):
        arr(out, n)[:] = LogScoreOf(p, n).score(arr(t[0].y, n))
        return 0

    def d_score(_, p, t, n, out):
        calls[0] += 1
        arr(out, n, 2)[:] = LogScoreOf(p, n).d_score(arr(t[0].y, n))
        return 7 if calls[0] == fail_at else 0

    def metric_(_, p, n, out):
        arr(out, n, 2, 2)[:] = LogScoreOf(p, n).metric()
        return 0

    def sample(_, p, n, rng, out):
        L.ngb_rng_normal.restype = C.c_double
        q, o = arr(p, n, 2), arr(out, n)
        for i in range(n):
            o[i] = L.ngb_rng_normal(P(rng), C.c_double(q[i, 0]), C.c_double(np.exp(q[i, 1])))
        return 0

    from ngboost.manifold import manifold

    M = manifold(LogScore, RD.Normal)
    LogScoreOf = lambda p, n: M(arr(p, n, 2).T)  # noqa: E731
    mean = lambda _, p, n, out: arr(out, n).__setitem__(slice(None), arr(p, n, 2)[:, 0]) or 0  # noqa: E731
    return Distribution(None, 2, FIT(fit), SCORE(score), SCORE(d_score), METRIC(metric_) if metric else METRIC(),
                        SAMPLE(sample), METRIC(mean))


def test_custom_distribution():
    X, y = problem("Normal")
    kw = dict(n_estimators=6, minibatch_frac=0.8)
    a = train(options(**kw), dataset(X, y))
    dist = custom_normal()
    b = train(options(**kw), dataset(X, y), dist=dist)
    assert predict(a, X).tobytes() == predict(b, X).tobytes()
    assert predict(a, X, what="predict", width=1).tobytes() == predict(b, X, what="predict", width=1).tobytes()
    sampled = custom_normal(metric=False)
    c = train(options(**kw), dataset(X, y), dist=sampled)
    assert np.corrcoef(predict(c, X)[:, 0], predict(a, X)[:, 0])[0, 1] > 0.9
    # through bytes, with the distribution given again
    size = I64()
    ok(L.ngb_model_to_bytes(b, None, I64(0), C.byref(size)))
    blob, back = (C.c_char * size.value)(), P()
    ok(L.ngb_model_to_bytes(b, blob, size, C.byref(size)))
    with pytest.raises(NgbError, match="custom distribution"):
        ok(L.ngb_model_from_bytes(blob, size, None, None, C.byref(back)))
    ok(L.ngb_model_from_bytes(blob, size, C.byref(dist), None, C.byref(back)))
    assert predict(back, X).tobytes() == predict(b, X).tobytes()


def test_callback_errors_keep_the_iterations():
    X, y = problem("Normal")
    dist, m = custom_normal(fail_at=4), P()
    assert L.ngb_train(options(n_estimators=9), dataset(X, y), None, C.byref(dist), None, None, C.byref(m)) == 3
    assert "d_score" in L.ngb_last_error().decode() and L.ngb_model_n_iterations(m) == 3


ITER = C.CFUNCTYPE(C.c_int, P, I64, C.c_double, C.c_double)
LOG = C.CFUNCTYPE(None, P, C.c_char_p)


class Callbacks(C.Structure):
    _fields_ = [("user", P), ("on_iteration", ITER), ("log", LOG)]


@pytest.mark.parametrize("method", ["exact", "hist"])
def test_callbacks(method):
    X, y = problem("Normal")
    seen, lines = [], []
    cb = Callbacks(None, ITER(lambda _, i, a, b: seen.append((i, a, b)) or int(i == 4)), LOG(lambda _, s: lines.append(s)))
    m = train(options(n_estimators=30, verbose=True, verbose_eval=2, tree_method=method), dataset(X, y), callbacks=cb)
    assert L.ngb_model_n_iterations(m) == 5 and [s[0] for s in seen] == list(range(5))
    assert [s[1] for s in seen] == losses(m, "train") and np.isnan(seen[0][2])
    assert len(lines) == 3 and lines[0].startswith(b"[iter 0] loss=")


COLS = C.POINTER(C.POINTER(C.c_float))
WRITE = C.CFUNCTYPE(None, P, C.c_char_p, I64)


class CustomLearner(C.Structure):
    _fields_ = [("user", P), ("fit", C.CFUNCTYPE(C.c_int, P, I64, COLS, I64, I64, D, D, C.c_uint32, C.POINTER(P))),
                ("predict", C.CFUNCTYPE(C.c_int, P, P, COLS, I64, I64, D)), ("free_fitted", C.CFUNCTYPE(None, P, P)),
                ("save", C.CFUNCTYPE(C.c_int, P, P, WRITE, P)), ("load", C.CFUNCTYPE(C.c_int, P, C.c_char_p, I64, C.POINTER(P)))]


@pytest.mark.parametrize("as_sparse", [False, True])
def test_custom_learner(as_sparse):
    """Linear regression instead of trees, against the same thing in the reference
    (all columns: the library draws a seed per learner, the reference only for
    learners with a random_state, so later column samples would differ)."""
    from sklearn.linear_model import LinearRegression

    X, y = problem("Normal")
    alive, ids = {}, iter(range(1, 10**6))

    def matrix(x, n, p):
        return np.stack([np.ctypeslib.as_array(x[j], (n,)) for j in range(p)], axis=1).astype(float)

    def fit(_, k, x, n, p, g, w, seed, out):
        key = next(ids)
        alive[key] = LinearRegression().fit(matrix(x, n, p), np.array(arr(g, n)))
        out[0] = key
        return 0

    def pred(_, h, x, n, p, out):
        arr(out, n)[:] = alive[h].predict(matrix(x, n, p))
        return 0

    learner = CustomLearner(None, CustomLearner._fields_[1][1](fit), CustomLearner._fields_[2][1](pred),
                            CustomLearner._fields_[3][1](lambda _, h: alive.pop(h) and None))
    Z = sparse.csr_matrix(X) if as_sparse else X
    m = train(options(n_estimators=5), dataset(Z, y), learner=learner)
    ref = ngboost.NGBRegressor(Base=LinearRegression(), n_estimators=5, verbose=False, random_state=0).fit(X, y)
    np.testing.assert_allclose(predict(m, Z), ref.pred_param(X), atol=1e-4)
    train(options(n_estimators=3, col_sample=0.6, minibatch_frac=0.5), dataset(Z, y), learner=learner)
    with pytest.raises(NgbError, match="save"):
        ok(L.ngb_model_to_bytes(m, None, I64(0), C.byref(I64())))
    assert len(alive) == 16
    L.ngb_model_free(m)
    assert len(alive) == 6


# ---- the starting fit with weights, and continued models (the reference after 0.7.1) ----


def start_of(model):
    out = np.empty(L.ngb_model_n_params(model))
    ok(L.ngb_model_init_params(model, ptr(out)))
    return out


def weights_of(kind, n):
    rng = np.random.RandomState(5)
    return {"random": lambda: rng.rand(n) + 0.05, "counts": lambda: rng.randint(0, 4, n).astype(float),
            "zeros": lambda: np.r_[rng.rand(n - n // 4) + 0.5, np.zeros(n // 4)], "equal": lambda: np.full(n, 2.5)}[kind]()


@same_math
@pytest.mark.parametrize("kind", ["random", "counts", "zeros", "equal"])
@pytest.mark.parametrize("name", NAMES)
def test_weighted_start(name, kind):
    """The starting parameters with sample weights are the reference's: its bits,
    but for the four distributions that reach their optimum by another route. (For
    Poisson the reference takes the weighted mean once there are weights, and so
    does the library, exactly.)"""
    X, y = problem(name, 300)
    w = weights_of(kind, len(y))
    Est = ngboost.NGBClassifier if name in CLASSES else ngboost.NGBRegressor
    np.random.seed(9)
    ref = Est(Dist=reference(name), n_estimators=1, verbose=False, random_state=4).fit(X, y, sample_weight=w)
    want = np.asarray(ref.init_params, dtype=float).ravel()
    m = train(options(distribution=name, n_estimators=1, random_state=4, sampling_seed=9), dataset(X, y, weight=w))
    got = start_of(m)
    if name in ("Beta", "NegativeBinomial", "MultivariateNormal"):
        # another search than the reference's, on the rows of positive weight (the
        # two searches stop within about 1e-4 of each other, as without weights)
        np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-6)
    else:
        assert got.tobytes() == want.tobytes()
        if name not in OTHER_START:
            assert predict(m, X).tobytes() == np.ascontiguousarray(ref.pred_param(X)).tobytes()


@same_math
def test_weighted_start_details():
    X, y = problem("Normal", 200)
    # survival: the weights reach the fit to the times
    w = weights_of("zeros", 200)
    t, event = np.exp(y), np.random.RandomState(2).rand(200) < 0.7
    for name in ("LogNormal", "Exponential"):
        ref = ngboost.NGBSurvival(Dist=getattr(RD, name), n_estimators=2, verbose=False, random_state=0)
        ref.fit(X, t, event, sample_weight=w)
        m = train(options(distribution=name, n_estimators=2), dataset(X, t, event, weight=w))
        assert start_of(m).tobytes() == np.asarray(ref.init_params, dtype=float).ravel().tobytes()
        assert predict(m, X).tobytes() == np.ascontiguousarray(ref.pred_param(X)).tobytes()
    # Laplace: equal targets, with weights whose sums are exact. (Not -0.0 next to
    # 0.0: which of two equal targets is taken is NumPy's sorting routine's choice.)
    ties = np.round(y, 0) + 0.0
    for w in (weights_of("counts", 200), np.full(200, 0.25), np.r_[np.ones(100), np.full(100, 2.0)]):
        ref = ngboost.NGBRegressor(Dist=RD.Laplace, n_estimators=1, verbose=False, random_state=0).fit(X, ties, sample_weight=w)
        m = train(options(distribution="Laplace", n_estimators=1), dataset(X, ties, weight=w))
        assert start_of(m).tobytes() == np.asarray(ref.init_params, dtype=float).ravel().tobytes()
    # a fit without weights is not a fit with equal weights: Exponential and Laplace
    # take another route for these (and the library follows either)
    for name, target in (("Exponential", np.exp(y)), ("Laplace", y), ("Poisson", np.round(np.exp(y)))):
        m = train(options(distribution=name, n_estimators=1), dataset(X, target))
        ref = ngboost.NGBRegressor(Dist=getattr(RD, name), n_estimators=1, verbose=False, random_state=0).fit(X, target)
        if name != "Poisson":
            assert start_of(m).tobytes() == np.asarray(ref.init_params, dtype=float).ravel().tobytes()


def test_weights_without_a_positive_value():
    X, y = problem("Normal", 60)
    with pytest.raises(NgbError, match="all weights are 0"):
        dataset(X, y, weight=np.zeros(60))
    with pytest.raises(NgbError, match="finite and >= 0"):
        dataset(X, y, weight=-np.ones(60))
    # an automatic validation split can leave the training part, or the validation
    # part, without weight (or with one such row, which gives no spread to start from)
    few = np.r_[np.zeros(57), 1.0, 1.0, 1.0]
    outcomes = set()
    for seed in range(16):
        try:
            train(options(n_estimators=2, early_stopping_rounds=2, validation_fraction=0.5, random_state=seed),
                  dataset(X, y, weight=few))
            outcomes.add("fitted")
        except NgbError as e:
            if "must have at least one positive value" in str(e):
                outcomes.add("no weight")
            else:
                assert "starting parameters are not finite" in str(e)
    assert outcomes == {"fitted", "no weight"}


def test_distributed_weighted_start_equals_one_process():
    X, y = problem("Gamma", 900)
    w = weights_of("random", 900)
    kw = dict(distribution="Gamma", n_estimators=6, learning_rate=0.1, tree_method="hist")
    for name, target in (("Normal", np.log(y)), ("Laplace", np.log(y)), ("Weibull", y), ("Gamma", y)):
        kw["distribution"] = name
        models = train_together([(X[:400], target[:400], None, w[:400]), (X[400:], target[400:], None, w[400:])], **kw)
        single = train(options(**kw), dataset(X, target, weight=w))
        assert all(start_of(m).tobytes() == start_of(single).tobytes() for m in models), name
        assert all(predict(m, X).tobytes() == predict(single, X).tobytes() for m in models), name
    # only one worker has weights: the others' rows count once
    models = train_together([(X[:400], y[:400], None, w[:400]), (X[400:], y[400:])], **kw)
    single = train(options(**kw), dataset(X, y, weight=np.r_[w[:400], np.ones(500)]))
    assert all(start_of(m).tobytes() == start_of(single).tobytes() for m in models)


def test_custom_fit_gets_the_rows_of_positive_weight():
    X, y = problem("Normal", 120)
    w = np.r_[np.random.RandomState(0).rand(90) + 0.5, np.zeros(30)]
    y = y.copy()
    y[90:] = 1000.0
    seen = []
    dist = custom_normal()

    def fit(_, t, n, out):
        seen.append(n)
        arr(out, 2)[:] = RD.Normal.fit(arr(t[0].y, n))
        return 0

    counting = FIT(fit)  # (kept: the structure holds the address only)
    dist.fit = counting
    m = train(options(n_estimators=2), dataset(X, y, weight=w), dist=dist)
    assert seen == [90]
    assert start_of(m).tobytes() == np.asarray(RD.Normal.fit(y[:90]), dtype=float).tobytes()


@same_math
def test_a_continued_model_keeps_its_start():
    """The reference's partial_fit since its commit 6611bff."""
    X, y = problem("Normal", 300)
    ref = ngboost.NGBRegressor(n_estimators=5, verbose=False, random_state=4).fit(X, y)
    m = train(options(n_estimators=5, random_state=4), dataset(X, y))
    start = start_of(m)
    ref.set_params(n_estimators=4).partial_fit(X, y + 100)
    ok(L.ngb_model_continue(m, I64(4), dataset(X, y + 100), None, None))
    assert L.ngb_model_n_iterations(m) == 9
    assert start_of(m).tobytes() == start.tobytes() == np.asarray(ref.init_params, dtype=float).ravel().tobytes()
    assert predict(m, X).tobytes() == np.ascontiguousarray(ref.pred_param(X)).tobytes()
