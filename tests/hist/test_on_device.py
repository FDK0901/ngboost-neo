"""Every distribution with a native kernel can be scored on a GPU: parameters,
gradients, the line search and the update stay on the device.

The row formulas are one source (src/dist/rows.h) compiled for the CPU and for
the GPU; on the GPU they use the device's exp / log / erfc / lgamma, so a model
is compared with the CPU's to a tolerance.

    pytest tests/hist/test_on_device.py --device cuda      (or rocm)
"""
import warnings

import numpy as np
import pytest

import ngboost_neo
import ngboost_neo.distns as ND
import ngboost_neo.scores as NS

warnings.filterwarnings("ignore")


def _require(device):
    from ngboost_neo import _core

    if device == "cpu":
        pytest.skip("needs a GPU device")
    info = _core.device_info(device)
    if info["problem"]:
        pytest.skip(f"device {device!r} is not usable here: {info['problem']}")


def _data(kind, n=6000, seed=11, missing=True):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, 8)
    if missing:
        X[rng.rand(n, 8) < 0.03] = np.nan
    f = np.nan_to_num(X[:, 0]) + 0.5 * np.sin(np.nan_to_num(X[:, 1]) * 2)
    noise = (0.4 + 0.3 * np.abs(np.nan_to_num(X[:, 2]))) * rng.randn(n)
    if kind == "real":
        y = 2 * f + noise
    elif kind == "centred":  # mean zero everywhere; only the spread depends on X
        y = noise * np.exp(0.5 * f)
    elif kind == "positive":
        y = np.exp(0.5 * f + 0.4 * noise)
    elif kind == "count":
        y = rng.poisson(np.exp(0.6 * f + 1.0)).astype(float)
    elif kind == "unit":
        y = 1 / (1 + np.exp(-(f + noise)))
    elif kind == "binary":
        y = (f + noise > 0).astype(int)
    elif kind == "classes3":
        y = np.digitize(f + noise, [-0.7, 0.7])
    elif kind == "classes5":
        y = np.digitize(f + noise, [-1.2, -0.4, 0.4, 1.2])
    elif kind in ("classes10", "classes20"):
        c = int(kind[7:])
        z = f + noise
        y = np.digitize(z, np.quantile(z, np.arange(1, c) / c))
    else:
        raise ValueError(kind)
    return X, y, rng


REGRESSION = [
    ("Normal", "LogScore", "real"), ("Normal", "CRPScore", "real"),
    ("NormalFixedVar", "LogScore", "real"), ("NormalFixedVar", "CRPScore", "real"),
    ("NormalFixedMean", "LogScore", "centred"), ("NormalFixedMean", "CRPScore", "centred"),
    ("Laplace", "LogScore", "real"), ("Laplace", "CRPScore", "real"),
    ("T", "LogScore", "real"), ("TFixedDf", "LogScore", "real"), ("TFixedDfFixedVar", "LogScore", "real"),
    ("Cauchy", "LogScore", "real"),
    ("LogNormal", "LogScore", "positive"), ("LogNormal", "CRPScore", "positive"),
    ("Exponential", "LogScore", "positive"), ("Exponential", "CRPScore", "positive"),
    ("HalfNormal", "LogScore", "positive"), ("Gamma", "LogScore", "positive"),
    ("Weibull", "LogScore", "positive"), ("Poisson", "LogScore", "count"),
    ("Beta", "LogScore", "unit"),
]
CLASSIFICATION = [("Bernoulli", "binary"), ("BetaBernoulli", "binary"), ("k3", "classes3"), ("k5", "classes5"), ("k10", "classes10"),
                  ("k20", "classes20")]
SURVIVAL = [("LogNormal", "LogScore"), ("LogNormal", "CRPScore"), ("Exponential", "LogScore"),
            ("Exponential", "CRPScore")]


def _dist(name):
    if name == "k3":
        return ND.k_categorical(3)
    if name[0] == "k":
        return ND.k_categorical(int(name[1:]))
    return getattr(ND, name)


# The device's exp / log / lgamma differ from the CPU's in the last bit (on MLX,
# whose numbers have 48 bits, in the last few digits), and a
# formula passes that on multiplied by its condition number. Two of the
# reference's formulas are badly conditioned: the Fisher information of T's
# degrees of freedom (a difference of nearly equal trigamma values) and
# BetaBernoulli's metric (rank one plus 1e-8 on the diagonal).
RTOL = {"T": 1e-3, "BetaBernoulli": 1e-4}


def assert_same_model(dev, cpu, X, rtol=1e-7, atol=1e-10):
    """The same trees (structure and split points), step sizes, and parameters
    that agree to the rounding of the device's elementary functions."""
    assert dev._state().report["on_device"] is True
    assert cpu._state().report["on_device"] is False
    assert len(dev.base_models) == len(cpu.base_models)
    assert dev.scalings == cpu.scalings
    for ra, rb in zip(dev.base_models, cpu.base_models):
        for ta, tb in zip(ra, rb):
            na, nb = ta.tree_.__getstate__()["nodes"], tb.tree_.__getstate__()["nodes"]
            for field in ("left_child", "right_child", "feature", "threshold", "n_node_samples", "missing_go_to_left"):
                assert (na[field] == nb[field]).all(), field
            np.testing.assert_allclose(ta.tree_.value, tb.tree_.value, rtol=rtol, atol=atol)
    np.testing.assert_allclose(dev.pred_param(X), cpu.pred_param(X), rtol=rtol, atol=10 * atol)
    (key,) = dev.evals_result["train"].keys()
    np.testing.assert_allclose(dev.evals_result["train"][key], cpu.evals_result["train"][key],
                               rtol=max(1e-9, rtol * 1e-3), atol=1e-10)


COMMON = dict(n_estimators=20, verbose=False, random_state=5, learning_rate=0.1, tree_method="hist")


@pytest.mark.parametrize("dist,score,kind", REGRESSION, ids=[f"{d}-{s}" for d, s, _ in REGRESSION])
def test_regression_on_device(device, dist, score, kind):
    _require(device)
    X, y, _ = _data(kind)
    kw = dict(COMMON, Dist=_dist(dist), Score=getattr(NS, score))
    dev = ngboost_neo.NGBRegressor(device=device, **kw).fit(X, y)
    cpu = ngboost_neo.NGBRegressor(device="cpu", **kw).fit(X, y)
    assert_same_model(dev, cpu, X, rtol=RTOL.get(dist, 1e-7))


@pytest.mark.parametrize("p", [1, 2, 3, 4, 5, 7])
@pytest.mark.parametrize("minibatch_frac", [1.0, 0.5])
def test_multivariate_normal_on_device(device, p, minibatch_frac):
    _require(device)
    X, y, rng = _data("real", n=4000)
    Y = np.column_stack([y] + [0.5 * y * (-1) ** j + np.nan_to_num(X[:, j]) + 0.5 * rng.randn(len(y)) for j in range(1, p)])
    kw = dict(COMMON, n_estimators=8, Dist=ND.MultivariateNormal(p), minibatch_frac=minibatch_frac)
    dev = ngboost_neo.NGBRegressor(device=device, **kw).fit(X, Y)
    cpu = ngboost_neo.NGBRegressor(device="cpu", **kw).fit(X, Y)
    assert_same_model(dev, cpu, X, rtol=1e-6)


@pytest.mark.parametrize("dist,kind", CLASSIFICATION, ids=[d for d, _ in CLASSIFICATION])
def test_classification_on_device(device, dist, kind):
    _require(device)
    X, y, _ = _data(kind)
    kw = dict(COMMON, Dist=_dist(dist))
    dev = ngboost_neo.NGBClassifier(device=device, **kw).fit(X, y)
    cpu = ngboost_neo.NGBClassifier(device="cpu", **kw).fit(X, y)
    rtol = RTOL.get(dist, 1e-7)
    assert_same_model(dev, cpu, X, rtol=rtol)
    np.testing.assert_allclose(dev.predict_proba(X), cpu.predict_proba(X), rtol=rtol, atol=1e-10)


@pytest.mark.parametrize("dist,score", SURVIVAL, ids=[f"{d}-{s}" for d, s in SURVIVAL])
def test_survival_on_device(device, dist, score):
    _require(device)
    X, t, rng = _data("positive", missing=False)  # NGBSurvival does not take missing values
    c = np.exp(rng.randn(len(t)) * 0.8 + 0.6)  # censoring times
    T, E = np.minimum(t, c), (t <= c).astype(int)
    assert 0.2 < E.mean() < 0.95
    kw = dict(COMMON, Dist=_dist(dist), Score=getattr(NS, score))
    dev = ngboost_neo.NGBSurvival(device=device, **kw).fit(X, T, E)
    cpu = ngboost_neo.NGBSurvival(device="cpu", **kw).fit(X, T, E)
    assert_same_model(dev, cpu, X)


@pytest.mark.parametrize("dist", ["LogNormal", "Exponential"])
def test_censored_far_in_the_tail_on_device(device, dist):
    """A few rows censored far beyond everything else: their score is logsf (the
    reference since 0.7.1), which for LogNormal is log_ndtr more than 8.5 standard
    deviations out, where the device computes erfcx by its asymptotic series."""
    _require(device)
    X, t, rng = _data("positive", missing=False)
    c = np.exp(rng.randn(len(t)) * 0.8 + 0.6)
    T, E = np.minimum(t, c), (t <= c).astype(int)
    far = rng.choice(len(T), 12, replace=False)
    T[far], E[far] = T[far] * np.exp(12.0), 0
    kw = dict(COMMON, Dist=_dist(dist), Score=NS.LogScore)
    dev = ngboost_neo.NGBSurvival(device=device, **kw).fit(X, T, E)
    cpu = ngboost_neo.NGBSurvival(device="cpu", **kw).fit(X, T, E)
    if dist == "LogNormal":
        mu, log_sigma = cpu.init_params
        assert ((np.log(T[far]) - mu) / np.exp(log_sigma)).min() > 8.5
        z = (np.log(T[far]) - cpu.pred_param(X)[far, 0]) / np.exp(cpu.pred_param(X)[far, 1])
        assert np.isfinite(z).all()
    assert_same_model(dev, cpu, X)


@pytest.mark.parametrize("variant", ["weighted", "col_sample", "validation", "plain_gradient", "partial_fit"])
def test_gamma_variants_on_device(device, variant):
    """The options of a fit, on a distribution with a full (non-diagonal) metric."""
    _require(device)
    X, y, rng = _data("positive", n=8000)
    kw = dict(COMMON, Dist=ND.Gamma)
    fit_kw = {}
    if variant == "weighted":
        w = rng.rand(len(y)) + 0.1
        w[:200] = 0.0
        fit_kw["sample_weight"] = w
    elif variant == "col_sample":
        kw["col_sample"] = 0.6
    elif variant == "validation":
        kw.update(n_estimators=150, learning_rate=0.5, early_stopping_rounds=4)
        Xv, yv, _ = _data("positive", n=2000, seed=12)
        fit_kw.update(X_val=Xv, Y_val=yv)
    elif variant == "plain_gradient":
        kw["natural_gradient"] = False

    def run(dev_name):
        m = ngboost_neo.NGBRegressor(device=dev_name, **kw).fit(X, y, **fit_kw)
        if variant == "partial_fit":
            m.partial_fit(X, y)
        return m

    dev, cpu = run(device), run("cpu")
    assert_same_model(dev, cpu, X)
    if variant == "validation":
        assert dev.best_val_loss_itr == cpu.best_val_loss_itr
    # a fit on the device is reproducible, bit for bit
    again = run(device)
    assert again.pred_param(X).tobytes() == dev.pred_param(X).tobytes()


@pytest.mark.parametrize("case", ["normal", "gamma_weighted", "bernoulli", "survival", "tiny_batch"])
def test_minibatches_on_device(device, case):
    """A row subsample per iteration: the score, the gradients and the trees use
    the batch, and the update routes every row of the data through the trees."""
    _require(device)
    kw = dict(COMMON, minibatch_frac=0.5, col_sample=0.7)
    fit_kw = {}
    if case == "normal":
        X, y, _ = _data("real", n=9000)
        cls, args = ngboost_neo.NGBRegressor, (X, y)
    elif case == "gamma_weighted":
        X, y, rng = _data("positive", n=9000)
        w = rng.rand(len(y)) + 0.1
        w[:300] = 0.0
        cls, args, fit_kw = ngboost_neo.NGBRegressor, (X, y), dict(sample_weight=w)
        kw["Dist"] = ND.Gamma
    elif case == "bernoulli":
        X, y, _ = _data("binary", n=9000)
        cls, args = ngboost_neo.NGBClassifier, (X, y)
    elif case == "survival":
        X, t, rng = _data("positive", n=9000, missing=False)
        c = np.exp(rng.randn(len(t)) * 0.8 + 0.6)
        cls, args = ngboost_neo.NGBSurvival, (X, np.minimum(t, c), (t <= c).astype(int))
    else:
        X, y, _ = _data("real", n=3000)
        cls, args = ngboost_neo.NGBRegressor, (X, y)
        kw["minibatch_frac"] = 0.01  # 30 rows per iteration
    dev = cls(device=device, **kw).fit(*args, **fit_kw)
    cpu = cls(device="cpu", **kw).fit(*args, **fit_kw)
    assert_same_model(dev, cpu, X)


def test_singular_metric_is_solved_by_the_host(device):
    """An exactly singular metric is rare; the device hands that step to the
    host's pseudo-inverse, so the fit goes on as it does on the CPU."""
    _require(device)
    rng = np.random.RandomState(0)
    n = 4000
    X = rng.randn(n, 4)
    # Laplace's metric is diag(1 / scale^2, 1): a huge scale makes 1 / scale^2 underflow to 0
    y = X[:, 0] * 1e160 + rng.randn(n) * 1e200
    if device.split(":")[0] == "mlx":
        # pairs of float32: 1 / scale^2 underflows from 1e19 on, and targets
        # beyond 1e30 are left to the host altogether
        y = X[:, 0] * 1e18 + rng.randn(n) * 1e21
    kw = dict(n_estimators=4, verbose=False, random_state=0, tree_method="hist", Dist=ND.Laplace)
    cpu = ngboost_neo.NGBRegressor(device="cpu", **kw).fit(X, y)
    dev = ngboost_neo.NGBRegressor(device=device, **kw).fit(X, y)
    assert dev._state().report["on_device"] is True
    assert dev._state().report["host_gradient_steps"] > 0
    np.testing.assert_allclose(dev.pred_param(X), cpu.pred_param(X), rtol=1e-7)


def test_what_stays_on_the_host(device):
    _require(device)
    rng = np.random.RandomState(1)
    X = rng.randn(3000, 5)
    y = X[:, 0] + 0.3 * rng.randn(3000)
    base = dict(n_estimators=4, verbose=False, random_state=0, tree_method="hist", device=device)
    # a user-defined distribution (here: a subclass) is scored by its Python methods

    class MyNormal(ND.Normal):
        pass

    m = ngboost_neo.NGBRegressor(Dist=MyNormal, **base).fit(X, y)
    assert m._state().report["on_device"] is False
    # beyond 16 dimensions the multivariate normal is scored by its Python class
    Y17 = X[:200, :1] + rng.randn(200, 17)
    m = ngboost_neo.NGBRegressor(Dist=ND.MultivariateNormal(17), **dict(base, n_estimators=1)).fit(X[:200], Y17)
    assert m._state().report["on_device"] is False
    assert m._state().report["device"].startswith(device.split(":")[0])


@pytest.mark.parametrize("dist,kind", [("NegativeBinomial", "count"), ("BetaBinomialEstN", "count"), ("BetaBinomial", "binary"),
                                       ("LogitNormal", "unit")])
def test_sampled_metric_distributions(device, dist, kind):
    """In histogram mode the metric of these is the mean that the reference
    estimates from samples, taken exactly (src/dist/rows.h), so a GPU computes it
    too. With MLX the two that are sums over counts stay on the host."""
    _require(device)
    X, y = _data(kind)[:2]
    out = []
    for d in (device, "cpu"):
        np.random.seed(len(out))  # no samples are drawn: the seed must not matter
        out.append(ngboost_neo.NGBRegressor(Dist=getattr(ND, dist), n_estimators=8, verbose=False, random_state=0, device=d,
                                            tree_method="hist").fit(X, y))
    dev, cpu = out
    assert dev._state().report["distribution"]
    if device.startswith("mlx") and dist != "LogitNormal":
        assert not dev._state().report["on_device"]
        assert dev.scalings == cpu.scalings and dev.pred_param(X).tobytes() == cpu.pred_param(X).tobytes()
    else:
        # With one trial only alpha / (alpha + beta) can be told from the data: the
        # metric has rank one but for the 1e-8 added to its diagonal, and solving
        # with it leaves 8 digits, on the CPU and on the device.
        assert_same_model(dev, cpu, X, rtol=1e-6, atol=1e-6 if dist == "BetaBinomial" else 1e-10)
