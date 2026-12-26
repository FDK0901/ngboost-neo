"""NumPy's legacy random variates and the distributions whose metric is sampled."""
import numpy as np
import pytest

from ngboost_neo import _core

CASES = [
    ("normal", 0.3, 2.0), ("standard_gamma", 0.2, 0), ("standard_gamma", 1.0, 0), ("standard_gamma", 7.3, 0),
    ("standard_gamma", 1e5, 0), ("beta", 0.3, 0.6), ("beta", 1.0, 1.0), ("beta", 1e-3, 1e-3), ("beta", 0.2, 5.0),
    ("beta", 40.0, 3.0), ("binomial", 1, 0.3), ("binomial", 20, 0.9), ("binomial", 500, 0.3), ("binomial", 500, 0.8),
    ("binomial", 100000, 0.5), ("binomial", 10, 0.0), ("binomial", 10, 1.0), ("poisson", 0.0, 0), ("poisson", 3.0, 0),
    ("poisson", 10.0, 0), ("poisson", 4000.0, 0), ("negative_binomial", 0.4, 0.2), ("negative_binomial", 30.0, 0.01),
    ("negative_binomial", 5.0, 1.0),
]


@pytest.mark.parametrize("fn,a,b", CASES)
def test_legacy_variates(fn, a, b):
    rng = np.random.RandomState(5)
    rng.normal()  # leaves a cached normal behind
    got, state = _core.legacy_draw(fn, a, b, 20000, rng.get_state())
    args = (a,) if fn in ("standard_gamma", "poisson") else (a, b)
    want = np.asarray(getattr(rng, fn)(*args, size=20000), dtype=float)
    assert got.tobytes() == want.tobytes()
    end = rng.get_state()
    assert state[2:] == end[2:] and np.array_equal(state[1], end[1])


NAMES = ["BetaBinomial", "BetaBinomialEstN", "NegativeBinomial", "LogitNormal"]


def problem(name, n=300):
    rng = np.random.RandomState(8)
    X = rng.randn(n, 5)
    s = 1 / (1 + np.exp(-X[:, 0]))
    y = {
        "BetaBinomial": lambda: rng.binomial(1, s),
        "BetaBinomialEstN": lambda: rng.binomial(12, rng.beta(3 * s + 0.1, 2)),
        "NegativeBinomial": lambda: rng.negative_binomial(2, 0.2 + 0.6 * s),
        "LogitNormal": lambda: 1 / (1 + np.exp(-(X[:, 0] + 0.4 * rng.randn(n)))),
    }[name]()
    return X, y


@pytest.mark.parametrize("name", NAMES)
def test_probe_accepts_kernel(name):
    import ngboost_neo.distns as ND

    assert getattr(ND, name)._ngb_native[0] == name


@pytest.mark.parametrize("kw", [{}, dict(minibatch_frac=0.6, col_sample=0.8), dict(natural_gradient=False)])
@pytest.mark.parametrize("name", NAMES)
def test_fit(name, kw):
    """Models, and the state the global generator is left in."""
    import ngboost
    import ngboost.distns as RD
    import ngboost_neo
    import ngboost_neo.distns as ND

    X, y = problem(name)
    out = []
    for lib, D in ((ngboost, RD), (ngboost_neo, ND)):
        np.random.seed(11)
        m = lib.NGBRegressor(Dist=getattr(D, name), n_estimators=12, verbose=False, random_state=2, **kw)
        m.fit(X[:220], y[:220], X_val=X[220:], Y_val=y[220:])
        out.append((m, np.random.get_state()))
    (ref, s), (neo, t) = out
    assert neo._state().report["distribution"]
    assert ref.scalings == neo.scalings and ref.evals_result == neo.evals_result
    assert ref.pred_param(X).tobytes() == neo.pred_param(X).tobytes()
    assert s[2:] == t[2:] and np.array_equal(s[1], t[1])


@pytest.mark.parametrize("name", NAMES)
def test_refused_parameters_go_to_the_class(name):
    """What the kernel cannot sample raises what the reference raises."""
    import ngboost
    import ngboost.distns as RD
    import ngboost_neo
    import ngboost_neo.distns as ND

    X, y = problem(name, 30)
    out = []
    for lib, D in ((ngboost, RD), (ngboost_neo, ND)):
        np.random.seed(1)
        with pytest.raises(Exception) as e:  # one row per batch: the sample is a scalar
            lib.NGBRegressor(Dist=getattr(D, name), n_estimators=2, verbose=False, minibatch_frac=0.04).fit(X, y)
        out.append((type(e.value), str(e.value)))
    assert out[0] == out[1]


@pytest.mark.parametrize("name", NAMES)
def test_fast_mode(name):
    """Histogram mode takes the mean that the samples estimate exactly: no random
    numbers, the same model on any number of threads, and on average the loss of
    the exact mode (whose loss moves by up to 0.15 with the seed, as the
    reference's does)."""
    import ngboost_neo
    import ngboost_neo.distns as ND

    X, y = problem(name, 3000)

    def fit(seed, **kw):
        np.random.seed(seed)
        m = ngboost_neo.NGBRegressor(Dist=getattr(ND, name), n_estimators=40, learning_rate=0.05, verbose=False,
                                     random_state=0, **kw)
        return m.fit(X[:2000], y[:2000])

    one, many, other = (fit(s, tree_method="hist", n_jobs=j) for s, j in ((1, 1), (1, 8), (2, 8)))
    assert one.pred_param(X).tobytes() == many.pred_param(X).tobytes() == other.pred_param(X).tobytes()
    assert np.random.get_state()[1].tobytes() == np.random.RandomState(2).get_state()[1].tobytes()  # untouched
    exact = np.array([fit(s, tree_method="exact").score(X[2000:], y[2000:]) for s in range(6)])
    # (not worse: the exact mean is the better metric, so it may well be better)
    assert one.score(X[2000:], y[2000:]) > exact.mean() - max(4 * exact.std(ddof=1), 0.02)


@pytest.mark.parametrize("name,size", [("LogitNormal", 0), ("NegativeBinomial", 0), ("BetaBinomial", 1), ("BetaBinomialEstN", 0)])
def test_expected_metric_is_what_the_samples_estimate(name, size):
    """The exact metric against 20,000 samples of the class's own."""
    import ngboost_neo.distns as ND
    from ngboost_neo.manifold import manifold
    from ngboost_neo.scores import LogScore

    rng = np.random.RandomState(0)
    p = rng.randn(8, getattr(ND, name).n_params)
    if name == "NegativeBinomial":
        p[:, 0] += 1
    if name == "BetaBinomialEstN":
        p[:, 2] = np.log(rng.randint(2, 60, 8) + rng.rand(8))
    p = np.ascontiguousarray(p)
    got = _core.kernel_eval(name, "LogScore", False, size, 0.0, p, {"y": np.zeros(8)}, "expected_metric")
    D = manifold(LogScore, getattr(ND, name))(p.T)
    np.random.seed(1)
    with np.errstate(all="ignore"):
        grads = np.stack([D.d_score(Y) for Y in D.sample(20000)])
    outer = np.einsum("sik,sij->sijk", grads, grads)
    mean, se = outer.mean(axis=0), outer.std(axis=0) / np.sqrt(len(outer))
    assert (np.abs(got - mean) <= 5 * se + 1e-7 * (1 + np.abs(mean))).all()


@pytest.mark.parametrize("log_mean,log_size", [(1.77, -5.65), (np.log(300.0), 0.0), (np.log(1e5), 0.0), (8.0, 3.0),
                                               (1.0, 37.5), (1.77, 144.0), (-82.0, 144.0), (-20.0, -5.0), (5.0, 12.0)])
def test_negative_binomial_metric_for_every_shape(log_mean, log_size):
    """Long tails, sizes that make it a Poisson distribution, means near zero: the
    sum is taken in blocks and agrees with the sum over every count."""
    import scipy.special as sc
    import scipy.stats as st

    p = np.array([[log_mean, log_size]])
    got = _core.kernel_eval("NegativeBinomial", "LogScore", False, 0, 0.0, p, {"y": np.zeros(1)}, "expected_metric")
    assert got is not None
    mu, n = np.exp(p[0])
    hi = int(min(mu + 60 * max(np.sqrt(mu * (1 + mu / n)), 1 + mu / n) + 60, 3e7))
    y = np.arange(hi + 1.0)
    w = st.nbinom.pmf(y, n, n / (n + mu)) if n < 1e12 else st.poisson.pmf(y, mu)
    with np.errstate(all="ignore"):
        g0 = n * (mu - y) / (n + mu)
        g1 = n * (y / (n + mu) - mu / (n + mu) - np.log(n / (n + mu)) + sc.digamma(n) - sc.digamma(y + n))
    want = np.array([[w @ (g0 * g0), w @ (g0 * g1)], [w @ (g0 * g1), w @ (g1 * g1)]]) / w.sum() + 1e-8 * np.eye(2)
    scale = np.sqrt(np.outer(np.diag(want), np.diag(want)))
    if n < 1e12:  # (beyond that the gradient by the size is rounding noise, here and in the reference)
        assert (np.abs(got[0] - want) <= 2e-5 * scale + 1e-9).all()
    else:
        assert abs(got[0][0, 0] - want[0, 0]) <= 2e-5 * want[0, 0] + 1e-9
