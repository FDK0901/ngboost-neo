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
    """Histogram mode samples with its own streams: the same model on any number of
    threads, and on average the loss of the exact one. (The metric is so noisy
    that one fit's loss moves by up to 0.15 with the seed, in the reference too.)"""
    import ngboost_neo
    import ngboost_neo.distns as ND

    X, y = problem(name, 3000)

    def fit(seed, **kw):
        np.random.seed(seed)
        m = ngboost_neo.NGBRegressor(Dist=getattr(ND, name), n_estimators=40, learning_rate=0.05, verbose=False,
                                     random_state=0, **kw)
        return m.fit(X[:2000], y[:2000])

    one, many = (fit(1, tree_method="hist", n_jobs=j).pred_param(X) for j in (1, 8))
    assert one.tobytes() == many.tobytes()
    hist, exact = (
        np.array([fit(s, tree_method=m).score(X[2000:], y[2000:]) for s in range(6)]) for m in ("hist", "exact")
    )
    se = np.sqrt((hist.var(ddof=1) + exact.var(ddof=1)) / 6)
    assert abs(hist.mean() - exact.mean()) < 4 * se
