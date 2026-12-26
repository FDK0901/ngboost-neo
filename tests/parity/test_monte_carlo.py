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
    numbers, the same model on any number of threads, and after these 40
    iterations a held-out likelihood that is not below that of the sampled exact
    mode (which moves with the seed, as the reference's does)."""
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
    # (score() is the mean log-likelihood: higher is better)
    assert one.score(X[2000:], y[2000:]) > exact.mean() - max(4 * exact.std(ddof=1), 0.02)


def test_logitnormal_in_histogram_mode_is_normal_on_the_logit_scale():
    """LogitNormal for y is Normal for logit(y): the same gradient and, with the
    exact metric, the same natural gradient, so the same trees and steps. (The two
    classes find their starting points differently, to about 1e-5.)"""
    import ngboost_neo
    import ngboost_neo.distns as ND

    X, y = problem("LogitNormal", 2000)
    kw = dict(n_estimators=40, learning_rate=0.05, verbose=False, random_state=0, tree_method="hist")
    a = ngboost_neo.NGBRegressor(Dist=ND.LogitNormal, **kw).fit(X, y)
    b = ngboost_neo.NGBRegressor(Dist=ND.Normal, **kw).fit(X, np.log(y / (1 - y)))
    assert np.abs(np.array(a.init_params) - np.array(b.init_params)).max() < 1e-3
    assert np.abs(a.pred_param(X) - b.pred_param(X)).max() < 1e-3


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


def test_negative_binomial_metric_against_its_closed_form_part():
    """Two of the three entries are known: the mean of the squared gradient by
    log(mean) is mean * size / (size + mean), and the two gradients are
    uncorrelated. Over twelve orders of magnitude, with sizes that make it a
    Poisson distribution. Where a billion counts would not hold the weight, the
    metric is not computed (and the fit samples, as the exact mode does)."""
    computed = 0
    for mean in (1e-3, 1.0, 1e3, 1e6, 1e8, 3e8, 1e9, 1e12):
        for size in (1e-3, 0.5, 100.0, 1e6, 1e10, 1e13, 1e20, 1e60):
            p = np.array([[np.log(mean), np.log(size)]])
            got = _core.kernel_eval("NegativeBinomial", "LogScore", False, 0, 0.0, p, {"y": np.zeros(1)}, "expected_metric")
            sigma = np.sqrt(mean * (1 + mean / size))
            if mean + 40 * max(sigma, 1 + mean / size) + 41 >= 1e9:
                assert got is None, (mean, size)
                continue
            computed += 1
            m, want = got[0], mean * size / (size + mean)
            assert abs(m[0, 0] - 1e-8 - want) <= 2e-6 * want, (mean, size)
            if size <= 100:  # (beyond that the gradient by the size is rounding noise, in the reference too)
                assert abs(m[0, 1]) <= 2e-6 * np.sqrt(m[0, 0] * m[1, 1]), (mean, size)
            assert m[1, 1] >= 1e-8 and m[0, 1] == m[1, 0]
    assert computed >= 40


def test_negative_binomial_stable_forms():
    """Histogram mode computes the negative binomial's score and gradient in forms
    that keep their digits for any size n; the reference's own are differences of
    terms that grow with n (the exact mode keeps those, bit for bit). Both against
    arithmetic with 700 digits."""
    mp = pytest.importorskip("mpmath")

    def evaluate(prefix, p, y):
        t = {"y": np.array([y])}
        s = _core.kernel_eval("NegativeBinomial", "LogScore", False, 0, 0.0, p, t, prefix + "score")[0]
        return s, _core.kernel_eval("NegativeBinomial", "LogScore", False, 0, 0.0, p, t, prefix + "d_score")[0]

    reference_fails = 0
    with mp.workdps(700):
        for mu in (1e-3, 0.3, 3.2, 40.5, 1000.0, 2e5):
            for n in (1e-4, 0.02, 0.7, 5.0, 63.0, 65.0, 900.0, 9999.0, 10001.0, 1e5, 3e6, 1e8, 1e11, 1e15, 1e20, 1e60, 1e303):
                for y in (0.0, 1.0, 7.0, 60.0, 150.0):
                    p = np.array([[np.log(mu), np.log(n)]])
                    m, s, c = (mp.mpf(float(v)) for v in (np.exp(p[0, 0]), np.exp(p[0, 1]), y))  # as the kernel sees them
                    score = -c * mp.log(m / (s + m)) - s * mp.log(s / (s + m)) + mp.loggamma(c + 1) + mp.loggamma(s) - mp.loggamma(c + s)
                    g_mu = s * (m - c) / (s + m)
                    g_n = s * ((c - m) / (s + m) - mp.log(s / (s + m)) + mp.digamma(s) - mp.digamma(c + s))
                    got, grad = evaluate("stable_", p, y)
                    assert abs(got - float(score)) <= 1e-9 * max(1.0, abs(float(score))), (mu, n, y)
                    assert abs(grad[0] - float(g_mu)) <= 1e-12 * abs(float(g_mu)) + 1e-300, (mu, n, y)
                    assert abs(grad[1] - float(g_n)) <= 2e-8 * abs(float(g_n)) + 1e-13, (mu, n, y)
                    old = evaluate("", p, y)[1]
                    reference_fails += abs(old[1] - float(g_n)) > 0.5 * abs(float(g_n)) + 1e-9
    assert reference_fails > 50  # what the stable forms are for


def test_negative_binomial_long_fit():
    """With the reference's forms this fit ended with "The fit diverged" at
    iteration 114: rows that look like Poisson counts go to sizes beyond 1e40,
    where the gradient by the size was rounding noise times the size."""
    import ngboost_neo
    import ngboost_neo.distns as ND

    X, y = problem("NegativeBinomial", 3000)
    m = ngboost_neo.NGBRegressor(Dist=ND.NegativeBinomial, n_estimators=300, learning_rate=0.05, verbose=False, random_state=0,
                                 tree_method="hist").fit(X[:2000], y[:2000])
    assert len(m.scalings) == 300
    params = m.pred_param(X)
    assert np.isfinite(params).all() and params[:, 1].max() > 40 and np.abs(params[:, 0]).max() < 10
    losses = np.array(m.evals_result["train"]["LOGSCORE"])
    # (once no step along a tree lowers the loss, the reference's line search ends on
    # its tolerance with a step that raises it by parts in 1e8: the fit stays where it is)
    assert np.isfinite(losses).all() and losses[-1] < losses[0] - 0.05 and losses[-1] < losses.min() + 1e-4
    assert m.score(X[2000:], y[2000:]) > -1.90


def test_beta_binomial_metric_for_many_trials():
    """With many trials and large alpha and beta the weights are those of a binomial
    distribution. Against the sum over every count. (The numbers of trials have a
    fractional part: the class samples with floor(n), and the last count alone
    carries a good part of the metric, so n and floor(n) must not be confused.)"""
    import scipy.special as sc
    import scipy.stats as st

    for a, b, n in ((0.7, 1.9, 2000.5), (300.0, 40.0, 50000.5), (1e7, 3e7, 400.5), (1e12, 1e12, 3000.5), (0.01, 0.02, 100000.5)):
        p = np.array([[np.log(a), np.log(b), np.log(n)]])
        got = _core.kernel_eval("BetaBinomialEstN", "LogScore", False, 0, 0.0, p, {"y": np.zeros(1)}, "expected_metric")
        assert got is not None
        c = np.floor(n)
        y = np.arange(c + 1.0)
        logw = -sc.gammaln(y + 1) - sc.gammaln(c - y + 1) + sc.betaln(y + a, c - y + b) - sc.betaln(a, b) + sc.gammaln(c + 1)
        if a > 1e6:  # the binomial limit, where betaln has no digits left
            logw = st.binom.logpmf(y, c, a / (a + b))
        w = np.exp(logw - logw.max())
        g = np.stack([
            a * (sc.digamma(a) - sc.digamma(y + a) - sc.digamma(a + b) + sc.digamma(n + a + b)),
            b * (sc.digamma(b) - sc.digamma(a + b) - sc.digamma(n - y + b) + sc.digamma(n + a + b)),
            n * (-sc.digamma(n + 1) + sc.digamma(n - y + 1) - sc.digamma(n - y + b) + sc.digamma(n + a + b)),
        ])
        want = (g * w) @ g.T / w.sum() + 1e-8 * np.eye(3)
        scale = np.sqrt(np.outer(np.diag(want), np.diag(want)))
        if a > 1e6:  # (digamma differences of huge arguments are rounding noise: the entry of n alone)
            assert abs(got[0][2, 2] - want[2, 2]) <= 1e-4 * want[2, 2], (a, b, n, got[0], want)
            continue
        assert (np.abs(got[0] - want) <= 2e-5 * scale + 1e-9).all(), (a, b, n, got[0], want)
    far = np.array([[0.0, 0.0, np.log(3e9)]])
    assert _core.kernel_eval("BetaBinomialEstN", "LogScore", False, 0, 0.0, far, {"y": np.zeros(1)}, "expected_metric") is None
