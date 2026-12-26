"""Vendored xsf must return the bits scipy.special returns on this platform."""
import numpy as np
import pytest
import scipy.special as sc

from ngboost_neo import _core

from parity_utils import stable_seed

N = 400_000


def _check(name, got, expect):
    got = np.asarray(got)
    expect = np.asarray(expect, dtype=np.float64)
    both_nan = np.isnan(got) & np.isnan(expect)
    bad = (got.view(np.uint64) != expect.view(np.uint64)) & ~both_nan
    assert not bad.any(), f"{name}: {int(bad.sum())} of {bad.size} values differ"


def _inputs(kind, rng):
    if kind == "real":
        return np.concatenate([rng.randn(N) * 3, rng.uniform(-40, 40, N), rng.randn(N) * 1e-6,
                               [0.0, -0.0, np.inf, -np.inf, np.nan, 1e300, -1e300]])
    if kind == "positive":
        return np.concatenate([np.exp(rng.uniform(-30, 30, N)), rng.uniform(0, 5, N), rng.uniform(1, 200, N),
                               [0.0, 1.0, 2.0, 0.5, np.inf, np.nan, 1e-300, 171.0, 172.0]])
    if kind == "any":
        return np.concatenate([rng.uniform(-60, 60, N), np.exp(rng.uniform(-30, 30, N)), -np.exp(rng.uniform(-30, 5, N)),
                               np.arange(-30.0, 31.0), [np.inf, -np.inf, np.nan]])
    raise ValueError(kind)


@pytest.mark.parametrize("name,kind", [
    ("ndtr", "real"), ("log_ndtr", "real"), ("erf", "real"), ("erfc", "real"),
    ("expit", "real"), ("log_expit", "real"),
    ("gamma", "any"), ("gammaln", "any"), ("loggamma", "any"), ("digamma", "any"),
])
def test_unary(name, kind):
    if name == "log_ndtr":
        from ngboost_neo import _native

        if not _native.log_ndtr_matches():
            pytest.skip("this build's log_ndtr differs from SciPy's in the last bit (GCC before 14 on arm64): LogNormal's log score is left to its Python class, which test_special checks")
    rng = np.random.RandomState(stable_seed(name))
    x = _inputs(kind, rng)
    with np.errstate(all="ignore"):
        expect = getattr(sc, name)(x)
    _check(name, _core.special_apply(name, x, None), expect)


def test_log1p_is_scipys_not_libms():
    rng = np.random.RandomState(4)
    x = np.concatenate([rng.uniform(-0.999, 60, N), rng.randn(N) * 1e-7, [-1.0, 0.0, np.inf, np.nan, -2.0]])
    with np.errstate(all="ignore"):
        _check("log1p", _core.special_apply("log1p", x, None), sc.log1p(x))


@pytest.mark.parametrize("name", ["zeta", "betaln", "xlogy", "xlog1py"])
def test_binary(name):
    rng = np.random.RandomState(stable_seed(name))
    if name == "zeta":
        a = np.concatenate([np.full(N, 2.0), rng.uniform(1.01, 12, N)])
        b = np.concatenate([np.exp(rng.uniform(-20, 12, N)), np.exp(rng.uniform(-5, 8, N))])
    elif name == "betaln":
        a = np.exp(rng.uniform(-12, 12, 2 * N))
        b = np.exp(rng.uniform(-12, 12, 2 * N))
    else:
        a = np.concatenate([rng.randn(N) * 10, np.zeros(1000), rng.uniform(0, 50, N)])
        b = np.concatenate([np.exp(rng.uniform(-40, 40, N)), rng.uniform(-1, 1, 1000), rng.uniform(-0.99, 30, N)])
    with np.errstate(all="ignore"):
        expect = getattr(sc, name)(a, b)
    _check(name, _core.special_apply(name, np.ascontiguousarray(a), np.ascontiguousarray(b)), expect)


def test_the_package_checks_what_its_kernels_use(monkeypatch):
    """The check that runs once per process finds no difference here. If it did,
    the exact mode would hand the affected distributions to their Python classes,
    with the reference's results."""
    import warnings

    import ngboost
    import ngboost.distns as RD
    import ngboost_neo
    import ngboost_neo.distns as ND
    from ngboost_neo import _native

    assert _native.special_functions_match() is True
    monkeypatch.setattr(_native, "_SPECIAL_MATCH", False)
    rng = np.random.RandomState(0)
    X = rng.randn(200, 4)
    for name, y in (("Gamma", np.exp(X[:, 0] + rng.randn(200))), ("Normal", X[:, 0] + rng.randn(200)),
                    ("T", X[:, 0] + rng.randn(200))):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = ngboost.NGBRegressor(Dist=getattr(RD, name), n_estimators=5, verbose=False, random_state=1).fit(X, y)
            neo = ngboost_neo.NGBRegressor(Dist=getattr(ND, name), n_estimators=5, verbose=False, random_state=1).fit(X, y)
        assert neo._state().report["distribution"] is (name == "Normal")
        assert neo.pred_param(X).tobytes() == ref.pred_param(X).tobytes()


def test_log_ndtr_is_checked_for_the_kernel_that_uses_it(monkeypatch):
    """LogNormal's log score calls scipy.special.log_ndtr (the censored part is
    logsf since the reference's 0.7.1). It is the one function a GCC before 14
    changes on arm64; where it differs, that score goes to the Python class and
    every other distribution stays native."""
    import ngboost
    import ngboost.distns as RD
    import ngboost_neo
    import ngboost_neo.distns as ND
    from ngboost_neo import _native

    _native.log_ndtr_matches()  # True with GCC 14 or Clang; the rest holds either way
    monkeypatch.setattr(_native, "_LOG_NDTR_MATCH", False)
    rng = np.random.RandomState(0)
    X = rng.randn(200, 4)
    y = np.exp(X[:, 0] + rng.randn(200))
    for name, score, native in (("LogNormal", "LogScore", False), ("LogNormal", "CRPScore", True), ("Gamma", "LogScore", True)):
        fits = [lib.NGBRegressor(Dist=getattr(D, name), Score=getattr(lib.scores, score), n_estimators=5, verbose=False,
                                 random_state=1).fit(X, y) for lib, D in ((ngboost, RD), (ngboost_neo, ND))]
        assert fits[1]._state().report["distribution"] is native
        assert fits[1].pred_param(X).tobytes() == fits[0].pred_param(X).tobytes()


def test_polygamma_one_is_zeta_two():
    """scipy.special.polygamma(1, x) is (-1.0)**2 * gamma(2.0) * zeta(2, x)."""
    rng = np.random.RandomState(0)
    x = np.exp(rng.uniform(-20, 12, N))
    expect = sc.polygamma(1, x)
    got = np.asarray(_core.special_apply("zeta", np.full(N, 2.0), x))
    got = ((-1.0) ** 2 * sc.gamma(2.0)) * got
    _check("polygamma(1, x)", got, expect)
    assert (-1.0) ** 2 * sc.gamma(2.0) == 1.0
