"""Reductions, libm calls and the LAPACK solve must give NumPy's bits."""
import numpy as np
import pytest

from ngboost_neo import _core


def f64(buf, shape=-1):
    return np.frombuffer(buf, dtype=np.float64).reshape(shape)


def same_bits(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and a.tobytes() == b.tobytes()


@pytest.mark.parametrize("n", list(range(0, 40)) + [63, 64, 65, 127, 128, 129, 130, 255, 256, 257, 1000, 1023, 1024, 1025, 4097, 100003])
def test_sum_and_mean_match_numpy(n):
    rng = np.random.RandomState(n)
    for scale in (1.0, 1e-8, 1e12):
        a = rng.randn(n) * scale * np.exp(rng.randn(n) * 3)
        assert same_bits(_core.np_sum(a), np.sum(a))
        if n:
            assert same_bits(_core.np_mean(a), np.mean(a))
            w = rng.rand(n) + 0.1
            # np.average(a, weights=w) == sum(a * w) / sum(w)
            expect = np.average(a, weights=w)
            got = _core.np_sum(a * w) / _core.np_sum(w)
            assert same_bits(got, expect)


def test_sum_of_signed_zeros():
    for a in (np.array([-0.0]), np.array([-0.0, -0.0]), np.array([0.0, -0.0]), np.zeros(9), -np.zeros(9), -np.zeros(200)):
        assert same_bits(_core.np_sum(a), np.sum(a))


@pytest.mark.parametrize("fn", ["exp", "log", "sqrt", "log1p"])
def test_libm_matches_numpy(fn):
    from ngboost_neo import _native

    if _native.ensure_numpy_backends()["math"].get(fn, "libm") == "numpy":
        # NumPy has its own vector code for this function on this machine and the
        # kernels call that instead (test_elementwise_math_equals_numpy)
        pytest.skip(f"NumPy does not use the C library for {fn} here")
    rng = np.random.RandomState(1)
    if fn == "exp":
        x = np.concatenate([rng.uniform(-745, 709, 200000), rng.randn(200000) * 3, [0.0, -0.0, np.inf, -np.inf, np.nan, 710.0, -746.0]])
    elif fn == "log1p":
        x = np.concatenate([rng.uniform(-0.999, 50, 200000), rng.randn(200000) * 1e-6])
    else:
        x = np.concatenate([np.exp(rng.uniform(-700, 700, 200000)), rng.uniform(0.5, 1.5, 200000), [0.0, np.inf, 1.0, 5e-324]])
    with np.errstate(all="ignore"):
        expect = getattr(np, fn)(x)
    got = f64(_core.libm_apply(fn, x))
    np.testing.assert_array_equal(got.view(np.uint64), expect.view(np.uint64))


def _metrics(kind, n, k, rng):
    if kind == "spd":
        A = rng.randn(n, k, k)
        M = A @ np.swapaxes(A, 1, 2) + 1e-3 * np.eye(k)
    elif kind == "diag":
        M = np.zeros((n, k, k))
        for j in range(k):
            M[:, j, j] = np.exp(rng.randn(n) * 4)
    elif kind == "general":
        M = rng.randn(n, k, k)
    elif kind == "illcond":
        A = rng.randn(n, k, k)
        s = np.exp(rng.uniform(-18, 18, size=(n, 1, k)))
        M = (A * s) @ np.swapaxes(A, 1, 2)
    return np.ascontiguousarray(M)


@pytest.mark.parametrize("kind", ["spd", "diag", "general", "illcond"])
@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 9])
def test_rowwise_solve_matches_numpy(kind, k):
    rng = np.random.RandomState(k)
    n = 20000
    M = _metrics(kind, n, k, rng)
    g = rng.randn(n, k) * np.exp(rng.randn(n, 1) * 3)
    # Solve row by row so that an exactly singular row (possible for "illcond")
    # is compared as "both sides refuse it" instead of aborting the batch.
    expect = np.full((n, k), np.nan)
    ok = np.ones(n, dtype=bool)
    try:
        expect = np.linalg.solve(M, g[..., None])[..., 0]
    except np.linalg.LinAlgError:
        for i in range(n):
            try:
                expect[i] = np.linalg.solve(M[i], g[i])
            except np.linalg.LinAlgError:
                ok[i] = False
    got, bad = _core.solve_rows(M, g, False)
    assert bad == int((~ok).sum())
    got = f64(got, (n, k))
    np.testing.assert_array_equal(got[ok].view(np.uint64), expect[ok].view(np.uint64))


def test_singular_rows_are_reported():
    M = np.zeros((3, 2, 2))
    M[0] = np.eye(2)
    M[2] = [[1.0, 2.0], [2.0, 4.0]]
    g = np.ones((3, 2))
    _, bad = _core.solve_rows(M, g, False)
    assert bad == 2
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.solve(M, g[..., None])


def test_lapack_backend_is_numpys():
    assert _core.lapack_backend() != "generic"


def _singular(kind, k, rng):
    """Exactly singular k x k matrices (dgesv reports a zero pivot)."""
    if kind == "zero":
        return np.zeros((k, k))
    if kind == "zero_row_col":
        A = rng.randn(k, k)
        M = A @ A.T
        j = rng.randint(k)
        M[j, :] = 0.0
        M[:, j] = 0.0
        return M
    if kind == "diag_with_zero":
        d = np.exp(rng.randn(k) * 3)
        d[rng.randint(k)] = 0.0
        return np.diag(d)
    if kind == "duplicate_rows":
        M = rng.randint(1, 5, size=(k, k)).astype(float)
        M[-1] = M[0]
        M = np.triu(M)  # exact zero pivot after elimination
        M[-1, -1] = 0.0
        return M
    raise ValueError(kind)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 6])
@pytest.mark.parametrize("kind", ["zero", "zero_row_col", "diag_with_zero", "duplicate_rows"])
def test_natural_gradient_with_singular_rows_matches_reference(k, kind):
    """The reference falls back to np.linalg.pinv(metric[i]) @ grad[i]."""
    from ngboost.scores import Score

    rng = np.random.RandomState(k * 7 + len(kind))
    n = 60
    A = rng.randn(n, k, k)
    metric = A @ np.swapaxes(A, 1, 2) + 0.1 * np.eye(k)
    rows = rng.choice(n, 12, replace=False)
    for r in rows:
        metric[r] = _singular(kind, k, rng)
    grad = rng.randn(n, k) * 3
    expect = Score()._natural_gradient(grad, metric)
    for threads in (1, 4):
        got = np.asarray(_core.natural_gradient(np.ascontiguousarray(metric), np.ascontiguousarray(grad), threads))
        bad = got.view(np.uint64) != expect.view(np.uint64)
        assert not bad.any(), f"{int(bad.any(axis=1).sum())} rows differ; singular rows: {sorted(rows)}"


def test_natural_gradient_raises_like_numpy_for_non_finite_singular_metric():
    from ngboost.scores import Score

    metric = np.zeros((2, 2, 2))
    metric[0] = np.eye(2)
    metric[1] = [[0.0, 0.0], [0.0, np.nan]]
    grad = np.ones((2, 2))
    with pytest.raises(np.linalg.LinAlgError, match="SVD did not converge"):
        Score()._natural_gradient(grad, metric)
    with pytest.raises(np.linalg.LinAlgError, match="SVD did not converge"):
        _core.natural_gradient(metric, grad, 1)


# ---------------------------------------------------------------------------
# exp / log / log1p / power as the kernels compute them == NumPy's, whichever
# implementation NumPy uses on this machine (the C library, or its own vector
# loops on x86-64 with AVX-512; see _native.bind_numpy_math).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["exp", "log", "log1p", "power"])
def test_elementwise_math_equals_numpy(name):
    from ngboost_neo import _core, _native

    assert _native.ensure_numpy_backends()["math"][name] in ("libm", "libm+nan", "numpy")
    rng = np.random.RandomState(7)
    n = 200_000
    special = np.array(_native._SPECIAL)
    if name == "exp":
        args = (np.concatenate([rng.uniform(-745, 709, n), rng.randn(n) * 3, special]),)
    elif name == "log":
        args = (np.concatenate([np.exp(rng.uniform(-700, 700, n)), rng.uniform(0, 2, n), -rng.rand(100), special]),)
    elif name == "log1p":
        args = (np.concatenate([rng.uniform(-0.999, 5, n), rng.randn(n) * 1e-5, -1 - rng.rand(100), special]),)
    else:
        a, b = np.meshgrid(special, np.concatenate([special, [1 / 3, 2.5, -2.5, 3.0]]))
        args = (np.concatenate([np.exp(rng.uniform(-20, 20, 2 * n)), -rng.rand(100), a.ravel()]),
                np.concatenate([rng.uniform(-4, 4, 2 * n), rng.uniform(-3, 3, 100), b.ravel()]))
    with np.errstate(all="ignore"):
        want = getattr(np, name)(*args)
    got = np.frombuffer(_core.npmath_apply(name, *args), dtype=np.float64)
    # bit for bit, the sign and payload of every NaN included
    assert got.tobytes() == np.ascontiguousarray(want).tobytes()
