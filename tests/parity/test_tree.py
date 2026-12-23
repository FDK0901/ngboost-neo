"""The exact tree must reproduce scikit-learn's DecisionTreeRegressor byte for byte."""
import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor

from ngboost_neo import _core

from parity_utils import stable_seed

RAND_R_MAX = 2147483647


def sk_fit(X, y, w, seed, **kw):
    t = DecisionTreeRegressor(criterion="squared_error", random_state=seed, **kw)
    t.fit(X, y, sample_weight=w)
    st = t.tree_.__getstate__()
    return st["nodes"].tobytes(), st["values"].tobytes(), st["max_depth"], t.predict(X).tobytes()


def neo_fit(X, y, w, seed, max_depth=None, min_samples_split=2, min_samples_leaf=1,
            min_weight_fraction_leaf=0.0, min_impurity_decrease=0.0, n_threads=1, use_index=True):
    n = X.shape[0]
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    y64 = np.ascontiguousarray(y, dtype=np.float64)
    w64 = None if w is None else np.ascontiguousarray(w, dtype=np.float64)
    md = np.iinfo(np.int32).max if max_depth is None else max_depth
    msl = min_samples_leaf if isinstance(min_samples_leaf, (int, np.integer)) else int(np.ceil(min_samples_leaf * n))
    if isinstance(min_samples_split, (int, np.integer)):
        mss = min_samples_split
    else:
        mss = max(2, int(np.ceil(min_samples_split * n)))
    mss = max(mss, 2 * msl)
    mwl = min_weight_fraction_leaf * (n if w is None else np.sum(w64))
    state = np.random.RandomState(seed).randint(0, RAND_R_MAX)
    return _core.fit_exact_tree(X32, y64, w64, md, mss, msl, float(mwl), min_impurity_decrease, int(state),
                                n_threads, use_index)


# Every way the builder can run must give scikit-learn's bytes: with and without
# the presorted orders, on one thread and on several.
MODES = [(1, False), (1, True), (8, True), (8, False)]


def check(X, y, w=None, seed=0, **kw):
    a = sk_fit(X, y, w, seed, **kw)
    for n_threads, use_index in MODES:
        b = neo_fit(X, y, w, seed, n_threads=n_threads, use_index=use_index, **kw)
        where = f"(n_threads={n_threads}, use_index={use_index})"
        assert a[2] == b[2], "max_depth differs " + where
        assert a[0] == b[0], "node arrays differ " + where
        assert a[1] == b[1], "leaf values differ " + where
        assert a[3] == b[3], "predictions differ " + where


def make(kind, n, p, rng):
    if kind == "continuous":
        X = rng.randn(n, p)
    elif kind == "ties":
        X = rng.randint(0, 6, size=(n, p)).astype(float)
    elif kind == "mixed":
        X = rng.randn(n, p)
        X[:, ::2] = np.round(X[:, ::2], 1)
        if p > 2:
            X[:, 2] = 1.5  # a constant feature
    elif kind == "near_ties":
        X = rng.randint(0, 4, size=(n, p)).astype(float) + rng.randn(n, p) * 1e-8
    elif kind == "duplicated_cols":
        base = rng.randn(n, max(1, p // 2))
        X = np.hstack([base, base])[:, :p] if p > 1 else base
    else:
        raise ValueError(kind)
    y = X[:, 0] * 2.0 + np.sin(X[:, -1]) + rng.randn(n) * 0.5
    return X, y


KINDS = ["continuous", "ties", "mixed", "near_ties", "duplicated_cols"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n,p", [(1, 1), (2, 3), (5, 2), (16, 4), (17, 4), (100, 5), (1000, 8), (5000, 12)])
@pytest.mark.parametrize("max_depth", [1, 3, 6, None])
def test_default_tree(kind, n, p, max_depth):
    rng = np.random.RandomState(stable_seed(kind, n, p))
    X, y = make(kind, n, p, rng)
    for seed in (0, 1, 2):
        check(X, y, seed=seed, max_depth=max_depth)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n,p", [(50, 3), (777, 6), (3000, 10)])
def test_sample_weight(kind, n, p):
    rng = np.random.RandomState(11)
    X, y = make(kind, n, p, rng)
    for seed in range(3):
        w = rng.rand(n) + 0.01
        check(X, y, w, seed=seed, max_depth=3)
        w0 = w.copy()
        w0[rng.rand(n) < 0.3] = 0.0  # zero weights drop rows from the tree
        check(X, y, w0, seed=seed, max_depth=4)
        wi = rng.randint(1, 5, size=n).astype(float)
        check(X, y, wi, seed=seed, max_depth=None)


@pytest.mark.parametrize("kind", ["continuous", "ties", "mixed"])
@pytest.mark.parametrize("frac", [0.02, 0.3, 0.9])
def test_missing_values(kind, frac):
    rng = np.random.RandomState(5)
    for n, p in [(30, 3), (400, 5), (2500, 7)]:
        X, y = make(kind, n, p, rng)
        X[rng.rand(n, p) < frac] = np.nan
        X[:, 0] = np.where(np.isnan(X[:, 0]), 0.0, X[:, 0])  # one column without NaN
        if p > 3:
            X[:, 3] = np.nan  # one column that is all NaN
        y = np.nan_to_num(y) + rng.randn(n)
        for seed in range(3):
            check(X, y, seed=seed, max_depth=3)
            check(X, y, seed=seed, max_depth=None, min_samples_leaf=3)
            w = rng.rand(n) + 0.1
            check(X, y, w, seed=seed, max_depth=5)


@pytest.mark.parametrize("kw", [
    dict(min_samples_leaf=5), dict(min_samples_leaf=0.05), dict(min_samples_split=20),
    dict(min_samples_split=0.1), dict(min_weight_fraction_leaf=0.05), dict(min_impurity_decrease=0.01),
    dict(min_samples_leaf=3, min_samples_split=10, min_weight_fraction_leaf=0.01),
])
def test_stopping_parameters(kw):
    rng = np.random.RandomState(3)
    for kind in KINDS:
        X, y = make(kind, 600, 6, rng)
        w = rng.rand(600) + 0.1
        for seed in range(2):
            check(X, y, seed=seed, max_depth=None, **kw)
            check(X, y, w, seed=seed, max_depth=6, **kw)


def test_large_magnitudes_and_degenerate_targets():
    rng = np.random.RandomState(9)
    X = rng.randn(500, 4)
    for y in (np.zeros(500), np.full(500, 3.25), rng.randn(500) * 1e12, rng.randn(500) * 1e-12,
              np.where(rng.rand(500) < 0.5, 1.0, -1.0)):
        for seed in range(3):
            check(X, y, seed=seed, max_depth=None)
    check(X * 1e30, rng.randn(500), seed=0, max_depth=4)
    check(X * 1e-30, rng.randn(500), seed=0, max_depth=4)


def test_already_sorted_and_adversarial_orders():
    """Orders that push the introsort towards its heapsort fallback."""
    n = 4096
    base = np.arange(n, dtype=float)
    organ = np.concatenate([np.arange(n // 2), np.arange(n // 2)[::-1]]).astype(float)
    rng = np.random.RandomState(1)
    for col in (base, base[::-1].copy(), organ, np.tile([0.0, 1.0], n // 2), np.repeat(np.arange(8.0), n // 8)):
        X = np.column_stack([col, rng.randn(n), col[::-1]])
        y = rng.randn(n) + col * 1e-3
        for seed in range(2):
            check(X, y, seed=seed, max_depth=None, min_samples_leaf=2)


def test_presorted_path_is_actually_used():
    """Guards the tests above: continuous columns must take the presorted path."""
    rng = np.random.RandomState(0)
    X, y = make("continuous", 500, 6, rng)
    assert neo_fit(X, y, None, 0, max_depth=3)[4] == 6
    Xm, ym = make("mixed", 500, 6, rng)
    assert 0 < neo_fit(Xm, ym, None, 0, max_depth=3)[4] < 6
    Xt, yt = make("ties", 500, 6, rng)
    assert neo_fit(Xt, yt, None, 0, max_depth=3)[4] == 0


@pytest.mark.parametrize("pattern", ["DTTD", "TDTT", "TTTT", "DDDD", "TDDT", "DTDTDT"])
@pytest.mark.parametrize("n", [40, 3000, 70000])
def test_mixed_distinct_and_tied_columns(pattern, n):
    """Order-dependent columns interleaved with order-free ones, at sizes on both
    sides of the thresholds where sorting and scanning go parallel."""
    rng = np.random.RandomState(stable_seed(pattern, n))
    cols = []
    for kind in pattern:
        if kind == "D":
            cols.append(rng.randn(n))
        else:
            c = rng.randint(0, 7, size=n).astype(float)
            c[rng.rand(n) < 0.02] = np.nan
            cols.append(c)
    X = np.column_stack(cols)
    y = np.nan_to_num(X).sum(axis=1) + rng.randn(n)
    w = rng.rand(n) + 0.1
    depth = 3 if n > 10000 else None
    for seed in (0, 1, 2):
        check(X, y, seed=seed, max_depth=depth, min_samples_leaf=1 if n < 100 else 2)
    check(X, y, w, seed=3, max_depth=4)
    w[rng.rand(n) < 0.2] = 0.0
    check(X, y, w, seed=4, max_depth=4)


def test_large_node_parallel_sort_matches():
    """A tied column large enough for the task-parallel introsort."""
    rng = np.random.RandomState(5)
    n = 150000
    X = np.column_stack([rng.randint(0, 50, n).astype(float), np.round(rng.randn(n), 2), rng.randn(n)])
    y = X[:, 0] * 0.1 + X[:, 1] + rng.randn(n)
    for seed in (0, 1):
        check(X, y, seed=seed, max_depth=3)
