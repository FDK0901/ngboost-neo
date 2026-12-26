"""DecisionTreeRegressor's options in histogram mode: constraints, feature
subsets, random cuts, leaf limits and pruning are decided on the host from the
histograms, so every device builds the same trees; and sparse input, which is
binned without a dense copy.

    pytest tests/hist/test_hist_options.py [--device cuda|rocm|mlx]
"""
import warnings

import numpy as np
import pytest
from scipy import sparse
from sklearn.tree import DecisionTreeRegressor

import ngboost_neo
import ngboost_neo.distns as ND

from test_distributed import fit_distributed, split, trees_of

warnings.filterwarnings("ignore")
KW = dict(verbose=False, random_state=0, learning_rate=0.1)


def lossless(n=3000, seed=1):
    """At most 40 values per feature: every exact split is a bin boundary."""
    rng = np.random.RandomState(seed)
    X = rng.randint(0, 40, size=(n, 6)).astype(float)
    y = X[:, 0] - 2 * (X[:, 1] > 20) + 0.1 * X[:, 2] * X[:, 3] / 40 + rng.randn(n)
    return X, y


def continuous(n=4000, seed=2, missing=True):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, 8)
    if missing:
        X[rng.rand(n, 8) < 0.05] = np.nan
    f = np.nan_to_num(X)
    y = 2 * f[:, 0] - f[:, 1] + np.sin(3 * f[:, 2]) + rng.randn(n) * 0.5
    return X, y


def fit(X, y, base, device="cpu", method="hist", n_estimators=25, **kw):
    return ngboost_neo.NGBRegressor(Base=DecisionTreeRegressor(**base), n_estimators=n_estimators, tree_method=method,
                                    device=device, **dict(KW, **kw)).fit(X, y)


SAME_AS_EXACT = {
    "leaves": dict(max_leaf_nodes=9, max_depth=6),
    "few_leaves": dict(max_leaf_nodes=3, max_depth=5),
    "leaves_only": dict(max_leaf_nodes=12, max_depth=None),
    "pruned": dict(max_depth=5, ccp_alpha=0.02),
    "leaves_pruned": dict(max_leaf_nodes=14, max_depth=6, ccp_alpha=0.01, min_samples_leaf=10),
    "monotonic": dict(max_depth=4, monotonic_cst=[1, -1, 0, 0, 0, 0]),
    "monotonic_leaves": dict(max_leaf_nodes=10, max_depth=5, monotonic_cst=[1, 0, 1, 0, 0, -1]),
}


@pytest.mark.parametrize("name", SAME_AS_EXACT)
def test_same_trees_as_exact_when_bins_lose_nothing(device, name):
    X, y = lossless()
    base = SAME_AS_EXACT[name]
    exact = fit(X, y, base, method="exact")
    hist = fit(X, y, base, device=device)
    assert hist._state().report["trees"] == [True, True]
    for re_, rh in zip(exact.base_models[:6], hist.base_models[:6]):
        for te, th in zip(re_, rh):
            assert te.tree_.node_count == th.tree_.node_count
            assert sorted(te.tree_.n_node_samples) == sorted(th.tree_.n_node_samples)
            if "max_leaf_nodes" in base:
                assert th.tree_.n_leaves <= base["max_leaf_nodes"]
    np.testing.assert_allclose(hist.pred_param(X), exact.pred_param(X), rtol=1e-6, atol=1e-8)


OPTIONS = dict(SAME_AS_EXACT, **{
    "sqrt": dict(max_depth=4, max_features="sqrt"),
    "three": dict(max_depth=5, max_features=3, min_samples_leaf=5),
    "random": dict(max_depth=5, splitter="random"),
    "random_half": dict(max_depth=6, splitter="random", max_features=0.5, max_leaf_nodes=20),
    "seeded": dict(max_depth=4, splitter="random", random_state=11),
})


@pytest.mark.parametrize("name", OPTIONS)
def test_every_device_and_thread_count_builds_the_same_model(device, name):
    X, y = continuous()
    base = dict(OPTIONS[name])
    if "monotonic_cst" in base:
        base["monotonic_cst"] = list(base["monotonic_cst"]) + [0, 0]
    one = fit(X, y, base, n_jobs=1)
    many = fit(X, y, base, n_jobs=8)
    assert one.pred_param(X).tobytes() == many.pred_param(X).tobytes()
    assert one._state().report["trees"] == [True, True]
    if device == "cpu":
        return
    dev = fit(X, y, base, device=device, minibatch_frac=0.7)
    cpu = fit(X, y, base, minibatch_frac=0.7)
    for name_ in ("left_child", "feature", "threshold", "n_node_samples"):
        for ra, rb in zip(dev.base_models, cpu.base_models):
            for ta, tb in zip(ra, rb):
                na, nb = ta.tree_.__getstate__()["nodes"], tb.tree_.__getstate__()["nodes"]
                assert (na[name_] == nb[name_]).all(), name_
    np.testing.assert_allclose(dev.pred_param(X), cpu.pred_param(X), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("name", ["leaves", "pruned", "monotonic", "three", "random", "leaves_pruned"])
def test_scores_and_trees_stay_on_the_device(device, name):
    """With a device that scores as well, nothing of this moves to the host."""
    if device == "cpu":
        pytest.skip("needs a GPU device")
    X, y = continuous(missing=False)
    base = dict(OPTIONS[name])
    if "monotonic_cst" in base:
        base["monotonic_cst"] = list(base["monotonic_cst"]) + [0, 0]
    dev, cpu = fit(X, y, base, device=device), fit(X, y, base)
    assert dev._state().report["on_device"] is True
    assert dev.scalings == cpu.scalings
    for ra, rb in zip(dev.base_models, cpu.base_models):
        for ta, tb in zip(ra, rb):
            na, nb = ta.tree_.__getstate__()["nodes"], tb.tree_.__getstate__()["nodes"]
            assert (na["feature"] == nb["feature"]).all() and (na["threshold"] == nb["threshold"]).all()
    np.testing.assert_allclose(dev.pred_param(X), cpu.pred_param(X), rtol=1e-6, atol=1e-8)


def test_what_the_options_do():
    X, y = continuous(missing=False)
    plain = fit(X, y, dict(max_depth=5))
    # a leaf limit and pruning leave fewer nodes; pruning with a large alpha leaves a stump
    limited, pruned = fit(X, y, dict(max_depth=5, max_leaf_nodes=6)), fit(X, y, dict(max_depth=5, ccp_alpha=0.01))
    stump = fit(X, y, dict(max_depth=5, ccp_alpha=1e9))
    for i in range(5):
        full = plain.base_models[i][0].tree_
        assert limited.base_models[i][0].tree_.n_leaves == 6 < full.n_leaves
        assert pruned.base_models[i][0].tree_.node_count < full.node_count
    assert stump.base_models[0][0].tree_.node_count == 1  # (and a fit that ends there)
    start = fit(X, y, dict(max_depth=5), n_estimators=1).score(X, y)
    # a feature subset and random cuts give other trees, the same ones every time, and a model of use
    for base in (dict(max_depth=5, max_features=2), dict(max_depth=5, splitter="random")):
        a, b = fit(X, y, base), fit(X, y, base)
        assert a.pred_param(X).tobytes() == b.pred_param(X).tobytes() != plain.pred_param(X).tobytes()
        assert fit(X, y, base, random_state=5).pred_param(X).tobytes() != a.pred_param(X).tobytes()
        assert a.score(X, y) > start + 0.3
    # a tree with a seed of its own takes the same cuts in every iteration and for every parameter
    seeded = fit(X, y, dict(max_depth=3, max_features=1, random_state=3))
    assert len({int(t.tree_.feature[0]) for row in seeded.base_models for t in row}) == 1


@pytest.mark.parametrize("cst", [[1, 0, -1, 0, 0, 0, 0, 0], [-1, 1, 1, 0, 0, 0, 0, 0]])
def test_monotonic_constraints_hold(device, cst):
    X, y = continuous(missing=False)
    m = fit(X, y, dict(max_depth=5, monotonic_cst=cst), device=device, n_estimators=10)
    rng = np.random.RandomState(0)
    grid = np.linspace(-3, 3, 60)
    for j, sign in enumerate(cst):
        if sign == 0:
            continue
        for _ in range(20):
            rows = np.repeat(rng.randn(1, 8), len(grid), axis=0)
            rows[:, j] = grid
            for row in m.base_models:
                for tree in row:
                    assert (np.diff(tree.predict(rows)) * sign >= -1e-12).all()
    with pytest.raises(ValueError, match="monotonic_cst"):
        fit(X, y, dict(max_depth=3, monotonic_cst=[1, 0]))


@pytest.mark.parametrize("name", ["leaves", "leaves_pruned", "monotonic", "three", "random"])
def test_distributed_workers_build_the_single_process_model(device, name):
    X, y = continuous(n=6000)
    base = dict(OPTIONS[name])
    if "monotonic_cst" in base:
        base["monotonic_cst"] = list(base["monotonic_cst"]) + [0, 0]
    kw = dict(n_estimators=12, tree_method="hist", Base=DecisionTreeRegressor(**base), col_sample=0.75, **KW)
    single = ngboost_neo.NGBRegressor(**kw).fit(X, y)
    rng = np.random.RandomState(1)
    models = fit_distributed(lambda: ngboost_neo.NGBRegressor(device=device, **kw), split(X, y, None, 3, rng),
                             np.asarray(single.init_params))
    for m in models[1:]:
        assert trees_of(m) == trees_of(models[0])
    for (dn, _), (sn, _) in zip(trees_of(models[0]), trees_of(single)):
        a = np.frombuffer(dn, dtype=single.base_models[0][0].tree_.__getstate__()["nodes"].dtype)
        b = np.frombuffer(sn, dtype=a.dtype)
        for field in ("left_child", "right_child", "feature", "threshold", "n_node_samples"):
            assert (a[field] == b[field]).all(), field
    np.testing.assert_allclose(models[0].pred_param(X), single.pred_param(X), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("kind", ["csr", "csc", "duplicates"])
def test_sparse_input_is_binned_as_the_dense_matrix(device, kind):
    rng = np.random.RandomState(4)
    D = rng.randn(3000, 12) * (rng.rand(3000, 12) < 0.3)
    y = D[:, 0] * 2 - D[:, 1] + rng.randn(3000) * 0.3
    S = sparse.csr_matrix(D) if kind != "csc" else sparse.csc_matrix(D)
    if kind == "duplicates":  # the same matrix, stored with entries to add up and out of order
        indices, data = [], []
        for r in range(S.shape[0]):
            a, b = S.indptr[r], S.indptr[r + 1]
            indices += [S.indices[a:b][::-1], S.indices[a:b]]
            data += [S.data[a:b][::-1] * 0.25, S.data[a:b] * 0.75]
        S = sparse.csr_matrix((np.concatenate(data), np.concatenate(indices), S.indptr * 2), shape=D.shape)
        assert not S.has_canonical_format
    kw = dict(n_estimators=15, tree_method="hist", device=device, minibatch_frac=0.8, **KW)
    a = ngboost_neo.NGBRegressor(**kw).fit(S[:2500], y[:2500], X_val=S[2500:], Y_val=y[2500:])
    b = ngboost_neo.NGBRegressor(**kw).fit(D[:2500], y[:2500], X_val=D[2500:], Y_val=y[2500:])
    assert a._state().report["trees"] == [True, True]
    assert a.evals_result == b.evals_result
    assert a.pred_param(S).tobytes() == b.pred_param(D).tobytes() == a.pred_param(D).tobytes()


def test_what_histograms_cannot_do_goes_to_scikit_learn():
    X, y = continuous(n=600, missing=False)
    m = fit(X, y, dict(max_depth=3, criterion="absolute_error"), n_estimators=3)
    assert m._state().report["trees"] == [False, False]
    X[:, 1] = np.random.RandomState(0).randint(0, 5, len(y))
    m = fit(X, y, dict(max_depth=3, categorical_features=[1]), n_estimators=3)
    assert m._state().report["trees"] == [False, False]
    with pytest.raises(ValueError, match="max_depth"):
        fit(X, y, dict(max_depth=None), n_estimators=2)
