"""Every option of DecisionTreeRegressor except categorical features, and sparse
input, fitted natively: the models are the reference's, byte for byte."""
import warnings

import numpy as np
import pytest
from scipy import sparse
from sklearn.tree import DecisionTreeRegressor

import ngboost
import ngboost.distns as RD
import ngboost_neo
import ngboost_neo.distns as ND
from parity_utils import tree_state

warnings.filterwarnings("ignore")
P = 6
OPTIONS = {
    "sqrt": dict(max_features="sqrt"),
    "log2": dict(max_features="log2"),
    "count": dict(max_features=2),
    "too_many": dict(max_features=50),
    "fraction": dict(max_features=0.4),
    "random": dict(splitter="random"),
    "random_sqrt": dict(splitter="random", max_features="sqrt", max_depth=6),
    "leaves": dict(max_leaf_nodes=7, max_depth=None),
    "leaves_deep": dict(max_leaf_nodes=20, min_samples_leaf=4, max_depth=5),
    "mae": dict(criterion="absolute_error"),
    "mae_leaves": dict(criterion="absolute_error", max_leaf_nodes=6, min_samples_leaf=3),
    "pruned": dict(ccp_alpha=0.02, max_depth=6),
    "pruned_mae": dict(ccp_alpha=0.01, criterion="absolute_error", max_depth=5),
    "monotonic": dict(monotonic_cst=[1, -1, 0, 0, 1, 0], max_depth=5),
    "monotonic_random": dict(monotonic_cst=[1, -1, 0, 0, 1, 0], splitter="random", max_leaf_nodes=9),
    "monotonic_mae": dict(monotonic_cst=[-1, 0, 1, 0, 0, 0], criterion="absolute_error"),
    "weight_leaf": dict(min_weight_fraction_leaf=0.05, max_features=3, min_impurity_decrease=1e-3),
}


def data(kind, n):
    rng = np.random.RandomState(n)
    X = rng.randn(n, P)
    if kind == "ties":
        X = np.round(X)
    elif kind == "missing":
        X[rng.rand(n, P) < 0.15] = np.nan
    elif kind.startswith("sparse"):
        X = X * (rng.rand(n, P) < (0.02 if kind == "sparse_thin" else 0.4))
        if kind == "sparse_ties":
            X = np.round(X * 2)
    base = np.nan_to_num(X)
    y = base[:, 0] * 2 + np.sin(base[:, 1] * 3) + rng.randn(n) * 0.5
    if kind.startswith("sparse"):
        X = (sparse.csc_matrix if kind == "sparse_ties" else sparse.csr_matrix)(X)
    return X, y, rng


def check(X, y, base, n_iter=4, **kw):
    fit = {k: kw.pop(k) for k in ("sample_weight", "X_val", "Y_val") if k in kw}
    kw = dict(n_estimators=n_iter, verbose=False, random_state=7, learning_rate=0.3, **kw)
    ref = ngboost.NGBRegressor(Base=DecisionTreeRegressor(**base), **kw).fit(X, y, **fit)
    neo = ngboost_neo.NGBRegressor(Base=DecisionTreeRegressor(**base), **kw).fit(X, y, **fit)
    assert neo._state().report["trees"] == [True, True]
    assert neo.scalings == ref.scalings
    for a, b in zip(ref.base_models, neo.base_models):
        for s, t in zip(a, b):
            assert tree_state(s) == tree_state(t)
            assert s.max_features_ == t.max_features_
    assert neo.pred_param(X).tobytes() == ref.pred_param(X).tobytes()
    assert neo.evals_result == ref.evals_result


@pytest.mark.parametrize("kind", ["continuous", "ties", "missing", "sparse", "sparse_ties", "sparse_thin"])
@pytest.mark.parametrize("name", OPTIONS)
def test_option(name, kind):
    X, y, rng = data(kind, 400)
    check(X, y, dict(dict(max_depth=3), **OPTIONS[name]))
    w = rng.rand(400) + 0.1
    w[:40] = 0
    if name not in ("mae", "mae_leaves"):
        check(X, y, dict(dict(max_depth=4), **OPTIONS[name]), n_iter=2, sample_weight=w, minibatch_frac=0.7)


@pytest.mark.parametrize("kind", ["sparse", "sparse_ties", "sparse_thin"])
@pytest.mark.parametrize("n", [3, 17, 150, 3000])
def test_sparse_input(kind, n):
    X, y, rng = data(kind, n)
    kw = dict(col_sample=0.7, minibatch_frac=0.8) if n > 3 else {}
    check(X, y, dict(max_depth=4), **kw)
    if n > 17:
        Xv, yv, _ = data(kind, n + 1)
        check(X, y, dict(max_depth=3), X_val=Xv, Y_val=yv, sample_weight=rng.rand(n))


@pytest.mark.parametrize("kind", ["continuous", "ties", "missing"])
@pytest.mark.parametrize("name", ["plain", "random", "leaves_deep", "pruned", "monotonic", "sqrt"])
def test_poisson_trees(name, kind):
    """Gradients take both signs, so no NGBoost fit gets far with this criterion;
    the tree itself is compared with scikit-learn's."""
    from ngboost_neo import _core, _native

    X, _, rng = data(kind, 500)
    y = rng.poisson(np.exp(np.nan_to_num(X[:, 0]) * 0.5)).astype(float)
    for w in (None, rng.rand(500)):
        t = DecisionTreeRegressor(**dict(dict(max_depth=5, random_state=4), **OPTIONS.get(name, {}), criterion="poisson"))
        nodes, values = _core.fit_tree(X.astype(np.float32), y, w, _native.tree_spec(t), 0)[:2]
        t.fit(X, y, sample_weight=w)
        state = t.tree_.__getstate__()
        assert state["nodes"].tobytes() == nodes and state["values"].tobytes() == values


def test_poisson_criterion_refuses_gradients():
    rng = np.random.RandomState(0)
    X = rng.randn(500, P)
    y = np.exp(rng.randn(500) * 0.3 + X[:, 0])
    t = DecisionTreeRegressor(criterion="poisson", max_depth=4, random_state=3)
    for lib in (ngboost, ngboost_neo):
        with pytest.raises(ValueError, match="Poisson regression"):
            lib.NGBRegressor(Base=t, n_estimators=2, verbose=False).fit(X, y)


def test_wrong_constraints_are_refused_alike():
    X, y, _ = data("continuous", 100)
    for cst in ([1, 0], [2, 0, 0, 0, 0, 0]):
        msgs = []
        for lib in (ngboost, ngboost_neo):
            with pytest.raises(ValueError) as e:
                lib.NGBRegressor(Base=DecisionTreeRegressor(monotonic_cst=cst), n_estimators=2, verbose=False).fit(X, y)
            msgs.append(str(e.value))
        assert msgs[0] == msgs[1]
