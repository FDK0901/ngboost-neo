"""Categorical tree features, natively: the trees, encoders and predictions of
scikit-learn, and its errors where it refuses."""
import pickle
import warnings

import numpy as np
import pytest
from scipy import sparse
from sklearn.tree import DecisionTreeRegressor

import ngboost
import ngboost_neo
from ngboost_neo import _core, _native
from parity_utils import tree_state

warnings.filterwarnings("ignore")
MASK = [False, True, False, True, False, True]
OPTIONS = {
    "plain": dict(max_depth=3),
    "deep": dict(max_depth=6, min_samples_leaf=3),
    "random": dict(max_depth=4, splitter="random"),
    "random_features": dict(max_depth=4, splitter="random", max_features=3),
    "leaves": dict(max_leaf_nodes=9),
    "leaves_random": dict(max_leaf_nodes=7, splitter="random"),
    "pruned": dict(max_depth=5, ccp_alpha=0.01),
    "features": dict(max_depth=4, max_features="sqrt"),
    "monotonic": dict(max_depth=4, monotonic_cst=[1, 0, -1, 0, 0, 0]),
    "weights": dict(max_depth=4, min_weight_fraction_leaf=0.05, min_impurity_decrease=1e-3),
    "indices": dict(max_depth=3, categorical_features=[1, 3, 5]),
}


def data(n=400, seed=0, missing=False):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, 6)
    X[:, 1] = rng.randint(0, 7, n)                        # codes
    X[:, 3] = rng.choice([10.0, 20.5, -3.0, 7.0, 0.0], n)  # any numbers
    X[:, 5] = rng.randint(0, 40, n)                       # many categories
    y = X[:, 0] + np.where(np.isin(X[:, 1], [1, 4]), 2.0, -1.0) + (X[:, 3] == 20.5) + 0.05 * (X[:, 5] % 7)
    y = y + rng.randn(n) * 0.3
    if missing:
        X[rng.rand(n) < 0.1, 1] = np.nan
        X[rng.rand(n) < 0.1, 0] = np.nan
        X[rng.rand(n) < 0.05, 5] = np.nan
    return X, y, rng


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("name", OPTIONS)
def test_single_tree(name, missing):
    """One tree against scikit-learn's, byte for byte, with its predictions."""
    X, y, rng = data(missing=missing)
    for w in (None, rng.rand(len(y)) + 0.1):
        base = DecisionTreeRegressor(**dict(dict(categorical_features=MASK, random_state=5), **OPTIONS[name]))
        spec = _native.resolve_categorical(_native.tree_spec(base), X, 1.0)
        assert spec is not None and sum(spec["categorical"]) == 3
        nodes, values, categories, pred = _core.fit_tree(X.astype(np.float32), y, w, spec, 0)
        base.fit(X, y, sample_weight=w)
        state = base.tree_.__getstate__()
        assert state["nodes"].tobytes() == nodes and state["values"].tobytes() == values
        assert pred.tobytes() == base.predict(X).tobytes()
        for j, values in zip(np.flatnonzero(MASK), base._categorical_encoder.categories_):
            mine = np.frombuffer(categories[j][0], dtype=np.float32)
            assert np.array_equal(mine, values[~np.isnan(values)]) and categories[j][1] == bool(np.isnan(values).any())


def check(X, y, base, n_iter=5, X_new=None, **kw):
    fit = {k: kw.pop(k) for k in ("sample_weight", "X_val", "Y_val") if k in kw}
    kw = dict(n_estimators=n_iter, verbose=False, random_state=7, learning_rate=0.3, **kw)
    ref = ngboost.NGBRegressor(Base=DecisionTreeRegressor(**base), **kw).fit(X, y, **fit)
    neo = ngboost_neo.NGBRegressor(Base=DecisionTreeRegressor(**base), **kw).fit(X, y, **fit)
    assert neo._state().report["trees"] == [True, True]
    assert neo.scalings == ref.scalings and neo.evals_result == ref.evals_result
    X_new = X if X_new is None else X_new
    assert neo.pred_param(X_new).tobytes() == ref.pred_param(X_new).tobytes()
    for a, b in zip(ref.base_models, neo.base_models):
        for s, t in zip(a, b):
            assert tree_state(s) == tree_state(t)
            assert np.array_equal(s.is_categorical_, t.is_categorical_)
            assert np.array_equal(s._categorical_counts, t._categorical_counts)
            for u, v in zip(s._categorical_encoder.categories_, t._categorical_encoder.categories_):
                assert np.array_equal(u, v, equal_nan=True) and u.dtype == v.dtype
            assert s.predict(X_new).tobytes() == t.predict(X_new).tobytes()
            assert s.tree_.n_features == t.tree_.n_features
    return ref, neo


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("name", OPTIONS)
def test_fit(name, missing):
    X, y, rng = data(missing=missing)
    base = dict(dict(categorical_features=MASK), **OPTIONS[name])
    # values the trees have not seen, and missing ones
    X_new = X.copy()
    X_new[:20, 1] = 99
    X_new[20:40, 3] = 0.25
    X_new[40:60, 5] = np.nan
    check(X, y, base, X_new=X_new)
    check(X, y, base, n_iter=3, sample_weight=rng.rand(len(y)) + 0.1, minibatch_frac=0.6, X_val=X[:80], Y_val=y[:80])


def test_models_survive_pickling_and_further_fitting():
    X, y, _ = data(seed=3, missing=True)
    ref, neo = check(X, y, dict(categorical_features=MASK, max_depth=3), n_iter=4)
    copy = pickle.loads(pickle.dumps(neo))
    assert copy.pred_param(X).tobytes() == ref.pred_param(X).tobytes()
    for m in (ref, neo, copy):
        m.partial_fit(X, y)
    assert copy.pred_param(X).tobytes() == ref.pred_param(X).tobytes() == neo.pred_param(X).tobytes()
    assert copy._state().report["trees"] == [True, True]


def test_values_that_float32_cannot_hold_go_to_scikit_learn():
    X, y, _ = data()
    X[:, 1] = X[:, 1] + 0.1  # 0.1 is not a float32 number
    for lib in (ngboost, ngboost_neo):
        m = lib.NGBRegressor(Base=DecisionTreeRegressor(categorical_features=MASK), n_estimators=3, verbose=False, random_state=0)
        m.fit(X, y)
        out = m.pred_param(X) if lib is ngboost else (out, m.pred_param(X))
    assert out[0].tobytes() == out[1].tobytes() and m._state().report["trees"] == [False, False]
    # a model with exact categories, asked about a value that is not
    X, y, _ = data()
    ref, neo = check(X, y, dict(categorical_features=MASK, max_depth=3))
    X[:50, 3] = 20.500000001
    assert neo.pred_param(X).tobytes() == ref.pred_param(X).tobytes()


@pytest.mark.parametrize("case", ["col_sample", "too_many", "absolute_error", "sparse", "monotonic", "bad_mask"])
def test_what_scikit_learn_refuses_is_refused_alike(case):
    X, y, rng = data()
    base, kw = dict(categorical_features=MASK), {}
    if case == "col_sample":
        kw["col_sample"] = 0.5
    elif case == "too_many":
        X[:, 5] = rng.permutation(len(y)) % 300
    elif case == "absolute_error":
        base["criterion"] = "absolute_error"
    elif case == "sparse":
        X = sparse.csr_matrix(X)
    elif case == "monotonic":
        base["monotonic_cst"] = [0, 1, 0, 0, 0, 0]
    else:
        base["categorical_features"] = [True, False]
    out = []
    for lib in (ngboost, ngboost_neo):
        with pytest.raises(Exception) as e:
            lib.NGBRegressor(Base=DecisionTreeRegressor(**base), n_estimators=2, verbose=False, random_state=0, **kw).fit(X, y)
        out.append((type(e.value), str(e.value)))
    assert out[0] == out[1]


def test_many_categories_with_the_random_splitter_and_a_column_without_values():
    X, y, rng = data()
    X[:, 5] = rng.permutation(len(y)) % 300
    X[:, 3] = np.nan
    check(X, y, dict(categorical_features=MASK, splitter="random", max_depth=5))
    X[:, 5] = X[:, 5] % 200
    check(X, y, dict(categorical_features=MASK, max_depth=4))
