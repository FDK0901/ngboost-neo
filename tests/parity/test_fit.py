"""Whole fits must match the Python reference byte for byte."""
import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.tree import DecisionTreeRegressor

import ngboost
import ngboost_neo
from ngboost.distns import Normal as RefNormal
from ngboost.scores import LogScore as RefLogScore
from ngboost_neo.distns import Normal as NeoNormal
from ngboost_neo.scores import LogScore as NeoLogScore

from parity_utils import assert_models_identical


@pytest.fixture(scope="module")
def diabetes():
    return load_diabetes(return_X_y=True)


def both(kw_ref, kw_neo=None, cls="NGBRegressor"):
    kw_neo = kw_ref if kw_neo is None else kw_neo
    return getattr(ngboost, cls)(**kw_ref), getattr(ngboost_neo, cls)(**kw_neo)


@pytest.mark.parametrize("seed", [0, 1, 7])
@pytest.mark.parametrize(
    "kw",
    [
        dict(),
        dict(minibatch_frac=0.5),
        dict(col_sample=0.5),
        dict(minibatch_frac=0.7, col_sample=0.3),
        dict(learning_rate=0.1),
        dict(natural_gradient=False),
        dict(tol=1e-2, learning_rate=0.5),
    ],
)
def test_normal_logscore(diabetes, seed, kw):
    X, y = diabetes
    ref, neo = both(dict(n_estimators=40, verbose=False, random_state=seed, **kw))
    ref.fit(X, y)
    neo.fit(X, y)
    assert_models_identical(ref, neo, X)


@pytest.mark.parametrize("minibatch_frac", [1.0, 0.6])
def test_sample_weight(diabetes, minibatch_frac):
    X, y = diabetes
    w = np.random.RandomState(3).rand(len(y)) + 0.05
    ref, neo = both(dict(n_estimators=40, verbose=False, random_state=2, minibatch_frac=minibatch_frac))
    ref.fit(X, y, sample_weight=w)
    neo.fit(X, y, sample_weight=w)
    assert_models_identical(ref, neo, X)


@pytest.mark.parametrize("early", [None, 5])
def test_validation_set(diabetes, early):
    X, y = diabetes
    Xt, Xv, yt, yv = X[:300], X[300:], y[:300], y[300:]
    ref, neo = both(dict(n_estimators=80, verbose=False, random_state=4, learning_rate=0.2))
    ref.fit(Xt, yt, X_val=Xv, Y_val=yv, early_stopping_rounds=early)
    neo.fit(Xt, yt, X_val=Xv, Y_val=yv, early_stopping_rounds=early)
    assert_models_identical(ref, neo, X)


def test_automatic_validation_split(diabetes, capsys):
    X, y = diabetes
    ref, neo = both(dict(n_estimators=120, verbose=False, random_state=5, learning_rate=0.3,
                         early_stopping_rounds=4, validation_fraction=0.2))
    ref.fit(X, y)
    neo.fit(X, y)
    assert_models_identical(ref, neo, X)
    w = np.random.RandomState(0).rand(len(y)) + 0.1
    ref.fit(X, y, sample_weight=w)
    neo.fit(X, y, sample_weight=w)
    assert_models_identical(ref, neo, X)


def test_partial_fit_continues_the_same_stream(diabetes):
    X, y = diabetes
    ref, neo = both(dict(n_estimators=15, verbose=False, random_state=6, minibatch_frac=0.8, col_sample=0.6))
    ref.fit(X, y)
    neo.fit(X, y)
    for _ in range(2):
        ref.partial_fit(X, y)
        neo.partial_fit(X, y)
        assert_models_identical(ref, neo, X)
    assert len(neo.base_models) == 45


def test_missing_values_and_ties(diabetes):
    X, y = diabetes
    rng = np.random.RandomState(8)
    X = X.copy()
    X[rng.rand(*X.shape) < 0.1] = np.nan
    X[:, 1] = np.round(np.nan_to_num(X[:, 1]), 2)
    X = np.hstack([X, X[:, :3]])  # duplicated columns: equal-gain ties
    for seed in (0, 1):
        ref, neo = both(dict(n_estimators=40, verbose=False, random_state=seed, col_sample=0.8))
        ref.fit(X, y)
        neo.fit(X, y)
        assert_models_identical(ref, neo, X)


@pytest.mark.parametrize(
    "tree_kw",
    [
        dict(max_depth=1),
        dict(max_depth=5, min_samples_leaf=4),
        dict(max_depth=None, min_samples_split=30),
        dict(max_depth=4, min_samples_leaf=0.05, min_weight_fraction_leaf=0.02),
        dict(max_depth=3, random_state=11),
    ],
)
def test_tree_hyperparameters(diabetes, tree_kw):
    X, y = diabetes
    w = np.random.RandomState(1).rand(len(y)) + 0.1
    ref, neo = both(dict(n_estimators=25, verbose=False, random_state=3, Base=DecisionTreeRegressor(**tree_kw)))
    ref.fit(X, y, sample_weight=w)
    neo.fit(X, y, sample_weight=w)
    assert_models_identical(ref, neo, X)


def test_refit_and_thread_count_do_not_change_the_model(diabetes):
    X, y = diabetes
    ref = ngboost.NGBRegressor(n_estimators=30, verbose=False, random_state=9, minibatch_frac=0.9).fit(X, y)
    for n_jobs in (1, 2, None, -1):
        neo = ngboost_neo.NGBRegressor(n_estimators=30, verbose=False, random_state=9, minibatch_frac=0.9, n_jobs=n_jobs)
        neo.fit(X, y)
        assert_models_identical(ref, neo, X)
        neo.fit(X, y)
        assert_models_identical(ref, neo, X)


def test_verbose_output_matches(diabetes, capsys):
    X, y = diabetes
    ngboost.NGBRegressor(n_estimators=30, verbose=True, verbose_eval=10, random_state=1).fit(X, y, X_val=X[:50], Y_val=y[:50])
    expected = capsys.readouterr().out
    ngboost_neo.NGBRegressor(n_estimators=30, verbose=True, verbose_eval=10, random_state=1).fit(X, y, X_val=X[:50], Y_val=y[:50])
    assert capsys.readouterr().out == expected
    assert expected.count("[iter") == 3
