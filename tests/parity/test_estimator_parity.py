"""The estimator's own methods and habits, against the reference: overridden
steps, interruption, n_jobs with custom learners, NumPy's warnings, bad settings."""
import threading
import time
import warnings

import numpy as np
import pytest
from scipy import sparse
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor

import ngboost
import ngboost.distns as RD
import ngboost_neo
import ngboost_neo.distns as ND

rng = np.random.RandomState(0)
X = rng.randn(300, 5)
Y = X[:, 0] + (0.3 + np.abs(X[:, 1])) * rng.randn(300)
KW = dict(n_estimators=12, verbose=False, random_state=3)


def same(ref, neo, Xt=X):
    assert neo.scalings == ref.scalings
    assert [c.tolist() for c in neo.col_idxs] == [c.tolist() for c in ref.col_idxs]
    assert neo.pred_param(Xt).tobytes() == ref.pred_param(Xt).tobytes()
    assert neo.evals_result == ref.evals_result


def subclass(Base, name):
    class Custom(Base):
        calls = 0

    def wrapped(self, *args, **kwargs):
        type(self).calls += 1
        out = getattr(Base, name)(self, *args, **kwargs)
        if name == "line_search":
            self.scalings[-1] = out = out * 0.5
        if name == "fit_base":
            out = out * 0.75
        return out

    setattr(Custom, name, wrapped)
    return Custom


@pytest.mark.parametrize("name", ["sample", "fit_base", "line_search", "pred_param"])
@pytest.mark.parametrize("validation", [False, True])
def test_overridden_steps_are_called(name, validation):
    models = []
    for lib in (ngboost, ngboost_neo):
        cls = subclass(lib.NGBRegressor, name)
        fit = dict(X_val=X[:60], Y_val=Y[:60], early_stopping_rounds=3) if validation else {}
        m = cls(minibatch_frac=0.7, col_sample=0.6, **KW).fit(X, Y, **fit)
        assert cls.calls > 0
        models.append(m)
    same(*models)
    for m in models:
        m.partial_fit(X, Y)
    same(*models)


def test_steps_called_directly():
    out = []
    for lib in (ngboost, ngboost_neo):
        m = lib.NGBRegressor(minibatch_frac=0.5, col_sample=0.5, **KW).fit(X, Y)
        params = m.pred_param(X)
        idxs, cols, Xb, Yb, w, P = m.sample(X, Y, None, params)
        grads = m.Manifold(P.T).grad(Yb)
        proj = m.fit_base(Xb, grads)
        scale = m.line_search(proj, P, Yb)
        out.append((idxs.tobytes(), cols.tobytes(), P.tobytes(), proj.tobytes(), scale, len(m.base_models), len(m.scalings)))
    assert out[0] == out[1]


class Slow(RegressorMixin, BaseEstimator):
    active, most, lock = 0, 0, threading.Lock()

    def fit(self, X, y, sample_weight=None):
        with Slow.lock:
            Slow.active += 1
            Slow.most = max(Slow.most, Slow.active)
        time.sleep(0.03)
        self.m_ = Ridge().fit(X, y, sample_weight=sample_weight)
        with Slow.lock:
            Slow.active -= 1
        return self

    def predict(self, X):
        return self.m_.predict(X)


@pytest.mark.parametrize("n_jobs,parallel", [(None, False), (1, False), (3, True)])
def test_custom_learners_fit_in_parallel(n_jobs, parallel):
    Slow.most = 0
    kw = dict(KW, n_estimators=3, Base=Slow(), Dist=ND.T, n_jobs=n_jobs)
    neo = ngboost_neo.NGBRegressor(**kw).fit(X, Y)
    assert (Slow.most > 1) is parallel
    same(ngboost.NGBRegressor(**dict(kw, Dist=RD.T)).fit(X, Y), neo)


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_sparse_and_mixed_learners(n_jobs):
    S = sparse.random(300, 6, 0.4, format="csr", random_state=1)
    for Xs, base in ((S, [Ridge(), DecisionTreeRegressor(max_depth=2)]), (X, [Ridge(), DecisionTreeRegressor(max_depth=2)])):
        kw = dict(KW, Base=base, n_jobs=n_jobs)
        same(ngboost.NGBRegressor(**kw).fit(Xs, Y), ngboost_neo.NGBRegressor(**kw).fit(Xs, Y), Xs)


class Stop(Exception):
    pass


@pytest.mark.parametrize("where", ["train", "val"])
def test_interrupted_fit_keeps_its_trees(where):
    def monitor(at):
        seen = []

        def f(D, y, *w):
            seen.append(1)
            if len(seen) == at:
                raise Stop
            return D.total_score(y)

        return f

    kw = dict(KW, minibatch_frac=0.6)
    args = dict(X_val=X[:50], Y_val=Y[:50])
    m = ngboost_neo.NGBRegressor(**kw)
    with pytest.raises(Stop):
        m.fit(X, Y, **args, **{f"{where}_loss_monitor": monitor(5)})
    done = 4 if where == "train" else 5
    assert len(m.base_models) == len(m.scalings) == len(m.col_idxs) == done
    whole = ngboost_neo.NGBRegressor(**kw).fit(X, Y)
    assert m.scalings == whole.scalings[:done]
    assert m.pred_param(X).tobytes() == whole.pred_param(X, max_iter=done).tobytes()
    ref = ngboost.NGBRegressor(**kw)
    with pytest.raises(Stop):
        ref.fit(X, Y, **args, **{f"{where}_loss_monitor": monitor(5)})
    assert m.pred_param(X).tobytes() == ref.pred_param(X).tobytes()
    m.partial_fit(X, Y)
    assert len(m.base_models) == len(m.scalings) == len(m.col_idxs) == done + 12
    assert len([t for row in m.base_models for t in row]) == 2 * (done + 12)
    if where == "val":  # the reference is left consistent too, with the same random stream
        ref.partial_fit(X, Y)
        same(ref, m)


def test_numpy_warnings_and_errstate():
    y = np.abs(Y) + 0.1
    y[:3] = 1e200  # squares overflow
    got = []
    for lib in (ngboost, ngboost_neo):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                lib.NGBRegressor(**dict(KW, n_estimators=2)).fit(X, y)
            except ValueError:
                pass
        got.append({str(i.message) for i in w if i.category is RuntimeWarning})
        with np.errstate(all="raise", under="ignore"), pytest.raises(FloatingPointError):
            lib.NGBRegressor(**dict(KW, n_estimators=2)).fit(X, y)
    assert got[0] == got[1] and got[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ngboost_neo.NGBRegressor(**KW).fit(X, Y)


@pytest.mark.parametrize("bad,error", [(dict(n_estimators=10.0), TypeError), (dict(n_jobs=0), ValueError)])
def test_settings_the_reference_rejects(bad, error):
    kw = dict(KW, **bad)
    for lib in (ngboost, ngboost_neo):
        with pytest.raises(error):
            lib.NGBRegressor(**kw).fit(X, Y)
