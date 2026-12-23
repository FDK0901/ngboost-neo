"""Distributed fits: several workers, each holding a share of the rows, joined
by the collective layer. Workers on any device must build the model a single
CPU process builds with tree_method="hist". Here the workers are threads of this process talking
to a local hub over TCP, exactly as worker processes would."""
import threading
import warnings

import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor

import ngboost_neo
import ngboost_neo.distns as ND
from ngboost_neo import _core

from parity_utils import tree_state

warnings.filterwarnings("ignore")


def fit_distributed(make_estimator, shards, init_params, val_shards=None, fit_method="fit", hub_host="127.0.0.1"):
    """Fit one estimator per shard; they must all come out the same."""
    n = len(shards)
    hub = _core.Hub(n)
    models, errors = [None] * n, [None] * n

    def work(rank):
        try:
            est = make_estimator()
            est._collective = dict(host=hub_host, port=hub.port, rank=rank, size=n,
                                   row_seed=1000 + rank, init_params=init_params)
            X, y, w = shards[rank]
            kw = {}
            if val_shards is not None:
                kw = dict(X_val=val_shards[rank][0], Y_val=val_shards[rank][1])
            getattr(est, fit_method)(X, y, sample_weight=w, **kw)
            models[rank] = est
        except BaseException as exc:  # noqa: BLE001
            errors[rank] = exc

    def work_then_release(rank):
        work(rank)
        if errors[rank] is not None:
            hub.close()  # a failed worker ends the session for the others

    threads = [threading.Thread(target=work_then_release, args=(r,)) for r in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    problem = hub.join()
    for e in errors:
        if e is not None and "collective" not in str(e):
            raise e  # the worker that failed first, not those it took down
    for e in errors:
        if e is not None:
            raise e
    assert problem == "", problem
    return models


def split(X, y, w, n_workers, rng):
    order = rng.permutation(len(y))
    parts = np.array_split(order, n_workers)
    return [(X[p], y[p], None if w is None else w[p]) for p in parts]


def trees_of(m):
    return [tree_state(est)[:2] for row in m.base_models for est in row]


def make_data(n=6000, p=8, seed=0, missing=True):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, p)
    if missing:
        X[rng.rand(n, p) < 0.05] = np.nan
    X[:, 2] = np.round(np.nan_to_num(X[:, 2]), 1)
    y = np.nan_to_num(X[:, 0]) * 2 + np.sin(np.nan_to_num(X[:, 1]) * 3) + rng.randn(n) * 0.5
    return X, y


@pytest.mark.parametrize("n_workers", [1, 2, 5])
@pytest.mark.parametrize("weighted", [False, True])
def test_distributed_equals_single_process(device, n_workers, weighted):
    X, y = make_data()
    rng = np.random.RandomState(1)
    w = rng.rand(len(y)) + 0.1 if weighted else None
    kw = dict(n_estimators=30, verbose=False, random_state=3, learning_rate=0.1, tree_method="hist",
              device=device, col_sample=0.75, Base=DecisionTreeRegressor(max_depth=4, min_samples_leaf=20))
    single = ngboost_neo.NGBRegressor(**dict(kw, device="cpu")).fit(X, y, sample_weight=w)
    models = fit_distributed(lambda: ngboost_neo.NGBRegressor(**kw), split(X, y, w, n_workers, rng),
                             np.asarray(single.init_params))
    # every worker holds the same model ...
    for m in models[1:]:
        assert trees_of(m) == trees_of(models[0])
        assert m.scalings == models[0].scalings
    # ... and it is the single-process model: same splits and leaf values, the
    # same step sizes, and so the same predictions
    d = models[0]
    assert len(d.base_models) == len(single.base_models)
    for (dn, dv), (sn, sv) in zip(trees_of(d), trees_of(single)):
        assert dv == sv, "leaf values differ"
        a = np.frombuffer(dn, dtype=single.base_models[0][0].tree_.__getstate__()["nodes"].dtype)
        b = np.frombuffer(sn, dtype=a.dtype)
        for field in ("left_child", "right_child", "feature", "threshold", "n_node_samples", "missing_go_to_left"):
            assert (a[field] == b[field]).all(), field
        np.testing.assert_allclose(a["impurity"], b["impurity"], rtol=1e-9, atol=1e-12)
    assert d.scalings == single.scalings
    np.testing.assert_array_equal(d.pred_param(X), single.pred_param(X))
    np.testing.assert_allclose(d.evals_result["train"]["LOGSCORE"], single.evals_result["train"]["LOGSCORE"], rtol=1e-10)


def test_distributed_validation_early_stopping_and_row_subsampling(device):
    X, y = make_data(n=8000, seed=2)
    Xv, yv = make_data(n=2000, seed=3)
    rng = np.random.RandomState(0)
    kw = dict(n_estimators=300, verbose=False, random_state=1, learning_rate=0.2, tree_method="hist",
              device=device, minibatch_frac=0.5, early_stopping_rounds=8)
    init = np.asarray(ngboost_neo.NGBRegressor(n_estimators=1, verbose=False).fit(X, y).init_params)  # CPU
    models = fit_distributed(lambda: ngboost_neo.NGBRegressor(**kw), split(X, y, None, 3, rng), init,
                             val_shards=split(Xv, yv, None, 3, rng))
    m = models[0]
    assert len(m.base_models) < 300 and m.best_val_loss_itr is not None
    for other in models[1:]:
        assert trees_of(other) == trees_of(m)
        assert other.evals_result["val"]["LOGSCORE"] == m.evals_result["val"]["LOGSCORE"]
    nll = float(-m.pred_dist(Xv).logpdf(yv).mean())
    single = ngboost_neo.NGBRegressor(**dict(kw, device="cpu")).fit(X, y, X_val=Xv, Y_val=yv)
    nll_single = float(-single.pred_dist(Xv).logpdf(yv).mean())
    assert abs(nll - nll_single) < 0.05, (nll, nll_single)


def test_distributed_classification_and_survival(device):
    X, y = make_data(n=5000, seed=4, missing=False)
    rng = np.random.RandomState(0)
    labels = np.digitize(y, np.quantile(y, [0.33, 0.66]))
    kw = dict(n_estimators=20, verbose=False, random_state=0, tree_method="hist", device=device)
    single = ngboost_neo.NGBClassifier(Dist=ND.k_categorical(3), **dict(kw, device="cpu")).fit(X, labels)
    models = fit_distributed(lambda: ngboost_neo.NGBClassifier(Dist=ND.k_categorical(3), **kw),
                             split(X, labels, None, 3, rng), np.asarray(single.init_params))
    np.testing.assert_allclose(models[0].predict_proba(X), single.predict_proba(X), rtol=1e-9, atol=1e-12)

    T = np.exp(y / 4)
    lognormal = dict(Dist=ND.LogNormal, **kw)
    single = ngboost_neo.NGBRegressor(**dict(lognormal, device="cpu")).fit(X, T)
    models = fit_distributed(lambda: ngboost_neo.NGBRegressor(**lognormal), split(X, T, None, 2, rng),
                             np.asarray(single.init_params))
    np.testing.assert_allclose(models[0].pred_param(X), single.pred_param(X), rtol=1e-9, atol=1e-12)


def test_distributed_rejects_python_callbacks_and_reports_lost_workers(device):
    X, y = make_data(n=600)
    rng = np.random.RandomState(0)
    from sklearn.linear_model import Ridge

    with pytest.raises(ValueError, match="distributed fit runs natively"):
        fit_distributed(lambda: ngboost_neo.NGBRegressor(n_estimators=3, verbose=False, Base=Ridge(), device=device),
                        split(X, y, None, 2, rng), np.zeros(2))
    # workers given different settings fall out of step: an error, not a hang
    counter = iter([3, 4])
    lock = threading.Lock()

    def uneven():
        with lock:
            depth = next(counter)
        return ngboost_neo.NGBRegressor(n_estimators=5, verbose=False, tree_method="hist", device=device,
                                        Base=DecisionTreeRegressor(max_depth=depth, min_samples_leaf=depth * 10),
                                        minibatch_frac=1.0 if depth == 3 else 0.5)

    with pytest.raises((RuntimeError, ValueError)):
        fit_distributed(uneven, split(X, y, None, 2, rng), np.array([0.0, 0.0]))


def test_distributed_multivariate_normal_and_beta(device):
    rng = np.random.RandomState(3)
    n = 3000
    X = rng.randn(n, 5)
    Y = np.column_stack([X[:, 0] + 0.5 * rng.randn(n), X[:, 1] - X[:, 0] + 0.4 * rng.randn(n)])
    kw = dict(n_estimators=15, verbose=False, random_state=0, learning_rate=0.1, tree_method="hist", device=device)
    mvn = dict(Dist=ND.MultivariateNormal(2), **kw)
    single = ngboost_neo.NGBRegressor(**dict(mvn, device="cpu")).fit(X, Y)
    models = fit_distributed(lambda: ngboost_neo.NGBRegressor(**mvn), split(X, Y, None, 3, rng),
                             np.asarray(single.init_params))
    np.testing.assert_array_equal(models[0].pred_param(X), single.pred_param(X))

    y = 1 / (1 + np.exp(-(X[:, 0] + 0.5 * rng.randn(n))))
    beta = dict(Dist=ND.Beta, **kw)
    single = ngboost_neo.NGBRegressor(**dict(beta, device="cpu")).fit(X, y)
    models = fit_distributed(lambda: ngboost_neo.NGBRegressor(**beta), split(X, y, None, 2, rng),
                             np.asarray(single.init_params))
    np.testing.assert_array_equal(models[0].pred_param(X), single.pred_param(X))
