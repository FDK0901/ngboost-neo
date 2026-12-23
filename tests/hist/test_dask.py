"""The Dask front end on a local cluster of worker processes."""
import warnings

import numpy as np
import pytest

dask = pytest.importorskip("dask")
distributed = pytest.importorskip("distributed")
import dask.array as da  # noqa: E402
from distributed import Client, LocalCluster  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

import ngboost_neo  # noqa: E402
import ngboost_neo.distns as ND  # noqa: E402
from ngboost_neo.dask import DaskNGBClassifier, DaskNGBRegressor, DaskNGBSurvival  # noqa: E402

from parity_utils import tree_state  # noqa: E402

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def client():
    cluster = LocalCluster(n_workers=3, threads_per_worker=2, processes=True, dashboard_address=None)
    c = Client(cluster)
    yield c
    c.close()
    cluster.close()


def data(n=9000, p=8, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, p)
    X[rng.rand(n, p) < 0.03] = np.nan
    y = np.nan_to_num(X[:, 0]) * 2 + np.sin(np.nan_to_num(X[:, 1]) * 3) + rng.randn(n) * 0.5
    return X, y


def trees_of(m):
    return [tree_state(est)[1] for row in m.base_models for est in row]


def assert_equals_single(model, single, X):
    """The single-process CPU model: exactly when the workers scored on the CPU,
    and with the same trees and values equal to rounding when they scored on
    their GPU (the device's exp / log)."""
    assert model.scalings == single.scalings
    if not model.fit_report_["on_device"]:
        assert trees_of(model) == trees_of(single)
        np.testing.assert_array_equal(model.pred_param(X), single.pred_param(X))
        return False
    for ra, rb in zip(model.base_models, single.base_models):
        for ta, tb in zip(ra, rb):
            na, nb = ta.tree_.__getstate__()["nodes"], tb.tree_.__getstate__()["nodes"]
            for field in ("left_child", "right_child", "feature", "threshold", "n_node_samples"):
                assert (na[field] == nb[field]).all(), field
    np.testing.assert_allclose(model.pred_param(X), single.pred_param(X), rtol=1e-7, atol=1e-9)
    return True


def test_dask_regressor_equals_single_process_hist(client, device):
    X, y = data()
    w = np.random.RandomState(1).rand(len(y)) + 0.1
    kw = dict(n_estimators=25, verbose=False, random_state=5, learning_rate=0.1, col_sample=0.8, device=device)
    dX, dy, dw = da.from_array(X, chunks=(1500, -1)), da.from_array(y, chunks=1500), da.from_array(w, chunks=1500)
    model = DaskNGBRegressor(**kw)
    model.client = client
    model.fit(dX, dy, sample_weight=dw)
    assert model.n_workers_ >= 2, "the data should be spread over several workers"

    # the same seed the front end hands its workers
    from sklearn.utils import check_random_state

    seed = int(check_random_state(5).randint(np.iinfo(np.int32).max))
    single = ngboost_neo.NGBRegressor(**dict(kw, random_state=seed, tree_method="hist", device="cpu")).fit(X, y, sample_weight=w)
    close = assert_equals_single(model, single, X)
    assert model.fit_report_["device"].startswith(device.split(":")[0])

    pred = model.predict(dX)
    assert isinstance(pred, da.Array)
    if close:
        np.testing.assert_allclose(pred.compute(), single.predict(X), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(model.predict(X), single.predict(X), rtol=1e-7, atol=1e-9)
    else:
        np.testing.assert_array_equal(pred.compute(), single.predict(X))
        np.testing.assert_array_equal(model.predict(X), single.predict(X))


def test_dask_classifier_and_validation(client, device):
    X, y = data(n=6000, seed=2)
    labels = np.array(["lo", "mid", "hi"])[np.digitize(y, np.quantile(y, [0.33, 0.66]))]
    Xv, yv = data(n=1500, seed=3)
    labels_v = np.array(["lo", "mid", "hi"])[np.digitize(yv, np.quantile(y, [0.33, 0.66]))]
    model = DaskNGBClassifier(Dist=ND.k_categorical(3), n_estimators=200, verbose=False, random_state=0,
                              learning_rate=0.2, early_stopping_rounds=5, device=device)
    model.client = client
    model.fit(da.from_array(X, chunks=(1000, -1)), da.from_array(labels, chunks=1000),
              X_val=da.from_array(Xv, chunks=(500, -1)), Y_val=da.from_array(labels_v, chunks=500))
    assert list(model.classes_) == ["hi", "lo", "mid"]
    assert len(model.base_models) < 200
    proba = model.predict_proba(da.from_array(Xv, chunks=(500, -1))).compute()
    assert proba.shape == (1500, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    acc = (model.predict(Xv) == labels_v).mean()
    assert acc > 0.6, acc


def test_dask_rejects_what_cannot_run_distributed(client, device):
    X, y = data(n=900)
    model = DaskNGBRegressor(n_estimators=3, verbose=False, Base=Ridge(), device=device)
    model.client = client
    with pytest.raises(ValueError, match="distributed fit runs natively"):
        model.fit(da.from_array(X, chunks=(300, -1)), da.from_array(y, chunks=300))
    # and the cluster is still usable afterwards
    ok = DaskNGBRegressor(n_estimators=3, verbose=False, device=device)
    ok.client = client
    ok.fit(da.from_array(X, chunks=(300, -1)), da.from_array(y, chunks=300))
    assert len(ok.base_models) == 3


def test_dask_survival_equals_single_process_hist(client, device):
    from sklearn.utils import check_random_state

    X, y = data(n=6000, seed=6)
    X = np.nan_to_num(X)  # NGBSurvival does not accept missing values
    T = np.exp(y / 4)
    E = np.random.RandomState(2).rand(len(T)) > 0.3
    Xv, yv = data(n=1200, seed=7)
    Xv = np.nan_to_num(Xv)
    Tv, Ev = np.exp(yv / 4), np.random.RandomState(3).rand(1200) > 0.3
    kw = dict(Dist=ND.LogNormal, n_estimators=20, verbose=False, random_state=11, learning_rate=0.1, device=device)
    model = DaskNGBSurvival(**kw)
    model.client = client
    model.fit(da.from_array(X, chunks=(1000, -1)), da.from_array(T, chunks=1000), da.from_array(E, chunks=1000),
              X_val=da.from_array(Xv, chunks=(400, -1)), T_val=da.from_array(Tv, chunks=400),
              E_val=da.from_array(Ev, chunks=400))
    seed = int(check_random_state(11).randint(np.iinfo(np.int32).max))
    single = ngboost_neo.NGBSurvival(**dict(kw, random_state=seed, tree_method="hist", device="cpu")).fit(
        X, T, E, X_val=Xv, T_val=Tv, E_val=Ev)
    close = assert_equals_single(model, single, X)
    np.testing.assert_allclose(model.evals_result["val"]["LOGSCORE"], single.evals_result["val"]["LOGSCORE"],
                               rtol=1e-8 if close else 1e-10)
    assert abs(model.score(Xv, Tv, Ev) - single.score(Xv, Tv, Ev)) < (1e-8 if close else 1e-12)
