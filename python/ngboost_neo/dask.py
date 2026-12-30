"""Distributed training with Dask, modelled on ``xgboost.dask``.

Each Dask worker that holds part of the data trains on its own rows, on its own
device, and the workers are joined by ngboost_neo's collective layer: a hub on
the scheduler sums their histograms and losses, so that every worker builds the
same model. One worker per GPU is the intended layout::

    from dask.distributed import Client
    from ngboost_neo.dask import DaskNGBRegressor

    client = Client(...)                       # e.g. one worker per GPU
    model = DaskNGBRegressor(device="cuda", n_estimators=500).fit(X, y)   # dask arrays
    model.predict(X)                           # dask array in, dask array out

What a distributed fit supports:

- ``tree_method="hist"`` (the default here) with a built-in distribution and
  ``LogScore`` / ``CRPScore``, and ``DecisionTreeRegressor`` base learners.
  Python callbacks (custom distributions, other base learners, loss monitors)
  are rejected: they would have to run on every worker in lock step.
- ``col_sample`` is drawn once for all workers; ``minibatch_frac`` is drawn by
  each worker from its own rows.
- The targets are brought to the client once to fit the starting parameters
  (``Dist.fit``), as the reference does on a single machine.

With ``minibatch_frac=1.0`` and up to 2**20 rows the model equals the one a
single process builds with ``tree_method="hist"`` on the same data.
"""

# pylint: disable=protected-access,too-many-arguments,too-many-locals
import uuid

import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import check_array, check_random_state

from ngboost_neo import _core
from ngboost_neo.api import NGBClassifier, NGBRegressor, NGBSurvival
from ngboost_neo.distns.utils import fit_marginal
from ngboost_neo.helpers import Y_from_censored

__all__ = ["DaskNGBRegressor", "DaskNGBClassifier", "DaskNGBSurvival", "train"]

_HUBS = {}  # hubs running in this process (the scheduler's), by key


# ---------------------------------------------------------------------------
# functions that run on the scheduler and on the workers
# ---------------------------------------------------------------------------


def _start_hub(n_workers, key):
    hub = _core.Hub(n_workers)
    _HUBS[key] = hub
    return hub.port


def _stop_hub(key, close):
    hub = _HUBS.pop(key, None)
    if hub is None:
        return ""
    if close:
        hub.close()
    return hub.join()


def _concat(parts):
    parts = [np.asarray(p) for p in parts]
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


def _fresh_fit(est, X, Y, **kwargs):
    """NGBoost.fit without re-learning what was decided for all workers."""
    est._build_manifold()
    est._state().reset()
    est.base_models = []
    est.scalings = []
    est.col_idxs = []
    est._rng = check_random_state(est.random_state)
    est.best_val_loss_itr = None
    return est.partial_fit(X, Y, **kwargs)


def _targets(y_parts, e_parts, empty_like=None):
    """Targets of this worker: plain values, or (time, event) for survival."""
    if not y_parts:
        y = np.empty((0,))
        return y if e_parts is None else Y_from_censored(y, np.empty((0,)))
    y = _concat(y_parts)
    if e_parts is None:
        return y
    return Y_from_censored(y, _concat(e_parts))


def _train_on_worker(template, verbose, collective, classes, x_parts, y_parts, w_parts, xv_parts, yv_parts,
                     e_parts=None, ev_parts=None):
    """Runs on one Dask worker: fit on this worker's rows, in step with the others.

    `template` is an unfitted estimator. It travels as a pickle, which rebuilds
    factory-made distributions (k_categorical, MultivariateNormal) on the worker
    through their factories, as loading a saved model does.
    """
    est = template
    est.verbose = verbose
    if est.n_jobs is None:
        try:
            from distributed import get_worker  # pylint: disable=import-outside-toplevel

            est.n_jobs = get_worker().state.nthreads
        except Exception:  # pylint: disable=broad-exception-caught
            pass
    est._collective = collective
    if classes is not None:
        est._le = LabelEncoder()
        est._le.classes_ = classes
        est.classes_ = classes
    kwargs = {}
    if w_parts:
        kwargs["sample_weight"] = _concat(w_parts)
    if xv_parts is not None:
        n_features = np.asarray(x_parts[0]).shape[1]
        kwargs["X_val"] = _concat(xv_parts) if xv_parts else np.empty((0, n_features))
        kwargs["Y_val"] = _targets(yv_parts, ev_parts if e_parts is not None else None)
    X = _concat(x_parts)
    if e_parts is not None:
        # NGBSurvival.fit validates X without allowing missing values
        X = check_array(X, accept_sparse=True)
        if "X_val" in kwargs and len(kwargs["X_val"]):
            kwargs["X_val"] = check_array(kwargs["X_val"], accept_sparse=True)
    _fresh_fit(est, X, _targets(y_parts, e_parts), **kwargs)
    if collective["rank"] != 0:
        return None
    est.__dict__.pop("_collective", None)
    # how the fit ran on this worker (device, whether scores stayed on it, timings)
    est.fit_report_ = dict(est._state().report)
    return est


# ---------------------------------------------------------------------------
# the client side
# ---------------------------------------------------------------------------


def _as_dask_array(obj, client, n_chunks):
    import dask.array as da  # pylint: disable=import-outside-toplevel

    if obj is None:
        return None
    if hasattr(obj, "to_dask_array"):  # dask dataframe / series
        return obj.to_dask_array(lengths=True)
    if isinstance(obj, da.Array):
        if any(np.isnan(c) for c in obj.chunks[0]):
            obj.compute_chunk_sizes()
        return obj
    arr = np.asarray(obj)
    rows = max(1, int(np.ceil(arr.shape[0] / max(1, n_chunks))))
    return da.from_array(arr, chunks=(rows,) + arr.shape[1:])


def _row_parts(arr, client):
    """Futures of the row blocks of a persisted dask array, in order."""
    if arr.ndim == 2:
        delayed = arr.to_delayed().ravel().tolist()
    else:
        delayed = arr.to_delayed().tolist()
    return client.compute(delayed)


def train(estimator, X, y, *, sample_weight=None, X_val=None, y_val=None, event=None, event_val=None,
          client=None):
    """Fit ``estimator`` (NGBRegressor, NGBClassifier or NGBSurvival) on Dask collections.

    For NGBSurvival ``y`` holds the times and ``event`` the event indicators
    (1: the time is an event, 0: it is a censoring time).
    Returns the estimator, fitted. Its ``tree_method`` is taken as "hist".
    """
    from distributed import default_client, wait  # pylint: disable=import-outside-toplevel

    client = client or default_client()
    n_workers_total = max(1, len(client.scheduler_info()["workers"]))
    X = _as_dask_array(X, client, n_workers_total)
    if X.ndim != 2:
        raise ValueError("X must be two-dimensional")
    X = X.rechunk({1: -1})
    y = _as_dask_array(y, client, n_workers_total).rechunk(X.chunks[0])
    w = _as_dask_array(sample_weight, client, n_workers_total)
    if w is not None:
        w = w.rechunk(X.chunks[0])
    is_survival = isinstance(estimator, NGBSurvival)
    if is_survival and event is None:
        raise ValueError("NGBSurvival needs the event indicators (event=...)")
    e = _as_dask_array(event, client, n_workers_total) if is_survival else None
    if e is not None:
        e = e.rechunk(X.chunks[0])
    has_val = X_val is not None and y_val is not None
    e_val = None
    if has_val:
        X_val = _as_dask_array(X_val, client, n_workers_total).rechunk({1: -1})
        y_val = _as_dask_array(y_val, client, n_workers_total).rechunk(X_val.chunks[0])
        if is_survival:
            if event_val is None:
                raise ValueError("NGBSurvival needs the validation event indicators (event_val=...)")
            e_val = _as_dask_array(event_val, client, n_workers_total).rechunk(X_val.chunks[0])

    names = ["X", "y", "w", "e", "X_val", "y_val", "e_val"]
    arrays = dict(zip(names, (X, y, w, e, X_val if has_val else None, y_val if has_val else None, e_val)))
    present = [k for k in names if arrays[k] is not None]
    held = client.persist([arrays[k] for k in present])
    wait(held)
    arrays.update(dict(zip(present, held)))
    X, y, w, e, X_val, y_val, e_val = (arrays[k] for k in names)

    # ---- what all workers must agree on is decided here, once ----
    # A fresh, aligned, contiguous copy: arrays rebuilt from network buffers can
    # make NumPy sum in a different order, and the starting parameters must be
    # the ones a single process computes from the same values.
    y_all = np.array(y.compute(), order="C", copy=True)
    y_all = np.require(y_all, requirements=["A", "O", "C"])
    is_classifier = isinstance(estimator, NGBClassifier)
    estimator._build_manifold()
    classes = None
    if is_classifier:
        encoder = LabelEncoder().fit(y_all)
        classes = encoder.classes_
        if len(classes) != estimator.Dist.n_classes:
            raise ValueError(
                f"NGBClassifier Dist expects {estimator.Dist.n_classes} classes, got {len(classes)}."
            )
        y_all = encoder.transform(y_all)
    # The weights of all rows take part in the starting fit, as in one process.
    w_all = None
    if w is not None:
        w_all = np.require(np.array(w.compute(), order="C", copy=True, dtype=np.float64), requirements=["A", "O", "C"])
        if not np.any(w_all > 0):
            raise ValueError("sample_weight must have at least one positive entry")
    if is_survival:
        e_all = np.require(np.array(e.compute(), order="C", copy=True), requirements=["A", "O", "C"])
        init_params = np.asarray(fit_marginal(estimator.Manifold, Y_from_censored(y_all, e_all), w_all))
    else:
        init_params = np.asarray(fit_marginal(estimator.Manifold, y_all, w_all))

    params = estimator.get_params(deep=False)
    seed = int(check_random_state(params["random_state"]).randint(np.iinfo(np.int32).max))
    params["random_state"] = seed
    if str(params.get("tree_method", "auto")).lower() == "auto":
        params["tree_method"] = "hist"

    template = _plain_class(estimator)(**params)

    # ---- which worker holds which rows ----
    x_parts, y_parts = _row_parts(X, client), _row_parts(y, client)
    w_parts = _row_parts(w, client) if w is not None else None
    e_parts = _row_parts(e, client) if e is not None else None
    wait(x_parts + y_parts + (w_parts or []) + (e_parts or []))
    who_has = client.who_has(x_parts)
    by_worker = {}
    for i, part in enumerate(x_parts):
        holders = who_has[part.key]
        worker = holders[0]
        entry = by_worker.setdefault(worker, ([], [], [], []))
        entry[0].append(part)
        entry[1].append(y_parts[i])
        if w_parts is not None:
            entry[2].append(w_parts[i])
        if e_parts is not None:
            entry[3].append(e_parts[i])
    workers = sorted(by_worker)
    val_by_worker = None
    if has_val:
        xv_parts, yv_parts = _row_parts(X_val, client), _row_parts(y_val, client)
        ev_parts = _row_parts(e_val, client) if e_val is not None else None
        val_by_worker = {wk: ([], [], []) for wk in workers}
        for i, part in enumerate(xv_parts):
            entry = val_by_worker[workers[i % len(workers)]]
            entry[0].append(part)
            entry[1].append(yv_parts[i])
            if ev_parts is not None:
                entry[2].append(ev_parts[i])

    # ---- the hub runs next to the scheduler; every worker connects to it ----
    key = uuid.uuid4().hex
    port = client.run_on_scheduler(_start_hub, len(workers), key)
    host = client.scheduler.address.split("://")[-1].rsplit(":", 1)[0]
    futures = []
    try:
        for rank, worker in enumerate(workers):
            collective = {
                "host": host,
                "port": int(port),
                "rank": rank,
                "size": len(workers),
                "row_seed": (seed + 1 + rank) % (2**32),
                "init_params": init_params,
            }
            parts = by_worker[worker]
            val_parts = val_by_worker[worker] if has_val else (None, None, None)
            futures.append(
                client.submit(
                    _train_on_worker, template, bool(params["verbose"]) and rank == 0,
                    collective, classes, parts[0], parts[1], parts[2], val_parts[0], val_parts[1],
                    parts[3] if is_survival else None, val_parts[2] if is_survival else None,
                    workers=[worker], allow_other_workers=False, pure=False,
                )
            )
        results = client.gather(futures)
    except BaseException:
        client.run_on_scheduler(_stop_hub, key, True)
        raise
    problem = client.run_on_scheduler(_stop_hub, key, False)
    if problem:
        raise RuntimeError(f"distributed fit failed: {problem}")

    fitted = results[0]
    for name in ("base_models", "scalings", "col_idxs", "init_params", "n_features", "evals_result",
                 "best_val_loss_itr"):
        setattr(estimator, name, getattr(fitted, name, None))
    estimator._state().reset()
    if is_classifier:
        estimator._le = LabelEncoder()
        estimator._le.classes_ = classes
        estimator.classes_ = classes
    estimator.n_workers_ = len(workers)
    # the first worker's account of the fit: device, on_device, timings, ...
    estimator.fit_report_ = getattr(fitted, "fit_report_", None)
    return estimator


def _plain_class(estimator):
    """NGBRegressor / NGBClassifier for an estimator of this module's classes."""
    for cls in type(estimator).__mro__:
        if cls in (NGBRegressor, NGBClassifier, NGBSurvival):
            return cls
    return type(estimator)


class _DaskMixin:
    """fit / predict on Dask collections; NumPy inputs behave as usual."""

    client = None  # set to use a specific distributed.Client

    # pylint: disable=arguments-differ
    def fit(self, X, Y, X_val=None, Y_val=None, sample_weight=None, **kwargs):
        if kwargs:
            raise TypeError(f"not supported in a distributed fit: {sorted(kwargs)}")
        return train(self, X, Y, sample_weight=sample_weight, X_val=X_val, y_val=Y_val, client=self.client)

    def _blockwise(self, method, X, new_cols=None, **kwargs):
        import dask.array as da  # pylint: disable=import-outside-toplevel

        if not isinstance(X, da.Array) and not hasattr(X, "to_dask_array"):
            return getattr(super(), method)(X, **kwargs)
        X = _as_dask_array(X, None, 1).rechunk({1: -1})
        local = self._local_model()

        def run(block):
            return getattr(local, method)(block, **kwargs)

        if new_cols is None:
            return X.map_blocks(run, drop_axis=1, dtype=np.float64)
        return X.map_blocks(run, chunks=(X.chunks[0], (new_cols,)), dtype=np.float64)

    def _local_model(self):
        """The fitted model as a plain (non-Dask) estimator, to ship to workers."""
        local = _plain_class(self)(**self.get_params(deep=False))
        for name in ("base_models", "scalings", "col_idxs", "init_params", "n_features"):
            setattr(local, name, list(getattr(self, name)) if name in ("base_models", "scalings", "col_idxs") else getattr(self, name))
        if hasattr(self, "classes_"):
            local._le, local.classes_ = self._le, self.classes_
        return local

    def predict(self, X, max_iter=None):
        return self._blockwise("predict", X, max_iter=max_iter)

    def pred_param(self, X, max_iter=None):
        import dask.array as da  # pylint: disable=import-outside-toplevel

        if isinstance(X, da.Array) or hasattr(X, "to_dask_array"):
            return self._blockwise("pred_param", X, new_cols=self.Manifold.n_params, max_iter=max_iter)
        return super().pred_param(X, max_iter)


class DaskNGBRegressor(_DaskMixin, NGBRegressor):
    """NGBRegressor trained on Dask collections, one worker per device."""

    __doc__ = (__doc__ or "") + "\n\n" + (NGBRegressor.__doc__ or "")


class DaskNGBClassifier(_DaskMixin, NGBClassifier):
    """NGBClassifier trained on Dask collections, one worker per device."""

    __doc__ = (__doc__ or "") + "\n\n" + (NGBClassifier.__doc__ or "")

    def predict_proba(self, X, max_iter=None):
        import dask.array as da  # pylint: disable=import-outside-toplevel

        if isinstance(X, da.Array) or hasattr(X, "to_dask_array"):
            return self._blockwise("predict_proba", X, new_cols=len(self.classes_), max_iter=max_iter)
        return super().predict_proba(X, max_iter)


class DaskNGBSurvival(_DaskMixin, NGBSurvival):
    """NGBSurvival trained on Dask collections, one worker per device."""

    __doc__ = (__doc__ or "") + "\n\n" + (NGBSurvival.__doc__ or "")

    # pylint: disable=arguments-differ,arguments-renamed
    def fit(self, X, T, E, X_val=None, T_val=None, E_val=None, sample_weight=None, **kwargs):
        if kwargs:
            raise TypeError(f"not supported in a distributed fit: {sorted(kwargs)}")
        return train(self, X, T, sample_weight=sample_weight, X_val=X_val, y_val=T_val, event=E,
                     event_val=E_val, client=self.client)
