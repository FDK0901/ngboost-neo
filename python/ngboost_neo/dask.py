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
from sklearn.utils import check_random_state

from ngboost_neo import _core
from ngboost_neo.api import NGBClassifier, NGBRegressor

__all__ = ["DaskNGBRegressor", "DaskNGBClassifier", "train"]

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


def _train_on_worker(template, verbose, collective, classes, x_parts, y_parts, w_parts, xv_parts, yv_parts):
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
        kwargs["Y_val"] = _concat(yv_parts) if yv_parts else np.empty((0,))
    _fresh_fit(est, _concat(x_parts), _concat(y_parts), **kwargs)
    if collective["rank"] != 0:
        return None
    est.__dict__.pop("_collective", None)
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


def train(estimator, X, y, *, sample_weight=None, X_val=None, y_val=None, client=None):
    """Fit ``estimator`` (an NGBRegressor or NGBClassifier) on Dask collections.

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
    has_val = X_val is not None and y_val is not None
    if has_val:
        X_val = _as_dask_array(X_val, client, n_workers_total).rechunk({1: -1})
        y_val = _as_dask_array(y_val, client, n_workers_total).rechunk(X_val.chunks[0])

    held = [a for a in (X, y, w, X_val if has_val else None, y_val if has_val else None) if a is not None]
    held = client.persist(held)
    wait(held)
    X, y = held[0], held[1]
    rest = held[2:]
    if w is not None:
        w, rest = rest[0], rest[1:]
    if has_val:
        X_val, y_val = rest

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
    init_params = np.asarray(estimator.Manifold.fit(y_all))

    params = estimator.get_params(deep=False)
    seed = int(check_random_state(params["random_state"]).randint(np.iinfo(np.int32).max))
    params["random_state"] = seed
    if str(params.get("tree_method", "auto")).lower() == "auto":
        params["tree_method"] = "hist"

    template = _plain_class(estimator)(**params)

    # ---- which worker holds which rows ----
    x_parts, y_parts = _row_parts(X, client), _row_parts(y, client)
    w_parts = _row_parts(w, client) if w is not None else None
    wait(x_parts + y_parts + (w_parts or []))
    who_has = client.who_has(x_parts)
    by_worker = {}
    for i, part in enumerate(x_parts):
        holders = who_has[part.key]
        worker = holders[0]
        entry = by_worker.setdefault(worker, ([], [], []))
        entry[0].append(part)
        entry[1].append(y_parts[i])
        if w_parts is not None:
            entry[2].append(w_parts[i])
    workers = sorted(by_worker)
    val_by_worker = None
    if has_val:
        xv_parts, yv_parts = _row_parts(X_val, client), _row_parts(y_val, client)
        val_by_worker = {wk: ([], []) for wk in workers}
        for i, part in enumerate(xv_parts):
            entry = val_by_worker[workers[i % len(workers)]]
            entry[0].append(part)
            entry[1].append(yv_parts[i])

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
            val_parts = val_by_worker[worker] if has_val else (None, None)
            futures.append(
                client.submit(
                    _train_on_worker, template, bool(params["verbose"]) and rank == 0,
                    collective, classes, parts[0], parts[1], parts[2], val_parts[0], val_parts[1],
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
    return estimator


def _plain_class(estimator):
    """NGBRegressor / NGBClassifier for an estimator of this module's classes."""
    for cls in type(estimator).__mro__:
        if cls in (NGBRegressor, NGBClassifier):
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
