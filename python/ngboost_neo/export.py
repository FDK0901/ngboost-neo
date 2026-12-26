"""Models for libngboost, the library for C, C++ and Rust (include/ngboost.h)."""

import numpy as np
from sklearn.utils.validation import _check_categorical_features

from ngboost_neo import _core, _native, _registry
from ngboost_neo.scores import CRPScore, LogScore

# kernel -> the library's name, where they differ
_NAMES = {"MVN": "MultivariateNormal"}


def _tree_options(base, n_features):
    """The options of a DecisionTreeRegressor as the library reads them."""
    out = {}
    for key, value in base.get_params(deep=False).items():
        if key == "categorical_features":
            mask = None if value is None else _check_categorical_features(np.empty((0, n_features)), value)
            if mask is not None:
                out[key] = ",".join(str(int(j)) for j in np.flatnonzero(mask))
            continue
        if key == "monotonic_cst" and value is not None:
            value = ",".join(str(int(v)) for v in value)
        out["tree_random_state" if key == "random_state" else key] = (
            "none" if value is None else repr(value) if isinstance(value, float) else str(value)
        )
    return out


def library_bytes(model):
    """A fitted model as the bytes that ngb_model_from_bytes and ngb_model_load read.

    The model has to consist of a built-in distribution (not a subclass), LogScore
    or CRPScore, and DecisionTreeRegressor base learners without categorical
    features. Predictions are the same as here, bit for bit; the library can also
    train it further.
    """
    if not getattr(model, "base_models", None):
        raise ValueError("the model is not fitted")
    dist = model.Dist
    tag = dist.__dict__.get("_ngb_fast") or dist.__dict__.get("_ngb_native")
    score = {LogScore: "LogScore", CRPScore: "CRPScore"}.get(model.Score)
    if tag is None or score is None or not _registry.unmodified(dist):
        raise ValueError(f"{dist.__name__} with {model.Score.__name__} is not a built-in distribution of libngboost")
    kernel, size, attr = tag
    param = 0.0 if attr is None else float(getattr(dist, attr))
    native, _ = model._sync_native()  # pylint: disable=protected-access
    base = model.Base[0] if isinstance(model.Base, (list, tuple)) else model.Base
    options = {
        "distribution": _NAMES.get(kernel, kernel),
        "score": score,
        "size": str(int(size)),
        "n_estimators": str(int(model.n_estimators)),
        "learning_rate": repr(float(model.learning_rate)),
        "minibatch_frac": repr(float(model.minibatch_frac)),
        "col_sample": repr(float(model.col_sample)),
        "tol": repr(float(model.tol)),
        "natural_gradient": "true" if model.natural_gradient else "false",
        "tree_method": str(model.tree_method).lower(),
    }
    if hasattr(base, "get_params") and _native.tree_spec(base, "exact") is not None:
        options.update(_tree_options(base, int(model.n_features)))
    results = getattr(model, "evals_result", None) or {}
    losses = [
        [float(v) for v in next(iter(results.get(part, {}).values()), []) if np.ndim(v) == 0] for part in ("train", "val")
    ]
    return _core.library_bytes(
        native,
        {
            "name": _NAMES.get(kernel, kernel),
            "score": score,
            "size": int(size),
            "fixed_df": param if kernel.startswith("TFixedDf") else 3.0,
            "max_df": param if kernel == "T" else 1000.0,
        },
        options,
        float(model.learning_rate),
        int(model.n_features),
        int(size) if kernel == "MVN" else 1,
        None if model.best_val_loss_itr is None else int(model.best_val_loss_itr),
        *losses,
        model._rng.get_state(),  # pylint: disable=protected-access
    )


def export_model(model, path):
    """Write a fitted model to a file for libngboost."""
    data = library_bytes(model)
    with open(path, "wb") as f:
        f.write(data)
