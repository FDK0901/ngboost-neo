"""Glue between the Python estimators and the native core.

Decides which parts of a fit can run natively (distribution kernel, exact tree),
exposes the remaining Python objects to the core through callbacks, and turns
native trees back into scikit-learn estimators on demand.
"""

# pylint: disable=protected-access,too-many-arguments,too-many-positional-arguments
import glob
import numbers
import os
import sys
import warnings

import numpy as np
from joblib import Parallel, delayed
from scipy.sparse import issparse
import sklearn
from sklearn.base import clone
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils.validation import _check_categorical_features
from sklearn.tree._tree import NODE_DTYPE, Tree  # pylint: disable=no-name-in-module

from ngboost_neo import _core, _registry

if NODE_DTYPE.itemsize != 96 or "split_kind" not in (NODE_DTYPE.names or ()):
    raise ImportError(
        "ngboost_neo exchanges trees with scikit-learn in the memory layout of "
        f"scikit-learn 1.10; the installed version {sklearn.__version__} uses another one."
    )

TRAIN, VAL, PREDICT = 0, 1, 2

_UINT32_MAX = 2**32 - 1


# ---------------------------------------------------------------------------
# threads
# ---------------------------------------------------------------------------


def n_threads(n_jobs):
    """Threads for the native engine: None means all cores (joblib rules otherwise)."""
    cores = os.cpu_count() or 1
    if n_jobs is None:
        return cores
    n_jobs = int(n_jobs)
    if n_jobs < 0:
        return max(1, cores + 1 + n_jobs)
    return max(1, n_jobs)


# ---------------------------------------------------------------------------
# distribution kernels
# ---------------------------------------------------------------------------


_PROBED = {}  # tag -> does the kernel reproduce the class here?


def _probed_tag(dist):
    from ngboost_neo.distns import _generated  # pylint: disable=import-outside-toplevel

    tag = dist.__dict__["_ngb_probed"]
    if tag not in _PROBED:
        _PROBED[tag] = _generated.kernel_matches(dist, tag[0], tag[1], "vector")
    return tag if _PROBED[tag] else None


_SPECIAL_MATCH = None  # do the kernels' special functions return scipy.special's bits here?
_LOG_NDTR_MATCH = None  # and scipy.special.log_ndtr, which one kernel calls?

# The kernel that calls scipy.special.log_ndtr: LogNormal's log score, whose
# censored part is logsf since the reference's 0.7.1. It is checked apart from the
# others, since it is the one function a GCC before 14 changes on arm64.
_USES_LOG_NDTR = frozenset((("LogNormal", "LogScore"),))

# Kernels that call no special function.
_NO_SPECIAL = frozenset(
    (
        ("Normal", "LogScore"),
        ("NormalFixedVar", "LogScore"),
        ("NormalFixedMean", "LogScore"),
        ("Laplace", "LogScore"),
        ("Categorical", "LogScore"),
    )
)


def special_functions_match():
    """Whether the special functions the kernels call return scipy.special's bits.

    They are SciPy's own code (xsf), compiled with this package. A compiler that
    contracts multiply-adds differently from the one that built the SciPy wheel
    can change last bits (GCC before 14 on arm64 does, for some functions). The
    exact mode then leaves the distributions that use them to their Python classes.
    """
    global _SPECIAL_MATCH  # pylint: disable=global-statement
    if _SPECIAL_MATCH is None:
        import scipy.special as sc  # pylint: disable=import-outside-toplevel

        rng = np.random.RandomState(20261227)
        n = 4096
        edge = [0.0, -0.0, 1.0, 2.0, 0.5, -0.5, np.inf, -np.inf, np.nan, 1e-300, 1e300, 171.0, 172.0]
        real = np.concatenate([rng.randn(n) * 3, rng.uniform(-40, 40, n), rng.randn(n) * 1e-6, edge])
        wide = np.concatenate([rng.uniform(-60, 60, n), np.exp(rng.uniform(-30, 30, n)), np.arange(-30.0, 31.0), edge])
        positive = np.concatenate([np.exp(rng.uniform(-30, 30, n)), rng.uniform(0, 5, n), rng.uniform(1, 200, n), edge])
        two, half = np.full(positive.size, 2.0), np.full(positive.size, 0.5)
        cases = [
            ("ndtr", (real,), sc.ndtr),
            ("expm1", (real,), sc.expm1),
            ("gamma", (wide,), sc.gamma),
            ("gammaln", (wide,), sc.gammaln),
            ("digamma", (wide,), sc.digamma),
            ("zeta", (two, positive), sc.zeta),
            ("poch", (positive, half), sc.poch),
            ("xlogy", (real, positive), sc.xlogy),
            ("xlog1py", (real, np.concatenate([positive[:-64], rng.uniform(-0.99, 1, 64)])), sc.xlog1py),
        ]
        ok = True
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            for name, args, reference in cases:
                args = [np.ascontiguousarray(a, dtype=np.float64) for a in args]
                got = np.asarray(_core.special_apply(name, args[0], args[1] if len(args) > 1 else None))
                want = np.asarray(reference(*args), dtype=np.float64)
                same = (got.view(np.uint64) == want.view(np.uint64)) | (np.isnan(got) & np.isnan(want))
                if not same.all():
                    ok = False
                    break
        _SPECIAL_MATCH = ok
        if not ok:
            warnings.warn(
                "This build of ngboost_neo computes special functions (such as "
                f"scipy.special.{name}) with last bits that differ from SciPy's, so with "
                'tree_method="exact" the distributions that use them are scored by their '
                "Python classes: correct, but slower. Building with GCC 14 or later, or "
                "Clang, avoids this.",
                RuntimeWarning,
                stacklevel=3,
            )
    return _SPECIAL_MATCH


def log_ndtr_matches():
    """Whether log_ndtr returns scipy.special's bits (see special_functions_match)."""
    global _LOG_NDTR_MATCH  # pylint: disable=global-statement
    if _LOG_NDTR_MATCH is None:
        import scipy.special as sc  # pylint: disable=import-outside-toplevel

        # (many points: where a compiler changes it, about one value in 4,000 differs)
        rng = np.random.RandomState(20261227)
        n = 400000
        x = np.concatenate([rng.randn(n) * 3, rng.uniform(-40, 40, n), rng.randn(n) * 1e-6, -np.exp(rng.uniform(0, 12, 4096)),
                            [0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan, 1e300, -1e300]])
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            got = np.asarray(_core.special_apply("log_ndtr", np.ascontiguousarray(x), None))
            want = np.asarray(sc.log_ndtr(x), dtype=np.float64)
        same = (got.view(np.uint64) == want.view(np.uint64)) | (np.isnan(got) & np.isnan(want))
        _LOG_NDTR_MATCH = bool(same.all())
        if not _LOG_NDTR_MATCH:
            warnings.warn(
                "This build of ngboost_neo computes scipy.special.log_ndtr with last bits "
                'that differ from SciPy\'s, so with tree_method="exact" the log score of '
                "LogNormal is computed by its Python class: correct, but slower. Building "
                "with GCC 14 or later, or Clang, avoids this.",
                RuntimeWarning,
                stacklevel=3,
            )
    return _LOG_NDTR_MATCH


def kernel_spec(est, exact=True):
    """Describe the native kernel for est.Dist / est.Score, or return None.

    A kernel is used only for an unmodified built-in distribution class (the
    class object itself, not a subclass) and the stock LogScore / CRPScore.
    Kernels tagged `_ngb_native` reproduce the Python class bit for bit; those
    tagged `_ngb_fast` agree with it to rounding and are used only when the
    caller does not need the bits (`exact=False`: histogram mode). A kernel
    tagged `_ngb_probed` serves the exact mode once it has reproduced the class.
    """
    from ngboost_neo.scores import CRPScore, LogScore  # pylint: disable=import-outside-toplevel

    dist = est.Dist
    tag = dist.__dict__.get("_ngb_native")
    if not exact:
        tag = dist.__dict__.get("_ngb_fast", tag)
    elif tag is None and "_ngb_probed" in dist.__dict__:
        # a kernel that depends on how NumPy calls BLAS: compared with the class first
        tag = _probed_tag(dist)
    if tag is None:
        return None
    if not _registry.unmodified(dist) or not _registry.manifold_is_standard(est):
        return None
    if est.Score is LogScore:
        score = "LogScore"
    elif est.Score is CRPScore:
        score = "CRPScore"
    else:
        return None
    name, size, param_attr = tag
    if exact and (name, score) not in _NO_SPECIAL and not special_functions_match():
        return None
    if exact and (name, score) in _USES_LOG_NDTR and not log_ndtr_matches():
        return None
    param = 0.0 if param_attr is None else float(getattr(dist, param_attr))
    censored = "censored_scores" in dist.__dict__
    if not _core.has_kernel(name, score, censored, int(size), param):
        return None
    sampled = "_ngb_sampled" in dist.__dict__
    if sampled and np.random.get_state(legacy=False)["bit_generator"] != "MT19937":
        return None  # np.random.set_bit_generator() was used
    return {
        "kind": "native",
        "sampled": sampled,
        "exact": exact,
        "dist": name,
        "score": score,
        "censored": censored,
        "size": int(size),
        "param": param,
    }


# Distributions whose fit(Y) searches with Nelder-Mead; the native search takes
# the same steps, several times faster.
_SEARCHED_FITS = frozenset(("T", "TFixedDf", "TFixedDfFixedVar", "Weibull", "LogitNormal"))


def marginal_fit(est, Y, threads):
    """Dist.fit(Y) from the native code, or None if the class has to do it."""
    tag = est.Dist.__dict__.get("_ngb_native")
    if tag is None or tag[0] not in _SEARCHED_FITS:
        return None
    if not isinstance(Y, np.ndarray) or Y.dtype != np.float64 or Y.ndim != 1:
        return None
    if not _registry.unmodified(est.Dist) or not _registry.fit_unmodified(est.Dist):
        return None
    if not _registry.manifold_is_standard(est) or getattr(est, "_dist_class", None) is not est.Dist:
        return None
    ensure_numpy_backends()
    if not special_functions_match():
        return None
    if tag[0] == "Weibull" and np.ptp(Y) <= 1e-12 * abs(np.mean(Y)):
        return None  # SciPy warns about nearly identical data
    param = 0.0 if tag[2] is None else float(getattr(est.Dist, tag[2]))
    start_df = float(getattr(est.Dist, "init_df", 3.0))
    try:
        params, exact = _core.fit_marginal(
            tag[0], False, tag[1], param, start_df, {"y": np.ascontiguousarray(Y)}, threads
        )
    except ValueError:
        return None  # the class raises the reference's error
    if not exact:
        return None
    if tag[0] == "TFixedDfFixedVar":
        return np.float64(params[0])  # this class's fit returns the location alone, not an array
    return params


def native_targets(est, spec, Y, training=True):
    """Targets for the native kernel, or None if Y needs the Python path."""
    Y = np.asarray(Y)
    if spec["censored"]:
        if Y.dtype.names is not None:
            if Y.dtype.names != ("Event", "Time"):
                return None
            event = np.ascontiguousarray(Y["Event"], dtype=np.uint8)
            time = np.ascontiguousarray(Y["Time"], dtype=np.float64)
        else:
            # NGBRegressor with a distribution that has only censored scores:
            # every row is an observed event (Y_from_censored(Y) with E=None).
            if Y.ndim != 1 or Y.dtype.kind not in "fiub":
                return None
            # Y_from_censored() casts the times to float64 before any arithmetic
            time = np.ascontiguousarray(Y, dtype=np.float64)
            event = np.ones(time.shape[0], dtype=np.uint8)
        return {"y": time, "event": event}
    if getattr(est._dist_class, "problem_type", None) == "classification" or hasattr(
        est._dist_class, "class_probs"
    ):
        if Y.ndim != 1 or Y.dtype.kind not in "iu":
            return None
        n_classes = spec["size"]
        if Y.size and (Y.min() < 0 or Y.max() >= n_classes):
            return None
        return {"label": np.ascontiguousarray(Y, dtype=np.int64)}
    # A kernel computes in float64. Where NumPy computes with the targets alone, it
    # computes in a type that follows theirs (float32 for float32 and 16-bit integers,
    # float16 for 8-bit ones; integer squares wrap around): the exact mode then
    # leaves the targets to the class.
    if spec["exact"] and spec["dist"] in _TARGET_FUNCTIONS and _function_dtype(Y.dtype) != np.float64:
        return None
    if spec["exact"] and spec["dist"] == "HalfNormal" and not _squares_fit(Y):
        return None
    if Y.dtype == np.float32:
        if training and spec["exact"] and spec["dist"] == "HalfNormal":
            spec["param"] = 32.0
    elif not _exact_real(Y) or (spec["sampled"] and Y.dtype.kind in "ub"):
        return None
    if est.multi_output:
        if Y.ndim != 2:
            return None
        return {"y": np.ascontiguousarray(Y, dtype=np.float64)}
    if Y.ndim != 1:
        return None
    return {"y": np.ascontiguousarray(Y, dtype=np.float64)}


# Classes that apply a function to the targets alone: np.log(y) and
# scipy.special.gamma(y) of the generated code, np.log(Y) in Gamma's gradient (since
# the reference's 0.7.1).
_TARGET_FUNCTIONS = frozenset(("Beta", "LogitNormal", "NegativeBinomial", "BetaBinomial", "BetaBinomialEstN", "Gamma"))


def _function_dtype(dtype):
    """The type NumPy gives a function such as np.log applied to an array of dtype."""
    try:
        with np.errstate(all="ignore"):
            return np.log(np.ones(1, dtype=dtype)).dtype
    except (TypeError, ValueError):
        return None


def _squares_fit(Y):
    """Whether Y**2 is the mathematical square: integers square in their own type
    and wrap around (HalfNormal's gradient squares the targets)."""
    if Y.dtype.kind not in "iu" or Y.size == 0:
        return True
    limit = int(np.iinfo(Y.dtype).max)
    return int(np.max(np.abs(Y.astype(np.int64, copy=False) if Y.dtype != np.uint64 else Y))) ** 2 <= limit


def _exact_real(Y):
    """True when float64 arithmetic on Y equals NumPy's arithmetic on Y as given.

    float64 always qualifies. Integers and booleans qualify while they are small
    enough that NumPy's integer squares and sums stay exact in float64. (float32
    is dealt with by the caller.) Other dtypes take the Python path.
    """
    if Y.dtype == np.float64:
        return True
    if Y.dtype.kind in "iub":
        return Y.size == 0 or int(np.max(np.abs(Y.astype(np.int64, copy=False)))) <= 2**26
    return False


# ---------------------------------------------------------------------------
# base learners
# ---------------------------------------------------------------------------

_TREE_DEFAULTS = DecisionTreeRegressor().get_params(deep=False)
_TREE_FREE = frozenset(
    (
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "min_weight_fraction_leaf",
        "min_impurity_decrease",
        "random_state",
    )
)
_CRITERIA = {"squared_error": 0, "absolute_error": 1, "poisson": 2}


def _general_options(params):
    """The options beyond _TREE_FREE as the core takes them, {} if all are at their
    defaults, None if scikit-learn has to fit the tree (or refuse the value)."""
    out = {}
    if params["criterion"] != "squared_error":
        if not isinstance(params["criterion"], str) or params["criterion"] not in _CRITERIA:
            return None
        out["criterion"] = _CRITERIA[params["criterion"]]
    if params["splitter"] != "best":
        if params["splitter"] != "random":
            return None
        out["random_splitter"] = True
    mf = params["max_features"]
    if isinstance(mf, str):
        if mf not in ("sqrt", "log2"):
            return None
        out["max_features_kind"] = 1 if mf == "sqrt" else 2
    elif _is_int(mf) and mf >= 1:
        out["max_features_kind"], out["max_features"] = 3, float(mf)
    elif _is_float(mf) and 0.0 < mf <= 1.0:
        out["max_features_kind"], out["max_features"] = 4, float(mf)
    elif mf is not None:
        return None
    if params["max_leaf_nodes"] is not None:
        if not _is_int(params["max_leaf_nodes"]) or params["max_leaf_nodes"] < 2:
            return None
        out["max_leaf_nodes"] = int(params["max_leaf_nodes"])
    ccp = params["ccp_alpha"]
    if not (isinstance(ccp, numbers.Real) and not isinstance(ccp, bool) and ccp >= 0.0):
        return None
    if ccp != 0.0:
        out["ccp_alpha"] = float(ccp)
    if params["monotonic_cst"] is not None:
        cst = np.asarray(params["monotonic_cst"])
        if cst.ndim != 1 or cst.size == 0 or not np.all(np.isin(cst, (-1, 0, 1))):
            return None
        out["monotonic_cst"] = [int(v) for v in cst]
    return out


def _max_features(value, p):
    """DecisionTreeRegressor.max_features_ for p features."""
    if value is None:
        return p
    if value == "sqrt":
        return max(1, int(np.sqrt(p)))
    if value == "log2":
        return max(1, int(np.log2(p)))
    return int(value) if _is_int(value) else max(1, int(value * p))



def _is_int(v):
    return isinstance(v, numbers.Integral) and not isinstance(v, (bool, np.bool_))


def _is_float(v):
    return isinstance(v, numbers.Real) and not isinstance(v, numbers.Integral)


def tree_spec(base, method="exact", max_bin=256):
    """Native tree spec for a base learner (exact or histogram), or None.

    The native tree reproduces DecisionTreeRegressor only for the options listed
    in _TREE_FREE with every other option at its default; anything else (and any
    subclass) is fitted by scikit-learn itself.
    """
    if type(base) is not DecisionTreeRegressor:  # pylint: disable=unidiomatic-typecheck
        return None
    params = base.get_params(deep=False)
    if set(params) != set(_TREE_DEFAULTS):
        return None
    options = _general_options(params)
    if params["categorical_features"] is not None and options is not None:
        # decided against the data, by resolve_categorical()
        options["categorical_features"] = params["categorical_features"]
    if options is None:
        return None
    if method == "hist" and ("criterion" in options or "categorical_features" in options):
        # medians and category sets are not made from histograms: scikit-learn's trees
        return None

    spec = {"kind": "exact_tree", **options}
    md = params["max_depth"]
    if md is None:
        spec["max_depth"] = None
    elif _is_int(md) and md >= 1:
        spec["max_depth"] = int(md)
    else:
        return None

    mss = params["min_samples_split"]
    if _is_int(mss) and mss >= 2:
        spec["min_samples_split"], spec["min_samples_split_is_fraction"] = int(mss), False
    elif _is_float(mss) and 0.0 < mss <= 1.0:
        spec["min_samples_split"], spec["min_samples_split_is_fraction"] = float(mss), True
    else:
        return None

    msl = params["min_samples_leaf"]
    if _is_int(msl) and msl >= 1:
        spec["min_samples_leaf"], spec["min_samples_leaf_is_fraction"] = int(msl), False
    elif _is_float(msl) and 0.0 < msl < 1.0:
        spec["min_samples_leaf"], spec["min_samples_leaf_is_fraction"] = float(msl), True
    else:
        return None

    mwf = params["min_weight_fraction_leaf"]
    if not (isinstance(mwf, numbers.Real) and not isinstance(mwf, bool) and 0.0 <= mwf <= 0.5):
        return None
    spec["min_weight_fraction_leaf"] = float(mwf)

    mid = params["min_impurity_decrease"]
    if not (isinstance(mid, numbers.Real) and not isinstance(mid, bool) and mid >= 0.0):
        return None
    spec["min_impurity_decrease"] = float(mid)

    rs = params["random_state"]
    if rs is None:
        spec["random_state"] = None
    elif _is_int(rs) and 0 <= rs <= _UINT32_MAX:
        spec["random_state"] = int(rs)
    else:
        return None
    if method == "hist":
        unlimited = spec["max_depth"] is None and "max_leaf_nodes" not in spec
        if unlimited or (spec["max_depth"] is not None and spec["max_depth"] > 12):
            raise ValueError(
                "tree_method='hist' grows trees level by level and needs the base "
                "learner's max_depth to be between 1 and 12 (with max_leaf_nodes it "
                "may be None: such trees are at most 12 levels deep)."
            )
        if not _is_int(max_bin) or not 2 <= max_bin <= 256:
            raise ValueError("max_bin must be an integer between 2 and 256.")
        spec["kind"] = "hist_tree"
        spec["max_bin"] = int(max_bin)
    return spec


def _float32_exact(values):
    """True if every value is a number that float32 holds exactly (NaN allowed)."""
    values = np.asarray(values)
    if values.dtype.kind not in "fiub":
        return False
    with np.errstate(over="ignore", invalid="ignore"):
        back = values.astype(np.float32).astype(np.float64)
    return np.array_equal(back, values.astype(np.float64), equal_nan=True)


def resolve_categorical(spec, X, col_sample, others=()):
    """Settle the categorical features of a tree spec against the data.

    Returns the spec for the core (with "categorical": one flag per feature), or
    None when scikit-learn has to fit the trees: the cases it refuses, so that it
    raises its own errors, and the ones where the columns of a batch are not the
    columns of X or a category is not a float32 number.
    """
    if spec is None or "categorical_features" not in spec:
        return spec
    spec = dict(spec)
    wanted = spec.pop("categorical_features")
    if col_sample != 1.0 or issparse(X) or spec.get("criterion") == _CRITERIA["absolute_error"]:
        return None
    try:
        mask = _check_categorical_features(X, wanted)
    except Exception:  # pylint: disable=broad-exception-caught
        return None
    if mask is None:
        return spec or None
    mask = np.asarray(mask, dtype=bool)
    if "monotonic_cst" in spec and len(spec["monotonic_cst"]) == mask.size:
        if np.any(mask & (np.asarray(spec["monotonic_cst"]) != 0)):
            return None
    for data in (X, *others):
        if data is None:
            continue
        if issparse(data) or not _float32_exact(np.asarray(data)[:, mask]):
            return None
    spec["categorical"] = [bool(m) for m in mask]
    return spec


def python_learner_spec(base):
    return {
        "kind": "python",
        "needs_seed": base.get_params().get("random_state", "set") is None,
    }


# ---------------------------------------------------------------------------
# datasets
# ---------------------------------------------------------------------------


def sparse_for_histograms(X):
    """X as the histogram builder takes it: a canonical CSC matrix, which is binned
    column by column without a dense copy, or a dense array if X stores values
    that are not finite (missing values have a bin of their own)."""
    csc = X.tocsc(copy=True) if X.format == "csc" else X.tocsc()
    csc.sum_duplicates()
    csc.sort_indices()
    if csc.dtype.kind in "fiub" and csc.nnz < 2**31 and np.all(np.isfinite(csc.data)):
        return csc
    return X.astype(np.float32).toarray()


def make_dataset(token, X, want_features, threads):
    """Wrap X for the core. With want_features, also hand it float32 columns."""
    n, p = X.shape
    if want_features and issparse(X):
        ds = _core.Dataset(token, n, p, None, threads)
        if X.format in ("csr", "csc") and X.has_canonical_format and X.dtype.kind in "fiub" and X.nnz < 2**31:
            csc = X.tocsc()
            with np.errstate(over="ignore"):
                data = np.ascontiguousarray(csc.data, dtype=np.float32)
            if np.all(np.isfinite(data)):
                ds.set_sparse(
                    np.ascontiguousarray(csc.indptr, dtype=np.int32),
                    np.ascontiguousarray(csc.indices, dtype=np.int32),
                    data,
                )
        return ds
    if not want_features:
        return _core.Dataset(token, n, p, None, threads)
    Xa = np.asarray(X)
    if Xa.dtype.kind not in "fiub":
        return _core.Dataset(token, n, p, None, threads)
    # The cast scikit-learn's trees apply to their input.
    with np.errstate(over="ignore", invalid="ignore"):
        X32 = np.ascontiguousarray(Xa, dtype=np.float32)
    return _core.Dataset(token, n, p, X32, threads)


# ---------------------------------------------------------------------------
# trees: native <-> scikit-learn
# ---------------------------------------------------------------------------


def sklearn_tree_from_native(base, seed, tree_tuple):
    """A fitted DecisionTreeRegressor equal to the one scikit-learn would build."""
    _, nodes_bytes, values_bytes, max_depth, n_features = tree_tuple[:5]
    categories = tree_tuple[5] if len(tree_tuple) > 5 else None
    est = clone(base)
    if seed is not None:
        est.set_params(random_state=seed)
    nodes = np.frombuffer(nodes_bytes, dtype=NODE_DTYPE).copy()
    values = np.frombuffer(values_bytes, dtype=np.float64).reshape(-1, 1, 1).copy()
    est.is_categorical_ = None
    est._categorical_encoder = None
    est._preprocessor = None
    est._categorical_counts = None
    if categories is not None:
        _fit_preprocessor(est, int(n_features), categories)
    counts = est._categorical_counts
    tree = Tree(
        n_features,
        np.array([1], dtype=np.intp),
        1,
        np.full(n_features, -1, dtype=np.intp) if counts is None else np.asarray(counts, dtype=np.intp),
    )
    tree.__setstate__(
        {
            "max_depth": int(max_depth),
            "node_count": int(nodes.shape[0]),
            "nodes": nodes,
            "values": values,
        }
    )
    est.n_features_in_ = int(n_features)
    est.n_outputs_ = 1
    est.max_features_ = _max_features(base.max_features, int(n_features))
    est.tree_ = tree
    return est


def _fit_preprocessor(est, n_features, categories):
    """Give `est` the encoder scikit-learn fitted on the rows of the tree's batch.

    The encoder is a real one, fitted by scikit-learn's own code on a few rows that
    hold every category once (and a missing value, if the batch had one): it then
    has the categories, and so the behaviour, of the one the reference fitted.
    """
    mask = _check_categorical_features(np.empty((0, n_features)), est.categorical_features)
    if mask is None:
        return
    lists = []
    for j in np.flatnonzero(mask):
        raw, has_nan = categories[j]
        values = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
        lists.append(np.append(values, np.nan) if has_nan else values)
    rows = max(1, max(len(v) for v in lists))
    X = np.zeros((rows, n_features))
    for j, values in zip(np.flatnonzero(mask), lists):
        # the first value fills the rows this feature has no category for
        X[:, j] = np.resize(values, rows) if len(values) else np.nan
        if len(values):
            X[len(values):, j] = values[0]
    est.is_categorical_ = np.asarray(mask, dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est._preprocess_X(X, reset=True)


def _categories_of(model, n_features):
    """The categories of a fitted tree's encoder as the core takes them, or None."""
    encoder = getattr(model, "_categorical_encoder", None)
    mask = model.is_categorical_
    if encoder is None or getattr(model, "_preprocessor", None) is None or len(mask) != n_features:
        return None
    out = [(b"", False)] * n_features
    for j, values in zip(np.flatnonzero(mask), encoder.categories_):
        values = np.asarray(values)
        if values.dtype.kind not in "fiub":
            return None
        values = values.astype(np.float64)
        has_nan = bool(len(values)) and bool(np.isnan(values[-1]))
        if has_nan:
            values = values[:-1]
        if not _float32_exact(values) or np.any(np.isnan(values)):
            return None
        out[j] = (values.astype(np.float32).tobytes(), has_nan)
    return out


def native_tree_from_sklearn(model):
    """Tree tuple for a fitted single-output regression tree, or None."""
    if type(model) is not DecisionTreeRegressor:  # pylint: disable=unidiomatic-typecheck
        return None
    tree = getattr(model, "tree_", None)
    if tree is None or getattr(model, "n_outputs_", None) != 1:
        return None
    state = tree.__getstate__()
    categories = None
    if getattr(model, "is_categorical_", None) is not None:
        categories = _categories_of(model, int(tree.n_features))
        if categories is None:
            return None
    nodes = state["nodes"]
    if nodes.dtype != NODE_DTYPE:
        return None
    values = state["values"]
    if values.shape != (nodes.shape[0], 1, 1):
        return None
    if categories is None and nodes.shape[0] and np.any(nodes["split_kind"] > 0):
        return None
    return (
        "tree",
        nodes.tobytes(),
        np.ascontiguousarray(values, dtype=np.float64).tobytes(),
        int(state["max_depth"]),
        int(tree.n_features),
        categories,
    )


# ---------------------------------------------------------------------------
# callbacks
# ---------------------------------------------------------------------------


def _as_index(col_idx):
    """The core's column numbers as NumPy's own integer type, the one np.arange
    gives the reference: the same values, and the same text in an error that
    quotes them."""
    if col_idx.dtype != np.intp or col_idx.dtype.char != np.dtype(np.intp).char:
        return col_idx.view(np.intp) if col_idx.dtype.itemsize == np.dtype(np.intp).itemsize else col_idx.astype(np.intp)
    return col_idx


class Bridge:
    """Python base learners and datasets, as the core sees them."""

    def __init__(self, base_learners=None, objs=None):
        self.base_learners = base_learners
        self.objs = [] if objs is None else objs
        self.data = {}
        self.n_jobs = None
        # pred_param checked X once: all the columns of X, for trees that then skip
        # their own checks (the reference's check_input=False)
        self.unchecked = None
        self._batch_key = None
        self._batch = None

    def _select(self, token, rows, col_idx, building=False):
        col_idx = _as_index(col_idx)
        key = (token, None if rows is None else rows.tobytes(), col_idx.tobytes())
        if key == self._batch_key:
            return self._batch
        X = self.data[token]
        if rows is None and not building:
            return X[:, col_idx]
        # The reference builds the batch as X[idxs, :][:, col_idx], with
        # idxs = arange(n) when there is no row subsampling.
        idx = np.arange(X.shape[0]) if rows is None else rows
        self._batch = X[idx, :][:, col_idx]
        self._batch_key = key
        return self._batch

    def needs_seed(self, k):
        return self.base_learners[k].get_params().get("random_state", "set") is None

    def fit(self, k, token, rows, col_idx, g, w, seed):
        X_batch = self._select(token, rows, col_idx, building=True)
        learner = clone(self.base_learners[k])
        if seed is not None:
            learner.set_params(random_state=seed)
        if w is None:
            fitted = learner.fit(X_batch, g)
        else:
            fitted = learner.fit(X_batch, g, sample_weight=w)
        self.objs.append(fitted)
        return len(self.objs) - 1

    def fit_many(self, ks, token, rows, col_idx, grads, w, seeds):
        """Fit several base learners on one batch, in parallel as n_jobs asks
        (None and 1: one after the other, as in the reference)."""
        X_batch = self._select(token, rows, col_idx, building=True)
        if issparse(X_batch) and X_batch.format in ("csr", "csc", "bsr"):
            # once, so that the threads do not sort the shared matrix in place
            X_batch.sort_indices()

        def fit_one(k, g, seed):
            learner = clone(self.base_learners[k])
            if seed is not None:
                learner.set_params(random_state=seed)
            return learner.fit(X_batch, g) if w is None else learner.fit(X_batch, g, sample_weight=w)

        fitted = Parallel(n_jobs=self.n_jobs, backend="threading")(
            delayed(fit_one)(k, g, seed) for k, g, seed in zip(ks, grads, seeds)
        )
        self.objs.extend(fitted)
        return list(range(len(self.objs) - len(fitted), len(self.objs)))

    @property
    def parallel(self):
        return self.n_jobs not in (None, 1)

    def predict(self, handle, token, rows, col_idx):
        if self.unchecked is not None and token == PREDICT and rows is None:
            # a round that reads every column uses X without a copy
            X = self.data[token]
            Xs = X if np.array_equal(col_idx, self.unchecked) else X[:, _as_index(col_idx)]
            out = self.objs[handle].predict(Xs, check_input=False)
        else:
            out = self.objs[handle].predict(self._select(token, rows, col_idx))
        return np.ascontiguousarray(out, dtype=np.float64)


class ManifoldBridge:
    """A Python distribution / score, as the core sees it."""

    def __init__(self, manifold, targets):
        self.manifold = manifold
        self.targets = targets  # token -> Y

    def _y(self, token, rows):
        Y = self.targets[token]
        return Y if rows is None else Y[rows]

    def total_score(self, token, rows, params, weights):
        return float(self.manifold(params.T).total_score(self._y(token, rows), weights))

    def grad(self, token, rows, params, natural):
        g = self.manifold(params.T).grad(self._y(token, rows), natural=natural)
        return np.ascontiguousarray(g, dtype=np.float64)


# ---------------------------------------------------------------------------
# NumPy's own BLAS / LAPACK
# ---------------------------------------------------------------------------

# (dgesv, dgesdd, cblas_dgemm, cblas_dgemv, cblas_ddot, 64-bit integers)
_BLAS_NAME_SCHEMES = (
    ("scipy_dgesv_64_", "scipy_dgesdd_64_", "scipy_cblas_dgemm64_", "scipy_cblas_dgemv64_", "scipy_cblas_ddot64_", True),
    ("dgesv_64_", "dgesdd_64_", "cblas_dgemm64_", "cblas_dgemv64_", "cblas_ddot64_", True),
    ("scipy_dgesv_", "scipy_dgesdd_", "scipy_cblas_dgemm", "scipy_cblas_dgemv", "scipy_cblas_ddot", False),
    ("dgesv_", "dgesdd_", "cblas_dgemm", "cblas_dgemv", "cblas_ddot", False),
)


_BACKENDS = None


def ensure_numpy_backends():
    """Bind NumPy's linear algebra and elementwise math once; returns what was bound."""
    global _BACKENDS  # pylint: disable=global-statement
    if _BACKENDS is None:
        _BACKENDS = {"lapack": bind_numpy_lapack(), "math": bind_numpy_math()}
    return _BACKENDS


_NUMPY_LOOPS = {}  # function name -> capsule, kept alive while the loop is in use


_SPECIAL = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, np.inf, -np.inf, np.nan, -np.nan, 5e-324, -5e-324,
            1e308, -1e308, 709.0, 710.0, -745.0, -746.0, 1e-300, -1e-300]


def _math_probe(name):
    """Inputs on which NumPy's `name` is compared with the kernels' version:
    the special values first (zeros, infinities, NaNs of both signs, arguments
    outside the domain), then random ones."""
    rng = np.random.RandomState(20261224)
    n = 4096
    sp = np.array(_SPECIAL)
    if name == "power":
        a, b = np.meshgrid(sp, np.array(_SPECIAL + [1.0 / 3, 2.5, -2.5, 3.0]))
        base = np.exp(rng.uniform(-20, 20, 3 * n))
        return (np.concatenate([a.ravel(), base]), np.concatenate([b.ravel(), rng.uniform(-4, 4, 3 * n)]))
    if name == "exp":
        x = np.concatenate([rng.uniform(-745, 709, n), rng.randn(n) * 3, rng.randn(n) * 1e-3])
    elif name == "log":
        x = np.concatenate([np.exp(rng.uniform(-700, 700, n)), rng.uniform(0.5, 1.5, n), rng.uniform(0, 1e-300, n)])
    else:
        x = np.concatenate([rng.uniform(-0.999, 5, n), rng.randn(n) * 1e-5, np.exp(rng.uniform(-20, 20, n))])
    return (np.concatenate([sp, x]),)


def _numpy_loop(ufunc, nin):
    """NumPy's float64 loop for `ufunc`, as the capsule _core.bind_numpy_loop takes."""
    f8 = np.dtype(np.float64)
    _, info = ufunc._resolve_dtypes_and_context((f8,) * nin + (None,))  # pylint: disable=protected-access
    ufunc._get_strided_loop(info)  # pylint: disable=protected-access
    return info


def bind_numpy_math():
    """Make the kernels compute exp, log, log1p and power the way NumPy does here.

    Usually NumPy calls the C library for these and so do the kernels: nothing
    to do ("libm"). On x86-64, glibc's log of a negative number is the NaN with
    the sign bit set and NumPy's is the plain one: the kernels then use the C
    library with NumPy's NaN ("libm+nan"). Where NumPy has its own vector code
    (x86-64 with AVX-512) the results themselves differ in the last bit for a
    few percent of the inputs, and the kernels are given NumPy's own loops
    ("numpy"). Returns {name: mode}; "differs" means nothing reproduces NumPy,
    so fits with tree_method="exact" can differ from the Python reference in
    the last bits on this machine.
    """
    result = {}
    for name, ufunc, nin in (("exp", np.exp, 1), ("log", np.log, 1), ("log1p", np.log1p, 1), ("power", np.power, 2)):
        args = _math_probe(name)
        n = len(args[0])
        # one element at a time has to give what the element gets inside an
        # array, or a loop called per element cannot stand in for NumPy
        picks = np.concatenate([np.arange(min(n, 600)), np.arange(600, n, 7)])
        with np.errstate(all="ignore"):
            want = np.ascontiguousarray(ufunc(*args)).tobytes()
            single = np.array([ufunc(*(a[i:i + 1] for a in args))[0] for i in picks])
            in_array = np.ascontiguousarray(ufunc(*args))[picks]
        mode = None
        for candidate, plain_nan in (("libm", False), ("libm+nan", True)):
            _core.bind_numpy_loop(name, None, plain_nan)
            if _core.npmath_apply(name, *args) == want:
                mode = candidate
                break
        if mode is None:
            try:
                info = _numpy_loop(ufunc, nin)
                if (single.tobytes() == in_array.tobytes() and _core.bind_numpy_loop(name, info)
                        and _core.npmath_apply(name, *args) == want):
                    _NUMPY_LOOPS[name] = info
                    mode = "numpy"
            except Exception:  # pylint: disable=broad-exception-caught
                mode = None
        if mode is None:
            _core.bind_numpy_loop(name, None, False)
            mode = "differs"
        result[name] = mode
    if "differs" in result.values():
        names = ", ".join(k for k, v in result.items() if v == "differs")
        warnings.warn(
            f"ngboost_neo cannot reproduce NumPy's {names} on this machine; fits with "
            "tree_method='exact' may differ from the Python reference in the last bits.",
            RuntimeWarning,
            stacklevel=2,
        )
    return result


def bind_numpy_lapack():
    """Make the core call the BLAS / LAPACK that NumPy itself calls.

    The natural gradient is a small linear solve per row; two LAPACK builds can
    differ in its last bit, so matching the Python reference exactly means
    calling NumPy's copy. On macOS that is Accelerate and the core links it
    directly. Elsewhere NumPy bundles its own OpenBLAS, found here. Returns the
    name of the backend in use.
    """
    if sys.platform == "darwin":
        return _core.lapack_backend()
    import ctypes  # pylint: disable=import-outside-toplevel

    site = os.path.dirname(os.path.dirname(os.path.abspath(np.__file__)))
    paths = []
    for pattern in ("numpy.libs/lib*openblas*", "numpy.libs/lib*blas*", "numpy/.libs/lib*openblas*"):
        paths.extend(sorted(glob.glob(os.path.join(site, pattern))))
    for path in paths:
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for names in _BLAS_NAME_SCHEMES:
            if all(hasattr(lib, name) for name in names[:5]):
                if _core.bind_lapack(path, *names):
                    return _core.lapack_backend()
    warnings.warn(
        "ngboost_neo could not find the BLAS/LAPACK library NumPy uses; natural "
        "gradients fall back to a built-in solver and may differ from the Python "
        "reference in the last bit.",
        RuntimeWarning,
        stacklevel=2,
    )
    return _core.lapack_backend()
