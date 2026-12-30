"""The NGBoost library

This module keeps the public behaviour of ``ngboost/ngboost.py`` from the Python
reference implementation (Apache-2.0, the NGBoost authors). The boosting loop,
the built-in distributions and the default tree learner run in the native core
(``ngboost_neo._core``); user-supplied Python distributions, scores, base
learners and monitors are called back from that same loop.
"""

# pylint: disable=line-too-long,too-many-instance-attributes,too-many-arguments
# pylint: disable=unused-argument,too-many-locals,too-many-branches,too-many-statements
# pylint: disable=unused-variable,invalid-unary-operand-type,attribute-defined-outside-init
# pylint: disable=redundant-keyword-arg,protected-access,unnecessary-lambda-assignment
import warnings
import weakref
from inspect import signature

import numpy as np
from joblib import Parallel, delayed
from scipy.sparse import issparse
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, ExtraTreeRegressor
from sklearn.utils import check_array, check_random_state, check_X_y

from ngboost_neo import _core, _native
from ngboost_neo.distns import MultivariateNormal, Normal, k_categorical
from ngboost_neo.learners import default_tree_learner
from ngboost_neo.manifold import manifold
from ngboost_neo.scores import LogScore

# The trees whose input the reference checks once per prediction (by exact type),
# and their predict as scikit-learn defines it.
_PLAIN_TREES = (DecisionTreeRegressor, ExtraTreeRegressor)
_TREE_PREDICT = DecisionTreeRegressor.predict

class _NativeState:
    """Native-side companion of an estimator.

    It mirrors base_models / scalings / col_idxs and is rebuilt from them when
    needed, so it is never pickled or copied: a copy starts empty.
    """

    __slots__ = ("model", "objs", "fp", "origin", "fit_bases", "report")

    def __init__(self):
        self.reset()

    def reset(self):
        self.model = None  # _core.Model
        self.objs = []  # Python base learners referenced by handle
        self.fp = None  # fingerprint of the Python state the model mirrors
        self.origin = {}  # id(tree we materialised) -> (tree, native tuple)
        # (first iteration, base learners) per fit call, newest last: a
        # materialised tree reports the hyper-parameters of its own fit
        self.fit_bases = []
        # what the last fit ran natively: {"distribution": bool, "trees": [bool]}
        self.report = None

    def __reduce__(self):
        return (_NativeState, ())

    def __copy__(self):
        return _NativeState()

    def __deepcopy__(self, memo):
        return _NativeState()


class _LazyModels(list):
    """``base_models`` after a native fit.

    A list of rows (one per boosting iteration, each a list with one fitted
    regressor per distribution parameter). Rows for trees built by the native
    engine are created the first time the list is read; ``len()`` and ``bool()``
    do not create them. Once read it is an ordinary list, and it always pickles
    and copies as a plain ``list``.
    """

    def __init__(self, rows=(), source=None, total=None):
        super().__init__(rows)
        self._source = source if source is not None and total is not None else None
        self._total = total if self._source is not None else None

    def _fill(self):
        source = self._source
        if source is not None:
            source(self)

    def _raw_len(self):
        return list.__len__(self)

    def __len__(self):
        if self._source is not None:
            return self._total
        return list.__len__(self)

    def __reduce_ex__(self, protocol):
        self._fill()
        return (list, (list(list.__iter__(self)),))

    def __reduce__(self):
        return self.__reduce_ex__(2)

    def __copy__(self):
        self._fill()
        return list(list.__iter__(self))

    def __deepcopy__(self, memo):
        import copy  # pylint: disable=import-outside-toplevel

        self._fill()
        return copy.deepcopy(list(list.__iter__(self)), memo)


def _filling(name):
    method = getattr(list, name)

    def wrapper(self, *args, **kwargs):
        self._fill()
        return method(self, *args, **kwargs)

    wrapper.__name__ = name
    wrapper.__doc__ = method.__doc__
    return wrapper


for _name in (
    "__getitem__", "__setitem__", "__delitem__", "__iter__", "__reversed__",
    "__contains__", "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__",
    "__add__", "__iadd__", "__mul__", "__rmul__", "__imul__", "__repr__",
    "append", "extend", "insert", "pop", "remove", "clear", "index", "count",
    "reverse", "sort", "copy",
):  # fmt: skip
    setattr(_LazyModels, _name, _filling(_name))
del _name


def _materialize(lazy, model, fit_bases, objs, owner_ref):
    """Create the rows a _LazyModels still owes, from the native model."""
    owner = owner_ref()
    state = None if owner is None else owner._state()
    tracked = (
        state is not None
        and state.model is model
        and owner.__dict__.get("base_models") is lazy
    )
    in_sync = tracked and state.fp == owner._fingerprint()
    rows = []
    for i in range(lazy._raw_len(), lazy._total):
        bases = None
        for first, snapshot in fit_bases:
            if first <= i:
                bases = snapshot
        it = model.iteration(i)
        row = []
        for k, (learner, seed) in enumerate(zip(it["learners"], it["seeds"])):
            if learner[0] == "tree":
                est = _native.sklearn_tree_from_native(bases[k], seed, learner)
                if tracked:
                    state.origin[id(est)] = (est, learner)
                row.append(est)
            else:
                row.append(objs[learner[1]])
        rows.append(row)
    list.extend(lazy, rows)
    lazy._source = None
    lazy._total = None
    if in_sync:
        state.fp = owner._fingerprint()


def _validate_sample_weight(sample_weight, X, input_name="sample_weight", some_positive=True):
    """Return sample_weight as a 1-D float array with one entry per row of X.

    Weights are matched to rows by position, so a pandas index is ignored.
    (some_positive=False: one worker of a distributed fit, which may hold only
    rows of zero weight; whoever started the fit checked all the weights.)
    """
    if sample_weight is None:
        return None
    sample_weight = check_array(
        sample_weight, ensure_2d=False, dtype=np.float64, input_name=input_name
    )
    if sample_weight.ndim != 1:
        raise ValueError(
            f"{input_name} must be 1-D, got an array of shape {sample_weight.shape}"
        )
    if sample_weight.shape[0] != X.shape[0]:
        raise ValueError(
            f"{input_name} must have one entry per row: got {sample_weight.shape[0]} "
            f"entries for {X.shape[0]} rows"
        )
    if some_positive and not np.any(sample_weight > 0):
        raise ValueError(f"{input_name} must have at least one positive entry")
    return sample_weight


class NGBoost:
    """
    Constructor for all NGBoost models.

    This class implements the methods that are common to all NGBoost models.
    Unless you are implementing a new kind of regression (e.g. interval-censored, etc.),
    you should probably use one of NGBRegressor, NGBClassifier, or NGBSurvival.

    Parameters:
        Dist              : assumed distributional form of Y|X=x.
                            A distribution from ngboost.distns, e.g. Normal
        Score             : rule to compare probabilistic predictions P̂ to the observed data y.
                            A score from ngboost.scores, e.g. LogScore
        Base              : base learner(s) to use in the boosting algorithm.
                            Pass a single instantiated sklearn regressor, e.g.
                            DecisionTreeRegressor(), to use the same learner for
                            every distribution parameter. To use different learners
                            per distribution parameter, pass a list/tuple of
                            instantiated sklearn regressors with length equal to
                            Dist.n_params. The sequence order matches the distribution
                            parameter order; for example, Normal uses
                            [loc_learner, scale_learner].
        natural_gradient  : logical flag indicating whether the natural gradient should be used
        n_estimators      : the number of boosting iterations to fit
        learning_rate     : the learning rate
        minibatch_frac    : the percent subsample of rows to use in each boosting iteration
        col_sample        : the percent subsample of columns to use in each boosting iteration
        verbose           : flag indicating whether output should be printed during fitting
        verbose_eval      : increment (in boosting iterations) at which output should be printed
        tol               : numerical tolerance to be used in optimization
        random_state      : seed for reproducibility.
                            See https://stackoverflow.com/questions/28064634/random-state-pseudo-random-number-in-scikit-learn
        validation_fraction: Proportion of training data to set aside as validation data for early stopping.
        early_stopping_rounds: The number of consecutive boosting iterations during which the
                                    loss has to increase before the algorithm stops early.
                                    Set to None to disable early stopping and validation.
                                    None enables running over the full data set.
        n_jobs            : number of threads. For the native engine None (the
                            default) uses all cores and ``-1`` does the same; the
                            fitted model never depends on the thread count. Base
                            learners that are Python objects are fitted one at a
                            time.
        device            : where the native engine runs: "cpu" (default),
                            "cuda", "cuda:N", "rocm", "rocm:N" or "mlx". A device
                            that is not available falls back to "cpu" with a
                            warning.
        tree_method       : "auto" (default), "exact" or "hist". "exact" builds
                            the same trees as scikit-learn's DecisionTreeRegressor
                            and is what "auto" means on "cpu"; "hist" builds
                            histogram trees and is what "auto" means elsewhere.
        max_bin           : number of histogram bins per feature for "hist".

    Output:
        An NGBRegressor object that can be fit.
    """

    # pylint: disable=too-many-positional-arguments
    def __init__(
        self,
        Dist=Normal,
        Score=LogScore,
        Base=default_tree_learner,
        natural_gradient=True,
        n_estimators=500,
        learning_rate=0.01,
        minibatch_frac=1.0,
        col_sample=1.0,
        verbose=True,
        verbose_eval=100,
        tol=1e-4,
        random_state=None,
        validation_fraction=0.1,
        early_stopping_rounds=None,
        n_jobs=None,
        device="cpu",
        tree_method="auto",
        max_bin=256,
    ):
        self.Dist = Dist
        self.Score = Score
        self.Base = Base
        self.natural_gradient = natural_gradient
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.minibatch_frac = minibatch_frac
        self.col_sample = col_sample
        self.verbose = verbose
        self.verbose_eval = verbose_eval
        self.init_params = None
        self.n_features = None
        self.base_models = []
        self.scalings = []
        self.col_idxs = []
        self.tol = tol
        self.random_state = random_state
        self.best_val_loss_itr = None
        self.validation_fraction = validation_fraction
        self.early_stopping_rounds = early_stopping_rounds
        self.n_jobs = n_jobs
        self.device = device
        self.tree_method = tree_method
        self.max_bin = max_bin
        self._ngb = _NativeState()
        self._build_manifold()

    # ------------------------------------------------------------------
    # native model bookkeeping
    # ------------------------------------------------------------------

    def _state(self):
        """The native companion of this estimator (created on demand)."""
        state = self.__dict__.get("_ngb")
        if not isinstance(state, _NativeState):
            state = self.__dict__["_ngb"] = _NativeState()
        return state

    def _fingerprint(self):
        """Identity of the Python-visible model state the native model mirrors."""
        models = self.base_models
        if isinstance(models, _LazyModels) and models._source is not None:
            pending = (id(models), models._raw_len(), models._total)
            rows = list.__iter__(models)
        else:
            pending = None
            rows = iter(models)
        return (
            pending,
            tuple((id(row), tuple(map(id, row))) for row in rows),
            tuple(self.scalings),
            tuple(map(id, self.col_idxs)),
        )

    def _sync_native(self, force_python=False):
        """Return (model, bridge) for the current base_models / scalings / col_idxs.

        After a native fit they are in step by construction. If the user edited
        the lists (or the estimator was unpickled) the native model is rebuilt
        from them: native trees are reused, plain scikit-learn regression trees
        are converted, anything else is called back through the bridge.
        """
        state = self._state()
        if (
            not force_python
            and state.model is not None
            and state.fp == self._fingerprint()
        ):
            return state.model, _native.Bridge(objs=state.objs)

        models = list(self.base_models)  # creates any rows still owed
        model = _core.Model()
        if self.init_params is not None:
            model.set_init_params(
                np.atleast_1d(np.asarray(self.init_params, dtype=np.float64)).ravel()
            )
        objs = []
        for row, scale, col_idx in zip(models, self.scalings, self.col_idxs):
            learners = []
            for est in row:
                tup = None
                if not force_python:
                    hit = state.origin.get(id(est))
                    if hit is not None and hit[0] is est:
                        tup = hit[1]
                    else:
                        tup = _native.native_tree_from_sklearn(est)
                if tup is None:
                    objs.append(est)
                    tup = ("py", len(objs) - 1)
                learners.append(tup)
            is_int = isinstance(scale, (int, np.integer)) and not isinstance(scale, bool)
            model.append_iteration(
                float(scale),
                bool(is_int),
                np.ascontiguousarray(col_idx, dtype=np.int64),
                learners,
            )
        if not force_python:
            state.model = model
            state.objs = objs
            state.fp = self._fingerprint()
        return model, _native.Bridge(objs=objs)

    def _resolve_engine(self):
        """Return the (device, tree_method) pair this estimator will use.

        "exact" reproduces scikit-learn's trees and exists on the CPU only;
        "auto" means "exact" on the CPU and "hist" on any other device. A
        device this build or machine does not have falls back to the CPU with a
        warning, as XGBoost does.
        """
        info = _core.device_info("cpu" if self.device is None else str(self.device))
        method = "auto" if self.tree_method is None else str(self.tree_method).lower()
        if method not in ("auto", "exact", "hist"):
            raise ValueError(
                f"tree_method must be 'auto', 'exact' or 'hist', got {self.tree_method!r}"
            )
        device = info["name"]
        if info["kind"] != "cpu":
            if method == "exact":
                raise ValueError(
                    "tree_method='exact' builds scikit-learn's trees and runs on "
                    f"device='cpu' only; use tree_method='hist' (or 'auto') with device={self.device!r}."
                )
            method = "hist"
            if info["problem"]:
                warnings.warn(
                    f"device={self.device!r} cannot be used ({info['problem']}); "
                    "falling back to device='cpu'.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                device = "cpu"
        elif method == "auto":
            method = "exact"
        return device, method

    # ------------------------------------------------------------------
    # reference API
    # ------------------------------------------------------------------

    def _make_dist_class(self):
        """
        Return the distribution class that fit and pred_dist use. Here it is Dist.
        NGBSurvival overrides this to add the censored scores to Dist, and
        NGBRegressor to uncensor a Dist that has only censored scores. So
        self.Dist stays the class the user passed, as scikit-learn's clone requires.
        """
        return self.Dist

    def _build_manifold(self):
        """Build the distribution class and the Manifold from Dist and Score."""
        self._dist_class = self._make_dist_class()
        self.Manifold = manifold(self.Score, self._dist_class)
        self.multi_output = getattr(self._dist_class, "multi_output", False)

    def __getstate__(self):
        state = self.__dict__.copy()
        # Remove the unpicklable entries.
        del state["Manifold"]
        del state["_dist_class"]
        # The reference layout: base_models is a plain list of lists.
        state["base_models"] = list(self.base_models)
        state.pop("_ngb", None)
        state["Dist_name"] = self.Dist.__name__
        if self.Dist.__name__ == "Categorical":
            del state["Dist"]
            state["K"] = self.Dist.n_params + 1
        elif self.Dist.__name__ == "MVN":
            del state["Dist"]
            state["K"] = (-3 + (9 + 8 * (self.Dist.n_params)) ** 0.5) / 2
        return state

    def __setstate__(self, state_dict):
        # Recreate the object which could not be pickled
        name_to_dist_dict = {"Categorical": k_categorical, "MVN": MultivariateNormal}
        if "K" in state_dict.keys():
            state_dict["Dist"] = name_to_dist_dict[state_dict["Dist_name"]](
                state_dict["K"]
            )
        # Pickles written by the Python reference have none of these.
        state_dict.setdefault("device", "cpu")
        state_dict.setdefault("tree_method", "auto")
        state_dict.setdefault("max_bin", 256)
        state_dict.setdefault("n_jobs", None)
        state_dict.setdefault("base_models", [])
        state_dict["_ngb"] = _NativeState()
        self.__dict__ = state_dict
        self._build_manifold()

    def __sklearn_is_fitted__(self):
        # check_is_fitted (used by Pipeline.predict) otherwise looks for
        # attributes that end in "_", and a fitted model has none of those
        return bool(getattr(self, "base_models", None))

    def fit_init_params_to_marginal(self, Y, sample_weight=None, iters=1000):
        # The reference's fit_marginal: a fit that takes sample_weight gets the
        # weights; any other gets the rows of positive weight.
        if sample_weight is not None:
            if "sample_weight" in signature(self.Manifold.fit).parameters:
                self.init_params = self.Manifold.fit(Y, sample_weight=sample_weight)
                return
            Y = Y[sample_weight > 0]
        params = _native.marginal_fit(self, Y, _native.n_threads(self.n_jobs))
        self.init_params = self.Manifold.fit(Y) if params is None else params

    def _iteration_limit(self, max_iter):
        """The number of boosting iterations a prediction uses, None for all of them.
        The reference stops before iteration i when
        ``max_iter is not None and i == max_iter``: 0 gives the starting parameters."""
        n_iter = min(len(self.base_models), len(self.scalings), len(self.col_idxs))
        for i in range(n_iter):
            if max_iter is not None and i == max_iter:
                return i
        return None

    def _predict_dataset(self, X, model, threads):
        """Dataset for prediction, or None when scikit-learn has to see X itself."""
        ds = _native.make_dataset(_native.PREDICT, X, True, threads)
        if ds.has_features and not ds.exact_safe:
            return None
        categorical = model.categorical_columns()
        if categorical:
            # categories are looked up as float32 numbers
            if issparse(X) or max(categorical) >= X.shape[1]:
                return None
            if not _native._float32_exact(np.asarray(X)[:, categorical]):
                return None
        return ds

    def _pred_param_array(self, X, max_iter=None, staged=False):
        if self.init_params is None:
            # the reference multiplies by init_params before anything else
            return np.ones((X.shape[0], self.Manifold.n_params)) * self.init_params
        threads = _native.n_threads(self.n_jobs)
        limit = max_iter if staged else self._iteration_limit(max_iter)
        model, bridge = self._sync_native()
        # The reference checks X once (float32, finite) when every base learner is a
        # scikit-learn regression tree, and its trees then skip their own checks.
        # With NaN, or anything else, each learner checks its own input as before.
        skip_checks = False
        if (
            not staged
            and not issparse(X)
            and all(type(est) in _PLAIN_TREES for est in bridge.objs)
        ):
            X_checked = check_array(X, dtype=np.float32, ensure_all_finite="allow-nan")
            if not np.isnan(X_checked).any():
                X, skip_checks = X_checked, True
        if not staged and limit == 0:
            # no base learner sees X
            return np.ones((X.shape[0], self.Manifold.n_params)) * self.init_params
        ds = self._predict_dataset(X, model, threads)
        p = X.shape[1]
        needs_python = (
            ds is None
            or not ds.has_features
            or any(len(c) and (np.max(c) >= p or np.min(c) < 0) for c in self.col_idxs)
            # someone replaced the trees' predict: it has to be the one that is called
            or DecisionTreeRegressor.predict is not _TREE_PREDICT
            # neither an array nor a sparse matrix (a DataFrame with NaN, which the check
            # above left as it was): the reference indexes it as it is, and that fails
            or not (isinstance(X, np.ndarray) or issparse(X))
        )
        if needs_python:
            # scikit-learn validates and predicts: same values, same errors
            model, bridge = self._sync_native(force_python=True)
            ds = _native.make_dataset(_native.PREDICT, X, False, threads)
        bridge.data[_native.PREDICT] = X
        bridge.unchecked = np.arange(p) if skip_checks else None
        return _core.pred_param(
            model, float(self.learning_rate), ds, int(limit or 0), threads, bridge, staged
        )

    def pred_param(self, X, max_iter=None):
        m, n = X.shape
        return self._pred_param_array(X, max_iter)

    def sample(self, X, Y, sample_weight, params):
        idxs = np.arange(len(Y))
        col_idx = np.arange(X.shape[1])

        if self.minibatch_frac != 1.0:
            sample_size = int(self.minibatch_frac * len(Y))
            idxs = self._rng.choice(np.arange(len(Y)), sample_size, replace=False)

        if self.col_sample != 1.0:
            if self.col_sample > 0.0:
                col_size = max(1, int(self.col_sample * X.shape[1]))
            else:
                col_size = 0
            col_idx = self._rng.choice(np.arange(X.shape[1]), col_size, replace=False)

        weight_batch = None if sample_weight is None else sample_weight[idxs]

        return (
            idxs,
            col_idx,
            X[idxs, :][:, col_idx],
            Y[idxs],
            weight_batch,
            params[idxs, :],
        )

    def _base_learners(self):
        if not isinstance(self.Base, (list, tuple)):
            return [self.Base] * self.Manifold.n_params

        if len(self.Base) != self.Manifold.n_params:
            raise ValueError(
                "Base must be a single estimator or a sequence with one estimator "
                "per distribution parameter "
                f"({self.Manifold.n_params} for {self.Dist.__name__}); "
                f"got {len(self.Base)}."
            )
        return self.Base

    def fit_base(self, X, grads, sample_weight=None):
        base_learners = self._base_learners()
        # Seed only the base learners that have no random_state of their own,
        # drawing from self._rng in this single thread so serial and
        # parallel fits agree. Learners that already fix their own randomness are
        # left untouched, so their RNG stream is not perturbed (this mirrors how
        # scikit learn's forests seed their sub estimators).
        seeds = [
            (
                int(self._rng.randint(np.iinfo(np.int32).max))
                if base.get_params().get("random_state", "set") is None
                else None
            )
            for base in base_learners
        ]

        def _fit_one(base, g, seed):
            learner = clone(base)
            if seed is not None:
                learner.set_params(random_state=seed)
            if sample_weight is None:
                return learner.fit(X, g)
            return learner.fit(X, g, sample_weight=sample_weight)

        if self.n_jobs in (None, 1):
            models = [
                _fit_one(base, g, seed)
                for base, g, seed in zip(base_learners, grads.T, seeds)
            ]
        else:
            if issparse(X) and X.format in ("csr", "csc", "bsr"):
                # Canonicalize once so the threaded fits do not race on an in
                # place sort_indices of this shared matrix. Only the compressed
                # formats have sortable indices; sklearn copies the rest.
                X.sort_indices()
            models = Parallel(n_jobs=self.n_jobs, backend="threading")(
                delayed(_fit_one)(base, g, seed)
                for base, g, seed in zip(base_learners, grads.T, seeds)
            )
        fitted = np.array([m.predict(X) for m in models]).T
        self.base_models.append(models)
        return fitted

    # pylint: disable=too-many-positional-arguments
    def line_search(self, resids, start, Y, sample_weight=None, scale_init=1):
        D_init = self.Manifold(start.T)
        loss_init = D_init.total_score(Y, sample_weight)
        scale = scale_init

        # A trial step can be far too large (it is not multiplied by the learning
        # rate), so computing its loss can overflow. Such a step gets a non-finite
        # or larger loss and is rejected below, so its warnings are only noise.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            # first scale up
            while True:
                scaled_resids = resids * scale
                D = self.Manifold((start - scaled_resids).T)
                loss = D.total_score(Y, sample_weight)
                norm = np.mean(np.linalg.norm(scaled_resids, axis=1))
                if not np.isfinite(loss) or loss > loss_init or scale > 256:
                    break
                scale = scale * 2

            # then scale down
            while True:
                scaled_resids = resids * scale
                D = self.Manifold((start - scaled_resids).T)
                loss = D.total_score(Y, sample_weight)
                norm = np.mean(np.linalg.norm(scaled_resids, axis=1))
                if norm < self.tol:
                    break
                if np.isfinite(loss) and loss < loss_init:
                    break
                scale = scale * 0.5
        self.scalings.append(scale)
        return scale

    # pylint: disable=too-many-positional-arguments
    def fit(
        self,
        X,
        Y,
        X_val=None,
        Y_val=None,
        sample_weight=None,
        val_sample_weight=None,
        train_loss_monitor=None,
        val_loss_monitor=None,
        early_stopping_rounds=None,
    ):
        """
        Fits an NGBoost model to the data

        Parameters:
            X                     : DataFrame object or List or
                                    numpy array of predictors (n x p) in Numeric format
            Y                     : DataFrame object or List or numpy array of outcomes (n)
                                    in numeric format. Should be floats for regression and
                                    integers from 0 to K-1 for K-class classification
            X_val                 : DataFrame object or List or
                                    numpy array of validation-set predictors in numeric format
            Y_val                 : DataFrame object or List or
                                    numpy array of validation-set outcomes in numeric format
            sample_weight         : how much to weigh each example in the training set.
                                    List, pandas Series or numpy array of size (n)
                                    (defaults to None). Weights are matched to rows by
                                    position, so the index of a Series is ignored.
            val_sample_weight     : how much to weigh each example in the validation set.
                                    List, pandas Series or numpy array of size (n_val),
                                    matched to rows by position (defaults to None)
            train_loss_monitor    : a custom score or set of scores to track on the training set
                                    during training. Defaults to the score defined in the NGBoost
                                    constructor
            val_loss_monitor      : a custom score or set of scores to track on the validation set
                                    during training. Defaults to the score defined in the NGBoost
                                    constructor
            early_stopping_rounds : the number of consecutive boosting iterations during which
                                    the loss has to increase before the algorithm stops early.

        Output:
            A fit NGBRegressor object

        With a validation set, fit stores the validation loss of each boosting iteration
        in evals_result["val"]. It sets best_val_loss_itr to the 0-based index of the
        iteration with the lowest validation loss. The model at that iteration has
        best_val_loss_itr + 1 trees. To predict with it, pass
        max_iter=best_val_loss_itr + 1 to predict or pred_dist.
        """

        # Rebuild from Dist and Score so that changes from set_params take effect
        self._build_manifold()
        self._state().reset()
        self.base_models = []
        self.scalings = []
        self.col_idxs = []
        self.init_params = None
        # Start a fresh random stream on every fit so that refitting with an
        # integer random_state gives the same model
        self._rng = check_random_state(self.random_state)

        self.best_val_loss_itr = None

        return self.partial_fit(
            X,
            Y,
            X_val=X_val,
            Y_val=Y_val,
            sample_weight=sample_weight,
            val_sample_weight=val_sample_weight,
            train_loss_monitor=train_loss_monitor,
            val_loss_monitor=val_loss_monitor,
            early_stopping_rounds=early_stopping_rounds,
        )

    # pylint: disable=too-many-positional-arguments
    def partial_fit(
        self,
        X,
        Y,
        X_val=None,
        Y_val=None,
        sample_weight=None,
        val_sample_weight=None,
        train_loss_monitor=None,
        val_loss_monitor=None,
        early_stopping_rounds=None,
    ):
        """
        Fits an NGBoost model to the data appending base models to the existing ones.

        NOTE: This method is not yet fully tested and may not work as expected, for example,
        the first call to partial_fit will be the most signifcant and later calls will just
        retune the model to newer data at the cost of making it more expensive. Use with caution.

        Parameters:
            X                     : DataFrame object or List or
                                    numpy array of predictors (n x p) in Numeric format
            Y                     : DataFrame object or List or numpy array of outcomes (n)
                                    in numeric format. Should be floats for regression and
                                    integers from 0 to K-1 for K-class classification
            X_val                 : DataFrame object or List or
                                    numpy array of validation-set predictors in numeric format
            Y_val                 : DataFrame object or List or
                                    numpy array of validation-set outcomes in numeric format
            sample_weight         : how much to weigh each example in the training set.
                                    List, pandas Series or numpy array of size (n)
                                    (defaults to None). Weights are matched to rows by
                                    position, so the index of a Series is ignored.
            val_sample_weight     : how much to weigh each example in the validation set.
                                    List, pandas Series or numpy array of size (n_val),
                                    matched to rows by position (defaults to None)
            train_loss_monitor    : a custom score or set of scores to track on the training set
                                    during training. Defaults to the score defined in the NGBoost
                                    constructor
            val_loss_monitor      : a custom score or set of scores to track on the validation set
                                    during training. Defaults to the score defined in the NGBoost
                                    constructor
            early_stopping_rounds : the number of consecutive boosting iterations during which
                                    the loss has to increase before the algorithm stops early.

        Output:
            A fit NGBRegressor object

        With a validation set, partial_fit stores the validation loss of each boosting
        iteration of this call in evals_result["val"]. It sets best_val_loss_itr to the
        0-based index of the iteration with the lowest validation loss. The index counts
        all the trees of the model, including the trees from earlier calls. The model at
        that iteration has best_val_loss_itr + 1 trees. To predict with it, pass
        max_iter=best_val_loss_itr + 1 to predict or pred_dist. If the model had trees
        before this call, best_val_loss_itr is not an index into evals_result["val"].
        """

        if len(self.base_models) != len(self.scalings) or len(self.base_models) != len(
            self.col_idxs
        ):
            raise RuntimeError(
                "Base models, scalings, and col_idxs are not the same length"
            )
        if getattr(self, "_rng", None) is None:
            self._rng = check_random_state(self.random_state)
        self._base_learners()

        # if early stopping is specified, split X,Y and sample weights (if given) into training and validation sets
        # This will overwrite any X_val and Y_val values passed by the user directly.
        if self.early_stopping_rounds is not None:
            early_stopping_rounds = self.early_stopping_rounds
            split_rng = self._rng
            if self.__dict__.get("_collective") is not None:
                # A worker of a distributed fit splits its own rows. The generator
                # all workers share (it draws the columns of every iteration) must
                # not move by a number of draws that depends on this worker's rows.
                split_rng = np.random.RandomState([int(self._collective["row_seed"]), 1])
            if X_val is None and Y_val is None:
                print(
                    f"early_stopping_rounds is set to {early_stopping_rounds} but no validation set is provided creating val set with {self.validation_fraction} of the training data"
                )
                if sample_weight is None:
                    print(
                        "Creating validation set without sample weight similar to the training data"
                    )
                    X, X_val, Y, Y_val = train_test_split(
                        X,
                        Y,
                        test_size=self.validation_fraction,
                        random_state=split_rng,
                    )

                else:
                    print(
                        "Creating validation set with sample weight similar to the training data"
                    )
                    (
                        X,
                        X_val,
                        Y,
                        Y_val,
                        sample_weight,
                        val_sample_weight,
                    ) = train_test_split(
                        X,
                        Y,
                        sample_weight,
                        test_size=self.validation_fraction,
                        random_state=split_rng,
                    )
            elif X_val is not None and Y_val is not None:
                if sample_weight is not None and val_sample_weight is None:
                    raise ValueError(
                        "Training data is passed with sample weights but the validation data is missing sample weights pass the appropriate val_sample_weights"
                    )
                if sample_weight is None and val_sample_weight is not None:
                    raise ValueError(
                        "sample weights mismatch between training and validation data check and pass the appropriate val_sample_weights"
                    )

                print("Using passed validation data to check for early stopping.")

            else:
                if (X_val is not None and Y_val is None) or (
                    X_val is None and Y_val is not None
                ):
                    raise ValueError(
                        "Inconsistent Validation data either X_val or Y_val is missing, check the data"
                    )

        if Y is None:
            raise ValueError("y cannot be None")

        X, Y = check_X_y(
            X,
            Y,
            accept_sparse=True,
            ensure_all_finite="allow-nan",
            multi_output=self.multi_output,
            y_numeric=True,
        )
        sample_weight = _validate_sample_weight(
            sample_weight, X, some_positive=self.__dict__.get("_collective") is None
        )

        self.n_features = X.shape[1]

        collective = self.__dict__.get("_collective")
        if self.init_params is not None:
            pass  # a fitted model keeps its starting parameters
        elif collective is None:
            self.fit_init_params_to_marginal(Y, sample_weight=sample_weight)
        else:
            # one worker of a distributed fit: the marginal fit was done once,
            # over all the data, by whoever started the fit
            self.init_params = collective["init_params"]

        has_val = X_val is not None and Y_val is not None
        if has_val:
            X_val, Y_val = check_X_y(
                X_val,
                Y_val,
                accept_sparse=True,
                ensure_all_finite="allow-nan",
                multi_output=self.multi_output,
                y_numeric=True,
            )
            val_sample_weight = _validate_sample_weight(
                val_sample_weight, X_val, input_name="val_sample_weight"
            )
        else:
            X_val = Y_val = None

        boost = self._boost_with_methods if self._overrides_a_step() else self._boost
        boost(
            X,
            Y,
            sample_weight,
            X_val,
            Y_val,
            val_sample_weight,
            train_loss_monitor,
            val_loss_monitor,
            early_stopping_rounds,
        )
        return self

    def _publish_model(self, model, bridge, base_learners, first, forced_python):
        """Mirror the native model in base_models, scalings and col_idxs."""
        state = self._state()
        if forced_python:
            # the model built for this call holds Python learners only
            state.model = model
            state.origin = {}
        state.objs = bridge.objs
        state.fit_bases.append((first, [clone(base) for base in base_learners]))
        self.scalings = model.scales()
        self.col_idxs = list(self.col_idxs[:first]) + model.col_idxs(first)
        current = self.base_models
        if isinstance(current, _LazyModels) and current._source is not None:
            rows = list(list.__iter__(current))  # rows created so far
        else:
            rows = list(current)
        if model.n_iterations > len(rows):
            source = lambda lazy, model=model, bases=state.fit_bases, objs=state.objs, ref=weakref.ref(self): _materialize(  # noqa: E731
                lazy, model, bases, objs, ref
            )
            self.base_models = _LazyModels(rows, source=source, total=model.n_iterations)
        else:
            self.base_models = rows
        state.fp = self._fingerprint()

    def _numpy_warnings(self, Y, Y_val, sample_weight, val_sample_weight):
        """What the core calls the first time a kernel overflows, divides by zero or
        meets an invalid value in each kind of step: the same step in NumPy, which
        issues its own warnings (or raises, under np.errstate(all="raise"))."""

        def replay(kind, rows, params):
            D = self.Manifold(params.T)
            if kind == "val":
                D.total_score(Y_val, sample_weight=val_sample_weight)
                return
            Yb = Y if rows is None else Y[rows]
            if kind == "grad":
                D.grad(Yb, natural=self.natural_gradient)
            elif sample_weight is None:
                D.total_score(Yb, sample_weight=None)
            else:
                D.total_score(Yb, sample_weight=sample_weight if rows is None else sample_weight[rows])

        return replay

    # pylint: disable=too-many-positional-arguments
    def _boost(
        self,
        X,
        Y,
        sample_weight,
        X_val,
        Y_val,
        val_sample_weight,
        train_loss_monitor,
        val_loss_monitor,
        early_stopping_rounds,
    ):
        """Run the boosting iterations of partial_fit in the native core."""
        # the arguments the reference hands to range() and joblib, which refuse a
        # fractional n_estimators and n_jobs=0
        range(len(self.col_idxs), self.n_estimators + len(self.col_idxs))
        if self.n_jobs is not None and self.n_jobs == 0:
            raise ValueError("n_jobs == 0 in Parallel has no meaning")
        device, method = self._resolve_engine()
        threads = _native.n_threads(self.n_jobs)
        has_val = X_val is not None
        collective = self.__dict__.get("_collective")
        if collective is not None:
            if str(self.tree_method).lower() == "exact":
                raise ValueError("a distributed fit uses tree_method='hist'; 'exact' is single-process.")
            method = "hist"
            if train_loss_monitor or val_loss_monitor:
                raise ValueError("loss monitors are Python callbacks and cannot be used in a distributed fit.")
        n_params = self.Manifold.n_params
        base_learners = list(self._base_learners())

        # A subsample that is empty or larger than the data is an error in the
        # reference, raised by NumPy or scikit-learn somewhere inside the loop.
        # Let the same code raise it: run such fits through the Python classes.
        n_rows, n_feats = X.shape
        degenerate = False
        if self.minibatch_frac != 1.0:
            sample_size = int(self.minibatch_frac * n_rows)
            degenerate = degenerate or not 1 <= sample_size <= n_rows
        if self.col_sample != 1.0:
            col_size = max(1, int(self.col_sample * n_feats)) if self.col_sample > 0.0 else 0
            degenerate = degenerate or not 1 <= col_size <= n_feats
        degenerate = degenerate or n_rows < 1 or n_feats < 1

        # ---- distribution: native kernel or the Python classes ----
        spec = (
            None
            if (degenerate and collective is None)
            else _native.kernel_spec(self, exact=method == "exact")
        )
        targets = val_targets = None
        if spec is not None:
            targets = _native.native_targets(self, spec, Y)
            if has_val and targets is not None:
                val_targets = _native.native_targets(self, spec, Y_val, training=False)
            if targets is None or (has_val and val_targets is None):
                spec = None
        if spec is not None:
            manifold_spec = dict(spec)
            manifold_spec["train"] = targets
            if spec["sampled"]:
                # the metric is sampled from NumPy's global random state; where the
                # kernel cannot (NumPy refuses the parameters), the class does it
                manifold_spec["random_state"] = np.random.mtrand._rand
                manifold_spec["fallback"] = _native.ManifoldBridge(
                    self.Manifold, {_native.TRAIN: Y, _native.VAL: Y_val}
                )
            if has_val:
                manifold_spec["val"] = val_targets
        else:
            manifold_spec = {
                "kind": "python",
                "n_params": int(n_params),
                "object": _native.ManifoldBridge(
                    self.Manifold, {_native.TRAIN: Y, _native.VAL: Y_val}
                ),
            }

        # ---- base learners: native exact tree or the Python estimators ----
        # histograms: sparse columns are binned one at a time
        native_X, native_X_val = X, X_val
        if method == "hist":
            if issparse(X):
                native_X = _native.sparse_for_histograms(X)
            if has_val and issparse(X_val):
                native_X_val = _native.sparse_for_histograms(X_val)
        tree_specs = [
            _native.tree_spec(base, method, self.max_bin) if not degenerate else None
            for base in base_learners
        ]
        tree_specs = [
            _native.resolve_categorical(s, X, self.col_sample, (X_val,)) for s in tree_specs
        ]
        want_features = any(s is not None for s in tree_specs)

        model, bridge = self._sync_native()
        has_native_trees = any(
            learner[0] == "tree"
            for i in range(model.n_iterations)
            for learner in model.iteration(i)["learners"]
        )
        train_ds = _native.make_dataset(
            _native.TRAIN, native_X, want_features or has_native_trees, threads
        )
        val_ds = None
        if has_val:
            val_ds = _native.make_dataset(
                _native.VAL, native_X_val, want_features or has_native_trees, threads
            )
        usable = train_ds.has_features and train_ds.exact_safe
        if has_val:
            usable = usable and val_ds.has_features and val_ds.exact_safe
        if (want_features or has_native_trees) and not usable:
            # scikit-learn itself has to see these inputs (it validates them)
            tree_specs = [None] * len(tree_specs)
            model, bridge = self._sync_native(force_python=True)
            train_ds = _native.make_dataset(_native.TRAIN, X, False, threads)
            if has_val:
                val_ds = _native.make_dataset(_native.VAL, X_val, False, threads)
            forced_python = True
        else:
            forced_python = False

        if collective is not None and (spec is None or any(s is None for s in tree_specs)):
            raise ValueError(
                "a distributed fit runs natively on every worker: it needs a built-in "
                "distribution with LogScore or CRPScore and DecisionTreeRegressor base "
                "learners with default options apart from max_depth, min_samples_split, "
                "min_samples_leaf, min_weight_fraction_leaf and min_impurity_decrease."
            )
        learner_specs = [
            s if s is not None else _native.python_learner_spec(base)
            for s, base in zip(tree_specs, base_learners)
        ]
        bridge.base_learners = base_learners
        bridge.n_jobs = self.n_jobs
        bridge.data[_native.TRAIN] = X
        bridge.data[_native.VAL] = X_val

        model.set_init_params(
            np.atleast_1d(np.asarray(self.init_params, dtype=np.float64)).ravel()
        )

        # ---- monitors and messages ----
        raw_train, raw_val = [], []
        hooks = {}
        if train_loss_monitor:

            def _train_monitor(rows, params, weights):
                value = train_loss_monitor(
                    self.Manifold(params.T), Y if rows is None else Y[rows], weights
                )
                raw_train.append(value)
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return float("nan")

            hooks["train_monitor"] = _train_monitor
        if val_loss_monitor and has_val:

            def _val_monitor(params):
                value = val_loss_monitor(self.Manifold(params.T), Y_val)
                raw_val.append(value)
                return float(value)

            hooks["val_monitor"] = _val_monitor

        def _on_verbose(itr, loss, val_loss, scale, grad_norm):
            print(
                f"[iter {itr}] loss={loss:.4f} val_loss={val_loss:.4f} scale={scale:.4f} "
                f"norm={grad_norm:.4f}"
            )

        def _on_message(kind, itr, value):
            if kind == 0:
                best = itr if itr >= 0 else self.best_val_loss_itr
                print("== Early stopping achieved.")
                print(f"== Best iteration / VAL{best} (val_loss={value:.4f})")
            else:
                print(f"== Quitting at iteration / GRAD {itr}")

        hooks["on_verbose"] = _on_verbose
        hooks["on_message"] = _on_message

        config = {
            "n_estimators": int(self.n_estimators),
            "learning_rate": float(self.learning_rate),
            "minibatch_frac": float(self.minibatch_frac),
            "col_sample": float(self.col_sample),
            "tol": float(self.tol),
            "natural_gradient": bool(self.natural_gradient),
            "use_early_stopping": early_stopping_rounds is not None,
            "early_stopping_rounds": (
                None if early_stopping_rounds is None else int(early_stopping_rounds)
            ),
            "verbose": bool(self.verbose),
            "verbose_eval": int(self.verbose_eval),
            "n_threads": int(threads),
            "device": device,
            "collective": (
                None
                if collective is None
                else {k: collective[k] for k in ("host", "port", "rank", "size", "row_seed")}
            ),
        }

        if spec is not None and not device.startswith(("cuda", "rocm", "mlx")):
            hooks["on_fp_error"] = self._numpy_warnings(Y, Y_val, sample_weight, val_sample_weight)

        rng_state = self._rng.get_state()
        first = model.n_iterations

        def _publish(rng_key, rng_pos):
            self._rng.set_state((rng_state[0], rng_key, int(rng_pos), rng_state[3], rng_state[4]))
            self._publish_model(model, bridge, base_learners, first, forced_python)

        try:
            out = _core.fit(
                model,
                config,
                manifold_spec,
                learner_specs,
                train_ds,
                sample_weight,
                val_ds,
                val_sample_weight if has_val else None,
                np.ascontiguousarray(rng_state[1], dtype=np.uint32),
                int(rng_state[2]),
                bridge,
                hooks,
            )
        except BaseException:
            # interrupted, or an error in a callback: keep the finished iterations
            _publish(*model.interrupted_rng(rng_state[1], int(rng_state[2])))
            raise
        _publish(out["rng_key"], out["rng_pos"])

        state = self._state()
        state.report = {
            "distribution": spec is not None,
            "trees": [s is not None for s in tree_specs],
            "tree_method": method,
            "device": device,
            # True when scores, gradients and the line search ran on the device too
            "on_device": bool(out["on_device"]),
            # on-device fits: steps whose gradients the host computed, because a
            # metric was exactly singular and needed the pseudo-inverse
            "host_gradient_steps": int(out.get("host_gradient_steps", 0)),
            # results of the GPU that failed their self-check and were recomputed (MLX)
            "gpu_repeats": int(out.get("gpu_repeats", 0)),
            "threads": threads,
            "seconds": dict(out["timing"]),
        }

        if out["has_best"]:
            self.best_val_loss_itr = int(out["best_val_loss_itr"])

        if out["status"] == 1:
            self.col_idxs.append(out["failed_col_idx"])
            raise ValueError(
                f"The fit diverged at iteration {out['status_itr']}: the gradient has "
                "non-finite values, usually because a predicted parameter "
                "overflowed or went to 0. Try a lower learning_rate, a base "
                "learner with shallower trees or larger leaves, or early "
                "stopping with a validation set."
            )

        self.evals_result = {}
        metric = self.Score.__name__.upper()
        loss_list = raw_train if train_loss_monitor else list(out["loss_list"])
        self.evals_result["train"] = {metric: loss_list}
        if has_val:
            val_loss_list = (
                raw_val if (val_loss_monitor and has_val) else list(out["val_loss_list"])
            )
            self.evals_result["val"] = {metric: val_loss_list}

    # ------------------------------------------------------------------
    # the reference's loop, for subclasses that change one of its steps
    # ------------------------------------------------------------------

    def _overrides_a_step(self):
        """Whether sample, fit_base, line_search or pred_param is not the one
        defined here: the native loop would not call the replacement."""
        return any(
            name in self.__dict__ or getattr(type(self), name) is not getattr(NGBoost, name)
            for name in ("sample", "fit_base", "line_search", "pred_param")
        )

    # pylint: disable=too-many-positional-arguments
    def _boost_with_methods(
        self,
        X,
        Y,
        sample_weight,
        X_val,
        Y_val,
        val_sample_weight,
        train_loss_monitor,
        val_loss_monitor,
        early_stopping_rounds,
    ):
        """The boosting loop of the reference, calling self.sample, self.fit_base,
        self.line_search and self.pred_param."""
        if self.__dict__.get("_collective") is not None:
            raise ValueError(
                "a distributed fit runs natively on every worker and cannot call an "
                "overridden sample, fit_base, line_search or pred_param."
            )
        device, method = self._resolve_engine()
        if device != "cpu" or method == "hist":
            warnings.warn(
                "an overridden sample, fit_base, line_search or pred_param runs the Python "
                "loop with the base learners as given; device and tree_method are ignored.",
                RuntimeWarning,
                stacklevel=4,
            )
        # rows created natively become ordinary list entries that can be appended to
        self.base_models = list(self.base_models)
        self.scalings = list(self.scalings)
        self.col_idxs = list(self.col_idxs)
        loss_list = []
        params = self.pred_param(X)
        if X_val is not None and Y_val is not None:
            val_params = self.pred_param(X_val)
            val_loss_list = []
            best_val_loss = np.inf

        if not train_loss_monitor:
            train_loss_monitor = lambda D, Y, W: D.total_score(  # noqa: E731
                Y, sample_weight=W
            )

        if not val_loss_monitor:
            val_loss_monitor = lambda D, Y: D.total_score(  # noqa: E731
                Y, sample_weight=val_sample_weight
            )

        for itr in range(len(self.col_idxs), self.n_estimators + len(self.col_idxs)):
            _, col_idx, X_batch, Y_batch, weight_batch, P_batch = self.sample(
                X, Y, sample_weight, params
            )
            self.col_idxs.append(col_idx)

            D = self.Manifold(P_batch.T)

            loss_list += [train_loss_monitor(D, Y_batch, weight_batch)]
            loss = loss_list[-1]
            grads = D.grad(Y_batch, natural=self.natural_gradient)
            if not np.all(np.isfinite(grads)):
                raise ValueError(
                    f"The fit diverged at iteration {itr}: the gradient has "
                    "non-finite values, usually because a predicted parameter "
                    "overflowed or went to 0. Try a lower learning_rate, a base "
                    "learner with shallower trees or larger leaves, or early "
                    "stopping with a validation set."
                )

            proj_grad = self.fit_base(X_batch, grads, weight_batch)
            scale = self.line_search(proj_grad, P_batch, Y_batch, weight_batch)

            params -= (
                self.learning_rate
                * scale
                * np.array([m.predict(X[:, col_idx]) for m in self.base_models[-1]]).T
            )

            val_loss = 0
            if X_val is not None and Y_val is not None:
                val_params -= (
                    self.learning_rate
                    * scale
                    * np.array(
                        [m.predict(X_val[:, col_idx]) for m in self.base_models[-1]]
                    ).T
                )
                val_loss = val_loss_monitor(self.Manifold(val_params.T), Y_val)
                val_loss_list += [val_loss]
                if val_loss < best_val_loss:
                    best_val_loss, self.best_val_loss_itr = val_loss, itr
                if (
                    early_stopping_rounds is not None
                    and len(val_loss_list) > early_stopping_rounds
                    and best_val_loss
                    < np.min(np.array(val_loss_list[-early_stopping_rounds:]))
                ):
                    if self.verbose:
                        print("== Early stopping achieved.")
                        print(
                            f"== Best iteration / VAL{self.best_val_loss_itr} (val_loss={best_val_loss:.4f})"
                        )
                    break

            if (
                self.verbose
                and int(self.verbose_eval) > 0
                and itr % int(self.verbose_eval) == 0
            ):
                grad_norm = np.linalg.norm(grads, axis=1).mean() * scale
                print(
                    f"[iter {itr}] loss={loss:.4f} val_loss={val_loss:.4f} scale={scale:.4f} "
                    f"norm={grad_norm:.4f}"
                )

            if np.linalg.norm(proj_grad, axis=1).mean() < self.tol:
                if self.verbose:
                    print(f"== Quitting at iteration / GRAD {itr}")
                break

        state = self._state()
        state.reset()
        state.report = {
            "distribution": False,
            "trees": [False] * self.Manifold.n_params,
            "tree_method": "python",
            "device": "cpu",
            "on_device": False,
            "host_gradient_steps": 0,
            "gpu_repeats": 0,
            "threads": 1,
            "seconds": {},
        }
        self.evals_result = {}
        metric = self.Score.__name__.upper()
        self.evals_result["train"] = {metric: loss_list}
        if X_val is not None and Y_val is not None:
            self.evals_result["val"] = {metric: val_loss_list}

    def _set_base_params(self, parameters):
        if not isinstance(self.Base, (list, tuple)):
            self.Base.set_params(**parameters)
            return

        base_learners = list(self.Base)
        for key, value in parameters.items():
            index, delim, sub_key = key.partition("__")
            try:
                index = int(index)
            except ValueError as exc:
                raise ValueError(
                    "Base sequence parameters must use integer positions, "
                    f"for example Base__0__max_depth. Got Base__{key}."
                ) from exc
            if index < 0 or index >= len(base_learners):
                raise ValueError(
                    f"Base sequence index {index} is out of range for "
                    f"{len(base_learners)} estimators."
                )
            if delim:
                base_learners[index].set_params(**{sub_key: value})
            else:
                base_learners[index] = value
        self.Base = type(self.Base)(base_learners)

    def set_params(self, **parameters):
        if not parameters:
            return self

        valid_params = self.get_params(deep=True)
        nested_params = {}
        for key, value in parameters.items():
            key, delim, sub_key = key.partition("__")
            if key not in valid_params:
                local_valid_params = self.get_params(deep=False).keys()
                raise ValueError(
                    f"Invalid parameter {key!r} for estimator {self}. "
                    f"Valid parameters are: {sorted(local_valid_params)!r}."
                )
            if delim:
                nested_params.setdefault(key, {})[sub_key] = value
            else:
                setattr(self, key, value)
                valid_params[key] = value

        for key, sub_params in nested_params.items():
            if key == "Base":
                self._set_base_params(sub_params)
            else:
                valid_params[key].set_params(**sub_params)
        return self

    def get_params(self, deep=True):
        """
        Parameters
        ----------
        deep : bool, default=True
            If True, return nested parameters for the base learner or learners.
        Returns
        ----------
        params : returns an dictionary of parameters.
        """
        params = {
            "Dist": self.Dist,
            "Score": self.Score,
            "Base": self.Base,
            "natural_gradient": self.natural_gradient,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "minibatch_frac": self.minibatch_frac,
            "col_sample": self.col_sample,
            "verbose": self.verbose,
            "verbose_eval": self.verbose_eval,
            "tol": self.tol,
            "random_state": self.random_state,
            "validation_fraction": self.validation_fraction,
            "early_stopping_rounds": self.early_stopping_rounds,
            "n_jobs": self.n_jobs,
            "device": self.device,
            "tree_method": self.tree_method,
            "max_bin": self.max_bin,
        }

        if not deep:
            return params

        if isinstance(self.Base, (list, tuple)):
            for i, base in enumerate(self.Base):
                params[f"Base__{i}"] = base
                if hasattr(base, "get_params"):
                    for key, value in base.get_params(deep=True).items():
                        params[f"Base__{i}__{key}"] = value
        elif hasattr(self.Base, "get_params"):
            for key, value in self.Base.get_params(deep=True).items():
                params[f"Base__{key}"] = value

        return params

    def score(self, X, Y):  # for sklearn
        """
        Score the predicted distributions at the points X=x against the outcomes Y.
        Higher is better, as scikit-learn expects, so this is the negative of the
        average scoring rule: the mean log-likelihood for LogScore and the negative
        mean CRPS for CRPScore.

        Parameters:
            X         : DataFrame object or List or
                        numpy array of predictors (n x p) in numeric format.
            Y         : numpy array of outcomes (n)

        Output:
            A float, the negative of the average score
        """
        return -self.Manifold(self.pred_dist(X)._params).total_score(Y)

    def pred_dist(self, X, max_iter=None):
        """
        Predict the conditional distribution of Y at the points X=x

        Parameters:
            X         : DataFrame object or List or
                        numpy array of predictors (n x p) in numeric format.
            max_iter  : get the prediction at the specified number of boosting iterations

        Output:
            A NGBoost distribution object
        """

        X = check_array(X, accept_sparse=True, ensure_all_finite="allow-nan")

        params = np.asarray(self.pred_param(X, max_iter))
        dist = self._dist_class(params.T)

        return dist

    def staged_pred_dist(self, X, max_iter=None):
        """
        Predict the conditional distribution of Y at the points X=x at multiple boosting iterations

        Parameters:
            X        : numpy array of predictors (n x p)
            max_iter : largest number of boosting iterations to get the prediction for

        Output:
            A list of NGBoost distribution objects, one per boosting stage up to max_iter
        """
        X = check_array(X, accept_sparse=True, ensure_all_finite="allow-nan")
        predictions = []
        if max_iter == 0:
            return predictions
        m, n = X.shape
        # the reference stops after stage i (counted from 1) when
        # ``max_iter and i == max_iter``
        limit = 0
        if max_iter:
            n_iter = min(len(self.base_models), len(self.scalings), len(self.col_idxs))
            for i in range(1, n_iter + 1):
                if i == max_iter:
                    limit = i
                    break
        stages = self._pred_param_array(X, limit, staged=True)
        return [self._dist_class(np.copy(stage.T)) for stage in stages]

    def predict(self, X, max_iter=None):
        """
        Point prediction of Y at the points X=x

        Parameters:
            X         : DataFrame object or List or numpy array of predictors (n x p)
                        in numeric Format
            max_iter  : get the prediction at the specified number of boosting iterations

        Output:
            Numpy array of the estimates of Y
        """

        X = check_array(X, accept_sparse=True, ensure_all_finite="allow-nan")

        return self.pred_dist(X, max_iter=max_iter).predict()

    def staged_predict(self, X, max_iter=None):
        """
        Point prediction of Y at the points X=x at multiple boosting iterations

        Parameters:
            X        : numpy array of predictors (n x p)
            max_iter : largest number of boosting iterations to get the prediction for

        Output:
            A list of numpy arrays of the estimates of Y, one per boosting stage up to max_iter
        """
        return [dist.predict() for dist in self.staged_pred_dist(X, max_iter=max_iter)]

    @property
    def feature_importances_(self):
        """Return the feature importances for all parameters in the distribution
            (the higher, the more important the feature).

        Returns:
            feature_importances_ : array, shape = [n_params, n_features]
                The summation along second axis of this array is an array of ones,
                unless all trees are single node trees consisting of only the root
                node, in which case it will be an array of zeros.
        """
        # Check whether the model is fitted
        if not self.base_models:
            return None
        # Check whether all base models are DecisionTreeRegressor
        if any(
            not isinstance(model, DecisionTreeRegressor)
            for models in self.base_models
            for model in models
        ):
            return None
        # Reshape the base_models
        params_trees = zip(*self.base_models)

        # Get the feature_importances_ for all the params and all the trees
        all_params_importances = [
            [
                self._get_feature_importance(tree, tree_index)
                for tree_index, tree in enumerate(trees)
            ]
            for trees in params_trees
        ]

        if not all_params_importances:
            return np.zeros(
                (
                    len(self.base_models[0]),
                    self.base_models[0][0].n_features_,
                ),
                dtype=np.float64,
            )

        # Weighted average of importance by tree scaling factors
        all_params_importances = np.average(
            all_params_importances, axis=1, weights=self.scalings
        )
        totals = np.sum(all_params_importances, axis=1, keepdims=True)
        return np.divide(
            all_params_importances,
            totals,
            out=np.zeros_like(all_params_importances),
            where=totals != 0,
        )

    def _get_feature_importance(self, tree, tree_index):
        tree_feature_importance = getattr(tree, "feature_importances_")
        total_feature_importance = np.zeros(self.n_features)
        total_feature_importance[self.col_idxs[tree_index]] = tree_feature_importance
        return total_feature_importance
