"""Histogram mode: determinism, agreement with the exact trees where the bins
lose nothing, and statistical parity with the Python reference."""
import warnings

import numpy as np
import pytest
from sklearn.datasets import fetch_california_housing, load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split

import ngboost
import ngboost.distns as RD
import ngboost.scores as RS
import ngboost_neo
import ngboost_neo.distns as ND
import ngboost_neo.scores as NS

from parity_utils import tree_state

warnings.filterwarnings("ignore")


def model_bytes(m, X):
    parts = [np.asarray(m.scalings, dtype=np.float64).tobytes(), m.pred_param(X).tobytes()]
    for row in m.base_models:
        for est in row:
            parts.extend(tree_state(est)[:2])
    return b"".join(parts)


@pytest.fixture(scope="module")
def diabetes():
    return load_diabetes(return_X_y=True)


def test_fit_does_not_depend_on_thread_count(diabetes, device):
    X, y = diabetes
    rng = np.random.RandomState(0)
    Xb = np.vstack([X + rng.randn(*X.shape) * 0.01 for _ in range(40)])  # 17680 rows
    yb = np.concatenate([y + rng.randn(len(y)) for _ in range(40)])
    kw = dict(n_estimators=15, verbose=False, random_state=3, tree_method="hist", device=device,
              minibatch_frac=0.7, col_sample=0.8)
    ref = None
    for n_jobs in (1, 2, 5, None):
        m = ngboost_neo.NGBRegressor(n_jobs=n_jobs, **kw).fit(Xb, yb)
        assert m._state().report["tree_method"] == "hist"
        b = model_bytes(m, Xb)
        ref = b if ref is None else ref
        assert b == ref, f"hist fit changed with n_jobs={n_jobs}"


def test_same_splits_as_exact_when_bins_lose_nothing(device):
    """With at most 255 distinct values per feature every exact split is a bin
    boundary, so the two modes must choose the same partitions."""
    rng = np.random.RandomState(1)
    n = 3000
    X = rng.randint(0, 40, size=(n, 6)).astype(float)
    y = X[:, 0] - 2 * (X[:, 1] > 20) + 0.1 * X[:, 2] * X[:, 3] / 40 + rng.randn(n)
    kw = dict(n_estimators=40, verbose=False, random_state=0, learning_rate=0.05)
    exact = ngboost_neo.NGBRegressor(**kw).fit(X, y)
    hist = ngboost_neo.NGBRegressor(tree_method="hist", device=device, **kw).fit(X, y)
    pe, ph = exact.pred_param(X), hist.pred_param(X)
    # same partitions give the same leaf means up to rounding in a different order
    np.testing.assert_allclose(ph, pe, rtol=1e-6, atol=1e-8)
    for re_, rh in zip(exact.base_models[:5], hist.base_models[:5]):
        for te, th in zip(re_, rh):
            ne, nh = te.tree_.node_count, th.tree_.node_count
            assert ne == nh
            assert sorted(te.tree_.n_node_samples) == sorted(th.tree_.n_node_samples)


def test_missing_values_weights_and_small_leaves(device):
    rng = np.random.RandomState(2)
    n = 4000
    X = rng.randn(n, 5)
    X[rng.rand(n, 5) < 0.15] = np.nan
    y = np.nan_to_num(X[:, 0]) * 2 + np.isnan(X[:, 1]) * 3.0 + rng.randn(n) * 0.3
    w = rng.rand(n) + 0.1
    w[:200] = 0.0
    from sklearn.tree import DecisionTreeRegressor

    m = ngboost_neo.NGBRegressor(
        n_estimators=150, verbose=False, random_state=0, learning_rate=0.1, tree_method="hist",
        device=device, Base=DecisionTreeRegressor(max_depth=4, min_samples_leaf=25),
    ).fit(X, y, sample_weight=w)
    for row in m.base_models[:10]:
        for est in row:
            t = est.tree_
            leaves = t.children_left == -1
            assert t.n_node_samples[leaves].min() >= 25
            assert t.max_depth <= 4
            # the tree object is a valid scikit-learn tree: predicting through it agrees
            Xs = X[:50][:, m.col_idxs[0]]
            np.testing.assert_array_equal(est.predict(Xs), t.predict(Xs.astype(np.float32)).ravel())
    pred = m.predict(X)
    assert np.isfinite(pred).all()
    # the indicator "feature 1 is missing" is learnable only through the missing direction
    assert np.corrcoef(pred, y)[0, 1] > 0.97


def test_validation_early_stopping_and_partial_fit(diabetes, device):
    X, y = diabetes
    m = ngboost_neo.NGBRegressor(n_estimators=400, verbose=False, random_state=0, learning_rate=0.1,
                                 tree_method="hist", device=device, early_stopping_rounds=10)
    m.fit(X[:330], y[:330], X_val=X[330:], Y_val=y[330:])
    assert len(m.base_models) < 400
    assert m.best_val_loss_itr is not None
    before = len(m.base_models)
    m.set_params(n_estimators=5, early_stopping_rounds=None)
    m.partial_fit(X[:330], y[:330])
    assert len(m.base_models) == before + 5


def test_hist_requires_bounded_depth(diabetes):
    from sklearn.tree import DecisionTreeRegressor

    X, y = diabetes
    with pytest.raises(ValueError, match="max_depth"):
        ngboost_neo.NGBRegressor(tree_method="hist", verbose=False, Base=DecisionTreeRegressor()).fit(X, y)
    with pytest.raises(ValueError, match="max_bin"):
        ngboost_neo.NGBRegressor(tree_method="hist", verbose=False, max_bin=1000).fit(X, y)


# ---------------------------------------------------------------------------
# Statistical parity with the Python reference (plan: at least 10 seeds; the
# mean difference must be within one standard error of the reference's scores).
# ---------------------------------------------------------------------------

SEEDS = range(10)


def _regression_scores(model, Xte, yte, crps):
    d = model.pred_dist(Xte)
    nll = float(-d.logpdf(yte).mean())
    if not crps:
        return nll
    z = (yte - d.loc) / d.scale
    from scipy.stats import norm

    return float(np.mean(d.scale * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))))


def _check_parity(name, ref_scores, hist_scores):
    ref_scores, hist_scores = np.asarray(ref_scores), np.asarray(hist_scores)
    diff = hist_scores - ref_scores
    se = ref_scores.std(ddof=1) / np.sqrt(len(ref_scores))
    print(f"\n{name}: reference {ref_scores.mean():.4f} (SE {se:.4f})  hist {hist_scores.mean():.4f}  "
          f"mean difference {diff.mean():+.4f}")
    assert abs(diff.mean()) <= se, (
        f"{name}: hist differs from the reference by {diff.mean():+.4f}, more than one "
        f"standard error ({se:.4f})"
    )


@pytest.mark.parametrize("score", ["LogScore", "CRPScore"])
def test_statistical_parity_regression_diabetes(diabetes, device, score):
    X, y = diabetes
    ref_s, hist_s = [], []
    for seed in SEEDS:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed)
        kw = dict(n_estimators=300, verbose=False, random_state=seed)
        r = ngboost.NGBRegressor(Score=getattr(RS, score), **kw).fit(Xtr, ytr)
        h = ngboost_neo.NGBRegressor(Score=getattr(NS, score), tree_method="hist", device=device, **kw).fit(Xtr, ytr)
        ref_s.append(_regression_scores(r, Xte, yte, score == "CRPScore"))
        hist_s.append(_regression_scores(h, Xte, yte, score == "CRPScore"))
    _check_parity(f"diabetes {score}", ref_s, hist_s)


def test_statistical_parity_regression_california(device):
    X, y = fetch_california_housing(return_X_y=True)
    rng = np.random.RandomState(0)
    keep = rng.choice(len(y), 5000, replace=False)
    X, y = X[keep], y[keep]
    ref_s, hist_s = [], []
    for seed in SEEDS:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed)
        kw = dict(n_estimators=200, verbose=False, random_state=seed, learning_rate=0.05)
        r = ngboost.NGBRegressor(**kw).fit(Xtr, ytr)
        h = ngboost_neo.NGBRegressor(tree_method="hist", device=device, **kw).fit(Xtr, ytr)
        ref_s.append(_regression_scores(r, Xte, yte, False))
        hist_s.append(_regression_scores(h, Xte, yte, False))
    _check_parity("california housing LogScore", ref_s, hist_s)


def test_statistical_parity_classification_breast_cancer(device):
    X, y = load_breast_cancer(return_X_y=True)
    ref_s, hist_s = [], []
    for seed in SEEDS:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed)
        kw = dict(n_estimators=200, verbose=False, random_state=seed)
        r = ngboost.NGBClassifier(Dist=RD.Bernoulli, **kw).fit(Xtr, ytr)
        h = ngboost_neo.NGBClassifier(Dist=ND.Bernoulli, tree_method="hist", device=device, **kw).fit(Xtr, ytr)
        for m, out in ((r, ref_s), (h, hist_s)):
            p = np.clip(m.predict_proba(Xte)[np.arange(len(yte)), yte], 1e-12, 1.0)
            out.append(float(-np.log(p).mean()))
    _check_parity("breast cancer log loss", ref_s, hist_s)


def test_statistical_parity_survival(device):
    X, y = load_diabetes(return_X_y=True)
    T = y / y.mean()
    rng = np.random.RandomState(0)
    E = rng.rand(len(T)) > 0.25
    ref_s, hist_s = [], []
    for seed in SEEDS:
        Xtr, Xte, Ttr, Tte, Etr, Ete = train_test_split(X, T, E, test_size=0.2, random_state=seed)
        kw = dict(n_estimators=200, verbose=False, random_state=seed)
        r = ngboost.NGBSurvival(Dist=RD.LogNormal, **kw).fit(Xtr, Ttr, Etr)
        h = ngboost_neo.NGBSurvival(Dist=ND.LogNormal, tree_method="hist", device=device, **kw).fit(Xtr, Ttr, Etr)
        ref_s.append(-r.score(Xte, Tte, Ete))
        hist_s.append(-h.score(Xte, Tte, Ete))
    _check_parity("survival LogNormal censored NLL", ref_s, hist_s)


# ---------------------------------------------------------------------------
# Other devices: histograms are integer sums, so a GPU must build exactly the
# trees the CPU builds.
# ---------------------------------------------------------------------------


def _require(device):
    from ngboost_neo import _core

    info = _core.device_info(device)
    if info["problem"]:
        pytest.skip(f"device {device!r} is not usable here: {info['problem']}")


@pytest.mark.parametrize("kw", [
    dict(),
    dict(minibatch_frac=0.6, col_sample=0.7),
    dict(Dist="LogNormal"),
    dict(weights=True),
    dict(depth=5, min_samples_leaf=7),
], ids=["plain", "subsampled", "lognormal", "weighted", "deeper"])
def test_device_builds_the_same_model_as_cpu(device, kw):
    if device == "cpu":
        pytest.skip("compares another device with the CPU")
    _require(device)
    from sklearn.tree import DecisionTreeRegressor

    kw = dict(kw)
    rng = np.random.RandomState(4)
    n = 30000
    X = rng.randn(n, 12)
    X[rng.rand(n, 12) < 0.05] = np.nan
    X[:, 3] = np.round(np.nan_to_num(X[:, 3]), 1)
    y = np.nan_to_num(X[:, 0]) * 2 + np.sin(np.nan_to_num(X[:, 1]) * 3) + rng.randn(n) * 0.5
    w = (rng.rand(n) + 0.1) if kw.pop("weights", False) else None
    if w is not None:
        w[:500] = 0.0
    dist_name = kw.pop("Dist", "Normal")
    if dist_name == "LogNormal":
        y = np.exp(y / 4)
    depth = kw.pop("depth", 3)
    msl = kw.pop("min_samples_leaf", 1)
    common = dict(n_estimators=25, verbose=False, random_state=2, learning_rate=0.1, tree_method="hist",
                  Dist=getattr(ND, dist_name), Base=DecisionTreeRegressor(max_depth=depth, min_samples_leaf=msl), **kw)
    cpu = ngboost_neo.NGBRegressor(device="cpu", **common).fit(X, y, sample_weight=w)
    dev = ngboost_neo.NGBRegressor(device=device, **common).fit(X, y, sample_weight=w)
    report = dev._state().report
    assert report["device"].startswith(device.split(":")[0])
    if report["on_device"]:
        # scores and gradients were computed by the device's own exp / log
        assert_close_models(dev, cpu, X)
    else:
        assert model_bytes(dev, X) == model_bytes(cpu, X), f"{device} built a different model than cpu"


def assert_close_models(a, b, X):
    """The same trees and step sizes, and parameters equal up to the last bits."""
    assert a.scalings == b.scalings
    assert len(a.base_models) == len(b.base_models)
    for ra, rb in zip(a.base_models, b.base_models):
        for ta, tb in zip(ra, rb):
            na, nb = ta.tree_.__getstate__()["nodes"], tb.tree_.__getstate__()["nodes"]
            for field in ("left_child", "right_child", "feature", "threshold", "n_node_samples", "missing_go_to_left"):
                assert (na[field] == nb[field]).all(), field
            np.testing.assert_allclose(ta.tree_.value, tb.tree_.value, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(a.pred_param(X), b.pred_param(X), rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(a.evals_result["train"]["LOGSCORE"], b.evals_result["train"]["LOGSCORE"], rtol=1e-11)


@pytest.mark.parametrize("variant", ["plain", "weighted", "col_sample", "validation", "plain_gradient", "partial_fit"])
def test_everything_on_the_device(device, variant):
    """Normal / LogScore on a GPU with a trainer: parameters, gradients, the line
    search and the update never leave the device."""
    if device == "cpu":
        pytest.skip("needs a GPU device")
    _require(device)
    rng = np.random.RandomState(8)
    n = 40000
    X = rng.randn(n, 10)
    X[rng.rand(n, 10) < 0.04] = np.nan
    y = np.nan_to_num(X[:, 0]) * 2 + np.sin(np.nan_to_num(X[:, 1]) * 3) + (0.3 + np.abs(np.nan_to_num(X[:, 2]))) * rng.randn(n)
    kw = dict(n_estimators=30, verbose=False, random_state=4, learning_rate=0.1, tree_method="hist")
    fit_kw = {}
    if variant == "weighted":
        w = rng.rand(n) + 0.1
        w[:300] = 0.0
        fit_kw["sample_weight"] = w
    elif variant == "col_sample":
        kw["col_sample"] = 0.6
    elif variant == "validation":
        kw.update(n_estimators=120, learning_rate=0.5, early_stopping_rounds=4)
        Xv = rng.randn(4000, 10)
        fit_kw.update(X_val=Xv, Y_val=Xv[:, 0] * 2 + np.sin(Xv[:, 1] * 3) + (0.3 + np.abs(Xv[:, 2])) * rng.randn(4000))
    elif variant == "plain_gradient":
        kw["natural_gradient"] = False

    def run(dev_name):
        m = ngboost_neo.NGBRegressor(device=dev_name, **kw).fit(X, y, **fit_kw)
        if variant == "partial_fit":
            m.partial_fit(X, y)
        return m

    dev, cpu = run(device), run("cpu")
    report = dev._state().report
    if not report["on_device"]:
        pytest.skip(f"device {device!r} has no trainer; scores stay on the host there")
    assert cpu._state().report["on_device"] is False
    assert_close_models(dev, cpu, X)
    if variant == "validation":
        assert len(dev.base_models) == len(cpu.base_models) and dev.best_val_loss_itr == cpu.best_val_loss_itr
        np.testing.assert_allclose(dev.evals_result["val"]["LOGSCORE"], cpu.evals_result["val"]["LOGSCORE"], rtol=1e-10)
    # a fit on the device is reproducible, byte for byte
    assert model_bytes(run(device), X) == model_bytes(dev, X)


# ---------------------------------------------------------------------------
# MultivariateNormal: a native kernel that agrees with the Python class to
# rounding, used in hist mode (tests/parity/test_mvn.py has the exact one).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("p", [1, 2, 3, 4, 5, 6])
def test_mvn_kernel_agrees_with_python_class(p):
    from ngboost_neo import _core
    from ngboost_neo.manifold import manifold

    rng = np.random.RandomState(p)
    n = 300
    MVN = ND.MultivariateNormal(p)
    k = MVN.n_params
    params = np.ascontiguousarray(rng.randn(n, k) * 0.6)
    Y = np.ascontiguousarray(rng.randn(n, p))
    D = manifold(NS.LogScore, MVN)(params.T)
    for what, want in (("score", D.score(Y)), ("d_score", D.d_score(Y)), ("metric", D.metric()),
                       ("natural_grad", D.grad(Y, natural=True))):
        got = np.asarray(_core.kernel_eval("MVN", "LogScore", False, p, 0.0, params, {"y": Y}, what))
        np.testing.assert_allclose(got, np.asarray(want).reshape(got.shape), rtol=1e-8, atol=1e-10, err_msg=what)


def test_mvn_hist_fit_runs_natively_and_matches_the_python_path(device):
    rng = np.random.RandomState(0)
    n = 4000
    X = rng.randn(n, 6)
    Y = np.column_stack([X[:, 0] + 0.5 * rng.randn(n), X[:, 1] - X[:, 0] + (0.3 + np.abs(X[:, 2])) * rng.randn(n)])
    kw = dict(n_estimators=25, verbose=False, random_state=0, learning_rate=0.1, tree_method="hist", device=device)
    native = ngboost_neo.NGBRegressor(Dist=ND.MultivariateNormal(2), **kw).fit(X, Y)
    assert native._state().report["distribution"] is True

    class Wrapped(ND.MultivariateNormal(2)):  # a subclass is evaluated by its Python methods
        pass

    python_path = ngboost_neo.NGBRegressor(Dist=Wrapped, **kw).fit(X, Y)
    assert python_path._state().report["distribution"] is False
    np.testing.assert_allclose(native.pred_param(X), python_path.pred_param(X), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("dist,size", [("MVN", p) for p in (1, 2, 3, 5, 6, 16)] + [("Categorical", c) for c in (2, 3, 5, 16, 17, 40)])
def test_closed_form_natural_gradient(dist, size):
    """F^-1 g without forming F, against the plain solve."""
    from ngboost_neo import _core

    rng = np.random.RandomState(size)
    n, k = 200 if size < 16 else 6, size * (size + 3) // 2 if dist == "MVN" else size - 1
    params = rng.randn(n, k) * (0.5 if size < 6 else 0.15)
    targets = {"y": rng.randn(n, size)} if dist == "MVN" else {"label": rng.randint(0, size, n)}
    args = (dist, "LogScore", False, size, 0.0, params, targets)
    closed, solved = (np.asarray(_core.kernel_eval(*args, w)) for w in ("natural_closed_form", "natural_grad"))
    np.testing.assert_allclose(closed, solved, rtol=1e-7, atol=1e-9)


def test_the_layout_of_the_input_does_not_change_a_prediction(device):
    """Predictions check their input once and pass on a float32 copy in the layout
    it came in (the reference since its commit 87863c8): C or Fortran order,
    float32 or float64, a view with strides, a DataFrame built from columns."""
    import pandas as pd

    rng = np.random.RandomState(0)
    X = rng.randn(400, 6)
    y = X[:, 0] - 0.5 * X[:, 3] + rng.randn(400)
    model = ngboost_neo.NGBRegressor(n_estimators=8, verbose=False, random_state=0, col_sample=0.7, tree_method="hist",
                                     device=device).fit(X, y)
    want = model.pred_param(np.ascontiguousarray(X))
    layouts = {
        "fortran": np.asfortranarray(X),
        "strided": np.repeat(X, 2, axis=0)[::2],
        "reversed": X[::-1, ::-1][::-1, ::-1],
        "transposed": np.ascontiguousarray(X.T).T,
    }
    for name, A in layouts.items():
        assert model.pred_param(A).tobytes() == want.tobytes(), name
    as32 = model.pred_param(np.ascontiguousarray(X.astype(np.float32)))
    assert model.pred_param(np.asfortranarray(X.astype(np.float32))).tobytes() == as32.tobytes()
    frame = pd.DataFrame({f"c{j}": X[:, j] for j in range(X.shape[1])})
    assert np.asarray(model.predict(frame)).tobytes() == np.asarray(model.predict(X)).tobytes()
