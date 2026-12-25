"""MultivariateNormal: the exact kernel makes the BLAS / LAPACK calls NumPy makes
for the reference's matrix products, so it returns the reference's bits."""
import warnings

import numpy as np
import pytest

import ngboost
import ngboost.distns as RD
import ngboost_neo
import ngboost_neo.distns as ND
from ngboost.manifold import manifold as ref_manifold
from ngboost.scores import LogScore as RefLogScore
from ngboost_neo import _core

warnings.filterwarnings("ignore")


@pytest.mark.parametrize("scale", [0.3, 1.0, 3.0])
@pytest.mark.parametrize("p", [1, 2, 3, 4, 5, 8, 9, 13])
def test_exact_kernel_is_the_reference(p, scale):
    rng = np.random.RandomState(p)
    n = 400 if p < 13 else 4  # K = 104: NumPy's threaded solve can take 0.1 s per row on a busy machine
    k = p * (p + 3) // 2
    params, Y = rng.randn(n, k) * scale, rng.randn(n, p) * 2
    D = ref_manifold(RefLogScore, RD.MultivariateNormal(p))(params.T)
    for what, want in (("score", D.score(Y)), ("d_score", D.d_score(Y)), ("metric", D.metric()),
                       ("natural_grad", D.grad(Y, natural=True))):
        got = np.asarray(_core.kernel_eval("MVNExact", "LogScore", False, p, 0.0, params, {"y": Y}, what))
        assert got.tobytes() == np.ascontiguousarray(want).reshape(got.shape).tobytes(), what


def _data(p, n=700):
    rng = np.random.RandomState(10 + p)
    X = rng.randn(n, 5)
    f = X[:, :1] * np.linspace(-1, 1, p) + np.sin(X[:, 1:2])
    return X, f + (0.3 + np.abs(X[:, 2:3])) * rng.randn(n, p), rng


@pytest.mark.parametrize("case", ["plain", "subsampled", "weights_validation", "fortran_targets"])
@pytest.mark.parametrize("p", [1, 2, 3, 6])
def test_exact_fit_is_the_reference(p, case):
    X, Y, rng = _data(p)
    kw = dict(n_estimators=12, verbose=False, random_state=3, learning_rate=0.1)
    fit = {}
    if case == "subsampled":
        kw.update(minibatch_frac=0.5, col_sample=0.6)
    elif case == "weights_validation":
        Xv, Yv, _ = _data(p, n=200)
        fit = dict(sample_weight=rng.rand(len(Y)) + 0.1, X_val=Xv, Y_val=Yv, early_stopping_rounds=5)
    elif case == "fortran_targets":
        Y = np.asfortranarray(Y)
    ref = ngboost.NGBRegressor(Dist=RD.MultivariateNormal(p), **kw).fit(X, Y, **fit)
    neo = ngboost_neo.NGBRegressor(Dist=ND.MultivariateNormal(p), **kw).fit(X, Y, **fit)
    assert neo._state().report["distribution"] is True
    assert neo.scalings == ref.scalings
    assert neo.pred_param(X).tobytes() == ref.pred_param(X).tobytes()
    assert neo.evals_result == ref.evals_result


def test_exactly_singular_covariance_raises_like_the_reference():
    params = np.array([[0.0, 0.0, -100.0, 1024.0, -100.0]])
    Y = np.zeros((1, 2))
    with pytest.raises(np.linalg.LinAlgError):
        ref_manifold(RefLogScore, RD.MultivariateNormal(2))(params.T).metric()
    with pytest.raises(np.linalg.LinAlgError, match="Singular matrix"):
        _core.kernel_eval("MVNExact", "LogScore", False, 2, 0.0, params, {"y": Y}, "metric")
