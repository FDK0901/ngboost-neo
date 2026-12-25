"""Decides whether a native kernel may stand in for a SymPy-factory distribution.

The factory (sympy_utils.make_distribution) generates NumPy code from symbolic
expressions, and the order of the operations in that code is up to SymPy. The
native kernels for Beta and BetaBernoulli are transcriptions of what SymPy
1.14.0 generates. Before one is used, it is compared here with the class it
replaces on a fixed set of probe points; only if score, gradient and metric
agree bit for bit is the class marked as having a native kernel. Otherwise the
Python class keeps doing the work, which is always correct.
"""

import warnings

import numpy as np


def kernel_matches(dist, kernel, size, target):
    """True if the native kernel reproduces `dist` (LogScore) on the probe points."""
    try:
        from ngboost_neo import _core, _native  # pylint: disable=import-outside-toplevel
        from ngboost_neo.manifold import manifold  # pylint: disable=import-outside-toplevel

        _native.ensure_numpy_backends()  # the kernel has to use NumPy's math before it is compared
        from ngboost_neo.scores import LogScore  # pylint: disable=import-outside-toplevel

        if not _core.has_kernel(kernel, "LogScore", False, int(size), 0.0):
            return False
        rng = np.random.RandomState(20261224)
        n = 512
        params = rng.randn(n, dist.n_params) * 2.0
        params[:16] *= 60.0  # reaches the clipping of the factory's parameters
        params = np.ascontiguousarray(params)
        if target == "vector":
            # half of the rows are moderate, half reach nearly singular matrices
            params[:16] /= 20.0
            params[: n // 2] /= 4.0
            y = rng.randn(n, int(size))
            targets, Y = {"y": y}, y
        elif target == "unit":
            y = rng.rand(n)
            y[:6] = [0.0, 1.0, -0.5, 1.5, 1e-300, 1 - 1e-16]
            targets, Y = {"y": y}, y
        else:
            y = rng.randint(0, 2, size=n)
            targets, Y = {"label": y.astype(np.int64)}, y
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            D = manifold(LogScore, dist)(params.T)
            expected = {
                "score": D.score(Y),
                "d_score": D.d_score(Y),
                "metric": D.metric(),
            }
        for what, want in expected.items():
            got = np.asarray(_core.kernel_eval(kernel, "LogScore", False, int(size), 0.0, params, targets, what))
            want = np.ascontiguousarray(want, dtype=np.float64)
            if got.shape != want.shape or got.tobytes() != want.tobytes():
                return False
        return True
    except Exception:  # pylint: disable=broad-exception-caught
        return False
