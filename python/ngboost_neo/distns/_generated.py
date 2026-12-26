"""Decides whether a native kernel may stand in for a SymPy-factory distribution.

The factory (sympy_utils.make_distribution) generates NumPy code from symbolic
expressions, and the order of the operations in that code is up to SymPy. The
native kernels for these distributions are transcriptions of what SymPy
1.14.0 generates. Before one is used, it is compared here with the class it
replaces on a fixed set of probe points; only if score, gradient and metric
agree bit for bit is the class marked as having a native kernel. Otherwise the
Python class keeps doing the work, which is always correct.
"""

import warnings

import numpy as np


def sampled_kernel_matches(dist, kernel, size, target):
    """The same for a distribution whose metric is an average over samples.

    The samples come from NumPy's global random state, which is put back
    afterwards. The state the metric leaves behind is compared as well.
    """
    try:
        from ngboost_neo import _core, _native  # pylint: disable=import-outside-toplevel
        from ngboost_neo.manifold import manifold  # pylint: disable=import-outside-toplevel
        from ngboost_neo.scores import LogScore  # pylint: disable=import-outside-toplevel

        _native.ensure_numpy_backends()
        if not _core.has_kernel(kernel, "LogScore", False, int(size), 0.0):
            return False
        rng = np.random.RandomState(20261226)
        n = 256
        params = rng.randn(n, dist.n_params) * 1.5
        if target == "unit":
            params[:8] *= 60.0
            y = rng.rand(n)
            y[:6] = [0.0, 1.0, -0.5, 1.5, 1e-300, 1 - 1e-16]
        else:
            # small, large and very large counts
            params[:32] += 4.0
            params[32:40] *= 6.0
            y = rng.randint(0, 40, size=n) if size == 0 else rng.randint(0, 2, size=n)
        params = np.ascontiguousarray(params)
        global_state = np.random.mtrand._rand  # pylint: disable=protected-access,no-member
        saved = global_state.get_state(legacy=False)
        try:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                D = manifold(LogScore, dist)(params.T)
                start = rng.get_state()
                np.random.set_state(start)
                expected = {"score": D.score(y), "d_score": D.d_score(y), "metric": D.metric()}
                end = np.random.get_state()
        finally:
            global_state.set_state(saved)
        result = _core.mc_metric(kernel, int(size), params, start)
        if result is None:
            return False
        targets = {"y": np.ascontiguousarray(y, dtype=np.float64)}
        got = {
            "metric": result[0],
            "score": _core.kernel_eval(kernel, "LogScore", False, int(size), 0.0, params, targets, "score"),
            "d_score": _core.kernel_eval(kernel, "LogScore", False, int(size), 0.0, params, targets, "d_score"),
        }
        same_stream = result[1][2:] == tuple(end[2:]) and np.array_equal(result[1][1], end[1])
        return same_stream and all(
            np.asarray(got[k]).tobytes() == np.ascontiguousarray(v, dtype=np.float64).tobytes()
            for k, v in expected.items()
        )
    except Exception:  # pylint: disable=broad-exception-caught
        return False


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
