"""Helpers that compare a reference model with an ngboost_neo model, byte for byte."""
import zlib

import numpy as np


def stable_seed(*parts):
    """A seed that is the same in every process (unlike hash() of strings)."""
    return zlib.crc32(repr(parts).encode()) % (2**31)


def _bytes(a):
    return np.ascontiguousarray(a).tobytes()


def tree_state(est):
    st = est.tree_.__getstate__()
    return st["nodes"].tobytes(), st["values"].tobytes(), st["max_depth"], st["node_count"]


def assert_models_identical(ref, neo, X, check_rng=True):
    """Everything a fit produces: parameters, trees, scalings, losses, predictions."""
    assert _bytes(np.asarray(ref.init_params, dtype=np.float64)) == _bytes(
        np.asarray(neo.init_params, dtype=np.float64)
    ), "init_params differ"

    assert len(ref.scalings) == len(neo.scalings), "number of iterations differs"
    assert [type(s) for s in ref.scalings] == [type(s) for s in neo.scalings], "scaling types differ"
    assert _bytes(np.asarray(ref.scalings, dtype=np.float64)) == _bytes(
        np.asarray(neo.scalings, dtype=np.float64)
    ), "scalings differ"

    assert len(ref.col_idxs) == len(neo.col_idxs)
    for i, (a, b) in enumerate(zip(ref.col_idxs, neo.col_idxs)):
        assert np.asarray(a).dtype == np.asarray(b).dtype, f"col_idx dtype differs at iteration {i}"
        assert _bytes(a) == _bytes(b), f"col_idx differs at iteration {i}"

    assert len(ref.base_models) == len(neo.base_models)
    for i, (ra, rb) in enumerate(zip(ref.base_models, neo.base_models)):
        assert len(ra) == len(rb)
        for k, (a, b) in enumerate(zip(ra, rb)):
            assert type(a) is type(b), f"learner type differs at iteration {i}, parameter {k}"
            if hasattr(a, "tree_"):
                assert tree_state(a) == tree_state(b), f"tree differs at iteration {i}, parameter {k}"
                assert a.get_params() == b.get_params(), f"tree params differ at iteration {i}, parameter {k}"
            else:
                assert _bytes(a.predict(X[:, ref.col_idxs[i]])) == _bytes(b.predict(X[:, neo.col_idxs[i]]))

    assert ref.evals_result.keys() == neo.evals_result.keys()
    for split in ref.evals_result:
        for metric in ref.evals_result[split]:
            a = np.asarray(ref.evals_result[split][metric], dtype=np.float64)
            b = np.asarray(neo.evals_result[split][metric], dtype=np.float64)
            assert _bytes(a) == _bytes(b), f"{split} {metric} history differs"
    assert ref.best_val_loss_itr == neo.best_val_loss_itr, "best_val_loss_itr differs"

    assert _bytes(ref.pred_param(X)) == _bytes(neo.pred_param(X)), "pred_param differs"
    for max_iter in (1, 3):
        assert _bytes(ref.pred_param(X, max_iter)) == _bytes(neo.pred_param(X, max_iter))
    pr, pn = ref.predict(X), neo.predict(X)
    assert pr.dtype == pn.dtype and _bytes(pr) == _bytes(pn), "predict differs"
    sr, sn = ref.staged_pred_dist(X[:20], max_iter=4), neo.staged_pred_dist(X[:20], max_iter=4)
    assert len(sr) == len(sn)
    for a, b in zip(sr, sn):
        assert _bytes(a._params) == _bytes(b._params), "staged parameters differ"
    fr, fn = ref.feature_importances_, neo.feature_importances_
    assert (fr is None) == (fn is None)
    if fr is not None:
        assert _bytes(fr) == _bytes(fn), "feature importances differ"

    if check_rng:
        a, b = ref._rng.get_state(), neo._rng.get_state()
        assert a[0] == b[0] and _bytes(a[1]) == _bytes(b[1]) and a[2] == b[2], "RNG state differs after fit"
