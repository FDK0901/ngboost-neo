"""Property-based check of the exact tree against scikit-learn: small matrices
full of ties, constants, near-ties and missing values."""
import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from test_tree import check

VALUES = [0.0, -0.0, 1.0, 1.0 + 5e-8, 1.0 + 2e-7, -3.5, 2.25, 1e-30, 1e30, np.nan]


@st.composite
def problems(draw):
    n = draw(st.integers(1, 60))
    p = draw(st.integers(1, 5))
    kinds = draw(st.lists(st.sampled_from(["pool", "constant", "distinct", "all_nan"]), min_size=p, max_size=p))
    seed = draw(st.integers(0, 2**31 - 1))
    rng = np.random.RandomState(seed)
    cols = []
    for kind in kinds:
        if kind == "pool":
            cols.append(rng.choice(VALUES, size=n))
        elif kind == "constant":
            cols.append(np.full(n, rng.choice(VALUES[:9])))
        elif kind == "distinct":
            cols.append(rng.permutation(n).astype(float) * 0.37 - 1.0)
        else:
            cols.append(np.full(n, np.nan))
    X = np.column_stack(cols)
    y_kind = draw(st.sampled_from(["normal", "few", "constant"]))
    if y_kind == "normal":
        y = rng.randn(n)
    elif y_kind == "few":
        y = rng.choice([-1.0, 0.0, 2.0], size=n)
    else:
        y = np.full(n, 0.5)
    weights = draw(st.sampled_from(["none", "positive", "with_zeros", "integer"]))
    if weights == "none":
        w = None
    elif weights == "positive":
        w = rng.rand(n) + 0.05
    elif weights == "with_zeros":
        w = rng.rand(n) + 0.05
        w[rng.rand(n) < 0.3] = 0.0
        if not w.any():
            w[0] = 1.0
    else:
        w = rng.randint(1, 4, size=n).astype(float)
    params = dict(
        max_depth=draw(st.sampled_from([1, 2, 3, None])),
        min_samples_leaf=draw(st.sampled_from([1, 2, 5])),
        min_samples_split=draw(st.sampled_from([2, 3, 10])),
        min_weight_fraction_leaf=draw(st.sampled_from([0.0, 0.1])),
    )
    return X, y, w, draw(st.integers(0, 50)), params


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(problems())
def test_exact_tree_matches_sklearn(problem):
    X, y, w, seed, params = problem
    check(X, y, w, seed=seed, **params)
