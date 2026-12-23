"""The C++ RNG must reproduce NumPy's legacy RandomState stream exactly."""
import numpy as np
import pytest

from ngboost_neo import _core


def _load(rs):
    _, key, pos, _, _ = rs.get_state()
    mt = _core.MT19937(0)
    mt.set_state(np.ascontiguousarray(key, dtype=np.uint32), int(pos))
    return mt


@pytest.mark.parametrize("seed", [0, 1, 42, 2**31 - 1, 2**32 - 1, 123456789])
def test_seed_matches_randomstate(seed):
    rs = np.random.RandomState(seed)
    mt = _core.MT19937(seed)
    key, pos = mt.get_state()
    _, rkey, rpos, _, _ = rs.get_state()
    assert key == rkey.tobytes()
    assert pos == rpos


@pytest.mark.parametrize("seed", range(20))
def test_randint_stream(seed):
    rs = np.random.RandomState(seed)
    mt = _core.MT19937(seed)
    highs = [2147483647, 2**31 - 1, 1, 2, 3, 7, 100, 2**32, 2**32 + 1, 2**40, 2**62]
    for i in range(400):
        high = highs[i % len(highs)]
        assert mt.randint(0, high) == int(rs.randint(0, high))
    assert mt.randint(5, 6) == int(rs.randint(5, 6))
    assert mt.randint(-10, 10) == int(rs.randint(-10, 10))


@pytest.mark.parametrize("n,size", [(1, 1), (2, 1), (10, 3), (442, 221), (1000, 999), (5000, 2500), (70000, 100)])
def test_choice_without_replacement(n, size):
    for seed in range(5):
        rs = np.random.RandomState(seed)
        rs.randint(10)  # advance a little first
        mt = _load(rs)
        expect = rs.choice(np.arange(n), size, replace=False)
        got = np.asarray(mt.choice_no_replace(n, size), dtype=np.int64)
        np.testing.assert_array_equal(got, expect)
        # and the two generators are left in the same state
        key, pos = mt.get_state()
        _, rkey, rpos, _, _ = rs.get_state()
        assert key == rkey.tobytes() and pos == rpos


def test_interleaved_calls_match_ngboost_usage():
    """sample() then one seed per tree, as NGBoost.partial_fit draws them."""
    rs = np.random.RandomState(7)
    mt = _core.MT19937(7)
    for _ in range(50):
        a = rs.choice(np.arange(300), 150, replace=False)
        b = np.asarray(mt.choice_no_replace(300, 150))
        np.testing.assert_array_equal(a, b)
        c = rs.choice(np.arange(13), 6, replace=False)
        d = np.asarray(mt.choice_no_replace(13, 6))
        np.testing.assert_array_equal(c, d)
        for _k in range(2):
            assert mt.randint(0, np.iinfo(np.int32).max) == int(rs.randint(np.iinfo(np.int32).max))
