import numpy as np
import pytest

from swnb.data import N_FEATURES, make_synthetic, preprocess
from swnb.environment import BanditStream


def _data(n=500):
    return make_synthetic(n, seed=3)


def test_reward_is_one_only_for_true_class():
    X, y = _data()
    env = BanditStream(X, y, 7, seed=0, shuffle=False, random_start=False)
    for t in range(50):
        env.next_context()
        label = int(y[t])
        env2 = BanditStream(X, y, 7, seed=0, shuffle=False, random_start=False)
        env2.t = t
        env2.next_context()
        assert env2.reward(label) == 1.0
        assert env.reward((label + 1) % 7) == 0.0


def test_circular_drift_mapping():
    X, y = _data()
    env = BanditStream(X, y, 7, seed=0, drift_period=100, shuffle=False, random_start=False)
    for t in range(350):
        env.next_context()
        expected = (int(y[t % len(y)]) + t // 100) % 7
        assert env._label == expected
        env.reward(0)
    assert env.drift_points(350) == [100, 200, 300]


def test_stream_loops_over_dataset_and_random_start():
    X, y = _data(50)
    env = BanditStream(X, y, 7, seed=1)
    ctx = []
    for _ in range(100):
        ctx.append(env.next_context().copy())
        env.reward(0)
    assert np.array_equal(ctx[0], ctx[50])
    starts = {BanditStream(X, y, 7, seed=s).start for s in range(20)}
    assert len(starts) > 1


def test_common_streams_same_seed():
    X, y = _data()
    a = BanditStream(X, y, 7, seed=5, drift_period=30)
    b = BanditStream(X, y, 7, seed=5, drift_period=30)
    for _ in range(100):
        assert np.array_equal(a.next_context(), b.next_context())
        assert a._label == b._label
        a.reward(0), b.reward(1)


def test_label_hidden_from_context_and_one_reward_per_context():
    X, y = _data()
    env = BanditStream(X, y, 7, seed=0)
    x = env.next_context()
    assert x.shape == (N_FEATURES,)
    env.reward(0)
    with pytest.raises(RuntimeError):
        env.reward(0)


def test_preprocess_shape_and_one_hot_groups():
    rng = np.random.default_rng(0)
    n = 2000
    cont = rng.normal(size=(n, 10)) * 100
    cont[:, 2] = rng.integers(0, 3, n)
    wild = np.eye(4)[rng.integers(0, 4, n)]
    soil = np.eye(40)[rng.integers(0, 40, n)]
    raw = np.hstack([cont, wild, soil])
    for method in ("quantile", "rank"):
        X = preprocess(raw, method)
        assert X.shape == (n, 94) and X.dtype == np.uint8
        groups = X[:, :50].reshape(n, 10, 5).sum(2)
        assert (groups == 1).all()
        assert (X.sum(1) == 12).all()
    Xr = preprocess(raw, "rank")
    occ = Xr[:, :5].mean(0)
    assert np.allclose(occ, 0.2, atol=1e-3)
