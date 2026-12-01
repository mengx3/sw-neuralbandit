import numpy as np
import pytest

from swnb.neuralbandit import NeuralBandit2
from swnb.replay import ReplayBuffer


def _add(buf, t, d=5, M=3):
    x = np.zeros(d, dtype=np.uint8)
    x[t % d] = 1
    buf.add(x, t % 7, float(t % 2), np.full(M, 0.5), 0.25)


def test_fifo_eviction_keeps_most_recent():
    buf = ReplayBuffer(capacity=10, n_models=3, rng=np.random.default_rng(0))
    for t in range(37):
        _add(buf, t)
    assert len(buf) == 10
    assert buf.stored_times().tolist() == list(range(27, 37))


def test_capacity_one_and_invalid():
    buf = ReplayBuffer(1, 3, np.random.default_rng(0))
    for t in range(5):
        _add(buf, t)
    assert buf.stored_times().tolist() == [4]
    with pytest.raises(ValueError):
        ReplayBuffer(0, 3, np.random.default_rng(0))


def test_unbounded_buffer_grows_and_keeps_everything():
    buf = ReplayBuffer(None, 3, np.random.default_rng(0), initial_size=4)
    for t in range(100):
        _add(buf, t)
    assert len(buf) == 100
    assert buf.stored_times().tolist() == list(range(100))
    buf2 = ReplayBuffer(None, 3, np.random.default_rng(0))
    buf2.reserve(10000)
    for t in range(10):
        _add(buf2, t)
    assert buf2._alloc == 10000 and len(buf2) == 10


def test_sampling_only_from_stored_records():
    buf = ReplayBuffer(8, 3, np.random.default_rng(0))
    assert len(buf.sample_indices(4)) == 0
    for t in range(3):
        _add(buf, t)
    idx = buf.sample_indices(1000)
    assert idx.min() >= 0 and idx.max() < 3
    assert set(idx.tolist()) == {0, 1, 2}


def test_stored_fields_roundtrip():
    buf = ReplayBuffer(4, 2, np.random.default_rng(0))
    x = np.array([0, 1, 1, 0], dtype=np.uint8)
    buf.add(x, 3, 1.0, [0.1, 0.9], 0.42)
    xs, a, r, p = buf.get(0)
    assert np.array_equal(xs, x) and a == 3 and r == 1.0
    assert np.allclose(p, [0.1, 0.9]) and np.isclose(buf.PL[0], 0.42)
    assert buf.X.dtype == np.uint8


def test_agent_buffer_holds_only_chosen_action_feedback():
    rng = np.random.default_rng(1)
    agent = NeuralBandit2(20, 7, hidden_grid=[2], lr_grid=[0.1], seed=0, replay={"capacity": 5, "batch": 2})
    for t in range(12):
        x = (rng.random(20) < 0.3).astype(np.uint8)
        a, info = agent.act(x)
        agent.update(x, a, 1.0 if a == 0 else 0.0, info)
        assert agent.buffer.A[(agent.buffer.ptr - 1) % 5] == a
    assert len(agent.buffer) == 5
    assert agent.n_replay_updates == 24
    assert agent.nets.n_updates == 12 + 24
