import numpy as np

from swnb.metrics import cumulative_regret, moving_average, recovery_time, summarize_run
from swnb.networks import CommitteeNetworks


def _net(bias=False, seed=0):
    return CommitteeNetworks(12, 3, [2, 5, 1], [0.1, 1.0, 0.5], np.random.default_rng(seed), bias=bias)


def test_forward_matches_independent_networks():
    net = _net(bias=True)
    x = (np.random.default_rng(1).random(12) < 0.5).astype(np.uint8)
    Y = net.forward(x)
    assert Y.shape == (3, 3)
    H = net.H
    for k in range(3):
        for m, (s, h) in enumerate(zip(net.starts, net.hidden_sizes)):
            cols = slice(k * H + s, k * H + s + h)
            hid = 1 / (1 + np.exp(-(x @ net.W1[:, cols] + net.b1[cols])))
            out = 1 / (1 + np.exp(-(hid @ net.W2[k, s:s + h] + net.b2[k, m])))
            assert np.isclose(Y[m, k], out)
        assert np.allclose(net.forward_action(x, k), Y[:, k])


def test_update_is_gradient_step_with_scaled_lr():
    for bias in (False, True):
        net = _net(bias=bias)
        x = (np.random.default_rng(2).random(12) < 0.5).astype(np.uint8)
        k, r = 1, 1.0
        _, gW1, gW2 = net.loss_and_grads(x, k, r)
        W1, W2 = net.W1.copy(), net.W2.copy()
        scale = np.array([2.0, 0.5, 0.0])
        net.update(x, k, r, scale)
        eta_u = (net.lrs * scale)[net.model_of_unit]
        H = net.H
        assert np.allclose(net.W1[:, k * H:(k + 1) * H], W1[:, k * H:(k + 1) * H] - gW1 * eta_u)
        assert np.allclose(net.W2[k], W2[k] - gW2 * eta_u)
        other = [j for j in range(3) if j != k]
        for j in other:
            assert np.array_equal(net.W2[j], W2[j])
            assert np.array_equal(net.W1[:, j * H:(j + 1) * H], W1[:, j * H:(j + 1) * H])


def test_finite_difference_gradient():
    net = _net()
    x = (np.random.default_rng(3).random(12) < 0.5).astype(np.uint8)
    k, r, eps = 2, 0.0, 1e-6
    _, gW1, gW2 = net.loss_and_grads(x, k, r)
    i = int(np.flatnonzero(x)[0])
    for unit in range(net.H):
        m = net.model_of_unit[unit]
        j = k * net.H + unit
        net.W1[i, j] += eps
        lp = net.loss_and_grads(x, k, r)[0][m]
        net.W1[i, j] -= 2 * eps
        lm = net.loss_and_grads(x, k, r)[0][m]
        net.W1[i, j] += eps
        assert np.isclose((lp - lm) / (2 * eps), gW1[i, unit], atol=1e-7)


def test_paper_init_and_parameter_count():
    net = CommitteeNetworks(94, 7, [25], [0.1], np.random.default_rng(0))
    assert np.abs(net.W1).max() < 0.5 and np.abs(net.W2).max() < 0.5
    assert net.n_parameters == 7 * (94 * 25 + 25)


def test_online_regression_learns():
    rng = np.random.default_rng(0)
    net = CommitteeNetworks(6, 1, [8], [0.5], rng)
    for _ in range(4000):
        x = np.zeros(6, dtype=np.uint8)
        x[rng.integers(6)] = 1
        net.update(x, 0, float(x[0] == 1), np.ones(1))
    e0 = np.eye(6, dtype=np.uint8)
    preds = np.array([net.forward(e0[i])[0, 0] for i in range(6)])
    assert preds[0] > 0.8 and preds[1:].max() < 0.2


def test_regret_and_moving_average():
    r = np.array([1, 0, 1, 1, 0])
    assert cumulative_regret(r).tolist() == [0, 1, 1, 1, 2]
    assert np.allclose(moving_average(r, 2), [0.5, 0.5, 1, 0.5])


def test_recovery_time_detects_sustained_recovery_and_non_recovery():
    r = np.r_[np.ones(1000), np.zeros(300), np.ones(1700)].astype(float)
    t = recovery_time(r, 1000, 3000, pre_window=500, roll_window=100, threshold=0.9, sustain=200)
    assert t == 390
    never = np.r_[np.ones(1000), np.zeros(2000)].astype(float)
    assert np.isnan(recovery_time(never, 1000, 3000, 500, 100, 0.9, 200))
    spike = np.r_[np.ones(1000), np.zeros(200), np.ones(150), np.zeros(1650)].astype(float)
    assert np.isnan(recovery_time(spike, 1000, 3000, 500, 100, 0.9, 200))


def test_summarize_run_with_drifts():
    rng = np.random.default_rng(0)
    r = (rng.random(3000) < 0.7).astype(float)
    s = summarize_run(r, [1000, 2000], {"final_window": 500, "pre_window": 200, "recovery_roll_window": 100,
                                       "recovery_sustain": 100, "post_drift_window": 300}, reference_accuracy=0.93)
    assert s["n_drifts"] == 2 and len(s["recovery_times"]) == 2 and len(s["segment_reward"]) == 3
    assert np.isclose(s["cum_regret_oracle"], 3000 - r.sum())
    assert np.isclose(s["cum_regret_reference"], 0.93 * 3000 - r.sum())
