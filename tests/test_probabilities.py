import numpy as np

from swnb.baselines import Banditron, ContextualThompson, LinUCB, RandomPolicy
from swnb.exp3 import EXP3
from swnb.neuralbandit import NeuralBandit1, NeuralBandit2, NeuralBandit3, committee_grid
from swnb.utils import greedy_probs, importance_weight

K, G = 7, 0.005


def _x(rng, d=30):
    return (rng.random(d) < 0.3).astype(np.uint8)


def test_greedy_probs():
    p = greedy_probs(3, K, G)
    assert np.isclose(p.sum(), 1)
    assert np.isclose(p[3], 1 - G + G / K) and np.isclose(p.min(), G / K)


def test_exp3_probs_and_update():
    e = EXP3(15, 0.1, np.random.default_rng(0), n_instances=3)
    p = e.probs()
    assert p.shape == (3, 15) and np.allclose(p.sum(1), 1) and np.allclose(p, 1 / 15)
    for _ in range(5000):
        e.update(0, 4, 1.0, e.probs()[0, 4])
    p = e.probs()
    assert np.allclose(p.sum(1), 1)
    assert p[0].min() >= 0.1 / 15 - 1e-12
    assert p[0].argmax() == 4 and np.isclose(p[0, 4], 0.9 + 0.1 / 15)
    assert np.allclose(p[1], 1 / 15)
    arms, _ = e.sample()
    assert arms.shape == (3,) and (arms >= 0).all() and (arms < 15).all()


def test_exp3_no_overflow_long_run():
    e = EXP3(3, 0.1, np.random.default_rng(0))
    for _ in range(200000):
        e.update(0, 0, 1.0, 1e-3)
    assert np.isfinite(e.probs()).all()


def test_committee_grid_matches_paper():
    hs, lrs = committee_grid([1, 5, 25, 50, 100], [0.01, 0.1, 1])
    assert len(hs) == 15 and set(hs) == {1, 5, 25, 50, 100} and set(lrs) == {0.01, 0.1, 1}


def test_nb1_logging_probability():
    rng = np.random.default_rng(0)
    ag = NeuralBandit1(30, K, hidden=4, lr=0.1, seed=0, gamma=G)
    for _ in range(200):
        x = _x(rng)
        a, info = ag.act(x)
        assert np.isclose(info["prob"], (1 - G + G / K) if a == info["greedy"] else G / K)
        ag.update(x, a, float(a == 1), info)


def test_nb2_propensities_consistent():
    rng = np.random.default_rng(0)
    ag = NeuralBandit2(30, K, hidden_grid=[2, 4], lr_grid=[0.1, 1.0], seed=0, gamma=G)
    for _ in range(300):
        x = _x(rng)
        a, info = ag.act(x)
        pm, pma = info["p_model"], info["pm_a"]
        assert np.isclose(pm.sum(), 1) and pma.shape == (4,)
        assert np.isin(np.round(pma, 12), np.round([G / K, 1 - G + G / K], 12)).all()
        assert np.isclose(info["prob"], pm @ pma)
        assert np.isclose(info["cond"], pma[info["model"]])
        assert G / K - 1e-12 <= info["prob"] <= 1
        ag.update(x, a, float(a == 2), info)


def test_nb2_marginal_matches_empirical_frequency():
    """Monte-Carlo check of the marginal action probability with frozen networks."""
    ag = NeuralBandit2(30, K, hidden_grid=[2, 4], lr_grid=[0.1, 1.0], seed=0, gamma=0.3)
    ag.exp3.log_w[0] = np.array([2.0, 0.0, -1.0, 0.5])
    x = _x(np.random.default_rng(5))
    counts = np.zeros(K)
    probs = {}
    for _ in range(40000):
        a, info = ag.act(x)
        counts[a] += 1
        probs[a] = info["prob"]
    for a, p in probs.items():
        assert abs(counts[a] / counts.sum() - p) < 0.01


def test_nb3_probabilities():
    rng = np.random.default_rng(0)
    ag = NeuralBandit3(30, K, hidden_grid=[2, 4], lr_grid=[0.1], seed=0, gamma=G)
    for _ in range(200):
        x = _x(rng)
        a, info = ag.act(x)
        assert info["models"].shape == (K,)
        assert np.isclose(info["prob"], 1 - G + G / K) or np.isclose(info["prob"], G / K)
        ag.update(x, a, float(a == 0), info)
    assert np.allclose(ag.exp3.probs().sum(1), 1)


def test_importance_weight_modes():
    assert np.isclose(importance_weight(0.01), 100)
    assert np.isclose(importance_weight(0.01, clip=10), 10)
    assert np.isclose(importance_weight(0.01, "none"), 1)


def test_baselines_run_and_learn_trivial_problem():
    rng = np.random.default_rng(0)
    for cls in (LinUCB, ContextualThompson, Banditron, RandomPolicy):
        ag = cls(10, 3, seed=0)
        rew = []
        for t in range(3000):
            c = int(rng.integers(3))
            x = np.zeros(10, dtype=np.uint8)
            x[c] = 1
            x[9] = 1
            a, info = ag.act(x)
            r = float(a == c)
            ag.update(x, a, r, info)
            rew.append(r)
        late = np.mean(rew[-1000:])
        if cls is RandomPolicy:
            assert 0.25 < late < 0.42
        else:
            assert late > 0.8, cls.__name__
