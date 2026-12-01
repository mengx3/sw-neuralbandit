"""NeuralBandit1/2/3 (Allesiardo et al., 2014) and the sliding-window replay extension.

Agent interface (shared with the baselines):

    action, info = agent.act(x)          # x: context vector (never the label)
    agent.update(x, action, reward, info)  # only the chosen action's reward
    agent.diagnostics() -> dict of small arrays (traced by the runner)

Replay (the proposed extension, "SW-NeuralBandit"):
    After the usual online update on the current interaction, the interaction
    is appended to a FIFO buffer of capacity W (oldest record evicted), and
    ``batch`` records are drawn uniformly (with replacement) from the buffer and
    used for additional network updates. EXP3 is updated with the current real
    interaction only -- replayed rewards never touch EXP3.

    Importance weighting of replayed samples uses the propensities that were
    stored at logging time (``replay_importance="logged"``, default) or no
    weighting (``"none"``, ablation). capacity=None is full-history replay.

Propensity rule for the network update in NeuralBandit2 (``propensity``):
    "per_model"   : each committee member m uses its own P_m(k)  -- literal reading
                    of the paper (Eq. 1 applied inside every NeuralBandit1 model). DEFAULT.
    "conditional" : every model uses P_{m_t}(k), the probability under the drawn model.
    "marginal"    : every model uses sum_m P_model(m) P_m(k), the true logging
                    probability of the committee policy (unbiased IPS).
"""

from __future__ import annotations

import itertools

import numpy as np

from .exp3 import EXP3
from .networks import CommitteeNetworks
from .replay import ReplayBuffer
from .utils import argmax_random_tie, greedy_probs, importance_weight, sample_categorical


class _NeuralBase:
    """Shared plumbing: networks, importance weights and optional replay."""

    name = "neural"

    def __init__(
        self,
        n_features,
        n_actions,
        hidden_sizes,
        learning_rates,
        seed=None,
        gamma=0.005,
        importance="ips",
        iw_clip=None,
        bias=False,
        replay=None,
        horizon=None,
    ):
        self.rng = np.random.default_rng(seed)
        self.K = int(n_actions)
        self.d = int(n_features)
        self.gamma = float(gamma)
        self.importance = importance
        self.iw_clip = iw_clip
        self.nets = CommitteeNetworks(n_features, n_actions, hidden_sizes, learning_rates, self.rng, bias=bias)
        self.M = self.nets.M
        self.replay_cfg = None
        self.buffer = None
        if replay:
            cfg = {"capacity": None, "batch": 4, "every": 1, "importance": "logged", "include_current": True}
            cfg.update(replay)
            if cfg["importance"] not in ("logged", "none"):
                raise ValueError("replay.importance must be 'logged' or 'none'")
            self.replay_cfg = cfg
            self.buffer = ReplayBuffer(cfg["capacity"], self.M, self.rng)
            if cfg["capacity"] is None and horizon:
                self.buffer.reserve(int(horizon))
        self.t = 0
        self.n_replay_updates = 0

    def _step_scale(self, props) -> np.ndarray:
        return importance_weight(props, self.importance, self.iw_clip) * np.ones(self.M)

    def _learn(self, x, a, r, props, logging_prob):
        """Online update (+ replay). ``props``: (M,) propensities for IW."""
        cfg = self.replay_cfg
        if cfg is None or cfg["include_current"]:
            self.nets.update(x, a, r, self._step_scale(props))
        if cfg is None:
            return
        self.buffer.add(x, a, r, props, logging_prob)
        if self.t % cfg["every"] == 0:
            for i in self.buffer.sample_indices(cfg["batch"]):
                xj, aj, rj, pj = self.buffer.get(i)
                scale = self._step_scale(pj) if cfg["importance"] == "logged" else np.ones(self.M)
                self.nets.update(xj, aj, rj, scale)
                self.n_replay_updates += 1

    def memory_bytes(self) -> dict:
        return {
            "network_bytes": self.nets.nbytes,
            "buffer_bytes": self.buffer.nbytes if self.buffer is not None else 0,
            "n_parameters": self.nets.n_parameters,
        }

    def counters(self) -> dict:
        return {"network_updates": int(self.nets.n_updates), "replay_updates": int(self.n_replay_updates)}


class NeuralBandit1(_NeuralBase):
    """One MLP per action, constant epsilon-style exploration gamma."""

    name = "NeuralBandit1"

    def __init__(self, n_features, n_actions, hidden=25, lr=0.1, **kw):
        super().__init__(n_features, n_actions, [hidden], [lr], **kw)

    def act(self, x):
        y = self.nets.forward(x)[0]
        greedy = argmax_random_tie(y, self.rng)
        p = greedy_probs(greedy, self.K, self.gamma)
        a = sample_categorical(p, self.rng)
        return a, {"prob": p[a], "greedy": greedy}

    def update(self, x, a, r, info):
        self._learn(x, a, r, np.full(self.M, info["prob"]), info["prob"])
        self.t += 1

    def diagnostics(self):
        return {}


def committee_grid(hidden_grid, lr_grid):
    """Cartesian product (hidden, lr) -- paper: {1,5,25,50,100} x {0.01,0.1,1} = 15 models."""
    pairs = list(itertools.product(hidden_grid, lr_grid))
    return [h for h, _ in pairs], [l for _, l in pairs]


class NeuralBandit2(_NeuralBase):
    """Committee of NeuralBandit1 models; EXP3 picks one model for all actions."""

    name = "NeuralBandit2"

    def __init__(
        self,
        n_features,
        n_actions,
        hidden_grid=(1, 5, 25, 50, 100),
        lr_grid=(0.01, 0.1, 1.0),
        gamma_model=0.1,
        propensity="per_model",
        **kw,
    ):
        hs, lrs = committee_grid(hidden_grid, lr_grid)
        super().__init__(n_features, n_actions, hs, lrs, **kw)
        if propensity not in ("per_model", "conditional", "marginal"):
            raise ValueError(f"unknown propensity rule {propensity!r}")
        self.propensity = propensity
        self.exp3 = EXP3(self.M, gamma_model, self.rng)
        self.model_labels = [f"h={h},lr={l}" for h, l in zip(hs, lrs)]
        self._last_pmodel = self.exp3.probs()[0]

    def act(self, x):
        Y = self.nets.forward(x)
        greedy = (Y + 1e-12 * self.rng.random(Y.shape)).argmax(axis=1)
        arms, pm = self.exp3.sample()
        m = int(arms[0])
        p_model = pm[0]
        a = sample_categorical(greedy_probs(int(greedy[m]), self.K, self.gamma), self.rng)
        pm_a = self.gamma / self.K + (1.0 - self.gamma) * (greedy == a)
        marginal = float(p_model @ pm_a)
        self._last_pmodel = p_model
        return a, {"model": m, "p_model": p_model, "pm_a": pm_a, "prob": marginal, "cond": float(pm_a[m])}

    def _props(self, info):
        if self.propensity == "per_model":
            return info["pm_a"]
        if self.propensity == "conditional":
            return np.full(self.M, info["cond"])
        return np.full(self.M, info["prob"])

    def update(self, x, a, r, info):
        self._learn(x, a, r, self._props(info), info["prob"])
        m = info["model"]
        self.exp3.update(0, m, r, info["p_model"][m])
        self.t += 1

    def diagnostics(self):
        return {"p_model": self._last_pmodel.astype(np.float32)}


class NeuralBandit3(_NeuralBase):
    """One EXP3 per action: action k is scored by the model its EXP3 draws."""

    name = "NeuralBandit3"

    def __init__(
        self,
        n_features,
        n_actions,
        hidden_grid=(1, 5, 25, 50, 100),
        lr_grid=(0.01, 0.1, 1.0),
        gamma_model=0.1,
        propensity="policy",
        exp3_reward="accuracy",
        **kw,
    ):
        hs, lrs = committee_grid(hidden_grid, lr_grid)
        super().__init__(n_features, n_actions, hs, lrs, **kw)
        if propensity not in ("policy", "per_model"):
            raise ValueError("NeuralBandit3 propensity must be 'policy' or 'per_model'")
        if exp3_reward not in ("accuracy", "reward"):
            raise ValueError("exp3_reward must be 'accuracy' or 'reward'")
        self.propensity = propensity
        self.exp3_reward = exp3_reward
        self.exp3 = EXP3(self.M, gamma_model, self.rng, n_instances=self.K)
        self._last_p = self.exp3.probs()

    def act(self, x):
        Y = self.nets.forward(x)
        models, P = self.exp3.sample()
        scores = Y[models, np.arange(self.K)]
        greedy = argmax_random_tie(scores, self.rng)
        p = greedy_probs(greedy, self.K, self.gamma)
        a = sample_categorical(p, self.rng)
        info = {"models": models, "p_sel": P[np.arange(self.K), models], "prob": float(p[a]),
                "y_sel": float(scores[a])}
        if self.propensity == "per_model":
            g = Y.argmax(axis=1)
            info["pm_a"] = self.gamma / self.K + (1.0 - self.gamma) * (g == a)
        self._last_p = P
        return a, info

    def update(self, x, a, r, info):
        props = info["pm_a"] if self.propensity == "per_model" else np.full(self.M, info["prob"])
        self._learn(x, a, r, props, info["prob"])
        g = 1.0 - (info["y_sel"] - r) ** 2 if self.exp3_reward == "accuracy" else r
        self.exp3.update(a, int(info["models"][a]), g, float(info["p_sel"][a]))
        self.t += 1

    def diagnostics(self):
        return {"p_model_per_action": self._last_p.astype(np.float32)}
