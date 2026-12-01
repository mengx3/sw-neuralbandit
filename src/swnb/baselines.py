"""Baselines from the original paper's comparison: LinUCB, CTS, Banditron, random.

The paper gives no hyperparameters for these baselines; defaults in
configs/methods.yaml are our choices and a small tuning group is provided.
All linear models are *disjoint* (one parameter vector per action) and exploit
the sparsity of the binary contexts exactly.
"""

from __future__ import annotations

import numpy as np

from .utils import argmax_random_tie, greedy_probs, sample_categorical, sparse_view


class RandomPolicy:
    name = "Random"

    def __init__(self, n_features, n_actions, seed=None, **_):
        self.K = n_actions
        self.rng = np.random.default_rng(seed)

    def act(self, x):
        return int(self.rng.integers(self.K)), {"prob": 1.0 / self.K}

    def update(self, x, a, r, info):
        pass

    def diagnostics(self):
        return {}

    def memory_bytes(self):
        return {"network_bytes": 0, "buffer_bytes": 0, "n_parameters": 0}

    def counters(self):
        return {}


class _LinearGaussian:
    """Per-action ridge regression with Sherman-Morrison inverse updates."""

    def __init__(self, n_features, n_actions, reg=1.0, seed=None):
        self.K, self.d = n_actions, n_features
        self.rng = np.random.default_rng(seed)
        self.A_inv = np.tile(np.eye(n_features) / reg, (n_actions, 1, 1))
        self.b = np.zeros((n_actions, n_features))
        self.theta = np.zeros((n_actions, n_features))

    def _mean_var(self, x):
        nz, xv = sparse_view(x)
        Ax = self.A_inv[:, :, nz] @ xv
        var = Ax[:, nz] @ xv
        mean = self.theta[:, nz] @ xv
        return mean, np.maximum(var, 0.0)

    def update(self, x, a, r, info):
        nz, xv = sparse_view(x)
        Ai = self.A_inv[a]
        Ax = Ai[:, nz] @ xv
        denom = 1.0 + Ax[nz] @ xv
        Ai -= np.outer(Ax, Ax) / denom
        self.b[a, nz] += r * xv
        self.theta[a] = Ai @ self.b[a]

    def diagnostics(self):
        return {}

    def memory_bytes(self):
        return {"network_bytes": int(self.A_inv.nbytes + self.b.nbytes + self.theta.nbytes),
                "buffer_bytes": 0, "n_parameters": int(self.A_inv.size + self.b.size)}

    def counters(self):
        return {}


class LinUCB(_LinearGaussian):
    """Disjoint LinUCB (Li et al., 2010)."""

    name = "LinUCB"

    def __init__(self, n_features, n_actions, alpha=0.5, reg=1.0, seed=None, **_):
        super().__init__(n_features, n_actions, reg, seed)
        self.alpha = float(alpha)

    def act(self, x):
        mean, var = self._mean_var(x)
        a = argmax_random_tie(mean + self.alpha * np.sqrt(var), self.rng)
        return a, {"prob": 1.0}


class ContextualThompson(_LinearGaussian):
    """Linear Thompson sampling / CTS (Agrawal & Goyal, 2013), disjoint arms.

    theta_k ~ N(mu_k, v^2 B_k^{-1}); only x^T theta_k is needed for the decision,
    and x^T theta_k ~ N(x^T mu_k, v^2 x^T B_k^{-1} x), which is sampled directly.
    """

    name = "CTS"

    def __init__(self, n_features, n_actions, v=0.25, reg=1.0, seed=None, **_):
        super().__init__(n_features, n_actions, reg, seed)
        self.v = float(v)

    def act(self, x):
        mean, var = self._mean_var(x)
        s = mean + self.v * np.sqrt(var) * self.rng.standard_normal(self.K)
        return int(np.argmax(s)), {"prob": float("nan")}


class Banditron:
    """Banditron (Kakade, Shalev-Shwartz & Tewari, 2008)."""

    name = "Banditron"

    def __init__(self, n_features, n_actions, gamma=0.05, seed=None, **_):
        self.K, self.d = n_actions, n_features
        self.gamma = float(gamma)
        self.rng = np.random.default_rng(seed)
        self.W = np.zeros((n_actions, n_features))

    def act(self, x):
        nz, xv = sparse_view(x)
        yhat = argmax_random_tie(self.W[:, nz] @ xv, self.rng)
        p = greedy_probs(yhat, self.K, self.gamma)
        a = sample_categorical(p, self.rng)
        return a, {"prob": float(p[a]), "greedy": yhat}

    def update(self, x, a, r, info):
        nz, xv = sparse_view(x)
        self.W[info["greedy"], nz] -= xv
        if r > 0:
            self.W[a, nz] += xv / info["prob"]

    def diagnostics(self):
        return {}

    def memory_bytes(self):
        return {"network_bytes": int(self.W.nbytes), "buffer_bytes": 0, "n_parameters": int(self.W.size)}

    def counters(self):
        return {}
