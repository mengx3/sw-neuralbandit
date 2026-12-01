"""EXP3 (Auer et al., 2002) in log space, batched over independent instances.

NeuralBandit2 uses one instance over the M models; NeuralBandit3 uses K
instances (one per action). Paper Eq. (2)-(3):

    P(m)   = (1 - g) * w_m / sum_i w_i + g / M
    w_m   <- w_m * exp( g * 1[m drawn] * reward / (P(m) * M) )

Weights are kept as log-weights so that millions of updates never overflow.
"""

from __future__ import annotations

import numpy as np


class EXP3:
    def __init__(self, n_arms: int, gamma: float, rng: np.random.Generator, n_instances: int = 1):
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        self.n = int(n_arms)
        self.B = int(n_instances)
        self.gamma = float(gamma)
        self.rng = rng
        self.log_w = np.zeros((self.B, self.n))

    def probs(self) -> np.ndarray:
        """Shape (B, n)."""
        z = self.log_w - self.log_w.max(axis=1, keepdims=True)
        w = np.exp(z)
        return (1.0 - self.gamma) * w / w.sum(axis=1, keepdims=True) + self.gamma / self.n

    def sample(self):
        """Draw one arm per instance. Returns (arms (B,), probs (B, n))."""
        p = self.probs()
        c = np.cumsum(p, axis=1)
        u = self.rng.random(self.B)[:, None] * c[:, -1:]
        arms = np.minimum((c <= u).sum(axis=1), self.n - 1)
        return arms, p

    def update(self, instance: int, arm: int, reward: float, prob_arm: float) -> None:
        self.log_w[instance, arm] += self.gamma * reward / (prob_arm * self.n)
