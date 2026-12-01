"""Contextual-bandit stream built from a classification dataset.

* The dataset is shuffled once (seeded) and replayed in a loop, starting at a
  random position (paper: "10 runs with random starting positions").
* Reward is 1 iff the chosen action equals the (possibly drifted) class.
* Concept drift: every ``drift_period`` steps the class->action mapping is
  shifted circularly (1->2, 2->3, ..., 7->1), i.e. after s drifts the rewarded
  action for an example of class c is (c + s) mod K.
* The label is hidden: agents receive only the context and the reward of the
  action they chose.

Common random numbers: the stream depends only on ``seed``, so every method
run with the same seed sees exactly the same sequence of contexts and drifts.
"""

from __future__ import annotations

import numpy as np


class BanditStream:
    def __init__(self, X, y, n_actions=None, seed=0, drift_period=None, shuffle=True, random_start=True):
        self.X = X
        self.y = np.asarray(y, dtype=np.int64)
        self.N = len(self.y)
        self.K = int(n_actions if n_actions is not None else self.y.max() + 1)
        if self.y.min() < 0 or self.y.max() >= self.K:
            raise ValueError("labels must be in [0, K)")
        rng = np.random.default_rng(seed)
        self.order = rng.permutation(self.N) if shuffle else np.arange(self.N)
        self.start = int(rng.integers(self.N)) if random_start else 0
        self.drift_period = int(drift_period) if drift_period else None
        self.t = 0
        self._label = None

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    def shift_at(self, t: int) -> int:
        return (t // self.drift_period) if self.drift_period else 0

    def drift_points(self, horizon: int):
        """Time steps at which a drift takes effect (excluding t=0)."""
        if not self.drift_period:
            return []
        return list(range(self.drift_period, horizon, self.drift_period))

    def next_context(self) -> np.ndarray:
        idx = self.order[(self.start + self.t) % self.N]
        self._label = int((self.y[idx] + self.shift_at(self.t)) % self.K)
        return self.X[idx]

    def reward(self, action: int) -> float:
        if self._label is None:
            raise RuntimeError("call next_context() first")
        r = 1.0 if int(action) == self._label else 0.0
        self._label = None
        self.t += 1
        return r
