"""Fixed-capacity FIFO replay buffer of *bandit* interactions.

Each record is (context, chosen action, observed reward, propensities used for
importance weighting, marginal logging probability). The labels/rewards of
unchosen actions are never stored -- the buffer only sees what the learner saw.

capacity=None means "unbounded" (full-history replay control); storage then
grows geometrically. When the runner knows the horizon it pre-allocates.
"""

from __future__ import annotations

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int | None, n_models: int, rng: np.random.Generator, initial_size: int = 4096):
        if capacity is not None and capacity < 1:
            raise ValueError("capacity must be >= 1 or None")
        self.capacity = capacity
        self.n_models = int(n_models)
        self.rng = rng
        self._alloc = capacity if capacity is not None else initial_size
        self.X = None
        self.A = np.zeros(self._alloc, dtype=np.int16)
        self.R = np.zeros(self._alloc, dtype=np.float32)
        self.P = np.zeros((self._alloc, self.n_models), dtype=np.float32)
        self.PL = np.zeros(self._alloc, dtype=np.float32)
        self.T = np.zeros(self._alloc, dtype=np.int64)
        self.ptr = 0
        self.size = 0
        self.n_added = 0

    def _grow(self):
        new = self._alloc * 2
        self.X = np.concatenate([self.X, np.zeros((new - self._alloc, self.X.shape[1]), self.X.dtype)])
        for name in ("A", "R", "PL", "T"):
            arr = getattr(self, name)
            setattr(self, name, np.concatenate([arr, np.zeros(new - self._alloc, arr.dtype)]))
        self.P = np.concatenate([self.P, np.zeros((new - self._alloc, self.n_models), self.P.dtype)])
        self._alloc = new

    def add(self, x: np.ndarray, action: int, reward: float, propensities, logging_prob: float) -> None:
        if self.X is None:
            self.X = np.zeros((self._alloc, x.shape[0]), dtype=x.dtype)
        if self.capacity is None and self.size == self._alloc:
            self._grow()
        i = self.ptr
        self.X[i] = x
        self.A[i] = action
        self.R[i] = reward
        self.P[i] = propensities
        self.PL[i] = logging_prob
        self.T[i] = self.n_added
        self.n_added += 1
        if self.capacity is None:
            self.ptr += 1
            self.size += 1
        else:
            self.ptr = (self.ptr + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample_indices(self, n: int) -> np.ndarray:
        """Uniform sampling with replacement over the stored records."""
        if self.size == 0:
            return np.zeros(0, dtype=int)
        return self.rng.integers(0, self.size, size=n)

    def get(self, i: int):
        return self.X[i], int(self.A[i]), float(self.R[i]), self.P[i].astype(np.float64)

    def stored_times(self) -> np.ndarray:
        return np.sort(self.T[: self.size])

    def __len__(self) -> int:
        return self.size

    @property
    def nbytes(self) -> int:
        n = self.A.nbytes + self.R.nbytes + self.P.nbytes + self.PL.nbytes + self.T.nbytes
        if self.X is not None:
            n += self.X.nbytes
        return int(n)

    def reserve(self, n: int) -> None:
        """Pre-allocate room for n records (unbounded buffer only)."""
        if self.capacity is None and n > self._alloc:
            self._alloc_to(n)

    def _alloc_to(self, n: int):
        extra = n - self._alloc
        if self.X is not None:
            self.X = np.concatenate([self.X, np.zeros((extra, self.X.shape[1]), self.X.dtype)])
        for name in ("A", "R", "PL", "T"):
            arr = getattr(self, name)
            setattr(self, name, np.concatenate([arr, np.zeros(extra, arr.dtype)]))
        self.P = np.concatenate([self.P, np.zeros((extra, self.n_models), self.P.dtype)])
        self._alloc = n
