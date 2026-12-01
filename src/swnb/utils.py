"""Small numerical helpers shared across modules."""

from __future__ import annotations

import numpy as np


def sigmoid(z):
    """Numerically stable logistic function (no overflow warnings)."""
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def sample_categorical(p: np.ndarray, rng: np.random.Generator) -> int:
    """Draw one index from a probability vector ``p`` (need not be exactly normalised)."""
    c = np.cumsum(p)
    i = int(np.searchsorted(c, rng.random() * c[-1], side="right"))
    return min(i, len(p) - 1)


def argmax_random_tie(s: np.ndarray, rng: np.random.Generator, tol: float = 1e-12) -> int:
    """Argmax with uniformly random tie-breaking (used by deterministic baselines)."""
    m = s.max()
    cand = np.flatnonzero(s >= m - tol)
    if len(cand) == 1:
        return int(cand[0])
    return int(cand[rng.integers(len(cand))])


def sparse_view(x: np.ndarray):
    """Return (nonzero indices, float64 values) of a 1-D context vector.

    The Forest Cover contexts are binary with exactly 12 active entries out of
    94 (10 binned continuous + 1 wilderness + 1 soil), so every network/linear model works on the active coordinates only.
    This is an exact computation, not an approximation.
    """
    nz = np.flatnonzero(x)
    return nz, x[nz].astype(np.float64)


def greedy_probs(greedy: int, n_actions: int, gamma: float) -> np.ndarray:
    """P(k) = (1 - gamma) * 1[k == greedy] + gamma / K  (paper, NeuralBandit1)."""
    p = np.full(n_actions, gamma / n_actions)
    p[greedy] += 1.0 - gamma
    return p


def importance_weight(prob, mode: str = "ips", clip: float | None = None):
    """Importance weight applied to the backprop step.

    mode="ips"  : 1 / P(k)  (paper, Eq. 1)
    mode="none" : 1          (plain online regression; ablation)
    clip        : optional upper bound on the weight (not in the paper; default off)
    """
    prob = np.asarray(prob, dtype=np.float64)
    if mode == "none":
        w = np.ones_like(prob)
    elif mode == "ips":
        w = 1.0 / prob
    else:
        raise ValueError(f"unknown importance mode {mode!r}")
    if clip is not None:
        w = np.minimum(w, clip)
    return w
