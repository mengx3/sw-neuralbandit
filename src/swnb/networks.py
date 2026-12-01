"""Reward networks: one single-hidden-layer sigmoid MLP per (model, action).

Paper (Sec. 3): each action k has its own MLP with C hidden sigmoid units,
quadratic error, N = dim(X)*C + C connections (no biases), weights initialised
uniformly in ]-0.5, 0.5[, trained online by backpropagation with step
lambda / P_t(k) on the played action only.

For speed the networks of all M committee members and all K actions are stored
in two dense arrays and evaluated with a handful of vectorised NumPy ops:

    W1 : (d, K*H)   input -> hidden, column block k*H:(k+1)*H belongs to action k;
                    inside a block the hidden units of model m occupy
                    starts[m]:starts[m]+h_m  (H = sum_m h_m)
    W2 : (K, H)     hidden -> output (one scalar output per (k, m))

This is mathematically identical to M*K independent networks.
"""

from __future__ import annotations

import numpy as np

from .utils import sigmoid, sparse_view


class CommitteeNetworks:
    def __init__(
        self,
        n_features: int,
        n_actions: int,
        hidden_sizes,
        learning_rates,
        rng: np.random.Generator,
        init_scale: float = 0.5,
        bias: bool = False,
    ):
        hidden_sizes = np.asarray(hidden_sizes, dtype=int)
        learning_rates = np.asarray(learning_rates, dtype=np.float64)
        if hidden_sizes.ndim != 1 or len(hidden_sizes) != len(learning_rates):
            raise ValueError("hidden_sizes and learning_rates must be 1-D and equal length")
        if (hidden_sizes < 1).any():
            raise ValueError("hidden sizes must be >= 1")
        self.d = int(n_features)
        self.K = int(n_actions)
        self.M = len(hidden_sizes)
        self.hidden_sizes = hidden_sizes
        self.lrs = learning_rates
        self.H = int(hidden_sizes.sum())
        self.starts = np.concatenate([[0], np.cumsum(hidden_sizes)[:-1]]).astype(int)
        self.model_of_unit = np.repeat(np.arange(self.M), hidden_sizes)
        self.bias = bool(bias)
        s = init_scale
        self.W1 = rng.uniform(-s, s, size=(self.d, self.K * self.H))
        self.W2 = rng.uniform(-s, s, size=(self.K, self.H))
        if self.bias:
            self.b1 = rng.uniform(-s, s, size=self.K * self.H)
            self.b2 = rng.uniform(-s, s, size=(self.K, self.M))
        else:
            self.b1 = np.zeros(self.K * self.H)
            self.b2 = np.zeros((self.K, self.M))
        self.n_updates = 0

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Predicted reward for every (model, action): array of shape (M, K)."""
        nz, xv = sparse_view(x)
        pre = xv @ self.W1[nz] + self.b1
        h = sigmoid(pre).reshape(self.K, self.H)
        out = np.add.reduceat(h * self.W2, self.starts, axis=1) + self.b2
        return sigmoid(out).T

    def forward_action(self, x: np.ndarray, k: int) -> np.ndarray:
        """Predictions of all M models for a single action k: shape (M,)."""
        nz, xv = sparse_view(x)
        sl = slice(k * self.H, (k + 1) * self.H)
        h = sigmoid(xv @ self.W1[nz, sl] + self.b1[sl])
        return sigmoid(np.add.reduceat(h * self.W2[k], self.starts) + self.b2[k])

    def update(self, x: np.ndarray, k: int, r: float, step_scale) -> np.ndarray:
        """One SGD step on 0.5*(y_hat - r)^2 for action k in every model.

        step_scale: shape (M,) multiplier of each model's learning rate
        (the importance weight 1/P(k) in the paper). A scale of 0 skips that model.
        Returns the pre-update predictions (M,).
        """
        nz, xv = sparse_view(x)
        H = self.H
        sl = slice(k * H, (k + 1) * H)
        W1k = self.W1[nz, sl]
        h = sigmoid(xv @ W1k + self.b1[sl])
        w2 = self.W2[k]
        o = sigmoid(np.add.reduceat(h * w2, self.starts) + self.b2[k])
        d_o = (o - r) * o * (1.0 - o)
        g_o = self.lrs * np.asarray(step_scale, dtype=np.float64) * d_o
        g_o_u = g_o[self.model_of_unit]
        d_h = g_o_u * w2 * h * (1.0 - h)
        self.W2[k] -= g_o_u * h
        if len(nz):
            self.W1[nz, sl] = W1k - np.outer(xv, d_h)
        if self.bias:
            self.b1[sl] -= d_h
            self.b2[k] -= g_o
        self.n_updates += 1
        return o

    def loss_and_grads(self, x: np.ndarray, k: int, r: float):
        """Reference (slow, dense) loss/gradients for gradient-check tests."""
        H = self.H
        sl = slice(k * H, (k + 1) * H)
        x = x.astype(np.float64)
        h = sigmoid(x @ self.W1[:, sl] + self.b1[sl])
        o = sigmoid(np.add.reduceat(h * self.W2[k], self.starts) + self.b2[k])
        loss = 0.5 * (o - r) ** 2
        d_o = (o - r) * o * (1 - o)
        d_o_u = d_o[self.model_of_unit]
        gW2 = d_o_u * h
        d_h = d_o_u * self.W2[k] * h * (1 - h)
        gW1 = np.outer(x, d_h)
        return loss, gW1, gW2

    @property
    def n_parameters(self) -> int:
        n = self.W1.size + self.W2.size
        if self.bias:
            n += self.b1.size + self.b2.size
        return int(n)

    @property
    def nbytes(self) -> int:
        return int(self.W1.nbytes + self.W2.nbytes + self.b1.nbytes + self.b2.nbytes)
