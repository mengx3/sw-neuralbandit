"""Evaluation metrics computed from per-step reward traces.

All functions take ``rewards`` as a 1-D array of 0/1 rewards for one run.

Cumulative regret (oracle): sum_t (1 - r_t). For this dataset the best possible
reward is 1 per interaction (the correct class is always available).
Cumulative regret (reference): sum_t (acc_ref - r_t) against an offline
classifier of accuracy acc_ref (the paper used a 93%-accurate classifier).

Adaptation speed (pre-registered rule, see configs):
    For a drift at t_d, the pre-drift level is the mean reward over
    [t_d - pre_window, t_d). Post-drift, a trailing moving average of width
    ``roll_window`` is computed on post-drift rewards only. The recovery time
    is the number of steps after t_d at which that moving average first reaches
    ``threshold * pre_level`` *and stays there* for ``sustain`` further steps,
    all before the next drift (or the end of the run). Otherwise the drift is
    reported as NOT recovered (NaN).
"""

from __future__ import annotations

import numpy as np


def cumulative_regret(rewards, reference: float = 1.0) -> np.ndarray:
    return np.cumsum(reference - np.asarray(rewards, dtype=np.float64))


def moving_average(x, window: int) -> np.ndarray:
    """Trailing moving average, 'valid' part only: out[i] = mean(x[i : i+window])."""
    x = np.asarray(x, dtype=np.float64)
    if window > len(x):
        return np.zeros(0)
    c = np.concatenate([[0.0], np.cumsum(x)])
    return (c[window:] - c[:-window]) / window


def rolling_reward(rewards, window: int, n_points: int | None = None):
    """(t_end, value) of the trailing moving average, optionally subsampled."""
    ma = moving_average(rewards, window)
    t = np.arange(window, len(rewards) + 1)
    if n_points and len(ma) > n_points:
        idx = np.linspace(0, len(ma) - 1, n_points).astype(int)
        return t[idx], ma[idx]
    return t, ma


def recovery_time(rewards, t_drift, t_next, pre_window=10000, roll_window=5000, threshold=0.9, sustain=10000):
    """Steps after t_drift until sustained recovery, or NaN if not recovered before t_next."""
    r = np.asarray(rewards, dtype=np.float64)
    pre = r[max(0, t_drift - pre_window): t_drift]
    if len(pre) == 0:
        return np.nan
    target = threshold * pre.mean()
    post = r[t_drift:t_next]
    ma = moving_average(post, roll_window)
    if len(ma) == 0:
        return np.nan
    ok = ma >= target
    need = sustain + 1
    if len(ok) < need:
        return np.nan
    c = np.concatenate([[0], np.cumsum(ok.astype(np.int64))])
    runs = c[need:] - c[:-need]
    hit = np.flatnonzero(runs == need)
    if len(hit) == 0:
        return np.nan
    return float(hit[0] + roll_window)


def post_drift_reward(rewards, t_drift, length):
    """Mean reward over the first ``length`` steps after a drift (threshold-free adaptation metric)."""
    r = np.asarray(rewards, dtype=np.float64)
    seg = r[t_drift: t_drift + length]
    return float(seg.mean()) if len(seg) else np.nan


def summarize_run(rewards, drift_points, cfg: dict, reference_accuracy: float | None = None) -> dict:
    """Scalar summary of one run. ``cfg`` = the ``metrics`` section of the config."""
    r = np.asarray(rewards, dtype=np.float64)
    T = len(r)
    fw = min(int(cfg.get("final_window", 100000)), T)
    out = {
        "horizon": T,
        "avg_reward": float(r.mean()),
        "final_window_reward": float(r[-fw:].mean()),
        "cum_regret_oracle": float(T - r.sum()),
    }
    if reference_accuracy is not None:
        out["cum_regret_reference"] = float(reference_accuracy * T - r.sum())
    bounds = [0] + list(drift_points) + [T]
    rec, post, pre_level = [], [], []
    for i, td in enumerate(drift_points):
        tn = bounds[i + 2]
        rec.append(recovery_time(r, td, tn, cfg.get("pre_window", 10000), cfg.get("recovery_roll_window", 5000),
                                 cfg.get("recovery_threshold", 0.9), cfg.get("recovery_sustain", 10000)))
        post.append(post_drift_reward(r, td, cfg.get("post_drift_window", 20000)))
        pre_level.append(float(r[max(0, td - cfg.get("pre_window", 10000)): td].mean()))
    if drift_points:
        rec_a = np.array(rec)
        out["recovery_times"] = rec
        out["recovery_mean"] = float(np.nanmean(rec_a)) if np.isfinite(rec_a).any() else float("nan")
        out["n_recovered"] = int(np.isfinite(rec_a).sum())
        out["n_drifts"] = len(drift_points)
        out["post_drift_reward"] = post
        out["post_drift_reward_mean"] = float(np.mean(post))
        out["pre_drift_reward"] = pre_level
        segs = [r[bounds[i]: bounds[i + 1]] for i in range(len(bounds) - 1)]
        out["segment_reward"] = [float(s.mean()) for s in segs]
    return out
