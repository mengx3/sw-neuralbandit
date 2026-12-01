"""Forest Cover Type data: download, preprocessing (94 binary features), synthetic stand-in.

Paper preprocessing (Sec. 5): each of the 10 continuous variables is recoded
into 5 binary variables by equal-frequency binning; the categorical variables
(4 wilderness areas, 40 soil types) are already binary-coded. 10*5 + 44 = 94.

Binning (documented choice): bin edges are the 20/40/60/80% quantiles over the
whole dataset (``method="quantile"``); with tied values bins can be unequal but
there are always 5 columns. ``method="rank"`` breaks ties by row order to get
exactly equal-frequency bins.
"""

from __future__ import annotations

import gzip
import os
from pathlib import Path

import numpy as np

N_CONTINUOUS = 10
N_BINARY = 44
N_BINS = 5
N_FEATURES = N_CONTINUOUS * N_BINS + N_BINARY
N_CLASSES = 7

CONTINUOUS_NAMES = [
    "Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology", "Horizontal_Distance_To_Roadways",
    "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm", "Horizontal_Distance_To_Fire_Points",
]

UCI_URL = "https://archive.ics.uci.edu/static/public/31/covertype.zip"


def load_raw(raw_dir: str | os.PathLike = "data/raw"):
    """Return (features (N, 54) float64, labels (N,) int in 0..6).

    Looks for ``covtype.data.gz`` / ``covtype.data`` in raw_dir; otherwise
    falls back to ``sklearn.datasets.fetch_covtype`` (downloads ~11 MB).
    """
    raw_dir = Path(raw_dir)
    for name in ("covtype.data.gz", "covtype.data"):
        p = raw_dir / name
        if p.exists():
            opener = gzip.open if p.suffix == ".gz" else open
            with opener(p, "rt") as f:
                arr = np.loadtxt(f, delimiter=",", dtype=np.int64)
            return arr[:, :54].astype(np.float64), (arr[:, 54] - 1).astype(np.int64)
    from sklearn.datasets import fetch_covtype

    d = fetch_covtype(data_home=str(raw_dir / "sklearn"), download_if_missing=True)
    return np.asarray(d.data, dtype=np.float64), (np.asarray(d.target) - 1).astype(np.int64)


def equal_frequency_bins(col: np.ndarray, n_bins: int = N_BINS, method: str = "quantile") -> np.ndarray:
    """Bin index in [0, n_bins) for each value."""
    if method == "quantile":
        edges = np.quantile(col, np.linspace(0, 1, n_bins + 1)[1:-1])
        return np.searchsorted(edges, col, side="right").clip(0, n_bins - 1)
    if method == "rank":
        order = np.argsort(col, kind="stable")
        ranks = np.empty(len(col), dtype=np.int64)
        ranks[order] = np.arange(len(col))
        return (ranks * n_bins // len(col)).clip(0, n_bins - 1)
    raise ValueError(f"unknown binning method {method!r}")


def preprocess(features: np.ndarray, method: str = "quantile") -> np.ndarray:
    """(N, 54) raw covtype features -> (N, 94) uint8 binary contexts."""
    if features.shape[1] != N_CONTINUOUS + N_BINARY:
        raise ValueError(f"expected 54 raw columns, got {features.shape[1]}")
    n = features.shape[0]
    X = np.zeros((n, N_FEATURES), dtype=np.uint8)
    rows = np.arange(n)
    for j in range(N_CONTINUOUS):
        b = equal_frequency_bins(features[:, j], N_BINS, method)
        X[rows, j * N_BINS + b] = 1
    X[:, N_CONTINUOUS * N_BINS:] = (features[:, N_CONTINUOUS:] > 0).astype(np.uint8)
    return X


def save_processed(path, X, y, **meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=X.astype(np.uint8), y=y.astype(np.int8), **{k: np.asarray(v) for k, v in meta.items()})


def make_synthetic(n: int = 20000, seed: int = 0, n_hidden: int = 16, noise: float = 0.05):
    """Covtype-shaped synthetic data for tests and smoke runs (NOT for results).

    Contexts have the same structure as the real ones (10 one-hot groups of 5,
    one active wilderness bit of 4, one active soil bit of 40 -> 94 dims with
    exactly 12 active bits) and labels come from a random two-layer teacher
    network so the reward is non-linear in the context.
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n, N_FEATURES), dtype=np.uint8)
    rows = np.arange(n)
    for j in range(N_CONTINUOUS):
        X[rows, j * N_BINS + rng.integers(0, N_BINS, n)] = 1
    X[rows, 50 + rng.integers(0, 4, n)] = 1
    X[rows, 54 + rng.integers(0, 40, n)] = 1
    W1 = rng.normal(0, 1.0, (N_FEATURES, n_hidden))
    W2 = rng.normal(0, 1.0, (n_hidden, N_CLASSES))
    logits = np.tanh(X @ W1) @ W2
    y = logits.argmax(1)
    flip = rng.random(n) < noise
    y[flip] = rng.integers(0, N_CLASSES, flip.sum())
    return X, y.astype(np.int64)


def load_dataset(source: str = "covtype", path: str = "data/processed/covtype_94.npz", synthetic_n: int = 20000, seed: int = 0):
    """Load (X uint8 (N, 94), y int (N,)) for an experiment."""
    if source == "synthetic":
        return make_synthetic(synthetic_n, seed=seed)
    if source == "covtype":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found. Run `python scripts/prepare_data.py` first (see README)."
            )
        d = np.load(p)
        return d["X"], d["y"].astype(np.int64)
    raise ValueError(f"unknown data source {source!r}")
