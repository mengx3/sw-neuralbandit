"""Download (if needed) and preprocess UCI Forest Cover Type into 94 binary features.

python scripts/prepare_data.py                     # uses data/raw/covtype.data.gz or sklearn download
python scripts/prepare_data.py --binning rank      # exact equal-frequency bins (ties broken by row order)

Manual download (if sklearn's download is blocked): get covtype.data.gz from
https://archive.ics.uci.edu/dataset/31/covertype and place it in data/raw/.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from swnb.data import CONTINUOUS_NAMES, N_BINS, N_FEATURES, load_raw, preprocess, save_processed  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", default=str(ROOT / "data/raw"))
    p.add_argument("--out", default=str(ROOT / "data/processed/covtype_94.npz"))
    p.add_argument("--binning", default="quantile", choices=["quantile", "rank"])
    a = p.parse_args()

    feats, y = load_raw(a.raw_dir)
    print(f"raw: {feats.shape[0]:,} examples x {feats.shape[1]} columns; classes {np.bincount(y).tolist()}")
    X = preprocess(feats, a.binning)
    assert X.shape[1] == N_FEATURES == 94
    occ = X[:, : 10 * N_BINS].mean(0).reshape(10, N_BINS)
    report = {"n_examples": int(X.shape[0]), "n_features": int(X.shape[1]), "binning": a.binning,
              "class_counts": np.bincount(y).tolist(),
              "active_per_row": sorted(set(X.sum(1).tolist())),
              "bin_occupancy": {n: [round(float(v), 4) for v in occ[i]] for i, n in enumerate(CONTINUOUS_NAMES)}}
    save_processed(a.out, X, y, binning=a.binning)
    Path(a.out).with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"saved {a.out}")
