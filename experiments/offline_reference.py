"""Estimate held-out random-forest accuracy for an optional regret reference.

The main tables use the published 93% reference. This experiment measures a separate reference on a held-out split.

python experiments/offline_reference.py                  # random forest on the 94 binary features
python experiments/offline_reference.py --features raw   # on the 54 raw features (usually higher)

Writes results/offline_reference.json; set metrics.reference_accuracy: auto in
configs/*.yaml to use it.
"""

import _common  # noqa: F401

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from swnb.data import load_dataset, load_raw

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--features", choices=["binary94", "raw"], default="binary94")
    p.add_argument("--n-estimators", type=int, default=100)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-jobs", type=int, default=-1)
    a = p.parse_args()

    if a.features == "raw":
        X, y = load_raw(_common.ROOT / "data/raw")
    else:
        X, y = load_dataset("covtype", str(_common.ROOT / "data/processed/covtype_94.npz"))
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=a.test_size, random_state=a.seed, stratify=y)
    clf = RandomForestClassifier(n_estimators=a.n_estimators, n_jobs=a.n_jobs, random_state=a.seed)
    t0 = time.time()
    clf.fit(Xtr, ytr)
    acc = float((clf.predict(Xte) == yte).mean())
    res = {"classifier": f"RandomForest(n_estimators={a.n_estimators})", "features": a.features,
           "test_size": a.test_size, "seed": a.seed, "test_accuracy": acc, "fit_sec": time.time() - t0}
    out = Path("results/offline_reference.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
