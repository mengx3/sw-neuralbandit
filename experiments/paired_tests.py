"""Paired seed-level significance tests used in the paper (common random numbers).

For a given seed every method sees the same context stream and drift times, so
methods are compared with paired two-sided tests over seeds (paired t-test and
Wilcoxon signed-rank). Recovery time is also compared over paired drift events.

python experiments/paired_tests.py                      # full scale (paper)
python experiments/paired_tests.py --scale fast

Writes results/tables/paired_tests_<scale>.md
"""

import _common  # noqa: F401

import argparse
from pathlib import Path

import numpy as np
from scipy import stats

from swnb import config as C
from swnb.analysis import load_runs
from swnb.metrics import recovery_time
from swnb.runner import run_dir

PAIRS = [("sw_nb2_w500", "nb2"), ("sw_nb2_w1000", "nb2"), ("sw_nb2_w5000", "nb2"),
         ("full_replay_nb2", "nb2"), ("sw_nb2_w5000", "full_replay_nb2")]


def _test(b, a):
    d = b - a
    t = stats.ttest_rel(b, a).pvalue
    w = stats.wilcoxon(b, a).pvalue if np.any(d != 0) else float("nan")
    return d, t, w


def main(scale, results_dir):
    lines = [f"# Paired tests ({scale} scale)\n",
             "| Setting | Metric | Comparison | Mean diff | Positive | paired t p | Wilcoxon p |",
             "|---|---|---|---|---|---|---|"]
    for setting in ("stationary", "nonstationary"):
        cfg = C.load_setting(setting, scale)
        met = cfg["metrics"]
        names = sorted({m for p in PAIRS for m in p})
        runs = load_runs(run_dir(results_dir, setting, scale), names)
        if not runs:
            continue
        seeds = {m: [x["seed"] for x in d["meta"]] for m, d in runs.items()}
        for b, a in PAIRS:
            if a not in runs or b not in runs:
                continue
            assert seeds[a] == seeds[b], f"seed mismatch {a} {b}"
            ra, rb = runs[a]["rewards"].astype(float), runs[b]["rewards"].astype(float)
            d, t, w = _test(rb.mean(1), ra.mean(1))
            lines.append(f"| {setting} | avg reward (pp) | {b} - {a} | {100 * d.mean():+.2f} | "
                         f"{int((d > 0).sum())}/{len(d)} | {t:.2g} | {w:.2g} |")
            dps = runs[a]["meta"][0]["drift_points"]
            if not dps or (b, a) != ("sw_nb2_w5000", "nb2"):
                continue
            T = ra.shape[1]
            bounds = dps + [T]
            pw = met.get("post_drift_window", 50000)
            post = lambda R: np.array([[r[td:td + pw].mean() for td in dps] for r in R]).mean(1)
            d, t, w = _test(post(rb), post(ra))
            lines.append(f"| {setting} | post-drift reward (pp) | {b} - {a} | {100 * d.mean():+.2f} | "
                         f"{int((d > 0).sum())}/{len(d)} | {t:.2g} | {w:.2g} |")
            rec = lambda R: np.array([[recovery_time(r, td, bounds[i + 1], met["pre_window"],
                                                     met["recovery_roll_window"], met["recovery_threshold"],
                                                     met["recovery_sustain"]) for i, td in enumerate(dps)]
                                      for r in R]).ravel()
            xa, xb = rec(ra), rec(rb)
            ok = np.isfinite(xa) & np.isfinite(xb)
            d, t, w = _test(xb[ok], xa[ok])
            lines.append(f"| {setting} | recovery (steps, paired events) | {b} - {a} | {d.mean():+.0f} | "
                         f"{int((d < 0).sum())}/{len(d)} faster | {t:.2g} | {w:.2g} |")
    out = Path(results_dir) / "tables" / f"paired_tests_{scale}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scale", default="full")
    p.add_argument("--results-dir", default="results")
    a = p.parse_args()
    main(a.scale, a.results_dir)
