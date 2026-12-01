"""Load saved runs, aggregate across seeds, and write summary tables (CSV + LaTeX)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .metrics import cumulative_regret, moving_average


def load_runs(run_root: Path, methods: list[str]) -> dict:
    """{method: {"rewards": (S, T) uint8, "meta": [json...], "npz": [NpzFile...]}} for available runs."""
    out = {}
    for m in methods:
        d = Path(run_root) / m
        metas = sorted(d.glob("seed*.json"), key=lambda p: int(p.stem[4:])) if d.exists() else []
        if not metas:
            print(f"[analyze] no runs for {m} in {d}")
            continue
        rewards, meta, npz = [], [], []
        for jp in metas:
            z = np.load(jp.with_suffix(".npz"))
            rewards.append(z["rewards"])
            npz.append(z)
            meta.append(json.load(open(jp)))
        T = min(len(r) for r in rewards)
        out[m] = {"rewards": np.stack([r[:T] for r in rewards]), "meta": meta, "npz": npz}
    return out


def downsample_index(T: int, n_points: int) -> np.ndarray:
    if T <= n_points:
        return np.arange(T)
    return np.unique(np.linspace(0, T - 1, n_points).astype(int))


def curve_cum_regret(rewards: np.ndarray, reference: float = 1.0, n_points: int = 1500):
    idx = downsample_index(rewards.shape[1], n_points)
    cr = np.stack([cumulative_regret(r, reference)[idx] for r in rewards])
    return idx + 1, cr.mean(0), cr.std(0)


def curve_rolling(rewards: np.ndarray, window: int, n_points: int = 1500):
    ma = np.stack([moving_average(r, window) for r in rewards])
    t = np.arange(window, rewards.shape[1] + 1)
    idx = downsample_index(len(t), n_points)
    return t[idx], ma[:, idx].mean(0), ma[:, idx].std(0)


def _ms(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return float("nan"), float("nan")
    return float(a.mean()), float(a.std(ddof=0))


def summary_table(runs: dict, labels: dict) -> list[dict]:
    """One row per method, mean and std across seeds of every scalar metric."""
    rows = []
    for m, d in runs.items():
        S = [x["summary"] for x in d["meta"]]
        row = {"method": m, "label": labels.get(m, m), "n_seeds": len(S)}
        for key in ("avg_reward", "final_window_reward", "cum_regret_oracle", "cum_regret_reference",
                    "post_drift_reward_mean"):
            if key in S[0]:
                row[key] = _ms([s[key] for s in S])
        if "recovery_times" in S[0]:
            allrec = np.array([s["recovery_times"] for s in S], dtype=float)
            row["recovery_mean"] = _ms(allrec.ravel())
            row["recovered"] = f"{int(np.isfinite(allrec).sum())}/{allrec.size}"
            row["recovery_per_drift"] = [_ms(allrec[:, j]) for j in range(allrec.shape[1])]
        row["runtime_min"] = _ms([x["runtime_sec"] / 60 for x in d["meta"]])
        row["steps_per_sec"] = _ms([x["steps_per_sec"] for x in d["meta"]])
        row["peak_rss_mb"] = _ms([x["peak_rss_mb"] for x in d["meta"]])
        row["buffer_mb"] = _ms([x["memory"]["buffer_bytes"] / 2**20 for x in d["meta"]])
        upd = [x["counters"].get("network_updates", 0) / x["horizon"] for x in d["meta"]]
        row["updates_per_step"] = _ms(upd)
        rows.append(row)
    return rows


COLUMNS = [
    ("avg_reward", "Avg. reward", "{:.4f}"),
    ("final_window_reward", "Final-window reward", "{:.4f}"),
    ("cum_regret_oracle", "Cum. regret (oracle)", "{:,.0f}"),
    ("cum_regret_reference", "Cum. regret (ref.)", "{:,.0f}"),
    ("post_drift_reward_mean", "Post-drift reward", "{:.4f}"),
    ("recovery_mean", "Recovery (steps)", "{:,.0f}"),
    ("recovered", "Recovered", "{}"),
    ("updates_per_step", "Updates/step", "{:.2f}"),
    ("runtime_min", "Runtime (min)", "{:.1f}"),
    ("peak_rss_mb", "Peak RSS (MB)", "{:.0f}"),
    ("buffer_mb", "Buffer (MB)", "{:.2f}"),
]


def _fmt(v, fmt, latex=False):
    if isinstance(v, tuple):
        m, s = v
        if not np.isfinite(m):
            return "n/a"
        pm = r" $\pm$ " if latex else " ± "
        return fmt.format(m) + pm + fmt.format(s)
    return fmt.format(v)


def write_tables(rows: list[dict], out_stem: Path, caption: str = "") -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    cols = [c for c in COLUMNS if any(c[0] in r for r in rows)]
    with open(out_stem.with_suffix(".csv"), "w") as f:
        head = ["method", "label", "n_seeds"]
        for k, _, _ in cols:
            head += [f"{k}_mean", f"{k}_std"] if k != "recovered" else [k]
        f.write(",".join(head) + "\n")
        for r in rows:
            vals = [r["method"], f"\"{r['label']}\"", str(r["n_seeds"])]
            for k, _, _ in cols:
                v = r.get(k, (float("nan"), float("nan")))
                vals += [f"{v[0]:.6g}", f"{v[1]:.6g}"] if isinstance(v, tuple) else [str(v)]
            f.write(",".join(vals) + "\n")
    with open(out_stem.with_suffix(".md"), "w") as f:
        f.write("| Method | " + " | ".join(c[1] for c in cols) + " |\n")
        f.write("|---" * (len(cols) + 1) + "|\n")
        for r in rows:
            f.write(f"| {r['label']} | " + " | ".join(_fmt(r.get(k, (np.nan, np.nan)), fmt) for k, _, fmt in cols) + " |\n")
    with open(out_stem.with_suffix(".tex"), "w") as f:
        f.write("\\begin{table*}[t]\n\\centering\\small\n")
        if caption:
            f.write(f"\\caption{{{caption}}}\n")
        f.write(f"\\label{{tab:{out_stem.name}}}\n")
        f.write("\\begin{tabular}{l" + "r" * len(cols) + "}\n\\toprule\n")
        f.write("Method & " + " & ".join(c[1] for c in cols) + " \\\\\n\\midrule\n")
        for r in rows:
            cells = [_fmt(r.get(k, (np.nan, np.nan)), fmt, latex=True).replace(",", "{,}") for k, _, fmt in cols]
            f.write(_tex_escape(r["label"]) + " & " + " & ".join(cells) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


def _tex_escape(s: str) -> str:
    return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
