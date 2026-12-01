"""Make figures and tables from saved runs.

python experiments/analyze.py --scale fast --group reproduce
python experiments/analyze.py --scale fast --group compare
python experiments/analyze.py --scale fast --group ablation_window

Outputs: results/figures/<setting>_<scale>_<group>_*.{png,pdf}
         results/tables/<setting>_<scale>_<group>.{csv,md,tex}
"""

import _common  # noqa: F401

import argparse
import itertools
import re
from pathlib import Path

import numpy as np

from swnb import config as C
from swnb.analysis import curve_cum_regret, curve_rolling, load_runs, summary_table, write_tables
from swnb.plotting import line_figure, model_probability_figure, window_ablation_figure
from swnb.runner import reference_accuracy_from, run_dir


def analyze(setting, scale, group, methods, results_dir="results", n_points=1500):
    cfg = C.load_setting(setting, scale)
    mcfg = C.load_methods()
    runs = load_runs(run_dir(results_dir, setting, scale), methods)
    if not runs:
        print(f"[analyze] nothing to analyze for {setting}/{scale}/{group}")
        return
    labels = {m: C.method_spec(m, mcfg).get("label", m) for m in methods}
    tag = f"{setting}_{scale}_{group}"
    fig_dir = Path(results_dir) / "figures"
    tab_dir = Path(results_dir) / "tables"
    drift_points = next(iter(runs.values()))["meta"][0]["drift_points"]
    met = cfg.get("metrics", {})
    S = {m: len(d["meta"]) for m, d in runs.items()}
    seeds_note = f"mean ± std over {min(S.values())}–{max(S.values())} seeds" if len(set(S.values())) > 1 \
        else f"mean ± std over {next(iter(S.values()))} seeds"

    series = {m: curve_cum_regret(d["rewards"], 1.0, n_points) for m, d in runs.items()}
    line_figure(series, labels, fig_dir / f"{tag}_cum_regret", "iteration", "cumulative regret (oracle)",
                f"{setting.capitalize()}: cumulative regret ({seeds_note})", drift_points)

    ref = reference_accuracy_from(cfg, results_dir)
    if ref is not None:
        series = {m: curve_cum_regret(d["rewards"], ref, n_points) for m, d in runs.items()}
        line_figure(series, labels, fig_dir / f"{tag}_cum_regret_ref", "iteration",
                    f"cumulative regret vs. {ref:.0%} offline reference",
                    f"{setting.capitalize()}: regret vs. offline reference", drift_points)

    w = int(met.get("rolling_window", 10000))
    series = {m: curve_rolling(d["rewards"], w, n_points) for m, d in runs.items()}
    line_figure(series, labels, fig_dir / f"{tag}_rolling_reward", "iteration",
                f"rolling reward (window {w:,})", f"{setting.capitalize()}: rolling reward ({seeds_note})",
                drift_points, ylim=(0, 1))

    rows = summary_table(runs, labels)
    write_tables(rows, tab_dir / tag, caption=f"{setting} setting, {scale} scale ({seeds_note}).")
    print((tab_dir / f"{tag}.md").read_text())

    sw = [(m, C.method_spec(m, mcfg)) for m in runs if re.fullmatch(r"sw_nb2_w\d+", m)]
    if len(sw) >= 2:
        rowmap = {r["method"]: r for r in rows}
        metric_keys = [("final_window_reward", "final-window reward")]
        if drift_points:
            metric_keys = [("post_drift_reward_mean", "mean post-drift reward"),
                           ("recovery_mean", "recovery time (steps)")]
        for key, lab in metric_keys:
            pts = []
            for m, s in sorted(sw, key=lambda z: z[1]["replay"]["capacity"]):
                mu, sd = rowmap[m].get(key, (np.nan, np.nan))
                note = rowmap[m].get("recovered", "") if key == "recovery_mean" else ""
                pts.append({"W": s["replay"]["capacity"], "mean": mu, "std": sd, "note": note})
            base = {}
            for bm, blab in (("nb2", "NB2 (no replay)"), ("full_replay_nb2", "Full-history replay")):
                if bm in rowmap:
                    if key == "recovery_mean":
                        blab += f" (recovered {rowmap[bm].get('recovered', '?')})"
                    base[blab] = rowmap[bm].get(key, (np.nan, np.nan))
            window_ablation_figure(pts, base, fig_dir / f"{tag}_window_{key}", lab,
                                   f"{setting.capitalize()}: window-size ablation")

    for m, d in runs.items():
        z = d["npz"][0]
        if "trace_p_model" in z.files:
            spec = C.method_spec(m, mcfg)
            mlabels = [f"h={h}, λ={l}" for h, l in itertools.product(spec["hidden_grid"], spec["lr_grid"])]
            model_probability_figure(z["trace_t"], z["trace_p_model"], mlabels, fig_dir / f"{tag}_{m}_exp3",
                                     f"{labels[m]}: EXP3 model probabilities (seed {d['meta'][0]['seed']})",
                                     drift_points)
    print(f"[analyze] figures -> {fig_dir}, tables -> {tab_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--setting", nargs="+", default=["stationary", "nonstationary"])
    p.add_argument("--scale", default="fast")
    p.add_argument("--group", default="reproduce")
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--results-dir", default="results")
    a = p.parse_args()
    mcfg = C.load_methods()
    methods = a.methods or C.group_methods(a.group, mcfg)
    for s in a.setting:
        analyze(s, a.scale, a.group, methods, a.results_dir)
