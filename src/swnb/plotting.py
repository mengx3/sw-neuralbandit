"""Paper figures (static PNG + PDF) with matplotlib.

Style: fixed categorical palette (color follows the method, not its rank),
2 px lines, recessive grid/axes, legend for >= 2 series plus direct end labels
for <= 4 series, a single y-axis per panel, line styles as secondary encoding
so identity never depends on color alone (print / colour-vision deficiency).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#8a8a8a"
TEXT = "#1f1f1f"
MUTED = "#5c5c5c"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

PREFERRED = {
    "nb2": 0, "sw_nb2_w500": 1, "sw_nb2_w1000": 2, "sw_nb2_w5000": 3, "full_replay_nb2": 4,
    "nb1": 5, "nb3": 6, "linucb": 7, "cts": 1, "banditron": 3,
    "sw_nb2_w100": 7, "sw_nb2_w2000": 5, "sw_nb2_w20000": 6,
    "nb1_paper": 1, "nb2_paper": 2, "nb3_paper": 3, "nb2_clip100": 4, "nb2_noiw": 7,
}
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1)), (0, (5, 3))]


def assign_colors(methods: list[str]) -> dict:
    used, out = set(), {}
    for m in methods:
        if m == "random":
            out[m] = NEUTRAL
            continue
        slot = PREFERRED.get(m)
        if slot is None or slot in used:
            free = [i for i in range(len(PALETTE)) if i not in used]
            slot = free[0] if free else None
        if slot is None:
            out[m] = NEUTRAL
        else:
            used.add(slot)
            out[m] = PALETTE[slot]
    return out


def _style(ax, xlabel, ylabel, title=None):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xlabel(xlabel, color=TEXT, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=9)
    if title:
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")


def _drifts(ax, drift_points):
    for i, d in enumerate(drift_points):
        ax.axvline(d, color=NEUTRAL, linewidth=1, linestyle=(0, (2, 2)), zorder=1)
        ax.annotate("drift" if i == 0 else "", (d, 1), xycoords=("data", "axes fraction"),
                    xytext=(3, -10), textcoords="offset points", fontsize=7, color=MUTED)


def _legend_and_labels(ax, handles, curves):
    if len(handles) >= 2:
        ax.legend(handles=handles, fontsize=7, frameon=False, loc="best")
    if 2 <= len(curves) <= 4:
        for (x, y, label) in curves:
            ax.annotate(label, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=7, color=TEXT, va="center")


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def line_figure(series: dict, labels: dict, path: Path, xlabel: str, ylabel: str, title: str,
                drift_points=(), ylim=None):
    """series: {method: (x, mean, std)} -> mean line with +/- 1 std band."""
    methods = list(series)
    colors = assign_colors(methods)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    handles, curves = [], []
    for i, m in enumerate(methods):
        x, mu, sd = series[m]
        (h,) = ax.plot(x, mu, color=colors[m], linewidth=2, linestyle=LINESTYLES[i % len(LINESTYLES)],
                       label=labels.get(m, m), zorder=3)
        ax.fill_between(x, mu - sd, mu + sd, color=colors[m], alpha=0.15, linewidth=0, zorder=2)
        handles.append(h)
        curves.append((x, mu, labels.get(m, m)))
    _drifts(ax, drift_points)
    if ylim:
        ax.set_ylim(*ylim)
    _style(ax, xlabel, ylabel, title)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    _legend_and_labels(ax, handles, curves if len(methods) <= 4 else [])
    _save(fig, path)


def window_ablation_figure(points: list[dict], baselines: dict, path: Path, metric_label: str, title: str):
    """points: [{"W": int, "mean": float, "std": float, "note": str}] for sliding windows.
    baselines: {"label": (mean, std)} drawn as horizontal reference lines (no replay / full history)."""
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    pts = [p for p in points if np.isfinite(p["mean"])]
    if pts:
        W = np.array([p["W"] for p in pts])
        mu = np.array([p["mean"] for p in pts])
        sd = np.array([p["std"] for p in pts])
        ax.errorbar(W, mu, yerr=sd, color=PALETTE[2], linewidth=2, marker="o", markersize=6,
                    capsize=3, label="SW-NB2 (window W)", zorder=3)
        for p in pts:
            if p.get("note"):
                ax.annotate(p["note"], (p["W"], p["mean"]), xytext=(7, -3), textcoords="offset points",
                            fontsize=7, color=MUTED, ha="left", va="top")
    for i, (lab, (m, s)) in enumerate(baselines.items()):
        if np.isfinite(m):
            ax.axhline(m, color=[PALETTE[0], PALETTE[4]][i % 2], linewidth=1.5,
                       linestyle=["--", "-."][i % 2], label=lab, zorder=2)
    missing = [p for p in points if not np.isfinite(p["mean"])]
    if missing:
        ax.annotate("not recovered: W=" + ", ".join(str(p["W"]) for p in missing), (0.02, 0.02),
                    xycoords="axes fraction", fontsize=7, color=MUTED)
    ax.set_xscale("log")
    _style(ax, "window capacity W (log scale)", metric_label, title)
    ax.legend(fontsize=7, frameon=False, loc="best")
    _save(fig, path)


def model_probability_figure(t, P, model_labels, path: Path, title: str, drift_points=()):
    """Heatmap of EXP3 model probabilities over time (one run). P: (n_trace, M)."""
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    im = ax.imshow(P.T, aspect="auto", origin="lower", cmap="Blues", vmin=0, vmax=1,
                   extent=[t[0], t[-1], -0.5, P.shape[1] - 0.5], interpolation="nearest")
    ax.set_yticks(range(len(model_labels)))
    ax.set_yticklabels(model_labels, fontsize=5)
    for d in drift_points:
        ax.axvline(d, color=TEXT, linewidth=1, linestyle=(0, (2, 2)))
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.ax.tick_params(labelsize=7, colors=MUTED)
    cb.set_label("EXP3 probability", fontsize=8, color=TEXT)
    _style(ax, "iteration", "committee member", title)
    ax.grid(False)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    _save(fig, path)
