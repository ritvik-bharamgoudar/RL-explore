"""Figures for the report, built from episodes.csv and records.csv of an evaluation run.

    plot_coverage_curves   mean coverage vs distance per method, one panel per condition
    plot_metric            mean and 95% CI of an episode metric per method and condition
    plot_success_rate      success rate within the distance budget, with Wilson intervals
    plot_generalization    a metric vs map size, one panel per layout (does it hold on larger maps?)
    plot_failure_case      one episode's decision points over its ground-truth map

Variability follows summary.py: maps are the unit of repetition; RL methods are first
averaged over their training seeds on each map.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, works without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .summary import summarize

# Fixed color per method (color follows the method in every figure, never its rank).
METHOD_ORDER = ["closest", "gain_distance", "area", "area_distance", "potential"]
METHOD_LABELS = {
    "closest": "Closest frontier",
    "gain_distance": "Gain vs distance",
    "area": "RL: area",
    "area_distance": "RL: area - distance",
    "potential": "RL: potential",
}
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "D", "^", "v", "P", "X", "*"]  # second cue, so identity is not color-only
SEQUENTIAL = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"

METRIC_LABELS = {
    "coverage_auc": "Coverage-distance AUC (higher is better)",
    "coverage_at_budget": "Coverage at distance budget",
    "final_coverage": "Final coverage",
    "distance_to_95": "Distance to 95% coverage, cells (lower is better)",
    "distance_traveled": "Distance traveled, cells",
    "redundancy": "Redundancy: revisit / total distance (lower is better)",
    "decisions": "Decisions per episode",
}


def _methods(values) -> list[str]:
    present = list(dict.fromkeys(values))
    return [m for m in METHOD_ORDER if m in present] + sorted(m for m in present if m not in METHOD_ORDER)


def method_style(method: str) -> dict:
    extra = [m for m in sorted(METHOD_LABELS) if m not in METHOD_ORDER]
    slot = METHOD_ORDER.index(method) if method in METHOD_ORDER else len(METHOD_ORDER) + extra.index(method)
    if slot >= len(PALETTE):
        raise ValueError("more than 8 methods: split them over several figures")
    return {"color": PALETTE[slot], "marker": MARKERS[slot], "label": METHOD_LABELS.get(method, method)}


def _figure(nrows, ncols, width=3.4, height=2.8):
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, height * nrows), squeeze=False,
                             facecolor=SURFACE)
    for ax in axes.flat:
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
        ax.xaxis.label.set_color(TEXT_SECONDARY)
        ax.yaxis.label.set_color(TEXT_SECONDARY)
    return fig, axes


def _legend_and_save(fig, ax, out):
    handles, labels = ax.get_legend_handles_labels()
    fig.tight_layout()
    if len(handles) >= 2:
        fig.legend(handles, labels, loc="upper center", ncol=min(len(handles), 5), frameon=False,
                   fontsize=8, labelcolor=TEXT_SECONDARY, bbox_to_anchor=(0.5, 0.0))
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
        plt.close(fig)
    return fig


def _conditions(df) -> list[tuple]:
    keys = df[["map_rows", "map_cols", "layout"]].drop_duplicates()
    layout_rank = {"mixed": 0, "doors": 1, "corridors": 2}
    keys = keys.assign(_l=keys["layout"].map(layout_rank).fillna(9)).sort_values(["map_rows", "map_cols", "_l"])
    return [tuple(r) for r in keys[["map_rows", "map_cols", "layout"]].itertuples(index=False)]


def _label(rows, cols, layout) -> str:
    return f"{rows}x{cols} · {layout}"


# --------------------------------------------------------------------------- coverage curves


def _resample(ep: pd.DataFrame, grid: np.ndarray) -> np.ndarray:
    """One episode's coverage step function on a distance grid (final value held after the end)."""
    ep = ep.sort_values("decision")
    d, c = ep["distance_traveled"].to_numpy(), ep["coverage"].to_numpy()
    return c[np.clip(np.searchsorted(d, grid, side="right") - 1, 0, len(c) - 1)]


def plot_coverage_curves(records: pd.DataFrame, episodes: pd.DataFrame, out=None, points: int = 200):
    """Mean coverage vs distance with a 95% CI band, one panel per condition.

    Each panel's x-axis runs to that condition's distance budget (= the AUC horizon), so the
    area under each line is exactly the coverage AUC.
    """
    conditions = _conditions(episodes)
    ncols = 3
    fig, axes = _figure(int(np.ceil(len(conditions) / ncols)), ncols)
    for ax, (rows, cols, layout) in zip(axes.flat, conditions):
        cond = (records["map_rows"] == rows) & (records["map_cols"] == cols) & (records["layout"] == layout)
        sub = records[cond]
        budget = float(episodes.loc[(episodes["map_rows"] == rows) & (episodes["layout"] == layout)
                                    & (episodes["map_cols"] == cols), "distance_budget"].max())
        grid = np.linspace(0, budget, points)
        for method in _methods(sub["method"]):
            per_map = []
            for _, map_eps in sub[sub["method"] == method].groupby("seed"):
                # average the method's policies (RL training seeds) on this map
                per_map.append(np.mean([_resample(ep, grid) for _, ep in map_eps.groupby("train_seed", dropna=False)],
                                       axis=0))
            curves = np.array(per_map)
            mean = curves.mean(axis=0)
            style = method_style(method)
            if len(curves) > 1:
                half = stats.t.ppf(0.975, len(curves) - 1) * curves.std(axis=0, ddof=1) / np.sqrt(len(curves))
                ax.fill_between(grid, mean - half, mean + half, color=style["color"], alpha=0.15, linewidth=0)
            ax.plot(grid, mean, color=style["color"], linewidth=2, label=style["label"])
        ax.axhline(0.95, color=TEXT_SECONDARY, linewidth=0.8, linestyle=(0, (4, 3)))
        ax.set_xlim(0, budget)
        ax.set_ylim(0, 1.02)
        ax.set_title(_label(rows, cols, layout), fontsize=9, color=TEXT)
        ax.set_xlabel("Distance traveled (cells)")
        ax.set_ylabel("Coverage")
    for ax in list(axes.flat)[len(conditions):]:
        ax.set_visible(False)
    fig.suptitle("Coverage vs distance (mean over maps, 95% CI; dashed line = 95% coverage)",
                 color=TEXT, fontsize=10)
    return _legend_and_save(fig, axes.flat[0], out)


# --------------------------------------------------------------------------- per-condition metrics


def _point_range(ax, summary, mean_col, low_col, high_col):
    labels = [_label(*c) for c in _conditions(summary)]
    summary = summary.assign(label=[_label(r, c, l) for r, c, l in
                                    zip(summary["map_rows"], summary["map_cols"], summary["layout"])])
    methods = _methods(summary["method"])
    x = np.arange(len(labels))
    width = 0.75 / len(methods)
    for j, method in enumerate(methods):
        s = summary[summary["method"] == method].set_index("label").reindex(labels)
        style = method_style(method)
        xs = x - 0.375 + width * (j + 0.5)
        low = (s[mean_col] - s[low_col]).clip(lower=0).fillna(0)
        high = (s[high_col] - s[mean_col]).clip(lower=0).fillna(0)
        ax.errorbar(xs, s[mean_col], yerr=[low, high], fmt=style["marker"], color=style["color"],
                    markersize=6, elinewidth=1.5, capsize=0, label=style["label"],
                    markeredgecolor=SURFACE, markeredgewidth=1)
    ax.set_xticks(x, labels, rotation=30, ha="right")


def plot_metric(episodes: pd.DataFrame, metric: str = "coverage_auc", out=None):
    """Mean and 95% CI of one metric, per method (color) and condition (x)."""
    summary = summarize(episodes, metrics=(metric,))
    fig, axes = _figure(1, 1, width=max(5.0, 1.0 * summary["condition"].nunique() + 2), height=3.6)
    ax = axes[0, 0]
    _point_range(ax, summary, f"{metric}_mean", f"{metric}_ci_low", f"{metric}_ci_high")
    ax.set_ylabel(METRIC_LABELS.get(metric, metric), fontsize=8)
    if metric == "distance_to_95":
        ax.set_title("Mean over episodes that reached 95% coverage", fontsize=8, color=TEXT_SECONDARY)
    return _legend_and_save(fig, ax, out)


def plot_success_rate(episodes: pd.DataFrame, out=None):
    """Share of episodes reaching 95% coverage within the distance budget (95% Wilson CI)."""
    summary = summarize(episodes, metrics=())
    fig, axes = _figure(1, 1, width=max(5.0, 1.0 * summary["condition"].nunique() + 2), height=3.6)
    ax = axes[0, 0]
    _point_range(ax, summary, "success_rate", "success_ci_low", "success_ci_high")
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("Success rate within distance budget", fontsize=8)
    return _legend_and_save(fig, ax, out)


def plot_generalization(episodes: pd.DataFrame, metric: str = "coverage_auc", out=None):
    """A metric vs map size (x), one line per method, one panel per layout."""
    summary = summarize(episodes, metrics=(metric,))
    layouts = [l for l in ("mixed", "doors", "corridors") if l in set(summary["layout"])]
    fig, axes = _figure(1, len(layouts), width=3.4, height=3.0)
    for ax, layout in zip(axes.flat, layouts):
        sub = summary[summary["layout"] == layout]
        sizes = sorted(set(sub["map_rows"]))
        for method in _methods(sub["method"]):
            s = sub[sub["method"] == method].set_index("map_rows").reindex(sizes)
            style = method_style(method)
            ax.plot(sizes, s[f"{metric}_mean"], color=style["color"], linewidth=2, marker=style["marker"],
                    markersize=6, markeredgecolor=SURFACE, label=style["label"])
            ax.fill_between(sizes, s[f"{metric}_ci_low"], s[f"{metric}_ci_high"], color=style["color"],
                            alpha=0.12, linewidth=0)
        ax.set_xticks(sizes, [f"{s}x{s}" for s in sizes])
        ax.set_title(layout, fontsize=9, color=TEXT)
        ax.set_xlabel("Map size")
    axes.flat[0].set_ylabel(METRIC_LABELS.get(metric, metric), fontsize=8)
    fig.suptitle("Generalization to larger maps and unseen layouts (training: 100x100 mixed)",
                 color=TEXT, fontsize=10)
    return _legend_and_save(fig, axes.flat[0], out)


# --------------------------------------------------------------------------- failure cases


def _cell(text) -> tuple[int, int]:
    numbers = re.findall(r"-?\d+", str(text))  # handles "(12, 3)" and "(np.int64(12), np.int64(3))"
    return int(numbers[-2]), int(numbers[-1])


def plot_failure_case(ground_truth: np.ndarray, episode_records: pd.DataFrame, out=None, title: str = ""):
    """Where each decision of one episode ended, over the ground-truth map.

    Only decision-end positions are recorded (not the A* paths between them), so the points
    are not joined by lines; color runs light -> dark from the first to the last decision.
    """
    ep = episode_records.sort_values("decision")
    cells = np.array([_cell(v) for v in ep["robot_rc"]])
    fig, axes = _figure(1, 1, width=5.2, height=4.6)
    ax = axes[0, 0]
    ax.grid(False)
    ax.imshow(ground_truth == 0, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    order = matplotlib.colors.LinearSegmentedColormap.from_list("order", SEQUENTIAL)
    points = ax.scatter(cells[:, 1], cells[:, 0], c=ep["decision"], cmap=order, s=14,
                        edgecolors=SURFACE, linewidths=0.5, zorder=2)
    ax.scatter(cells[:1, 1], cells[:1, 0], s=80, marker="*", color=PALETTE[1], edgecolors=TEXT,
               linewidths=0.6, zorder=3, label="start")
    bar = fig.colorbar(points, ax=ax, fraction=0.04, pad=0.02)
    bar.set_label("Decision", color=TEXT_SECONDARY, fontsize=8)
    bar.ax.tick_params(labelsize=7, colors=TEXT_SECONDARY)
    bar.outline.set_visible(False)
    ax.legend(loc="upper right", fontsize=7, framealpha=0.9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8, color=TEXT)
    fig.tight_layout()
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
        plt.close(fig)
    return fig
