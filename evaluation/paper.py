"""LaTeX tables, print-sized figures and number macros for the written report.

    uv run python -m evaluation.paper results/test report

Reads   <run_dir>/episodes.csv, records.csv (written by evaluation.evaluate)
Writes  <report_dir>/tables/results_by_size.tex   Table: all metrics per method and map size
        <report_dir>/tables/seed_variability.tex  Table: spread across RL training seeds
        <report_dir>/tables/numbers.tex           \\res{method}{size}{metric} macros used in the text
        <report_dir>/figures/eval_*.pdf           figures sized for an IEEE two-column page

Only conditions whose episodes are all finished are used, so the tables can be built while a
run is still going. \\evalstatus (in numbers.tex) prints a red note naming the missing
conditions, and is empty once the run is complete.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .plots import METHOD_LABELS, _cell, _methods, _resample, method_style
from .scenarios import TEST_LAYOUTS, TEST_MAP_SIZES, Scenario
from .summary import mean_std_ci, wilson_interval

# Short names for LaTeX macros (no underscores).
KEYS = {"closest": "cf", "gain_distance": "gd", "area": "area", "area_distance": "ad", "potential": "pot"}
TEX_LABELS = {
    "closest": "Closest frontier",
    "gain_distance": "Gain vs.\\ distance",
    "area": "RL: area",
    "area_distance": "RL: area $-$ distance",
    "potential": "RL: potential",
}
LAYOUTS = ("mixed", "doors", "corridors")
TEXT_WIDTH, COLUMN_WIDTH = 7.16, 3.5  # inches, IEEEtran conference
PRINT_STYLE = {
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
    "axes.edgecolor": "#8a8984", "axes.linewidth": 0.6, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
}


# --------------------------------------------------------------------------- data


def complete_conditions(episodes: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Keep conditions where every method has run on the same, full set of maps."""
    per_cond = episodes.groupby("condition").size()
    expected = per_cond.max()
    complete = per_cond.index[per_cond == expected]
    planned = {Scenario(size, layout, 0).condition for size in TEST_MAP_SIZES for layout in TEST_LAYOUTS}
    missing = sorted((planned | set(episodes["condition"])) - set(complete))
    return episodes[episodes["condition"].isin(complete)], missing


def per_map(episodes: pd.DataFrame, metric: str) -> pd.DataFrame:
    """One value per (method, map): RL training seeds averaged on each map (maps = unit)."""
    return (episodes.groupby(["method", "map_rows", "layout", "seed"])[metric].mean()
            .reset_index())


def by_size(episodes: pd.DataFrame) -> pd.DataFrame:
    """Every metric per method and map size, pooled over the layouts of that size."""
    rows = []
    for (method, size), group in episodes.groupby(["method", "map_rows"]):
        row = {"method": method, "size": int(size), "maps": group["seed"].nunique(),
               "layouts": group["layout"].nunique()}
        for metric in ("coverage_auc", "distance_to_95", "redundancy"):
            values = group.groupby("seed")[metric].mean().to_numpy(dtype=float)
            row[metric], _, row[f"{metric}_low"], row[f"{metric}_high"] = mean_std_ci(values)
            seeds = group.dropna(subset=["train_seed"]).groupby("train_seed")[metric].mean()
            row[f"{metric}_seed_std"] = float(seeds.std(ddof=1)) if len(seeds) > 1 else np.nan
            row[f"{metric}_seed_min"] = float(seeds.min()) if len(seeds) else np.nan
            row[f"{metric}_seed_max"] = float(seeds.max()) if len(seeds) else np.nan
        n, k = len(group), int(group["success"].sum())
        row["success"] = k / n
        row["success_low"], row["success_high"] = wilson_interval(k, n)
        row["reached"] = float(group["distance_to_95"].notna().mean())
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- tables


def _fmt_int(x) -> str:
    return "--" if pd.isna(x) else f"{x:,.0f}".replace(",", "{,}")


def results_table(table: pd.DataFrame) -> str:
    """Table: rows = methods, column groups = map sizes; best value per column in bold."""
    sizes = sorted(table["size"].unique())
    methods = _methods(table["method"])
    t = table.set_index(["method", "size"])
    cols = [("coverage_auc", True), ("success", True), ("distance_to_95", False), ("redundancy", False)]
    best = {}
    for size in sizes:
        for metric, higher in cols:
            values = t.xs(size, level="size")[metric]
            best[(size, metric)] = values.max() if higher else values.min()

    def cell(method, size, metric):
        r = t.loc[(method, size)]
        v = r[metric]
        if metric == "coverage_auc":
            text = f"{v:.3f}\\,$\\pm$\\,{(r['coverage_auc_high'] - v):.3f}" if pd.notna(r["coverage_auc_high"]) \
                else f"{v:.3f}"
        elif metric == "success":
            text = f"{100 * v:.0f}"
        elif metric == "distance_to_95":
            text = _fmt_int(v)
        else:
            text = f"{v:.2f}"
        is_best = pd.notna(v) and np.isclose(round(v, 3), round(best[(size, metric)], 3))
        return f"\\textbf{{{text}}}" if is_best else text

    spec = "l" + "".join("|cccc" for _ in sizes)
    lines = [
        "\\begin{tabular}{" + spec + "}",
        "\\hline",
        " & " + " & ".join(f"\\multicolumn{{4}}{{c{'|' if i < len(sizes) - 1 else ''}}}"
                           f"{{\\textbf{{{s}$\\times${s}}} (budget {_fmt_int(0.3 * s * s)})}}"
                           for i, s in enumerate(sizes)) + " \\\\",
        "\\textbf{Method}" + " & AUC$\\uparrow$ & Succ.\\,\\%$\\uparrow$ & $D_{95}\\downarrow$ & Red.$\\downarrow$"
        * len(sizes) + " \\\\",
        "\\hline",
    ]
    for i, method in enumerate(methods):
        if i == 2:
            lines.append("\\hline")
        lines.append(TEX_LABELS.get(method, method) + " & "
                     + " & ".join(cell(method, s, m) for s in sizes for m, _ in cols) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def seed_table(table: pd.DataFrame) -> str:
    """Table: coverage AUC across the 5 training seeds of each RL reward, per map size."""
    rl = table[table["coverage_auc_seed_std"].notna()]
    sizes = sorted(rl["size"].unique())
    t = rl.set_index(["method", "size"])
    lines = [
        "\\begin{tabular}{l" + "c" * len(sizes) + "}",
        "\\hline",
        "\\textbf{Reward} & " + " & ".join(f"\\textbf{{{s}$\\times${s}}}" for s in sizes) + " \\\\",
        "\\hline",
    ]
    for method in _methods(rl["method"]):
        cells = []
        for s in sizes:
            r = t.loc[(method, s)]
            cells.append(f"{r['coverage_auc_seed_std']:.3f} ({r['coverage_auc_seed_min']:.2f}--"
                         f"{r['coverage_auc_seed_max']:.2f})")
        lines.append(TEX_LABELS.get(method, method).replace("RL: ", "") + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def number_macros(table: pd.DataFrame, episodes: pd.DataFrame, missing: list[str]) -> str:
    r"""\res{gd}{100}{auc} etc., so numbers quoted in the text follow the data."""
    out = ["% Generated by evaluation/paper.py -- do not edit by hand.",
           "\\makeatletter",
           "\\newcommand{\\res}[3]{\\@ifundefined{res@#1@#2@#3}{\\textbf{??}}{\\@nameuse{res@#1@#2@#3}}}"]

    def define(name, value):
        out.append(f"\\@namedef{{res@{name}}}{{{value}}}")

    t = table.set_index(["method", "size"])
    for (method, size), r in t.iterrows():
        k = f"{KEYS.get(method, method)}@{size}"
        define(f"{k}@auc", f"{r['coverage_auc']:.3f}")
        define(f"{k}@auclow", f"{r['coverage_auc_low']:.3f}")
        define(f"{k}@auchigh", f"{r['coverage_auc_high']:.3f}")
        define(f"{k}@succ", f"{100 * r['success']:.0f}\\%")
        define(f"{k}@dnf", _fmt_int(r["distance_to_95"]))
        define(f"{k}@red", f"{r['redundancy']:.2f}")
        define(f"{k}@seedstd", f"{r['coverage_auc_seed_std']:.3f}" if pd.notna(r["coverage_auc_seed_std"]) else "--")
        if "gain_distance" in t.index.get_level_values(0):
            gd = t.loc[("gain_distance", size)]
            define(f"{k}@dnfratio", f"{r['distance_to_95'] / gd['distance_to_95']:.1f}")
            define(f"{k}@aucgap", f"{100 * (1 - r['coverage_auc'] / gd['coverage_auc']):.0f}\\%")

    # failure types (unsuccessful episodes that never reached 95% vs. reached it late)
    failed = episodes[~episodes["success"].astype(bool)]
    define("all@ep@failed", f"{len(failed):,}".replace(",", "{,}"))
    define("all@ep@failedlate", f"{int(failed['distance_to_95'].notna().sum()):,}".replace(",", "{,}"))
    define("all@ep@episodes", f"{len(episodes):,}".replace(",", "{,}"))
    define("all@ep@maps", str(episodes.groupby("condition")["seed"].nunique().min()))
    define("all@ep@conditions", str(episodes["condition"].nunique()))

    out.append("\\makeatother")
    if missing:
        note = ("\\textcolor{red}{\\textbf{[Preliminary: the evaluation run is still going. Tables, "
                "figures and numbers use the finished conditions only; missing: "
                + ", ".join(m.replace("x", "$\\times$", 1) for m in missing) + ".]}}")
    else:
        note = ""
    out.append(f"\\newcommand{{\\evalstatus}}{{{note}}}")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- figures


def _style_axes(ax):
    ax.set_axisbelow(True)
    ax.tick_params(length=2, colors="#3a3936")


def _legend(fig, ax, ncol=5, y=-0.02):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y),
               handlelength=1.6, columnspacing=1.2)


def fig_coverage_curves(records, episodes, out, layout="mixed", points=300):
    """Coverage vs distance on one layout at every map size (x-axis = AUC horizon)."""
    sizes = sorted(episodes.loc[episodes["layout"] == layout, "map_rows"].unique())
    with plt.rc_context(PRINT_STYLE):
        fig, axes = plt.subplots(1, len(sizes), figsize=(TEXT_WIDTH, 2.0), squeeze=False)
        for ax, size in zip(axes.flat, sizes):
            sub = records[(records["map_rows"] == size) & (records["layout"] == layout)]
            budget = float(episodes.loc[(episodes["map_rows"] == size), "distance_budget"].max())
            grid = np.linspace(0, budget, points)
            for method in _methods(sub["method"]):
                curves = np.array([
                    np.mean([_resample(ep, grid) for _, ep in m.groupby("train_seed", dropna=False)], axis=0)
                    for _, m in sub[sub["method"] == method].groupby("seed")
                ])
                style = method_style(method)
                mean = curves.mean(axis=0)
                if len(curves) > 1:
                    half = stats.t.ppf(0.975, len(curves) - 1) * curves.std(axis=0, ddof=1) / np.sqrt(len(curves))
                    ax.fill_between(grid, mean - half, mean + half, color=style["color"], alpha=0.18, lw=0)
                ax.plot(grid, mean, color=style["color"], lw=1.4, label=TEX_FREE_LABELS[method])
            ax.axhline(0.95, color="#52514e", lw=0.6, ls=(0, (4, 3)))
            ax.set_xlim(0, budget)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
            ax.set_ylim(0, 1.0)
            ax.set_title(f"{size}$\\times${size} {layout}" + (" (training)" if size == 100 and layout == "mixed" else ""))
            ax.set_xlabel("Distance traveled (cells)")
            _style_axes(ax)
        axes.flat[0].set_ylabel("Coverage")
        fig.tight_layout(w_pad=1.0)
        _legend(fig, axes.flat[0])
        _save(fig, out)


def fig_generalization(episodes, out):
    """Coverage AUC vs map size, one panel per layout (mean and 95% CI over maps)."""
    layouts = [l for l in LAYOUTS if l in set(episodes["layout"])]
    pm = per_map(episodes, "coverage_auc")
    with plt.rc_context(PRINT_STYLE):
        fig, axes = plt.subplots(1, len(layouts), figsize=(TEXT_WIDTH, 1.9), squeeze=False, sharey=True)
        for ax, layout in zip(axes.flat, layouts):
            sub = pm[pm["layout"] == layout]
            sizes = sorted(sub["map_rows"].unique())
            for method in _methods(sub["method"]):
                stats_ = [mean_std_ci(sub[(sub["method"] == method) & (sub["map_rows"] == s)]["coverage_auc"]
                                      .to_numpy(dtype=float)) for s in sizes]
                mean = np.array([s[0] for s in stats_])
                low = np.array([s[2] for s in stats_])
                high = np.array([s[3] for s in stats_])
                style = method_style(method)
                ax.errorbar(sizes, mean, yerr=[mean - low, high - mean], color=style["color"], marker=style["marker"],
                            ms=4, lw=1.2, elinewidth=0.8, capsize=0, markeredgecolor="white", markeredgewidth=0.5,
                            label=TEX_FREE_LABELS[method])
            ax.set_xticks(sizes, [f"{s}$\\times${s}" for s in sizes])
            ax.set_xlim(min(sizes) - 12, max(sizes) + 12)
            ax.set_title(layout + (" (training layout)" if layout == "mixed" else ""))
            ax.set_xlabel("Map size")
            _style_axes(ax)
        axes.flat[0].set_ylabel("Coverage AUC")
        fig.tight_layout(w_pad=1.0)
        _legend(fig, axes.flat[0])
        _save(fig, out)


def fig_trajectories(records, episodes, out, scenario: Scenario, methods=("closest", "area"), train_seed=None):
    """Targets chosen within the budget on one map, joined in order, for two methods."""
    env = scenario.make_env()
    env.reset(seed=scenario.seed, options=scenario.reset_options())
    grid = env.grid.copy()
    env.close()
    budget = 0.3 * scenario.map_size[0] * scenario.map_size[1]
    with plt.rc_context(PRINT_STYLE):
        fig, axes = plt.subplots(1, len(methods), figsize=(COLUMN_WIDTH, 1.95), squeeze=False)
        for ax, method in zip(axes.flat, methods):
            ep = records[(records["method"] == method) & (records["seed"] == scenario.seed)]
            if ep["train_seed"].notna().any():
                seed = train_seed if train_seed is not None else ep["train_seed"].min()
                ep = ep[ep["train_seed"] == seed]
            ep = ep.sort_values("decision")
            row = episodes[(episodes["method"] == method) & (episodes["seed"] == scenario.seed)
                           & ((episodes["train_seed"] == ep["train_seed"].iloc[0]) if ep["train_seed"].notna().any()
                              else episodes["train_seed"].isna())].iloc[0]
            within = ep[ep["distance_traveled"] <= budget]
            cells = np.array([_cell(v) for v in within["robot_rc"]])
            ax.imshow(grid == 0, cmap="gray", vmin=-0.25, vmax=1, interpolation="nearest")
            color = method_style(method)["color"]
            ax.plot(cells[:, 1], cells[:, 0], color=color, lw=0.5, alpha=0.8)
            ax.scatter(cells[:, 1], cells[:, 0], s=2.5, color=color, lw=0, zorder=2)
            ax.scatter(cells[:1, 1], cells[:1, 0], s=30, marker="*", color="#0b0b0b", zorder=3)
            ax.set_title(f"{TEX_FREE_LABELS[method]}\ncoverage {row['coverage_at_budget']:.0%}, "
                         f"red. {row['redundancy']:.2f}", fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_visible(False)
        fig.tight_layout(w_pad=0.5)
        _save(fig, out)


TEX_FREE_LABELS = {k: v.replace(" - ", " $-$ ") for k, v in METHOD_LABELS.items()}


def _save(fig, out):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------- main


def build_paper_assets(run_dir, report_dir, example_seed: int | None = None):
    run, report = Path(run_dir), Path(report_dir)
    all_episodes = pd.read_csv(run / "episodes.csv")
    records = pd.read_csv(run / "records.csv")
    episodes, missing = complete_conditions(all_episodes)
    records = records[records["condition"].isin(set(episodes["condition"]))]
    table = by_size(episodes)

    tables = report / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    (tables / "results_by_size.tex").write_text(results_table(table))
    (tables / "seed_variability.tex").write_text(seed_table(table))
    (tables / "numbers.tex").write_text(number_macros(table, episodes, missing))
    table.to_csv(tables / "results_by_size.csv", index=False)

    figures = report / "figures"
    fig_coverage_curves(records, episodes, figures / "eval_coverage_curves.pdf")
    fig_generalization(episodes, figures / "eval_generalization.pdf")
    seed = example_seed if example_seed is not None else int(
        episodes[(episodes["map_rows"] == 100) & (episodes["layout"] == "mixed")]["seed"].min())
    fig_trajectories(records, episodes, figures / "eval_trajectories.pdf", Scenario((100, 100), "mixed", seed))
    print(f"wrote tables and figures to {report}" + (f" (missing conditions: {', '.join(missing)})" if missing else ""))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", nargs="?", default="results/test")
    parser.add_argument("report_dir", nargs="?", default="report")
    parser.add_argument("--example-seed", type=int, help="map seed of the trajectory figure (100x100 mixed)")
    args = parser.parse_args(argv)
    build_paper_assets(args.run_dir, args.report_dir, args.example_seed)


if __name__ == "__main__":
    main()
