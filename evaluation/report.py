"""Tables and figures for the report, regenerated from an evaluation run's CSV files only.

    uv run python -m evaluation.report results/test

Reads   results/test/episodes.csv, records.csv (written by evaluation.evaluate)
Writes  results/test/summary.csv            full per-condition summary (all metrics, CIs)
        results/test/tables/*.md, *.csv     report tables, one per metric
        results/test/failure_reasons.csv    why episodes failed, per method and condition
        results/test/failure_cases.csv      worst failures, with seeds to replay them
        results/test/figures/*.png          figures, including failure-case maps
        results/test/report.md              all tables + the metric definitions
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .plots import (
    METHOD_LABELS,
    _conditions,
    _label,
    _methods,
    plot_coverage_curves,
    plot_failure_case,
    plot_generalization,
    plot_metric,
    plot_success_rate,
)
from .scenarios import Scenario
from .summary import failure_cases, failure_reasons, summarize

# (metric, title, number format, higher is better?)
TABLES = [
    ("coverage_auc", "Coverage-distance AUC", "{:.3f}", True),
    ("success_rate", "Success rate within the distance budget", "{:.0%}", True),
    ("distance_to_95", "Distance to 95% coverage (cells)", "{:,.0f}", False),
    ("coverage_at_budget", "Coverage at the distance budget", "{:.1%}", True),
    ("redundancy", "Redundancy (revisit distance / total distance)", "{:.2f}", False),
]

DEFINITIONS = """\
## Metric definitions

- **Coverage denominator.** Coverage = known-free cells / free cells of the ground-truth map
  (`info["coverage"]` from `IndoorEnv`). The task asks for coverage of the *reachable* free
  space: on every test map all free cells are 4-connected to the start cell, which is exactly
  what the shared A* can traverse (it forbids cutting corners), so the denominator equals the
  number of reachable free cells (checked with `metrics.all_free_reachable`).
- **Coverage curve.** One point per decision (cumulative distance, coverage), plus the start.
  Coverage is a step function between decisions: coverage gained along an A* path is counted
  when that decision ends.
- **Distance budget.** {budget}. Per condition: {budgets}.
- **Distance to 95% coverage.** Cumulative distance at the first decision with coverage >= 95%.
  Averaged over the episodes that reached 95% (the table notes "x% reached" when some did
  not); episodes run to the end, so this is known even beyond the budget.
- **Success.** 95% coverage reached within the distance budget.
- **Coverage-distance AUC.** Area under the coverage curve over **[0, distance budget]**,
  divided by the budget, so it lies in [0, 1]. The AUC horizon is the distance budget of the
  condition. After an episode ends, its final coverage is held until the horizon.
- **Redundancy.** Distance traveled through already-visited cells / total distance traveled.
- **Distances** are in cells: 1 per straight step, sqrt(2) per diagonal step.
- **Variability.** Maps are the unit of repetition ({maps} map seeds per condition). RL rewards
  are first averaged over their {train_seeds} training seeds on each map; mean and 95% CI
  (t-distribution) are over maps. "Seed std" is the std across training seeds of the
  per-seed means. Success rates have 95% Wilson intervals over all episodes.
- **Test conditions.** Training used 100x100 "mixed" maps; larger maps and the "doors" and
  "corridors" layouts are held out. Test map seeds start at 1,000,000 and never overlap with
  training (42, 123, 456, 789, 2026) or checkpoint-selection seeds (10,000-10,019).
"""


def _cell(row, metric, fmt) -> str:
    if metric == "success_rate":
        return f"{fmt.format(row['success_rate'])} [{fmt.format(row['success_ci_low'])}, " \
               f"{fmt.format(row['success_ci_high'])}]"
    mean, low, high = row[f"{metric}_mean"], row[f"{metric}_ci_low"], row[f"{metric}_ci_high"]
    if pd.isna(mean):
        return "–"
    text = fmt.format(mean)
    if pd.notna(low):
        text += f" [{fmt.format(low)}, {fmt.format(high)}]"
    if metric == "distance_to_95" and row["reached_rate"] < 1:
        text += f" ({row['reached_rate']:.0%} reached)"
    seed_std = row.get(f"{metric}_between_seed_std")
    if seed_std is not None and pd.notna(seed_std):
        text += f" ±{fmt.format(seed_std)} seed"
    return text


def metric_table(summary: pd.DataFrame, metric: str, fmt: str, higher_better: bool) -> pd.DataFrame:
    """Rows = conditions, columns = methods; cells 'mean [95% CI]'; best mean per row in bold."""
    methods = _methods(summary["method"])
    mean_col = "success_rate" if metric == "success_rate" else f"{metric}_mean"
    rows = []
    for rows_, cols_, layout in _conditions(summary):
        sub = summary[(summary["map_rows"] == rows_) & (summary["map_cols"] == cols_) & (summary["layout"] == layout)]
        sub = sub.set_index("method")
        means = sub[mean_col].dropna()
        best_value = (means.max() if higher_better else means.min()) if len(means) else None
        best = set(means.index[means == best_value]) if best_value is not None else set()  # ties: all bold
        row = {"condition": _label(rows_, cols_, layout)}
        for m in methods:
            if m not in sub.index:
                row[METHOD_LABELS.get(m, m)] = ""
                continue
            text = _cell(sub.loc[m], metric, fmt)
            row[METHOD_LABELS.get(m, m)] = f"**{text}**" if m in best else text
        rows.append(row)
    return pd.DataFrame(rows)


def _markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def build_report(run_dir: str | Path, failure_maps: int = 1) -> None:
    run = Path(run_dir)
    episodes = pd.read_csv(run / "episodes.csv")
    records = pd.read_csv(run / "records.csv")

    summary = summarize(episodes)
    summary.to_csv(run / "summary.csv", index=False)
    reasons = failure_reasons(episodes)
    reasons.to_csv(run / "failure_reasons.csv", index=False)
    worst = failure_cases(episodes, per_group=3)
    worst.to_csv(run / "failure_cases.csv", index=False)

    tables_dir = run / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    sections = []
    for metric, title, fmt, higher in TABLES:
        table = metric_table(summary, metric, fmt, higher)
        table.to_csv(tables_dir / f"{metric}.csv", index=False)
        md = f"### {title}\n\nMean [95% CI]; best per condition in bold" \
             f"{'; ±… seed = std across RL training seeds' if metric != 'success_rate' else ''}.\n\n" \
             + _markdown(table)
        (tables_dir / f"{metric}.md").write_text(md + "\n")
        sections.append(md)

    figures = run / "figures"
    plot_coverage_curves(records, episodes, figures / "coverage_curves.png")
    plot_success_rate(episodes, figures / "success_rate.png")
    for metric in ("coverage_auc", "distance_to_95", "redundancy"):
        plot_metric(episodes, metric, figures / f"{metric}.png")
    plot_generalization(episodes, "coverage_auc", figures / "generalization_auc.png")
    plot_generalization(episodes, "redundancy", figures / "generalization_redundancy.png")
    failure_figures = _plot_failures(records, worst, figures / "failures", failure_maps)

    budgets = episodes.groupby(["map_rows", "map_cols"])["distance_budget"].first()
    config = json.loads((run / "run_config.json").read_text()) if (run / "run_config.json").exists() else {}
    n_train = episodes.dropna(subset=["train_seed"]).groupby("method")["train_seed"].nunique()
    definitions = DEFINITIONS.format(
        budget=config.get("distance_budget", "see summary.csv"),
        budgets=", ".join(f"{r}x{c}: {b:,.0f} cells" for (r, c), b in budgets.items()),
        maps=int(episodes.groupby("condition")["seed"].nunique().min()),
        train_seeds=int(n_train.max()) if len(n_train) else 0,
    )
    reasons_md = _markdown(reasons.rename(columns={"method": "method", "condition": "condition"}))
    report = [
        "# Evaluation results",
        f"Run: `{run}` — {len(episodes)} episodes, {episodes['method'].nunique()} methods, "
        f"{episodes['condition'].nunique()} conditions. Git commit: `{config.get('git_commit', '?')}`"
        f"{' (uncommitted changes)' if config.get('git_dirty') else ''}.",
        definitions,
        "## Results",
        *sections,
        "## Failure cases",
        "Why episodes did not succeed within the budget (counts per method and condition):\n\n" + reasons_md,
        "The worst failures (lowest coverage at the budget) per method and condition are in "
        "`failure_cases.csv`, with the training seed and map seed needed to replay them. Maps of "
        "the worst failure per method:\n\n" + "\n".join(f"![{p.stem}](figures/failures/{p.name})" for p in failure_figures),
        "## Figures",
        *(f"![{name}](figures/{name}.png)" for name in
          ("coverage_curves", "coverage_auc", "success_rate", "distance_to_95", "redundancy",
           "generalization_auc", "generalization_redundancy")),
    ]
    (run / "report.md").write_text("\n\n".join(report) + "\n")
    print(f"wrote summary, tables, failure cases, figures and report.md to {run}")


def _plot_failures(records, worst, folder: Path, per_method: int) -> list[Path]:
    """Replay the map of the worst failure per method and draw where its decisions ended."""
    paths = []
    worst_overall = worst.sort_values(["method", "coverage_at_budget"]).groupby("method").head(per_method)
    for _, case in worst_overall.iterrows():
        rows, cols = (int(v) for v in case["condition"].split()[0].split("x"))
        layout = case["condition"].split()[1]
        scenario = Scenario((rows, cols), layout, int(case["seed"]))
        env = scenario.make_env()
        env.reset(seed=scenario.seed, options=scenario.reset_options())
        same_seed = records["train_seed"].isna() if pd.isna(case["train_seed"]) \
            else records["train_seed"] == case["train_seed"]
        ep = records[(records["method"] == case["method"]) & same_seed & (records["seed"] == case["seed"])]
        seed_text = "" if pd.isna(case["train_seed"]) else f" (train seed {int(case['train_seed'])})"
        title = (f"{METHOD_LABELS.get(case['method'], case['method'])}{seed_text} · {case['condition']} · "
                 f"map {int(case['seed'])}\ncoverage at budget {case['coverage_at_budget']:.0%} · "
                 f"{case['failure_type']} · redundancy {case['redundancy']:.2f}")
        path = folder / f"{case['method']}_{int(case['seed'])}.png"
        plot_failure_case(env.grid, ep, path, title)
        env.close()
        paths.append(path)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", nargs="?", default="results/test")
    parser.add_argument("--failure-maps", type=int, default=1, help="failure-case maps per method")
    build_report(parser.parse_args(argv).run_dir, parser.parse_args(argv).failure_maps)


if __name__ == "__main__":
    main()
