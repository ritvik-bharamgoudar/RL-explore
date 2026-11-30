"""Per-condition summaries with variability estimates, and failure cases.

Input: the episodes table from evaluate.evaluate() (or results/.../episodes.csv).
One condition = one map size + one layout; each condition has repeated map seeds.

Variability (state this in the report):
    - Maps are the unit of repetition. For RL methods, each map's value is first averaged
      over the training seeds, so the 5 models of one reward count as one method.
    - mean, std and the 95% confidence interval (t-distribution) are over those per-map values.
    - between_seed_std: std of the per-training-seed means, i.e. how much the result depends
      on which training run you picked. NaN for baselines (one policy).
    - success_rate has a 95% Wilson interval over all episodes.
    - distance_to_95 is averaged over the episodes that reached 95% only; reached_rate says how
      many did.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

GROUP = ["method", "map_rows", "map_cols", "layout"]
METRICS = (
    "coverage_auc",
    "coverage_at_budget",
    "final_coverage",
    "distance_to_95",
    "distance_traveled",
    "redundancy",
    "decisions",
)


def summarize(episodes: pd.DataFrame, metrics=METRICS, confidence: float = 0.95) -> pd.DataFrame:
    """One row per (method, condition)."""
    rows = []
    for key, group in episodes.groupby(GROUP, sort=True):
        row = dict(zip(GROUP, key))
        row["condition"] = group["condition"].iloc[0]
        row["episodes"] = len(group)
        row["maps"] = group["seed"].nunique()
        row["policies"] = max(group["train_seed"].nunique(), 1)

        successes = int(group["success"].sum())
        row["success_rate"] = successes / len(group)
        row["success_ci_low"], row["success_ci_high"] = wilson_interval(successes, len(group), confidence)
        row["reached_rate"] = float(group["distance_to_95"].notna().mean())

        for metric in metrics:
            per_map = group.groupby("seed")[metric].mean()  # averages training seeds; NaN-skipping
            mean, std, low, high = mean_std_ci(per_map.to_numpy(dtype=float), confidence)
            row[f"{metric}_mean"], row[f"{metric}_std"] = mean, std
            row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = low, high
            row[f"{metric}_between_seed_std"] = _between_seed_std(group, metric)
        rows.append(row)
    return pd.DataFrame(rows)


def mean_std_ci(values: np.ndarray, confidence: float = 0.95) -> tuple[float, float, float, float]:
    """Mean, sample std and t-based confidence interval of the finite values."""
    v = values[np.isfinite(values)]
    if len(v) == 0:
        return (np.nan,) * 4
    mean = float(v.mean())
    if len(v) == 1:
        return mean, np.nan, np.nan, np.nan
    std = float(v.std(ddof=1))
    half = float(stats.t.ppf(0.5 + confidence / 2, len(v) - 1) * std / np.sqrt(len(v)))
    return mean, std, mean - half, mean + half


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion; sensible even at 0% and 100%."""
    if n == 0:
        return np.nan, np.nan
    z = stats.norm.ppf(0.5 + confidence / 2)
    p = successes / n
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def _between_seed_std(group: pd.DataFrame, metric: str) -> float:
    per_seed = group.dropna(subset=["train_seed"]).groupby("train_seed")[metric].mean().dropna()
    return float(per_seed.std(ddof=1)) if len(per_seed) > 1 else np.nan


# --------------------------------------------------------------------------- failures


def failure_type(row) -> str:
    """Why an episode did not succeed within its budget."""
    if row["success"]:
        return "success"
    if pd.notna(row["distance_to_95"]):
        return "reached_95_after_budget"  # explored everything, but too slowly
    return {
        "no_candidates": "stuck_no_reachable_frontier",
        "truncated": "hit_max_steps",
        "max_decisions": "hit_max_decisions",
        "terminated": "stuck_no_reachable_frontier",  # env terminates when no candidates are left
    }.get(row["end_reason"], row["end_reason"])


def failure_reasons(episodes: pd.DataFrame) -> pd.DataFrame:
    """Count of each failure type per method and condition (successes included for scale)."""
    typed = episodes.assign(failure_type=episodes.apply(failure_type, axis=1))
    return (
        typed.groupby(["method", "condition", "failure_type"]).size().unstack(fill_value=0).reset_index()
    )


def failure_cases(episodes: pd.DataFrame, per_group: int = 3) -> pd.DataFrame:
    """The worst unsuccessful episodes per method and condition, lowest coverage at budget first.

    Each row has the method, training seed and map seed, so the episode can be replayed with
    rollout() to look at what went wrong.
    """
    typed = episodes.assign(failure_type=episodes.apply(failure_type, axis=1))
    failed = typed[typed["failure_type"] != "success"]
    columns = [
        "method", "train_seed", "condition", "seed", "failure_type", "end_reason",
        "coverage_at_budget", "final_coverage", "distance_to_95", "distance_budget",
        "distance_traveled", "decisions", "redundancy",
    ]
    return (
        failed.sort_values(["method", "condition", "coverage_at_budget", "seed"])
        .groupby(["method", "condition"], sort=True)
        .head(per_group)[columns]
        .reset_index(drop=True)
    )
