"""Exploration metrics for one episode, computed from the records of rollout.rollout().

Definitions (state these in the report):

Coverage
    info["coverage"] from IndoorEnv: known-free cells / free cells in the ground-truth map.
    The task asks for coverage of the *reachable* free space. On the generated maps every
    free cell is reachable from the start (checked on all 180 test scenarios), so the two
    are the same; all_free_reachable() checks this for any map.

Coverage curve
    One point per decision: (cumulative distance traveled, coverage) after that decision,
    plus the start point after reset. Between points coverage is a step function: it keeps
    the last recorded value until the next decision ends. Coverage gained partway along a
    long A* path is only counted when that decision ends, so distances are slightly
    pessimistic, but equally so for every method.

Distance to 95% coverage
    Cumulative distance at the first decision after which coverage >= 95%.
    NaN if the episode ended without reaching 95%.

Success within a distance budget
    Reached 95% coverage with distance_to_95 <= distance_budget.

Coverage-distance AUC
    Area under the coverage curve over [0, horizon], divided by horizon, so it lies in [0, 1].
    The horizon defaults to the distance budget. After the episode ends the final coverage
    is held until the horizon (the robot has stopped, nothing more is revealed). Higher is
    better: it rewards exploring a lot early, not just finishing.

Revisit / redundancy
    revisit_distance: distance traveled through cells the robot had already been in
    (cumulative, from the env). redundancy = revisit_distance / distance_traveled, in [0, 1].

All distances are in cell-traversal units: 1 per straight step, sqrt(2) per diagonal step.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .rollout import Episode

COVERAGE_THRESHOLD = 0.95
FREE = 0


def coverage_curve(episode: Episode) -> tuple[np.ndarray, np.ndarray]:
    """(distance, coverage) arrays, one point per record, starting at the reset state."""
    distance = np.array([r["distance_traveled"] for r in episode.records], dtype=float)
    coverage = np.array([r["coverage"] for r in episode.records], dtype=float)
    if len(distance) == 0:
        raise ValueError("episode has no records")
    if np.any(np.diff(distance) < 0):
        raise ValueError("distance_traveled must be cumulative (non-decreasing)")
    return distance, coverage


def distance_to_coverage(episode: Episode, threshold: float = COVERAGE_THRESHOLD) -> float:
    """Distance at the first decision with coverage >= threshold; NaN if never reached."""
    distance, coverage = coverage_curve(episode)
    reached = np.flatnonzero(coverage >= threshold)
    return float(distance[reached[0]]) if len(reached) else float("nan")


def success_within_budget(
    episode: Episode, distance_budget: float, threshold: float = COVERAGE_THRESHOLD
) -> bool:
    """True if coverage >= threshold was reached within distance_budget."""
    d = distance_to_coverage(episode, threshold)
    return bool(np.isfinite(d) and d <= distance_budget)


def coverage_at_distance(episode: Episode, distance: float) -> float:
    """Value of the coverage step function at a given distance traveled."""
    d, c = coverage_curve(episode)
    index = np.searchsorted(d, distance, side="right") - 1
    return float(c[max(index, 0)])


def coverage_auc(episode: Episode, horizon: float) -> float:
    """Normalized area under the coverage step function over [0, horizon]."""
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    d, c = coverage_curve(episode)
    # Point i holds from d[i] until d[i + 1]; the last point holds until the horizon.
    edges = np.minimum(np.append(d, horizon), horizon)
    return float(np.sum(c * np.diff(edges)) / horizon)


def revisit_distance(episode: Episode) -> float:
    return float(episode.records[-1]["revisit_distance"])


def redundancy(episode: Episode) -> float:
    """Fraction of the distance traveled that went through already-visited cells."""
    total = float(episode.records[-1]["distance_traveled"])
    return revisit_distance(episode) / total if total > 0 else 0.0


def episode_metrics(
    episode: Episode,
    distance_budget: float,
    threshold: float = COVERAGE_THRESHOLD,
    auc_horizon: float | None = None,
) -> dict:
    """All metrics for one episode. auc_horizon defaults to distance_budget."""
    horizon = distance_budget if auc_horizon is None else auc_horizon
    last = episode.records[-1]
    return {
        "seed": episode.seed,
        "end_reason": episode.end_reason,
        "decisions": int(last["decision"]),
        "final_coverage": float(last["coverage"]),
        "distance_traveled": float(last["distance_traveled"]),
        "distance_to_95": distance_to_coverage(episode, threshold),
        "success": success_within_budget(episode, distance_budget, threshold),
        "coverage_at_budget": coverage_at_distance(episode, distance_budget),
        "coverage_auc": coverage_auc(episode, horizon),
        "revisit_distance": revisit_distance(episode),
        "redundancy": redundancy(episode),
    }


def all_free_reachable(grid: np.ndarray, start_rc: tuple[int, int]) -> bool:
    """True if every free cell can be reached from start_rc, i.e. the env's coverage equals
    reachable-free-space coverage.

    4-connectivity matches the shared A*: it only allows a diagonal step when both cells
    beside it are free, so anything 8-connected-only is unreachable.
    """
    free = np.asarray(grid) == FREE
    labels, _ = ndimage.label(free)
    return bool(np.all(labels[free] == labels[tuple(start_rc)]))
