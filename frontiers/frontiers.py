"""Frontier detection and candidate generation.

A frontier cell is a known-free cell with at least one unknown neighbour. Adjacent frontier
cells are grouped into clusters, and each cluster becomes one candidate target for the policy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .config import FREE, UNKNOWN, FrontierConfig

# 3x3 block of True: a cell plus its 8 neighbours (up, down, left, right and diagonals).
_BLOCK_3X3 = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class Candidate:
    """One action slot the policy can choose.

    The first three fields are required by the team contract; add more as you need them.
    """

    target_rc: tuple[int, int]  # (row, col) the robot will navigate to with A*
    path_distance: float  # A*-consistent distance from the robot: 1 straight, sqrt(2) diagonal
    estimated_gain: float  # unknown cells expected to be revealed at target_rc (known map only)
    cluster_size: int = 0  # number of frontier cells in the cluster this target represents


def find_frontier_cells(discovered_map: np.ndarray) -> np.ndarray:
    """Return all frontier cells as an (N, 2) int array of (row, col), in row-major order.

    A frontier cell is FREE and has at least one UNKNOWN cell in the 3x3 block around it
    (diagonals included). Cells outside the map do not count as unknown.
    """
    discovered_map = np.asarray(discovered_map)
    unknown = discovered_map == UNKNOWN
    # Mark every cell that has an UNKNOWN cell somewhere in its 3x3 block.
    near_unknown = ndimage.binary_dilation(unknown, structure=_BLOCK_3X3) # spreads True to a 3x3 block - all 3x3 tiles nearby will be considered near unknown
    frontier = (discovered_map == FREE) & near_unknown
    return np.argwhere(frontier)  # row-major order, shape (N, 2)


def cluster_frontiers(frontier_cells: np.ndarray, map_shape: tuple[int, int]) -> list[np.ndarray]:
    """Group adjacent frontier cells into clusters, each an (M, 2) array of (row, col).

    Hint: paint the cells into a boolean mask and use scipy.ndimage.label.
    The returned order must be deterministic for the same input.
    """
    raise NotImplementedError


def get_candidates(
    discovered_map: np.ndarray,
    robot_position: tuple[int, int],
    config: FrontierConfig,
) -> list[Candidate]:
    """Return at most config.K reachable candidates, in a fixed deterministic order.

    Slot i of the action space refers to the i-th returned candidate.
    Returns [] when no reachable frontier exists; the environment must then end or
    truncate the episode instead of calling the policy with an all-False mask.
    """
    frontier_cells = find_frontier_cells(discovered_map)
    if len(frontier_cells) == 0:
        return []

    clusters = [
        c for c in cluster_frontiers(frontier_cells, discovered_map.shape) if len(c) >= config.min_cluster_size
    ]

    candidates = []
    for cluster in clusters:
        target = _choose_target(cluster, discovered_map, robot_position)
        distance = _path_distance(discovered_map, robot_position, target)
        if distance is None:  # unreachable through known free cells
            continue
        gain = _estimate_gain(discovered_map, target, config.sensor_range)
        candidates.append(Candidate(target, distance, gain, len(cluster)))

    candidates.sort(key=_rank_key)
    return candidates[: config.K]  # TODO: document the rule when there are more than K frontiers


def path_length(cells: np.ndarray) -> float:
    """Length of a path of (row, col) cells, costing 1 per straight step and sqrt(2) per diagonal.

    This matches the step cost in cpp_grid_tools/src/a_star.cpp.
    """
    cells = np.asarray(cells)
    if len(cells) < 2:
        return 0.0
    steps = np.abs(np.diff(cells, axis=0))
    diagonal = np.count_nonzero((steps[:, 0] == 1) & (steps[:, 1] == 1))
    straight = len(steps) - diagonal
    return straight + diagonal * math.sqrt(2.0)


# ---------------------------------------------------------------------------
# Internals: fill these in.
# ---------------------------------------------------------------------------


def _choose_target(
    cluster: np.ndarray, discovered_map: np.ndarray, robot_position: tuple[int, int]
) -> tuple[int, int]:
    """Pick the cell of a cluster the robot navigates to (e.g. centroid snapped to the cluster)."""
    raise NotImplementedError


def _path_distance(
    discovered_map: np.ndarray, robot_position: tuple[int, int], target: tuple[int, int]
) -> float | None:
    """Distance through known free cells, or None if unreachable.

    Simple option: grid_tools.a_star.planPath + path_length (one A* call per candidate).
    Faster option: one Dijkstra distance map from the robot, reused for every candidate.
    Either way, unknown cells are not traversable and the diagonal rule must match A*.
    """
    raise NotImplementedError


def _estimate_gain(discovered_map: np.ndarray, target: tuple[int, int], sensor_range: int) -> float:
    """Expected newly revealed cells if the robot senses from `target`.

    Must use only the discovered map, never the ground truth.
    Simple option: count UNKNOWN cells within sensor_range of target.
    """
    raise NotImplementedError


def _rank_key(candidate: Candidate):
    """Deterministic ordering for slots. Ties must break on something stable such as target_rc."""
    return (candidate.path_distance, candidate.target_rc)

