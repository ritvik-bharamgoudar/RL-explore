"""Frontier detection and candidate generation.

A frontier cell is a known-free cell with at least one unknown neighbour. Adjacent frontier
cells are grouped into clusters, and each cluster becomes one candidate target for the policy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import grid_tools
from grid_tools.a_star import planPath
from grid_tools._cpp_grid_tools import expectedGain
import numpy as np
from scipy import ndimage

from .config import FREE, UNKNOWN, FrontierConfig

# 3x3 block of True: a cell plus its 8 neighbours (up, down, left, right and diagonals).
_BLOCK_3X3 = np.ones((3, 3), dtype=bool)
_CROSS_3X3 = np.array([[False, True, False], [True, True, True], [False, True, False]], dtype=bool)


@dataclass(frozen=True)
class Candidate:
    """One action slot the policy can choose.

    The first three fields are required by the team contract; add more as you need them.
    """

    target_rc: tuple[int, int]  # (row, col) the robot will navigate to with A*
    path_distance: float  # A*-consistent distance from the robot: 1 straight, sqrt(2) diagonal
    estimated_gain: float  # unknown cells expected to be revealed at target_rc (known map only)
    cluster_size: int = 0  # number of frontier cells in the cluster this target represents


def find_frontier_cells(discovered_map: np.ndarray, config: FrontierConfig | None = None) -> np.ndarray:
    """Return all frontier cells as an (N, 2) int array of (row, col), in row-major order.

    A frontier cell is FREE and has at least one UNKNOWN neighbour. With config.detect_by_block
    (default) the neighbourhood is the 3x3 block around the cell, diagonals included; otherwise
    it is the cross of 4 cells directly above, below, left and right. Cells outside the map do
    not count as unknown.

    The robot moves in 8 directions, but A* forbids a diagonal step when either cell beside it
    is not free, so a cross can match how the robot squeezes past corners more closely.
    """
    if config is None:
        config = FrontierConfig()
    discovered_map = np.asarray(discovered_map)
    unknown = discovered_map == UNKNOWN

    neighbourhood = _BLOCK_3X3 if config.detect_by_block else _CROSS_3X3
    # Mark every cell that has an UNKNOWN cell in its neighbourhood.
    near_unknown = ndimage.binary_dilation(unknown, structure=neighbourhood)
    frontier = (discovered_map == FREE) & near_unknown
    return np.argwhere(frontier)  # row-major order, shape (N, 2)


def cluster_frontiers(
    frontier_cells: np.ndarray, map_shape: tuple[int, int], config: FrontierConfig | None = None
) -> list[np.ndarray]:
    """Group adjacent frontier cells into clusters, each an (M, 2) array of (row, col).

    With config.cluster_by_block (default) cells touching in the 3x3 block, diagonals included,
    are connected; otherwise only cells touching up, down, left or right.
    The returned order is deterministic for the same input.
    """
    if config is None:
        config = FrontierConfig()

    painted = np.zeros(map_shape, dtype=bool)
    painted[frontier_cells[:, 0], frontier_cells[:, 1]] = True # convert list of frontier cells into a bool mask for map

    connectivity = _BLOCK_3X3 if config.cluster_by_block else _CROSS_3X3
    clusters, _ = ndimage.label(painted, structure=connectivity)
    return [np.argwhere(clusters == i) for i in range(1, np.max(clusters) + 1)] # list of clusters, each cluster is an array of (row, col) coordinates

def get_candidates(
    discovered_map: np.ndarray,
    robot_position: tuple[int, int],
    config: FrontierConfig,
) -> list[Candidate]:
    """Return at most config.K reachable candidates, in a fixed deterministic order.

    Candidates are sorted by A* path distance, nearest first, with ties broken by target_rc
    (row-major). If there are more than config.K, only the nearest K are kept.
    Slot i of the action space refers to the i-th returned candidate.
    Returns [] when no reachable frontier exists; the environment must then end or
    truncate the episode instead of calling the policy with an all-False mask.
    """
    frontier_cells = find_frontier_cells(discovered_map, config)
    if len(frontier_cells) == 0:
        return []

    clusters = [
        c for c in cluster_frontiers(frontier_cells, discovered_map.shape, config) if len(c) >= config.min_cluster_size
    ]

    candidates = []
    for cluster in clusters:
        target = _choose_target(cluster, discovered_map, robot_position)
        if target is None:  # no cell of this cluster is reachable
            continue
        distance = _path_distance(discovered_map, robot_position, target)
        if distance is None:  # unreachable through known free cells
            continue
        gain = _estimate_gain(discovered_map, target, config.sensor_range)
        candidates.append(Candidate(target, distance, gain, len(cluster)))

    candidates.sort(key=_rank_key) # sort by closest path distance, then row-major order of target_rc
    return candidates[: config.K]  # more than K: keep the nearest K, drop the farthest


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




def _choose_target(
    cluster: np.ndarray, discovered_map: np.ndarray, robot_position: tuple[int, int]
) -> tuple[int, int] | None:
    """Pick the nearest reachable cell of a cluster for the robot to navigate to; None if none is reachable."""

    # min of _path_distance over the cluster, breaking ties by row-major order
    best_cell = None
    best_distance = math.inf
    for cell in cluster:
        distance = _path_distance(discovered_map, robot_position, tuple(cell))
        if distance is not None and (distance < best_distance or (distance == best_distance and tuple(cell) < best_cell)):
            best_cell = tuple(cell)
            best_distance = distance
    return best_cell


def _path_distance(
    discovered_map: np.ndarray, robot_position: tuple[int, int], target: tuple[int, int]
) -> float | None:
    """Distance through known free cells, or None if unreachable.

    Uses `cells, cost = grid_tools.a_star.planPath(...)`; cost is inf when unreachable.
    Unknown cells are not traversable: 1 per straight step, sqrt(2) per diagonal, and no
    diagonal step past a non-free cell beside it.
    """
    _, cost = planPath(discovered_map, robot_position, target)

    if math.isinf(cost):
        return None
    return cost



def _estimate_gain(discovered_map: np.ndarray, target: tuple[int, int], sensor_range: int) -> float:
    """Expected newly revealed cells if the robot senses from `target`.

    Must use only the discovered map, never the ground truth.
    Ready-made: grid_tools._cpp_grid_tools.expectedGain(discovered_map, row, col, sensor_range)
    traces sensor lines from the target, treats unknown cells as free and stops at known walls.
    """

    return grid_tools._cpp_grid_tools.expectedGain(discovered_map, target[0], target[1], sensor_range)



def _rank_key(candidate: Candidate):
    """Deterministic ordering for slots. Ties must break on something stable such as target_rc."""
    return (candidate.path_distance, candidate.target_rc)

