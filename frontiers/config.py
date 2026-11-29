"""Shared constants and settings for the frontier pipeline.

Map encoding and coordinates follow the team contract (work plan, section 6):
    int8 grid, -1 = unknown, 0 = free, 1 = occupied; cells are (row, col), zero-based.
"""

from __future__ import annotations

from dataclasses import dataclass

UNKNOWN = -1
FREE = 0
WALL = 1


@dataclass(frozen=True)
class FrontierConfig:
    # Action space: the policy picks one of K candidate slots.
    K: int = 20

    # Sensor range in cells. Must match the range the environment passes to senseCells,
    # since estimated_gain is "unknown cells the robot could reveal from the target".
    sensor_range: int = 10

    # Frontier clusters smaller than this are ignored (noise from sensor rays).
    min_cluster_size: int = 1

    # Normalisation scales for features. TODO: agree on these with the team; a natural
    # choice is the map diagonal for distances and the sensor disc area for gains.
    distance_scale: float = 150.0
    gain_scale: float = 314.0  # ~ pi * sensor_range**2
    cluster_size_scale: float = 50.0  # cluster size feature = min(cluster_size / this, 1)

    # Frontier potential: utility = gain_norm - potential_lambda * distance_norm.
    potential_lambda: float = 1.0

    # Feature layout. F must match the length of observations._candidate_features(),
    # and G the length of observations._global_features().
    F: int = 7 #Previously 8, but I removed utility
    G: int = 2  # 3 once budget_used is re-enabled in observations._global_features

    # Neighbourhoods: True = 3x3 block (diagonals included), False = cross (up, down, left, right).
    detect_by_block: bool = True  # find_frontier_cells: which cells count as touching unknown space
    cluster_by_block: bool = True  # cluster_frontiers: which frontier cells count as connected
