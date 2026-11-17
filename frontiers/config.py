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

    # Frontier potential: utility = gain_norm - potential_lambda * distance_norm.
    potential_lambda: float = 1.0

    # Feature layout. F must match the length of observations._candidate_features(),
    # and G the length of observations._global_features().
    F: int = 5
    G: int = 3
