"""Fixed-size observation vector for Maskable PPO.

Layout: K slots of F candidate features, followed by G global features, as float32.
Empty slots are zero-padded; the action mask (action_masking.py) marks which slots are real.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import UNKNOWN, FrontierConfig
from .frontiers import Candidate


@dataclass(frozen=True)
class RobotState:
    """What the observation encoder may know about the robot. Never include ground truth."""

    position: tuple[int, int]  # (row, col)
    map_shape: tuple[int, int]  # (rows, cols)
    known_fraction: float = 0.0  # known cells / all cells of the discovered map; see known_fraction()
    # TODO: add budget_used (0 at start, 1 at the episode limit) once the team picks the limit
    # (distance travelled / distance_budget vs decisions / max_decisions) and its value.
    # budget_used: float = 0.0


def known_fraction(discovered_map: np.ndarray) -> float:
    """Fraction of cells that are no longer UNKNOWN. Uses only the discovered map, never ground truth."""
    discovered_map = np.asarray(discovered_map)
    return float(np.count_nonzero(discovered_map != UNKNOWN)) / discovered_map.size


def observation_size(config: FrontierConfig) -> int:
    return config.K * config.F + config.G


def encode_observation(
    candidates: list[Candidate], robot_state: RobotState, config: FrontierConfig
) -> np.ndarray:
    """Always returns shape (K * F + G,), dtype float32."""
    obs = np.zeros(observation_size(config), dtype=np.float32)

    for i, candidate in enumerate(candidates[: config.K]):
        features = _candidate_features(candidate, robot_state, config)
        assert len(features) == config.F, "update FrontierConfig.F to match _candidate_features"
        obs[i * config.F : (i + 1) * config.F] = features

    global_features = _global_features(candidates, robot_state, config)
    assert len(global_features) == config.G, "update FrontierConfig.G to match _global_features"
    obs[config.K * config.F :] = global_features
    return obs


def _candidate_features(candidate: Candidate, robot_state: RobotState, config: FrontierConfig) -> list[float]:
    """F normalised features for one candidate, each roughly in [0, 1] or [-1, 1].

    [slot is real, distance, gain, cluster size, direction row, direction col, detour, utility]
    """
    d_row = candidate.target_rc[0] - robot_state.position[0]
    d_col = candidate.target_rc[1] - robot_state.position[1]
    straight_line = math.hypot(d_row, d_col)

    #distance_norm = candidate.path_distance / config.distance_scale

    # Path distance relative to sensor range instead of fixed value
    distance_norm = math.log1p(
        candidate.path_distance / config.sensor_range
    )

    gain_norm = candidate.estimated_gain / config.gain_scale

    #Cluster size not capped at 1 anymore
    cluster_norm=cluster_norm = math.log1p(
        candidate.cluster_size
    ) / math.log1p(config.cluster_size_scale)
    #cluster_norm=min(candidate.cluster_size / config.cluster_size_scale, 1.0)

    # Unit vector towards the target, so it means the same on any map size; (0, 0) if the robot is on it.
    if straight_line > 0:
        direction = (d_row / straight_line, d_col / straight_line)
    else:
        direction = (0.0, 0.0)

    # 1 = straight route, near 0 = long way round walls. A* never beats the straight line, so <= 1.
    detour = straight_line / candidate.path_distance if candidate.path_distance > 0 else 1.0

    #Removed utility from candidate_features since distance_norm and gain_norm are already provided.
    #This makes the reward comparison more fair

    #gain_norm - config.potential_lambda * distance_norm,  # utility, same score as frontier_potential
    return [
        1.0,  # slot is real
        distance_norm,
        gain_norm,
        cluster_norm,
        direction[0],
        direction[1],
        detour,
    ]


def _global_features(candidates: list[Candidate], robot_state: RobotState, config: FrontierConfig) -> list[float]:
    """G features about the whole state: [known fraction, candidate count / K]."""
    return [
        robot_state.known_fraction,
        min(len(candidates), config.K) / config.K,
        # TODO: re-enable with RobotState.budget_used and set FrontierConfig.G = 3.
        # robot_state.budget_used,
    ]
