"""Frontier detection, RL observations, action masks and frontier potential.

Public interface:
    get_candidates(discovered_map, robot_position, config) -> list[Candidate]
    encode_observation(candidates, robot_state, config) -> np.ndarray
    build_action_mask(candidates, K) -> np.ndarray
    frontier_potential(discovered_map, robot_position, config) -> float
"""

from .action_masking import build_action_mask
from .config import FREE, UNKNOWN, WALL, FrontierConfig
from .frontier_potential import frontier_potential
from .frontiers import Candidate, cluster_frontiers, find_frontier_cells, get_candidates, path_length
from .observations import RobotState, encode_observation, known_fraction, observation_size

__all__ = [
    "Candidate",
    "FrontierConfig",
    "RobotState",
    "UNKNOWN",
    "FREE",
    "WALL",
    "build_action_mask",
    "cluster_frontiers",
    "encode_observation",
    "find_frontier_cells",
    "frontier_potential",
    "get_candidates",
    "known_fraction",
    "observation_size",
    "path_length",
]
