"""Fixed-size observation vector for Maskable PPO.

Layout: K slots of F candidate features, followed by G global features, as float32.
Empty slots are zero-padded; the action mask (action_masking.py) marks which slots are real.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import FrontierConfig
from .frontiers import Candidate


@dataclass(frozen=True)
class RobotState:
    """What the observation encoder may know about the robot. Never include ground truth."""

    position: tuple[int, int]  # (row, col)
    map_shape: tuple[int, int]  # (rows, cols)
    coverage: float = 0.0  # fraction of known free space; TODO agree definition with the environment code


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
    """F normalised features for one candidate, ideally each in [0, 1] or [-1, 1].

    Suggested: [1.0 (slot is real), distance_norm, gain_norm, d_row_norm, d_col_norm].
    """
    raise NotImplementedError


def _global_features(candidates: list[Candidate], robot_state: RobotState, config: FrontierConfig) -> list[float]:
    """G features about the whole state.

    Suggested: [coverage, number of candidates / K, robot row / rows] or similar.
    """
    raise NotImplementedError
