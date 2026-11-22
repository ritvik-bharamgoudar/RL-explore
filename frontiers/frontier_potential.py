"""Frontier potential used by the potential-based reward.

From the proposal: the maximum frontier utility, using normalised travel cost and estimated
information gain. The reward is area_gain + potential(next) - potential(current)
(or gamma * potential(next) - potential(current); that choice belongs to the reward code).
"""

from __future__ import annotations

import numpy as np

from .config import FrontierConfig
from .frontiers import Candidate, get_candidates


def frontier_potential(
    discovered_map: np.ndarray, robot_position: tuple[int, int], config: FrontierConfig
) -> float:
    """max over candidates of (gain_norm - potential_lambda * distance_norm); 0.0 if none.

    TODO: confirm the exact utility form against the proposal, and document what happens
    when there are no candidates (0.0 is a placeholder).
    """

    candidates : list[Candidate] = get_candidates(discovered_map, robot_position, config)
    if not candidates:
        return 0.0

    # candidate score = scaled gain - lamda * scaled distance
    candidate_value = [c.estimated_gain/config.gain_scale - config.potential_lambda * c.path_distance / config.distance_scale for c in candidates]

    return max(candidate_value)
