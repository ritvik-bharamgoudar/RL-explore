from dataclasses import dataclass

import numpy as np


@dataclass
class Baseline:
    def baseline_action(self, candidates, frontier_mask) -> int:
        """Returns the index of the frontier in `candidates` chosen by a classical baseline.

        Args:
            candidates: ordered candidate list.
            frontier_mask: bool array that determines which candidates can be used.
        """
        mask = np.asarray(frontier_mask, dtype=bool)
        valid_candidates = [i for i in np.flatnonzero(mask) if i < len(candidates)]
        if not valid_candidates:
            raise ValueError(
                "no valid actions: the policy must not be called with an all-False mask"
            )

        scores = self._score(candidates, valid_candidates)
        best = int(np.argmax(scores))  # first maximum, so ties go to the lowest slot
        return int(valid_candidates[best])

    def _score(self, candidates, valid_candidates):
        """Returns the scores of the candidates. Higher is better."""
        pass


@dataclass
class ClosestFrontierBaseline(Baseline):
    """Nearest reachable frontier: argmin(path_distance)"""

    def _score(self, candidates, valid_candidates):
        return [-float(candidates[i].path_distance) for i in valid_candidates]


@dataclass
class GainDistanceBaseline(Baseline):
    """Information gain versus distance: argmax(gain * exp(-lambda * distance))"""

    gd_lambda: float = 0.05

    def _score(self, candidates, valid_candidates):
        return [
            float(candidates[i].estimated_gain)
            * np.exp(-self.gd_lambda * float(candidates[i].path_distance))
            for i in valid_candidates
        ]
