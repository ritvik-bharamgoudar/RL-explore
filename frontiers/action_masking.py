"""Valid-action mask for Maskable PPO: True where a slot holds a real candidate."""

from __future__ import annotations

import numpy as np

from .frontiers import Candidate


def build_action_mask(candidates: list[Candidate], K: int) -> np.ndarray:
    """Bool array of shape (K,). Slot i is valid iff candidates has an i-th entry.

    The caller must not query the policy when the mask is all False (no reachable frontiers).
    """
    mask = np.zeros(K, dtype=bool)
    mask[: min(len(candidates), K)] = True
    return mask
