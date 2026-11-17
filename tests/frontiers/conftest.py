"""Fixtures for the frontier pipeline. Independent of the Gymnasium environment."""

import numpy as np
import pytest

from frontiers import FrontierConfig

_CHARS = {"?": -1, ".": 0, "#": 1}


def grid_from_ascii(art: str) -> np.ndarray:
    """'?' = unknown, '.' = free, '#' = wall. Rows separated by newlines."""
    rows = [line.strip() for line in art.strip().splitlines()]
    return np.array([[_CHARS[ch] for ch in row] for row in rows], dtype=np.int8)


@pytest.fixture
def config():
    return FrontierConfig(K=4, sensor_range=3, min_cluster_size=1)


@pytest.fixture
def tiny_map():
    """Robot at (2, 2). Two frontiers: one to the east (col 5), one to the south (row 5)."""
    grid = grid_from_ascii(
        """
        #######
        #....??
        #....??
        #....??
        #...###
        #??????
        """
    )
    return grid, (2, 2)


@pytest.fixture
def no_frontier_map():
    """Fully explored room: no unknown cells, so no candidates."""
    grid = grid_from_ascii(
        """
        #####
        #...#
        #...#
        #####
        """
    )
    return grid, (1, 1)


@pytest.fixture
def sensed_generated_map():
    """Realistic input: a generated map partly revealed by the C++ sensor, as the env will do."""
    from grid_tools._cpp_grid_tools import senseCells
    from indoor_env import FREE, generate_indoor_map

    rng = np.random.default_rng(0)
    truth = generate_indoor_map((60, 60), rng=rng)
    discovered = np.full(truth.shape, -1, dtype=np.int8)
    r, c = (int(v) for v in np.argwhere(truth == FREE)[0])
    senseCells(truth, discovered, r, c, 10)
    return discovered, (r, c)
