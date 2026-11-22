import math

import numpy as np
import pytest

from frontiers import FREE, UNKNOWN, find_frontier_cells, get_candidates, path_length


def test_path_length_matches_astar_costs():
    assert path_length(np.array([[0, 0]])) == 0.0
    assert path_length(np.array([[0, 0], [0, 1], [0, 2]])) == 2.0
    assert path_length(np.array([[0, 0], [1, 1], [2, 2]])) == pytest.approx(2 * math.sqrt(2))


def test_frontier_cells_are_free_and_touch_unknown(tiny_map):
    grid, _ = tiny_map
    cells = find_frontier_cells(grid)
    assert len(cells) > 0
    for r, c in cells:
        assert grid[r, c] == FREE
        neighbourhood = grid[max(r - 1, 0) : r + 2, max(c - 1, 0) : c + 2]
        assert (neighbourhood == UNKNOWN).any()


def test_no_frontiers_gives_no_candidates(no_frontier_map, config):
    grid, robot = no_frontier_map
    assert get_candidates(grid, robot, config) == []


def test_candidates_respect_contract(tiny_map, config):
    grid, robot = tiny_map
    candidates = get_candidates(grid, robot, config)
    assert 0 < len(candidates) <= config.K
    for cand in candidates:
        assert grid[cand.target_rc] == FREE
        assert cand.path_distance >= 0
        assert cand.estimated_gain >= 0


def test_candidate_order_is_deterministic(sensed_generated_map, config):
    grid, robot = sensed_generated_map
    first = get_candidates(grid.copy(), robot, config)
    second = get_candidates(grid.copy(), robot, config)
    assert first == second


def test_candidates_are_reachable(sensed_generated_map, config):
    from grid_tools.a_star import planPath

    grid, robot = sensed_generated_map
    for cand in get_candidates(grid, robot, config):
        cells, cost = planPath(grid, robot, cand.target_rc)
        assert len(cells) > 0 and math.isfinite(cost)
        assert cand.path_distance == pytest.approx(cost)  # distance feature matches A*
