import numpy as np

from frontiers import (
    Candidate,
    RobotState,
    build_action_mask,
    encode_observation,
    frontier_potential,
    observation_size,
)


def _fake_candidates(n):
    return [Candidate((i, i), float(i), float(10 - i), 1) for i in range(n)]


def test_mask_shape_and_slots():
    mask = build_action_mask(_fake_candidates(3), K=5)
    assert mask.dtype == bool and mask.shape == (5,)
    assert mask.tolist() == [True, True, True, False, False]


def test_mask_truncates_to_K():
    assert build_action_mask(_fake_candidates(10), K=4).all()


def test_mask_empty():
    assert not build_action_mask([], K=4).any()


def test_observation_shape_and_dtype(config):
    state = RobotState(position=(1, 1), map_shape=(10, 10))
    for n in (0, 2, config.K, config.K + 3):
        obs = encode_observation(_fake_candidates(n), state, config)
        assert obs.shape == (observation_size(config),)
        assert obs.dtype == np.float32


def test_padded_slots_are_zero(config):
    state = RobotState(position=(1, 1), map_shape=(10, 10))
    obs = encode_observation(_fake_candidates(1), state, config)
    padded = obs[config.F : config.K * config.F]
    assert not padded.any()


def test_potential_is_zero_without_frontiers(no_frontier_map, config):
    grid, robot = no_frontier_map
    assert frontier_potential(grid, robot, config) == 0.0


def test_potential_is_finite(tiny_map, config):
    grid, robot = tiny_map
    assert np.isfinite(frontier_potential(grid, robot, config))
