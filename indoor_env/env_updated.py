"""Gymnasium environment for frontier-based robot exploration.

Actions select frontier candidates, not individual movements. 
Ground truth is used only by the simulator and metrics. """

from __future__ import annotations

import math
from typing import Any
import time

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .map_generator import FREE, WALL, UNKNOWN, generate_indoor_map
from grid_tools.a_star import planPath
from grid_tools._cpp_grid_tools import senseCells
from frontiers.config import FrontierConfig
from frontiers.frontiers import get_candidates
from frontiers.observations import RobotState, encode_observation, observation_size
from frontiers.action_masking import build_action_mask
from frontiers.frontier_potential import frontier_potential

from rewards import compute_reward


class IndoorEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 10}

    def __init__(
        self,
        size: tuple[int, int] = (100, 100),
        default_connection: str = "mixed",
        max_steps: int = 1000,
        render_mode: str | None = None,
        map_kwargs: dict | None = None,
        reward_cfg: Any = None,
        frontier_cfg: FrontierConfig | None = None,
        reward_fn=compute_reward,
    ):
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Invalid render_mode: {render_mode}")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        self.size = tuple(size)
        self.default_connection = default_connection
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.map_kwargs = dict(map_kwargs or {})
        self.reward_cfg = reward_cfg
        self.reward_fn = reward_fn  # Supply compute_reward from rewards.py.
        self.frontier_cfg = frontier_cfg or FrontierConfig()
        self.K = self.frontier_cfg.K
        self.sensor_range = self.frontier_cfg.sensor_range

        self.action_space = spaces.Discrete(self.K)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(observation_size(self.frontier_cfg),),
            dtype=np.float32,
        )

        self.grid: np.ndarray | None = None  # Simulator-only ground truth
        self.discovered_map: np.ndarray | None = None
        self.agent: tuple[int, int] | None = None  # (row, col)
        self.candidates = []
        self.steps = 0
        self.coverage = 0.0
        self.distance_traveled = 0.0
        self.step_distance = 0.0
        self.new_cells_discovered = 0
        self.revisit_distance = 0.0
        self.frontier_potential = 0.0
        self.map_seed: int | None = None
        self.visited_cells: set[tuple[int, int]] = set()
        self._done = False
        self._fig = None
        self._img = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        self.map_seed = seed

        if "grid" in options:
            self.grid = np.asarray(options["grid"], dtype=np.int8).copy()
            if self.grid.ndim != 2 or not np.isin(self.grid, [FREE, WALL]).all():
                raise ValueError("Fixed grid must be 2D and contain only FREE/WALL")
        else:
            connection = options.get("connection", self.default_connection)
            self.grid = generate_indoor_map(
                self.size, connection, rng=self.np_random, **self.map_kwargs
            )

        self.discovered_map = np.full(self.grid.shape, UNKNOWN, dtype=np.int8)
        free = np.argwhere(self.grid == FREE)
        if len(free) == 0:
            raise ValueError("Map contains no free cells")

        if "agent_coords" in options:
            # agent_coords is (row, col), NOT (x, y).
            row, col = map(int, options["agent_coords"])
            height, width = self.grid.shape
            if not (0 <= row < height and 0 <= col < width):
                raise ValueError("agent_coords outside map")
            if self.grid[row, col] != FREE:
                raise ValueError("agent_coords must be on a free cell")
            self.agent = (row, col)
        else:
            row, col = free[self.np_random.integers(len(free))]
            self.agent = (int(row), int(col))

        self.steps = 0
        self.coverage = 0.0
        self.distance_traveled = 0.0
        self.step_distance = 0.0
        self.new_cells_discovered = 0
        self.revisit_distance = 0.0
        self.frontier_potential = 0.0
        self.visited_cells = {self.agent}
        self._done = False

        # Reveal the initial surroundings BEFORE detecting frontiers.
        self._update_sensor()
        self._update_candidates()
        self._update_metrics()

        if not self.candidates:
            raise RuntimeError(
                "No reachable frontier candidates after reset. "
                "Try another map or starting position."
            )

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), self._get_info()

    def step(self, action: int):
        if self.grid is None:
            raise RuntimeError("Call reset() before step()")
        if self._done or not self.candidates:
            raise RuntimeError("Episode is finished or no reachable frontiers remain; reset()")
        action = int(action)
        if not self.action_space.contains(action) or not self.action_masks()[action]:
            raise ValueError(f"Invalid frontier action: {action}")

        prev_info = self._get_info()
        known_before = int(np.count_nonzero(self.discovered_map != UNKNOWN))
        self.step_distance = 0.0
        self.new_cells_discovered = 0

        target = self.candidates[action].target_rc  # (row, col)
        path, cost = planPath(self.discovered_map, self.agent, target)
        if len(path) == 0 or not np.isfinite(cost):
            raise RuntimeError("Selected reachable frontier has no A* path")
        if tuple(map(int, path[0])) != self.agent or tuple(map(int, path[-1])) != target:
            raise RuntimeError("A* path endpoints do not match start/target")

        # Decision rule: execute the complete A* path; sense after every movement.
        for cell in path[1:]:
            next_pos = tuple(map(int, cell))
            r, c = next_pos
            if not (0 <= r < self.grid.shape[0] and 0 <= c < self.grid.shape[1]):
                raise RuntimeError("A* path leaves the grid")
            if self.discovered_map[r, c] != FREE or self.grid[r, c] != FREE:
                raise RuntimeError("A* tried to traverse an unknown/occupied cell")
            dr, dc = abs(r - self.agent[0]), abs(c - self.agent[1])
            if max(dr, dc) != 1:
                raise RuntimeError("A* returned a non-adjacent move")
            distance = math.hypot(dr, dc)
            self.step_distance += distance
            self.distance_traveled += distance
            if next_pos in self.visited_cells:
                self.revisit_distance += distance
            self.agent = next_pos
            self.visited_cells.add(next_pos)
            self._update_sensor()

        self.new_cells_discovered = int(np.count_nonzero(self.discovered_map != UNKNOWN)) - known_before
        self.steps += 1
        self._update_candidates()
        self._update_metrics()

        success = self.coverage >= 0.95
        no_candidates = len(self.candidates) == 0
        terminated = bool(success or no_candidates)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        self._done = terminated or truncated

        next_info = self._get_info()
        next_info["no_candidates"] = no_candidates
        next_info["terminated"] = terminated
        next_info["truncated"] = truncated

        if self.reward_fn is None:
            raise RuntimeError(
                "Supply reward_fn=compute_reward from your team's rewards.py "
                "when constructing IndoorEnv."
            )
        reward = float(self.reward_fn(prev_info, next_info, self.reward_cfg))
        obs = self._get_obs()

        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, truncated, next_info #Should differ between terminate and truncated

    def action_masks(self) -> np.ndarray:
        return build_action_mask(self.candidates, self.K)

    def _update_candidates(self):
        # start = time.perf_counter()

        self.candidates = get_candidates(
        self.discovered_map,
        self.agent,
        self.frontier_cfg
        )

        # elapsed = time.perf_counter() - start

        # print(
        #     f"Frontier computation: {elapsed:.4f} seconds, "
        #     f"candidates: {len(self.candidates)}"
        # )

    # def _update_metrics(self):
    #     total_free = int(np.count_nonzero(self.grid == FREE))
    #     discovered_free = int(np.count_nonzero(self.discovered_map == FREE))
    #     self.coverage = discovered_free / total_free if total_free else 0.0
    #     self.frontier_potential = float(
    #         frontier_potential(self.discovered_map, self.agent, self.frontier_cfg)
    #     )

    def _update_metrics(self):
        total_free = int(np.count_nonzero(self.grid == FREE))
        discovered_free = int(
            np.count_nonzero(self.discovered_map == FREE)
        )

        self.coverage = (
            discovered_free / total_free if total_free else 0.0
        )

        if (
            self.reward_cfg is not None
            and self.reward_cfg.reward_type == "potential"
        ):
            if self.candidates:
                cfg = self.frontier_cfg

                self.frontier_potential = max(
                    c.estimated_gain / cfg.gain_scale
                    - cfg.potential_lambda
                    * c.path_distance / cfg.distance_scale
                    for c in self.candidates
                )
            else:
                self.frontier_potential = 0.0
        else:
            self.frontier_potential = 0.0

    def _get_obs(self) -> np.ndarray:
        # Observable proxy, not privileged ground-truth coverage.
        observed_fraction = float(np.count_nonzero(self.discovered_map != UNKNOWN)) / self.discovered_map.size
        
        robot_state = RobotState(
        position=self.agent,
        map_shape=self.grid.shape,
        known_fraction=observed_fraction,
        )

        return encode_observation(self.candidates, robot_state, self.frontier_cfg)

    def _get_info(self) -> dict:
        return {
            "steps": self.steps,
            "coverage": self.coverage,  # Evaluation only; do NOT use as policy input
            "distance_traveled": self.distance_traveled,
            "step_distance": self.step_distance,
            "new_cells_discovered": self.new_cells_discovered,
            "revisit_distance": self.revisit_distance,
            "frontier_potential": self.frontier_potential,
            "map_seed": self.map_seed,
            "success": self.coverage >= 0.95,
        }

    # def _update_sensor(self):
    #     """TEMPORARY line-of-sight sensor until the team implements sense.py.

    #     Reveals cells within Euclidean sensor_range, stopping rays at walls.
    #     Does not expose cells behind walls. This must be replaced with the
    #     team's shared sensor implementation before final experiments.
    #     """
    #     r0, c0 = self.agent
    #     radius = int(self.sensor_range)
    #     height, width = self.grid.shape
    #     for row in range(max(0, r0 - radius), min(height, r0 + radius + 1)):
    #         for col in range(max(0, c0 - radius), min(width, c0 + radius + 1)):
    #             if (row - r0) ** 2 + (col - c0) ** 2 > radius * radius:
    #                 continue
    #             for r, c in self._ray_cells(r0, c0, row, col):
    #                 self.discovered_map[r, c] = self.grid[r, c]
    #                 if self.grid[r, c] == WALL:
    #                     break

    # @staticmethod
    # def _ray_cells(r0: int, c0: int, r1: int, c1: int):
    #     """Integer Bresenham ray, including both endpoints."""
    #     dx = abs(c1 - c0)
    #     dy = abs(r1 - r0)
    #     sx = 1 if c0 < c1 else -1
    #     sy = 1 if r0 < r1 else -1
    #     err = dx - dy
    #     r, c = r0, c0
    #     while True:
    #         yield r, c
    #         if r == r1 and c == c1:
    #             break
    #         e2 = 2 * err
    #         if e2 > -dy:
    #             err -= dy
    #             c += sx
    #         if e2 < dx:
    #             err += dx
    #             r += sy

    def _update_sensor(self):
        row, col = self.agent

        senseCells(
            self.grid,
            self.discovered_map,
            row,
            col,
            self.sensor_range
        )

    def _frame(self) -> np.ndarray:
        # Render discovered_map, not full ground truth.
        frame = np.full((*self.discovered_map.shape, 3), 125, dtype=np.uint8)
        frame[self.discovered_map == FREE] = (255, 255, 255)
        frame[self.discovered_map == WALL] = (0, 0, 0)
        frame[self.agent] = (255, 0, 0)
        return frame

    def render(self):
        if self.grid is None:
            return None
        frame = self._frame()
        if self.render_mode == "rgb_array":
            return frame
        if self.render_mode == "human":
            import matplotlib.pyplot as plt
            if self._fig is None:
                plt.ion()
                self._fig, ax = plt.subplots()
                ax.set_axis_off()
                self._img = ax.imshow(frame)
            else:
                self._img.set_data(frame)
            self._fig.canvas.draw_idle()
            plt.pause(1 / self.metadata["render_fps"])
        return None

    def close(self):
        if self._fig is not None:
            import matplotlib.pyplot as plt
            plt.close(self._fig)
            self._fig = None
            self._img = None
