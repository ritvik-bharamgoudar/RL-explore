"""Gymnasium environment that places an agent in a random indoor map.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .map_generator import FREE, UNKNOWN, generate_indoor_map

# y goes downward, x goes to the right
MOVES = {
    "N": (0, -1),
    "NE": (1, -1),
    "E": (1, 0),
    "SE": (1, 1),
    "S": (0, 1),
    "SW": (-1, 1),
    "W": (-1, 0),
    "NW": (-1, -1),
}

ACTIONS = list(MOVES)


class IndoorEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 10}

    def __init__(
        self,
        size: tuple[int, int] = (100, 100),
        default_connection: str = "mixed",
        max_steps: int = 1000,
        render_mode: str | None = None,
        map_kwargs: dict | None = None,
    ):
        """
        Args:
            size: (height, width) of the map.
            default_connection: one of ["mixed", "doors" or "corridors"]. Can be overridden each episode.
            max_steps: episode is truncated after this many steps.
            render_mode: None, "rgb_array" or "human".
            map_kwargs: extra keyword arguments for generate_indoor_map().
        """
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"render_mode must be one of {self.metadata['render_modes']}"
            )

        self.size = size
        self.default_connection = default_connection
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.map_kwargs = dict(map_kwargs or {})

        height, width = self.size
        self.observation_space = spaces.Dict(
            {
                "grid": spaces.Box(low=-1, high=1, shape=self.size, dtype=np.int8),
                "agent": spaces.Box(
                    low=np.array([0, 0]),
                    high=np.array([width - 1, height - 1]),
                    dtype=np.int64,
                ),  # (x, y) = (col, row)
            }
        )
        self.action_space = spaces.Discrete(len(MOVES))

        self.grid: np.ndarray | None = None
        self.discovered_map = np.full(self.shape, UNKNOWN, dtype=np.int8)
        self.agent: tuple[int, int] | None = None  # (x, y)
        self.steps = 0
        self._fig = None
        self._img = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}

        if "grid" in options:  # use a fixed map, e.g. for evaluation
            self.grid = np.asarray(options["grid"], dtype=np.int8).copy()
        else:
            connection = options.get("connection", self.default_connection)
            self.grid = generate_indoor_map(
                self.size, connection, rng=self.np_random, **self.map_kwargs
            )

        free = np.argwhere(self.grid == FREE)  # (row, col) pairs
        if "agent_coords" in options:  # use fixed agent start point (x, y)
            agent_x, agent_y = (int(v) for v in options["agent_coords"])
            height, width = self.grid.shape
            if not (0 <= agent_x < width and 0 <= agent_y < height):
                raise ValueError(
                    f"agent_coords {(agent_x, agent_y)} are outside the {width}x{height} map"
                )
            if self.grid[agent_y, agent_x] != FREE:
                raise ValueError(
                    f"agent_coords {(agent_x, agent_y)} are not on a free cell"
                )
            self.agent = (agent_x, agent_y)
        else:
            row, col = free[self.np_random.integers(len(free))]
            self.agent = (col, row)
        self.steps = 0
        self.discovered_map[self.agent[1], self.agent[0]] = self.grid[
            self.agent[1], self.agent[0]
        ]

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), self._get_info()

    def step(self, action):
        if self.grid is None:
            raise RuntimeError("call reset() before step()")

        x, y = (
            self.agent[0] + MOVES[ACTIONS[int(action)]][0],
            self.agent[1] + MOVES[ACTIONS[int(action)]][1],
        )
        height, width = self.size
        moved = bool(0 <= x < width and 0 <= y < height and self.grid[y, x] == FREE)
        if moved:
            self.agent = (x, y)
        self.steps += 1
        self.discovered_map[self.agent[1], self.agent[0]] = self.grid[
            self.agent[1], self.agent[0]
        ]

        reward = self._compute_reward(moved)
        terminated = False
        truncated = self.steps >= self.max_steps

        if self.render_mode == "human":
            self.render()
        info = self._get_info()
        info["moved"] = moved
        return self._get_obs(), reward, terminated, truncated, info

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

    def _get_obs(self) -> dict:
        return {"grid": self.discovered_map.copy(), "agent": self.agent}

    def _get_info(self) -> dict:
        return {"steps": self.steps}

    def _compute_reward(self, moved: bool) -> float:  # TODO
        return 0.0

    def _frame(self) -> np.ndarray:
        """RGB image: free = white, wall = black, agent = red."""
        frame = (
            np.where(self.grid[..., None] == FREE, 255, 0)
            .astype(np.uint8)
            .repeat(3, axis=2)
        )
        x, y = self.agent
        frame[y, x] = (255, 0, 0)
        return frame
