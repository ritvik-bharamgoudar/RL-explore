"""Gymnasium environment that places an agent in a random indoor map.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .map_generator import FREE, UNKNOWN, generate_indoor_map
from rewards import RewardConfig, compute_reward
from cpp_grid_tools.python.grid_tools.a_star import planPath #Added this
from frontiers.observations import (
    RobotState,
    encode_observation
) #Added this
from frontiers.frontiers import get_candidates
from frontiers.action_masking import build_action_mask
from frontiers.frontier_potential import frontier_potential
from frontiers.config import FrontierConfig

# y goes downward, x goes to the right
MOVES = { #Change to frontier selection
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
        reward_cfg: RewardConfig | None = None, #lade till
        K: int = 20, #Added
        sensor_range: int = 5, #Added
        frontier_cfg: FrontierConfig | None = None,
    ):
        """
        Args:
            size: (height, width) of the map.
            default_connection: one of ["mixed", "doors" or "corridors"]. Can be overridden each episode.
            max_steps: episode is truncated after this many steps.
            render_mode: None, "rgb_array" or "human".
            map_kwargs: extra keyword arguments for generate_indoor_map().
            reward_cfg: reward function used to train the agent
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
        self.reward_cfg = reward_cfg #Lade till
        self.frontier_cfg = (
        frontier_cfg if frontier_cfg is not None
        else FrontierConfig()
        )

        self.K = self.frontier_cfg.K
        self.sensor_range = self.frontier_cfg.sensor_range
        # self.frontier_cfg = frontier_cfg if frontier_cfg is not None else {}
        # self.K = K
        # self.sensor_range = sensor_range


        height, width = self.size
        # self.observation_space = spaces.Dict(
        #     {
        #         "grid": spaces.Box(low=-1, high=1, shape=self.size, dtype=np.int8),
        #         "agent": spaces.Box(
        #             low=np.array([0, 0]),
        #             high=np.array([width - 1, height - 1]),
        #             dtype=np.int64,
        #         ),  # (x, y) = (col, row) #Shouldn't it be (row, col)?
        #     }
        # )

        self.F = self.frontier_cfg.F  # Number of features per frontier
        self.G = self.frontier_cfg.G  # Number of global features




        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.K * self.F + self.G,),
            dtype=np.float32
        )
        #self.action_space = spaces.Discrete(len(MOVES))
        self.action_space = spaces.Discrete(self.K) #Added this, should be frontier selection

        self.grid: np.ndarray | None = None
        self.discovered_map = np.full(self.size, UNKNOWN, dtype=np.int8) #Changed self.shape to self.size
        self.agent: tuple[int, int] | None = None  # (x, y)
        self.steps = 0
        self._fig = None
        self._img = None
        ###
        self.candidates = [] #Lade till
        self.coverage = 0.0
        self.distance_traveled = 0.0 #ratios so it can be used on larger maps. used as a feature
        self.step_distance = 0.0
        self.new_cells_discovered = 0
        self.revisit_distance = 0.0
        self.frontier_potential = 0.0
        self.map_seed = None

        self.visited_cells = set()
        ###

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

        #Reset discovered map at the start of each episode
        self.discovered_map = np.full(
        self.grid.shape,
        UNKNOWN,
        dtype=np.int8
        )

        #Find free cells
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
            self.agent = (row, col) #Changed from (col, row)

        #Reset episode counter
        self.steps = 0
        self.coverage = 0.0
        self.distance_traveled = 0.0
        self.step_distance = 0.0
        self.new_cells_discovered = 0
        self.revisit_distance = 0.0
        self.frontier_potential = 0.0
        self.visited_cells = {self.agent}

       # self._update_sensor() #instead of code below

        #Reveal starting cell (should later include sensor range too and list candidate frontiers to get first action)
        self.discovered_map[self.agent[1], self.agent[0]] = self.grid[
            self.agent[1], self.agent[0]
        ]

        self._update_candidates()

        #self._update_metrics

        if self.render_mode == "human":
            self.render()

        #return initial observation
        return self._get_obs(), self._get_info()


    def step(self, action):

        if self.grid is None:
            raise RuntimeError("call reset() before step()")

        # 1. Validate action
        action = int(action)

        if not self.action_space.contains(action):
            raise ValueError("Action outside action space")

        if not self.action_masks()[action]:
            raise ValueError("Invalid frontier action")

        # 2. Save information before action
        prev_info = self._get_info()

        known_before = np.count_nonzero(
            self.discovered_map != UNKNOWN
        )

        self.step_distance = 0.0

        # 3. Select frontier
        target = self.candidates[action].target_rc

        # 4. Calculate path
        path, cost = planPath(
            self.discovered_map,
            self.agent,
            target
        )

        # Handle path planning failure here
        if len(path) == 0:
            raise RuntimeError("No path found to selected frontier")

        # 5. Navigate along path
        for position in path[1:]:

            # Validate movement and collision rules here

            distance = np.linalg.norm(
                np.array(position) - np.array(self.agent)
            )

            self.step_distance += distance
            self.distance_traveled += distance

            if tuple(position) in self.visited_cells:
                self.revisit_distance += distance

            self.agent = tuple(position)
            self.visited_cells.add(self.agent)

            self._update_sensor()

        # 6. Calculate newly discovered cells
        known_after = np.count_nonzero(
            self.discovered_map != UNKNOWN
        )

        self.new_cells_discovered = known_after - known_before
        self.steps += 1

        # 7. Generate new frontier candidates
        self._update_candidates()

        # 8. Update coverage and frontier potential
        self._update_metrics()

        # 9. Construct next observation
        obs = self._get_obs()

        # 10. Check episode termination
        success = self.coverage >= 0.95
        no_candidates = not self.action_masks().any()

        terminated = success or no_candidates
        truncated = self.steps >= self.max_steps

        # 11. Calculate reward
        next_info = self._get_info()

        reward = compute_reward(
            prev_info,
            next_info,
            self.reward_cfg
        )

        # 12. Render
        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, next_info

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

    # def _get_obs(self) -> dict: #Add more observations and change output format to numpy array
    #     candidates=self._update_candidates()
    #     return {"grid": self.discovered_map.copy(), "agent": self.agent, "candidates": candidates}

    # def _get_info(self) -> dict: #Add more information
    #     return {"steps": self.steps}

    def _get_info(self) -> dict:
        return {
            "steps": self.steps,
            "coverage": self.coverage,
            "distance_traveled": self.distance_traveled,
            "step_distance": self.step_distance,
            "new_cells_discovered": self.new_cells_discovered,
            "revisit_distance": self.revisit_distance,
            "frontier_potential": self.frontier_potential,
            "map_seed": self.map_seed,
            "success": self.coverage >= 0.95
        }

    # def _compute_reward(self, moved: bool) -> float:  # TODO
    #     return 0.0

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

    def action_masks(self): #TODO
        return build_action_mask( #Något i denna stil
        self.candidates,
        self.K
        )

    def _get_obs(self) -> np.ndarray:

        robot_state = RobotState(
            position=self.agent,
            map_shape=self.grid.shape,
            coverage=self.coverage
        )

        return encode_observation(
            self.candidates,
            robot_state,
            self.frontier_cfg
        )

    def _update_candidates(self):
        self.candidates = get_candidates(
            self.discovered_map,
            self.agent,
            self.frontier_cfg
        )


    from frontiers.frontier_potential import frontier_potential

    def _update_metrics(self):

        total_free = np.count_nonzero(self.grid == FREE)

        discovered_free = np.count_nonzero(
            self.discovered_map == FREE
        )

        self.coverage = (
            discovered_free / total_free
            if total_free > 0 else 0.0
        )

        self.frontier_potential = frontier_potential(
            self.discovered_map,
            self.agent,
            self.frontier_cfg
        )
