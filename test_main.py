import numpy as np
from cpp_grid_tools.python.grid_tools.a_star import planPath
import matplotlib.pyplot as plt

from indoor_env import generate_indoor_map, FREE

rng = np.random.default_rng(0)   # change the seed for a different map

grid = generate_indoor_map((100, 100), connection="mixed", rng=rng)

# pick two random free cells as start and goal
free = np.argwhere(grid == FREE)
start_row, start_col = free[rng.integers(len(free))]
goal_row, goal_col = free[rng.integers(len(free))]
start = (start_row, start_col)
goal = (goal_row, goal_col)

path = planPath(grid, start, goal)
print("path length:", len(path))

plt.imshow(grid, cmap="gray_r")
plt.plot(path[:, 1], path[:, 0], "r-")
plt.scatter(start[1], start[0], color="green", label="start")
plt.scatter(goal[1], goal[0], color="blue", label="goal")
plt.legend(loc="upper right")
plt.title("Generated indoor environment")
plt.show()
