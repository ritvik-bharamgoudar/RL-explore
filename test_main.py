import numpy as np
from grid_tools.a_star_plan import planPath
import matplotlib.pyplot as plt

grid = np.zeros((100, 100), dtype=np.int8)   # 0 = free, 1 = wall

# a wall every 10 columns, with a 5-cell gap every 20 rows
for col in range(5, 100, 10):
    grid[:, col] = 1
    for row in range(0, 100, 20):
        grid[row:row + 5, col] = 0

start = (12, 5)      # (col, row)
goal = (90, 78)

path = planPath(grid, start, goal)
print("path length:", len(path))

plt.imshow(grid, cmap="gray")
plt.plot(path[:, 0], path[:, 1], "r-")
plt.scatter(start[0], start[1], color="green")
plt.scatter(goal[0], goal[1], color="blue")
plt.show()
