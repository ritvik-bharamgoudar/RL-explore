import numpy as np
from grid_tools.a_star import planPath
import matplotlib.pyplot as plt

grid = np.zeros((100, 100), dtype=np.int8)   # 0 = free, 1 = wall

# a wall every 10 columns, with a 5-cell gap every 20 rows
for col in range(5, 100, 10):
    grid[:, col] = 1
    for row in range(0, 100, 20):
        grid[row:row + 5, col] = 0

start = (5, 12)      # (row, col)
goal = (90, 78)

path = planPath(grid, start, goal)
print("path length:", len(path))

plt.imshow(grid, cmap="gray")
plt.plot(path[:, 1], path[:, 0], "r-")
plt.scatter(start[1], start[0], color="green")
plt.scatter(goal[1], goal[0], color="blue")
plt.show()
