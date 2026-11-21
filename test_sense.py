import numpy as np
from grid_tools.a_star import planPath
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from grid_tools._cpp_grid_tools import senseCells

# -1 = unknonw, 0 = free, 1 = wall
true_grid = np.zeros((300, 300), dtype=np.int8)
belief_grid = np.full(true_grid.shape, -1, dtype = np.int8)

# a wall every 10 columns, with a 5-cell gap every 20 rows
for col in range(35, 300, 30):
    true_grid[:, col] = 1
    for row in range(0, 300, 40):
        true_grid[row:row + 30, col] = 0

start = (160, 105)      # (row, col)
goal = (90, 200)
RANGE = 50

path = planPath(true_grid, start, goal)
print("true_grid path length:", len(path))

# check overlaps arent counted twice
sense_count1 = senseCells(true_grid, belief_grid, start[0], start[1], RANGE)
print(f"newly converted cells 1 = {sense_count1}")
sense_count2 = senseCells(true_grid, belief_grid, start[0], start[1], RANGE)
print(f"converted cells 2 = {sense_count2}")


path = planPath(belief_grid, start, goal)
print("belief_grid path length:", len(path))


cmap = ListedColormap(["grey", "white", "black"])   # -1 unknown, 0 free, 1 wall

plt.imshow(belief_grid, cmap=cmap, vmin=-1, vmax=1)
plt.scatter(start[1], start[0], color="red")        # scatter takes (x, y) = (col, row)
plt.title(f"belief after sense, range={RANGE}")
plt.show()

