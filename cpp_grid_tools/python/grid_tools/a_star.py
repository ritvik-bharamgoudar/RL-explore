import numpy as np   
from .grid_convert import cellToIndex, indicesToCells                                   
from cpp_grid_tools import searchAStar #changed from ._cpp_grid_tools   # compiled A*: grid, start index, goal index -> list of flat indices


def planPath(grid, start, goal):
    grid_height, grid_width = grid.shape   # rows, columns, from the 2D np.int8 array

    start_r, start_c = start[0], start[1] # starting cell
    goal_r, goal_c = goal[0], goal[1]     # goal cell

    for row, col in ((start_r, start_c), (goal_r, goal_c)):       # both cells must be on the grid before indexing
        if not (0 <= col < grid_width and 0 <= row < grid_height):
            return np.empty((0, 2), dtype=int), float("inf")        # off grid - no path and infinite cost
        
    start_idx = cellToIndex(start_r, start_c, grid_width)     # cell -> flat index
    goal_idx = cellToIndex(goal_r, goal_c, grid_width)
    indices, cost = searchAStar(grid, start_idx, goal_idx)          # call into C++

    if len(indices) == 0:                                     # search found nothing
        return np.empty((0, 2), dtype=int), float("inf")
    
    cells = indicesToCells(indices, grid_width)               # flat indices -> rows,cols

    return cells, cost