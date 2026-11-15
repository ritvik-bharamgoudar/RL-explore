import numpy as np   
from .grid_convert import cellToIndex, indicesToCells                                   
from ._cpp_grid_tools import searchAStar    # compiled A*: grid, start index, goal index -> list of flat indices


def planPath(grid, start, goal):
    grid_height, grid_width = grid.shape   # rows, columns, from the 2D np.int8 array

    start_i, start_j = start[0], start[1] # starting cell
    goal_i, goal_j = goal[0], goal[1]     # goal cell

    for i, j in ((start_i, start_j), (goal_i, goal_j)):       # both cells must be on the grid before indexing
        if not (0 <= i < grid_width and 0 <= j < grid_height):
            return np.empty((0, 2))                           # off grid - no path
        
    start_idx = cellToIndex(start_i, start_j, grid_width)     # cell -> flat index
    goal_idx = cellToIndex(goal_i, goal_j, grid_width)
    indices = searchAStar(grid, start_idx, goal_idx)          # call into C++

    if len(indices) == 0:                                     # search found nothing
        return np.empty((0, 2))
    
    cells = indicesToCells(indices, grid_width)               # flat indices -> columns, rows

    return cells         # attach theta