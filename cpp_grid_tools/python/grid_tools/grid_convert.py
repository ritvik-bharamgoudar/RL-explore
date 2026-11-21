import numpy as np

def worldToCell(x, y, resolution, origin):
    i = int(np.floor((x - origin[0]) / resolution))           # column; floor so values left of the origin round correctly
    j = int(np.floor((y - origin[1]) / resolution))           # row 
    return i, j                                               


def cellToIndex(row, col, grid_width):
    return row * grid_width + col                           # row-major flat index to match A* input


def indicesToCells(indices, grid_width):
    indices = np.asarray(indices)                             # the list of ints from C++ -> array
    return np.column_stack((indices // grid_width, indices % grid_width))   # (N, 2): column, row for every node


def cellsToWorld(cells, resolution, origin):
    x = origin[0] + (cells[:, 0] + 0.5) * resolution          # column -> metres at the cell centre
    y = origin[1] + (cells[:, 1] + 0.5) * resolution          # row -> metres at the cell centre
    return np.column_stack((x, y))                            # (N, 2)
