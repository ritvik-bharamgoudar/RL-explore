"""Show example maps for each connection mode and plan an A* path across one.

Run from the repo root:
    uv run python -m indoor_env.demo               # opens a window
    uv run python -m indoor_env.demo --save maps.png
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from grid_tools.a_star_plan import planPath

from .map_generator import CONNECTION_MODES, FREE, generate_indoor_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", help="save the figure to this path instead of showing it")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    n_cols = 3
    fig, axes = plt.subplots(len(CONNECTION_MODES), n_cols, figsize=(3 * n_cols, 3 * len(CONNECTION_MODES)))

    for r, mode in enumerate(CONNECTION_MODES):
        for c in range(n_cols):
            grid = generate_indoor_map((100, 100), mode, rng=rng)
            ax = axes[r, c]
            ax.imshow(grid, cmap="gray_r")
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(mode)

            # A* between the two free cells furthest apart in index order, as a quick sanity check
            free = np.argwhere(grid == FREE)  # (row, col)
            start, goal = free[0][::-1], free[-1][::-1]  # -> (col, row)
            path = planPath(grid, start, goal)
            if len(path):
                ax.plot(path[:, 0], path[:, 1], "r-", linewidth=1)

    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=120)
        print(f"saved {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
