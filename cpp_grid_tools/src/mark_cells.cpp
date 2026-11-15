#include "mark_cells.hpp"
#include <vector>
#include <cmath>
#include <queue>
#include <unordered_set>
#include <array>
#include <algorithm>


// steps along line towards endpoint (obstacle) marking as 0 (free cell)
void markCells::markLine(std::vector<int8_t> &grid, int x0, int y0, int x1, int y1, int8_t cost, int8_t free) 
{
    int dx = std::abs(x1 - x0);
    int dy = std::abs(y1 - y0);

    // step change in each axis: if +ve then +1, if -ve then -1, otherwise 0
    int step_x = (x1 > x0) ? 1 : (x1 < x0 ? -1 : 0);
    int step_y = (y1 > y0) ? 1 : (y1 < y0 ? -1 : 0);

    int x = x0;
    int y = y0;

    if (dx >= dy) 
    {
        // x is dominant: it steps every iteration 
        // y is minor: it only steps once the running cost overflows dx
        int runningCost = 0;

        for (int i = 0; i <= dx; ++i) 
        {

            // mark current cell free unless this is the final endpoint
            if (x >= 0 && x < WIDTH && y >= 0 && y < HEIGHT)
            {
            grid[y*WIDTH + x] = (x == x1 && y == y1) ? cost : free;
            }

            if (i == dx) break; // reached endpoint, stop stepping

            x += step_x;             // dominant axis always advances
            runningCost += dy;       // accumulate the minor delta

            if (runningCost >= dx)   // full circle completed
            {
                y += step_y;         // minor hand advances once
                runningCost -= dx;   // subtract the dominant delta, keep the remainder
            }
        }
    } 
    else 
    {
        // same as above but y is dominant, x is minor
        int runningCost = 0;
        for (int i = 0; i <= dy; ++i) 
        {

            if (x >= 0 && x < WIDTH && y >= 0 && y < HEIGHT)
            {
            grid[y*WIDTH + x] = (x == x1 && y == y1) ? cost : free;
            }

            if (i == dy) break;
            
            y += step_y;
            runningCost += dx;
            if (runningCost >= dy) 
            {
                x += step_x;
                runningCost -= dy;
            }
        }
    }
}