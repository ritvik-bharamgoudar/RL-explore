#include "sense_cells.hpp"
#include <vector>
#include <cmath>
#include <queue>
#include <unordered_set>
#include <array>
#include <algorithm>

// loops through a square of cells at row+-range, col+-range distance away from start 
// and calls mark line on each to return the count of cells converted
int senseRadius(const int8_t* true_grid, int8_t* belief_grid, int start_c, int start_r, int grid_width, int grid_height, int range)
{   
    int sense_count = 0;
    for (int i = start_c - range; i <= start_c + range; ++i)
    {
        sense_count += markLine(true_grid, belief_grid, start_c, start_r, i, start_r+range, grid_width, grid_height, range);
    }
    for (int i = start_c - range; i <= start_c + range; ++i)
    {
        sense_count += markLine(true_grid, belief_grid, start_c, start_r, i, start_r-range, grid_width, grid_height, range);
    }
    for (int i = start_r - range; i <= start_r + range; ++i)
    {
        sense_count += markLine(true_grid, belief_grid, start_c, start_r, start_c+range, i, grid_width, grid_height, range);
    }
    for (int i = start_r - range; i <= start_r + range; ++i)
    {
        sense_count += markLine(true_grid, belief_grid, start_c, start_r, start_c-range, i, grid_width, grid_height, range);
    }

    return sense_count;
}




// steps along line towards endpoint (obstacle) marking as 0 (free cell)
int markLine(const int8_t* true_grid, int8_t* belief_grid, int x0, int y0, int x1, int y1, int grid_width, int grid_height, int range) 
{
    int dx = std::abs(x1 - x0);
    int dy = std::abs(y1 - y0);

    // step change in each axis: if +ve then +1, if -ve then -1, otherwise 0
    int step_x = (x1 > x0) ? 1 : (x1 < x0 ? -1 : 0);
    int step_y = (y1 > y0) ? 1 : (y1 < y0 ? -1 : 0);

    // in grid, 0,0 is top left
    int col = x0;
    int row = y0;

    int max_dist = range*range;
    int cells_found = 0;

    if (dx >= dy) 
    {
        // col is dominant: it steps every iteration 
        // row is minor: it only steps once the running cost overflows dx
        int stepping_cost = 0;

        for (int i = 0; i <= dx; ++i) 
        {
            int grid_idx = row*grid_width + col;

            // break if out of grid bounds
            if (col < 0 || col >= grid_width || row < 0 || row >= grid_height) break;
            // break if out of range distance
            if ((col-x0)*(col-x0)+(row-y0)*(row-y0) > max_dist) break;

            if (belief_grid[grid_idx] == -1) // only update and count it if unknown cell and free
            {
                belief_grid[grid_idx] = true_grid[grid_idx];
                if (belief_grid[grid_idx] == 0)
                {
                    cells_found ++;
                }
            }
            if (true_grid[grid_idx] == 1) break; // stop stepping if obstacle cell


            if (i == dx) break; // reached endpoint, stop stepping

            col += step_x;             // dominant axis always advances
            stepping_cost += dy;       // accumulate the minor delta

            if (stepping_cost >= dx)   // full circle completed
            {
                row += step_y;         // minor hand advances once
                stepping_cost -= dx;   // subtract the dominant delta, keep the remainder
            }
        }
    } 
    else 
    {
        // same as above but row is dominant, col is minor
        int stepping_cost = 0;
        for (int i = 0; i <= dy; ++i) 
        {

            int grid_idx = row*grid_width + col;

            // break if out of grid bounds
            if (col < 0 || col >= grid_width || row < 0 || row >= grid_height) break;
            // break if out of range distance
            if ((col-x0)*(col-x0)+(row-y0)*(row-y0) > max_dist) break;
            
            // only update and count it if unknown cell
            if (belief_grid[grid_idx] == -1)
            {
                belief_grid[grid_idx] = true_grid[grid_idx];
                if (belief_grid[grid_idx] == 0)
                {
                    cells_found ++;
                }
            }

            // stop stepping if obstacle cell
            if (true_grid[grid_idx] == 1) break; 

            if (i == dy) break;

            row += step_y;             // dominant axis always advances
            stepping_cost += dx;       // accumulate the minor delta

            if (stepping_cost >= dy)   // full circle completed
            {
                col += step_x;         // minor hand advances once
                stepping_cost -= dy;   // subtract the dominant delta, keep the remainder
            }
        }
    }
    return cells_found;
}


// same as senseRadius but only reads the belief grid - returns the number of unknown cells we would expect to discover
int predictRadius(const int8_t* belief_grid, int start_c, int start_r, int grid_width, int grid_height, int range)
{   
    int side = 2*range + 1;
    std::vector<uint8_t> counted(side*side, 0); // one flag per cell in the sensing square, 1 = already counted

    int sense_count = 0;
    for (int i = start_c - range; i <= start_c + range; ++i)
    {
        sense_count += predictLine(belief_grid, counted, start_c, start_r, i, start_r+range, grid_width, grid_height, range);
    }
    for (int i = start_c - range; i <= start_c + range; ++i)
    {
        sense_count += predictLine(belief_grid, counted, start_c, start_r, i, start_r-range, grid_width, grid_height, range);
    }
    for (int i = start_r - range; i <= start_r + range; ++i)
    {
        sense_count += predictLine(belief_grid, counted, start_c, start_r, start_c+range, i, grid_width, grid_height, range);
    }
    for (int i = start_r - range; i <= start_r + range; ++i)
    {
        sense_count += predictLine(belief_grid, counted, start_c, start_r, start_c-range, i, grid_width, grid_height, range);
    }

    return sense_count;
}


// steps along line towards endpoint - unknown cells are assumed free (counted once), known obstacles stop the line
// cells outside the grid are treated as unknown so agent doesnt learn where map ends
int predictLine(const int8_t* belief_grid, std::vector<uint8_t>& counted, int x0, int y0, int x1, int y1, int grid_width, int grid_height, int range) 
{
    int dx = std::abs(x1 - x0);
    int dy = std::abs(y1 - y0);

    // step change in each axis: if +ve then +1, if -ve then -1, otherwise 0
    int step_x = (x1 > x0) ? 1 : (x1 < x0 ? -1 : 0);
    int step_y = (y1 > y0) ? 1 : (y1 < y0 ? -1 : 0);

    // in grid, 0,0 is top left
    int col = x0;
    int row = y0;

    int max_dist = range*range;
    int side = 2*range + 1; // width of the counted tally
    int cells_found = 0;

    if (dx >= dy) 
    {
        // col is dominant: it steps every iteration 
        // row is minor: it only steps once the running cost overflows dx
        int stepping_cost = 0;

        for (int i = 0; i <= dx; ++i) 
        {
            // break if out of range distance
            if ((col-x0)*(col-x0)+(row-y0)*(row-y0) > max_dist) break;

            // outside the grid counts as unknown, inside read the belief
            bool inside = (col >= 0 && col < grid_width && row >= 0 && row < grid_height);
            int8_t cell = inside ? belief_grid[row*grid_width + col] : -1;

            // stop stepping if known obstacle cell
            if (cell == 1) break;

            if (cell == -1) // unknown cell - assume free and count it once
                {
                    int slot = (row-y0+range)*side + (col-x0+range);
                    if (!counted[slot])
                    {
                        counted[slot] = 1;
                        cells_found ++;
                    }
                }

            if (i == dx) break; // reached endpoint, stop stepping

            col += step_x;             // dominant axis always advances
            stepping_cost += dy;       // accumulate the minor delta

            if (stepping_cost >= dx)   // full circle completed
            {
                row += step_y;         // minor hand advances once
                stepping_cost -= dx;   // subtract the dominant delta, keep the remainder
            }
        }
    } 
    else 
    {
        // same as above but row is dominant, col is minor
        int stepping_cost = 0;
        for (int i = 0; i <= dy; ++i) 
        {
            // break if out of range distance
            if ((col-x0)*(col-x0)+(row-y0)*(row-y0) > max_dist) break;

            // outside the grid counts as unknown, inside read the belief
            bool inside = (col >= 0 && col < grid_width && row >= 0 && row < grid_height);
            int8_t cell = inside ? belief_grid[row*grid_width + col] : -1;

            // stop stepping if known obstacle cell
            if (cell == 1) break;

            if (cell == -1) // unknown cell - assume free and count it once
                {
                    int slot = (row-y0+range)*side + (col-x0+range);
                    if (!counted[slot])
                    {
                        counted[slot] = 1;
                        cells_found ++;
                    }
                }

            if (i == dy) break;

            row += step_y;
            stepping_cost += dx;
            if (stepping_cost >= dy) 
            {
                col += step_x;
                stepping_cost -= dy;
            }
        }
    }
    return cells_found;
}
