#include "a_star.hpp"
#include <vector>
#include <cmath>
#include <queue>
#include <unordered_set>
#include <array>
#include <algorithm>
#include <limits>



double A_Star::calcHeuristic(int idx, int goal_idx, int grid_width) {
// convert both indices back into (x,y) grid coordinate
int x1 = idx % grid_width;
int y1 = idx / grid_width;
int x2 = goal_idx % grid_width;
int y2 = goal_idx / grid_width;

double dx = std::abs(x1 - x2);
double dy = std::abs(y1 - y2);

// octile distance - straight = 1, diagnonal = sqrt(2)
// better than euclidean as doesnt under estimate distance
return (dx+dy) + (std::sqrt(2.0) - 2.0) * std::min(dx,dy);
}

// for a given cell, return valid neighbours to add to search
std::vector<int> A_Star::getNeighbours(int idx, const int8_t* grid, int grid_width, int grid_height) {
    std::vector<int> neighbors;

    // convert index to x (col), y(row)
    int x = idx % grid_width;
    int y = idx / grid_width;

    // 8 possible moves: 4 cardinal, 4 diagonal
    const std::array<std::pair<int,int>, 8> directions = {{
        {0,1}, {1,0}, {-1,0}, {0,-1},
        {1,1}, {-1,1}, {1,-1}, {-1,-1}
    }};

    // loop through each surrounding cell
    for (const auto& d : directions) {
        int dx = d.first;
        int dy = d.second;
        int nx = x + dx;
        int ny = y + dy;

        // check bounds
        if (nx < 0 || nx >= grid_width || ny < 0 || ny >= grid_height) continue;
        // check if free cell
        if (grid[ny * grid_width + nx] != 0) continue; 
        //invalid if move cuts across obstacle/unknown cells
        if (dx != 0 && dy != 0)
        {
            // check adjacent to diagonal move
            if (grid[y * grid_width + nx] != 0) continue;
            if (grid[ny * grid_width + x] != 0) continue;

        }
        neighbors.push_back(ny * grid_width + nx);
    }
    return neighbors;
}

// hashmap stores the previous cell of each step - trace back to start
std::vector<int> A_Star::reconstructPath(int goal_idx, std::unordered_map<int,int>& came_from) {
    std::vector<int> path;
    int current = goal_idx;
    path.push_back(current);

    while (came_from.find(current) != came_from.end()) {
        current = came_from[current];
        path.push_back(current);
    }

    // above set of nodes is goal-to-start; reverse for start to goal path
    std::reverse(path.begin(), path.end());
    return path;
}

// returns a path: list of grid cells from start to finish 
std::pair<std::vector<int>, double> A_Star::searchAStar(const int8_t* grid, int start_idx, int goal_idx, int grid_width, int grid_height) {

    // open_set: a min-heap of (f_score, index) pairs - compared on f_score so top gives min f_score
    std::priority_queue<std::pair<double,int>, std::vector<std::pair<double,int>>, std::greater<>> open_set;

    // g_score: the cheapest accumulated cost found so far to reach each cell index
    std::unordered_map<int,double> g_score;

    // came_from: for each cell, which cell led to it on its current best route
    std::unordered_map<int,int> came_from;

    // closed: cells that have already been fully expanded
    std::unordered_set<int> closed;

    // start cell f_score is just the heuristic, since g=0
    g_score[start_idx] = 0.0;
    open_set.push({calcHeuristic(start_idx, goal_idx, grid_width), start_idx});

    // no goal found if heap empty
    while (!open_set.empty()) {
        // pop the cell with the lowest f_score currently known
        auto [f, current] = open_set.top();
        open_set.pop();

        // if this cell is in closed - no need to expand it
        if (closed.count(current)) continue;

        // exit loop if current at goal and current would have lowest f score in heap
        if (current == goal_idx) 
            return {reconstructPath(current, came_from), g_score[current]};

        // mark this cell as fully settled -- its g_score is now final
        closed.insert(current);

        // check every valid (in bounds, non-obstacle) neighbor
        for (int n_idx : getNeighbours(current, grid, grid_width, grid_height)) {
            if (closed.count(n_idx)) continue; // already settled, skip

            // check if step is diagonal or cardinal
            int cx = current % grid_width, cy = current / grid_width;
            int nx = n_idx % grid_width,   ny = n_idx / grid_width;
            bool diagonal = (cx != nx) && (cy != ny);

            // distance cost: 1 for cardinal, sqrt(2) for diagonal
            double step_cost = diagonal ? std::sqrt(2.0) : 1.0;

            // tentative g: proposed cost to reach this cell: current cost + step cost + any obstacle cost
            double tentative_g = g_score[current] + step_cost;

            // compare the proposed cost for cell to the g score in hashmap - and only take min
            if (g_score.find(n_idx) == g_score.end() || tentative_g < g_score[n_idx]) {
                g_score[n_idx] = tentative_g;      // store lower g score
                came_from[n_idx] = current;        // stepped into from current
                // evaluate f = g + h and add to heap
                open_set.push({tentative_g + calcHeuristic(n_idx, goal_idx, grid_width), n_idx});
            }
        }
    }

    return { {}, std::numeric_limits<double>::infinity() };
}
