#ifndef A_STAR_PLAN_HPP_
#define A_STAR_PLAN_HPP_

#include <vector>
#include <unordered_map>
#include <array>
#include <cstdint>


class A_star_plan {
  public:

    std::vector<int> searchAStar(const std::vector<int8_t>& grid, int start_idx, int goal_idx, int grid_width, int grid_height);

  private:
    double calcHeuristic(int idx, int goal_idx, int grid_width);
    std::vector<int> getNeighbours(int idx, const std::vector<int8_t>& grid, int grid_width, int grid_height);
    std::vector<int> reconstructPath(int goal_idx, std::unordered_map<int,int>& came_from);
};



#endif