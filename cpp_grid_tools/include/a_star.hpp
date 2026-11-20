#ifndef A_STAR_HPP_
#define A_STAR_HPP_

#include <vector>
#include <unordered_map>
#include <array>
#include <cstdint>
#include <utility>


class A_Star {
  public:

    std::pair<std::vector<int>, double> searchAStar(const int8_t* grid, int start_idx, int goal_idx, int grid_width, int grid_height);

  private:
    double calcHeuristic(int idx, int goal_idx, int grid_width);
    std::vector<int> getNeighbours(int idx, const int8_t* grid, int grid_width, int grid_height);
    std::vector<int> reconstructPath(int goal_idx, std::unordered_map<int,int>& came_from);
};



#endif