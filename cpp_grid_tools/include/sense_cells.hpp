#ifndef SENSE_CELLS_HPP_
#define SENSE_CELLS_HPP_

#include <vector>
#include <unordered_map>
#include <array>
#include <cstdint>





int senseRadius(const int8_t* true_grid, int8_t* belief_grid, int start_c, int start_r, int grid_width, int grid_height, int range);

int markLine(const int8_t* true_grid, int8_t* belief_grid, int x0, int y0, int x1, int y1, int grid_width, int grid_height, int range);

int predictRadius(const int8_t* belief_grid, int start_c, int start_r, int grid_width, int grid_height, int range);

int predictLine(const int8_t* belief_grid, std::vector<uint8_t>& counted, int x0, int y0, int x1, int y1, int grid_width, int grid_height, int range);


#endif