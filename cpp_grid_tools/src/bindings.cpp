#include <pybind11/pybind11.h>   
#include <pybind11/numpy.h>     
#include <pybind11/stl.h>        // lets a returned std::vector<int> become a Python list
#include <stdexcept>             
#include "a_star.hpp"           

namespace py = pybind11;

PYBIND11_MODULE(_cpp_grid_tools, m) {      // creates the Python module from C++ functions
    m.def("searchAStar", [](py::array_t<int8_t, py::array::c_style> grid, int start_idx, int goal_idx) {
        // the grid must be 2D (rows, columns), otherwise the width and height below mean nothing
        if (grid.ndim() != 2) throw std::invalid_argument("grid must be 2D (rows, cols)");

        int grid_height = static_cast<int>(grid.shape(0));   // number of rows
        int grid_width = static_cast<int>(grid.shape(1));    // number of columns

        // an index outside the grid would read outside the vector, so return "no path" instead
        int num_cells = grid_width * grid_height;
        if (start_idx < 0 || start_idx >= num_cells || goal_idx < 0 || goal_idx >= num_cells) return std::vector<int>{};

        // copy into a std::vector, because searchAStar takes a const std::vector<int8_t>&
        std::vector<int8_t> grid_vec(grid.data(), grid.data() + grid.size());

        A_Star planner;                              // the class has no state, so a fresh one per call is fine
        return planner.searchAStar(grid_vec, start_idx, goal_idx, grid_width, grid_height);   // converted to a Python list on return
    }, py::arg("grid"), py::arg("start_idx"), py::arg("goal_idx"));   // lets Python call it with names

    m.def("sense", [](py::array_t<int8_t, py::array:cstyle> true_grid, py::array_t<int8_t, py::array:cstyle> belief_grid, int start_idx, int range))
}