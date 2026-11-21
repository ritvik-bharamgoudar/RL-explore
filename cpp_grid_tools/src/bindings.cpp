#include <pybind11/pybind11.h>   
#include <pybind11/numpy.h>     
#include <pybind11/stl.h>        // lets a returned std::vector<int> become a Python list
#include <stdexcept>             
#include "a_star.hpp"     
#include "sense_cells.hpp"
#include <limits>      

namespace py = pybind11;

PYBIND11_MODULE(_cpp_grid_tools, m) {      // creates the Python module from C++ functions
    m.def("searchAStar", [](py::array_t<int8_t, py::array::c_style> grid, int start_idx, int goal_idx) -> std::pair<std::vector<int>, double> {
        // the grid must be 2D (rows, columns), otherwise the width and height below mean nothing
        if (grid.ndim() != 2) throw std::invalid_argument("grid must be 2D (rows, cols)");

        int grid_height = static_cast<int>(grid.shape(0));   // number of rows
        int grid_width = static_cast<int>(grid.shape(1));    // number of columns

        // an index outside the grid would read outside the vector, so return "no path" instead
        int num_cells = grid_width * grid_height;
        if (start_idx < 0 || start_idx >= num_cells || goal_idx < 0 || goal_idx >= num_cells) 
            return { std::vector<int>{}, std::numeric_limits<double>::infinity() };

        A_Star planner;                              // the class has no state, so a fresh one per call is fine
        return planner.searchAStar(grid.data(), start_idx, goal_idx, grid_width, grid_height);   // converted to a Python list on return
    }, py::arg("grid"), py::arg("start_idx"), py::arg("goal_idx"));   // lets Python call it with names

    // python function call: senseCells()
    m.def("senseCells", [](py::array_t<int8_t, py::array::c_style> true_grid, py::array_t<int8_t, py::array::c_style> belief_grid, int start_r, int start_c, int range) {
        if (true_grid.ndim() != 2 || belief_grid.ndim() != 2)
            throw std::invalid_argument("grids must be 2D (rows, cols)");
        if (true_grid.shape(0) != belief_grid.shape(0) || true_grid.shape(1) != belief_grid.shape(1))
            throw std::invalid_argument("true_grid and belief_grid must have the same shape");
        if (!belief_grid.writeable())
            throw std::invalid_argument("belief_grid must be writeable");

        int grid_height = static_cast<int>(belief_grid.shape(0));   // rows
        int grid_width  = static_cast<int>(belief_grid.shape(1));   // columns

        if (start_c < 0 || start_c >= grid_width || start_r < 0 || start_r >= grid_height)
            throw std::invalid_argument("start_idx is outside the grid");
        if (range < 0)
            throw std::invalid_argument("range must be >= 0");

        return senseRadius(true_grid.data(), belief_grid.mutable_data(), start_c, start_r, grid_width, grid_height, range);
    }, py::arg("true_grid"), py::arg("belief_grid").noconvert(), py::arg("start_r"), py::arg("start_c"), py::arg("range"));


    // python function call: expectedGain()
    m.def("expectedGain", [](py::array_t<int8_t, py::array::c_style> belief_grid, int start_r, int start_c, int range) {
        if (belief_grid.ndim() != 2)
            throw std::invalid_argument("grid must be 2D (rows, cols)");

        int grid_height = static_cast<int>(belief_grid.shape(0));   // rows
        int grid_width  = static_cast<int>(belief_grid.shape(1));   // columns

        if (start_c < 0 || start_c >= grid_width || start_r < 0 || start_r >= grid_height)
            throw std::invalid_argument("start_idx is outside the grid");
        if (range < 0)
            throw std::invalid_argument("range must be >= 0");

        return predictRadius(belief_grid.data(), start_c, start_r, grid_width, grid_height, range);
    }, py::arg("belief_grid"), py::arg("start_r"), py::arg("start_c"), py::arg("range"));


}