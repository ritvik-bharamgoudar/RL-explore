cmake_minimum_required(VERSION 3.15)                    
project(grid_tools LANGUAGES CXX)                      
set(CMAKE_CXX_STANDARD 17)                                # C++17 is needed 
set(CMAKE_CXX_STANDARD_REQUIRED ON)                       
find_package(pybind11 CONFIG REQUIRED)    
# builds the shared library               
pybind11_add_module(_cpp_grid_tools 
                    src/a_star.cpp 
                    src/bindings.cpp
                    src/sense_cells.cpp
                    )
target_include_directories(_cpp_grid_tools PRIVATE include)         
install(TARGETS _cpp_grid_tools LIBRARY DESTINATION grid_tools) 