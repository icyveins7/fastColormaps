cmake_minimum_required(VERSION 3.16)

project(fastColormaps LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_executable(lut_baseline src/main.cpp)
target_include_directories(lut_baseline PRIVATE include)
target_compile_features(lut_baseline PRIVATE cxx_std_17)
