cmake_minimum_required(VERSION 3.16)
project(TensorForge VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Compiler warnings
add_compile_options(-Wall -Wextra -Wpedantic -O2)

# Include directories
include_directories(${CMAKE_SOURCE_DIR}/include)

# Library sources
file(GLOB_RECURSE LIB_SOURCES "src/*.cpp")

add_library(tensorforge STATIC ${LIB_SOURCES})
target_include_directories(tensorforge PUBLIC ${CMAKE_SOURCE_DIR}/include)

# Testing
enable_testing()

file(GLOB TEST_SOURCES "tests/test_*.cpp")
foreach(TEST_SRC ${TEST_SOURCES})
    get_filename_component(TEST_NAME ${TEST_SRC} NAME_WE)
    add_executable(${TEST_NAME} ${TEST_SRC})
    target_link_libraries(${TEST_NAME} PRIVATE tensorforge)
    add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})
endforeach()

# Benchmark executable (not a test)
add_executable(benchmark tests/benchmark.cpp)
target_link_libraries(benchmark PRIVATE tensorforge)
