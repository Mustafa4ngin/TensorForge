cmake_minimum_required(VERSION 3.16)
project(TensorForge VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Compiler warnings (applied to all)
add_compile_options(-Wall -Wextra -Wpedantic)

# Optimization flags per build type (CRITICAL fix: proper Release -O3 -march=native -flto)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build." FORCE)
endif()
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    add_compile_options(-O3 -march=native -flto -DNDEBUG)
elseif(CMAKE_BUILD_TYPE STREQUAL "Debug")
    add_compile_options(-O0 -g)
endif()

# Include directories
include_directories(${CMAKE_SOURCE_DIR}/include)

# Explicit library sources (no GLOB_RECURSE for build reliability and IDE consistency)
set(LIB_SOURCES
    src/autograd.cpp
    src/broadcast.cpp
    src/dataloader.cpp
    src/debug.cpp
    src/distance.cpp
    src/functional.cpp
    src/init.cpp
    src/interpolate.cpp
    src/linalg.cpp
    src/loss.cpp
    src/memory_pool.cpp
    src/nn.cpp
    src/ops.cpp
    src/optimizer.cpp
    src/random.cpp
    src/reduce.cpp
    src/serialize.cpp
    src/shape.cpp
    src/stats.cpp
    src/storage.cpp
    src/svd.cpp
    src/fft.cpp
    src/conv.cpp
    src/sparse.cpp
    src/transformer.cpp
    src/solvers.cpp
    src/metrics.cpp
    src/tensor.cpp
    src/tensor_ops.cpp
    src/training.cpp
    src/window.cpp
)

add_library(tensorforge STATIC ${LIB_SOURCES})
target_include_directories(tensorforge PUBLIC ${CMAKE_SOURCE_DIR}/include)

# Testing
enable_testing()

# Explicit test sources (no GLOB)
set(TEST_SOURCES
    tests/test_attention.cpp
    tests/test_autograd.cpp
    tests/test_broadcast.cpp
    tests/test_creation.cpp
    tests/test_dataloader.cpp
    tests/test_debug.cpp
    tests/test_distance.cpp
    tests/test_edge_cases.cpp
    tests/test_functional.cpp
    tests/test_gru.cpp
    tests/test_init.cpp
    tests/test_integration_advanced.cpp
    tests/test_integration.cpp
    tests/test_interpolate.cpp
    tests/test_linalg_advanced.cpp
    tests/test_linalg.cpp
    tests/test_logical.cpp
    tests/test_memory_pool.cpp
    tests/test_model_save.cpp
    tests/test_nn.cpp
    tests/test_nn_layers.cpp
    tests/test_operators.cpp
    tests/test_ops.cpp
    tests/test_optimizer.cpp
    tests/test_reduce.cpp
    tests/test_schedulers.cpp
    tests/test_serialize.cpp
    tests/test_shape.cpp
    tests/test_stats.cpp
    tests/test_storage.cpp
    tests/test_svd.cpp
    tests/test_fft.cpp
    tests/test_conv.cpp
    tests/test_sparse.cpp
    tests/test_loss.cpp
    tests/test_transformer.cpp
    tests/test_solvers.cpp
    tests/test_metrics.cpp

    tests/test_tensor.cpp
    tests/test_tensor_ops.cpp
    tests/test_training.cpp
    tests/test_type_cast.cpp
    tests/test_window.cpp
)

foreach(TEST_SRC ${TEST_SOURCES})
    get_filename_component(TEST_NAME ${TEST_SRC} NAME_WE)
    add_executable(${TEST_NAME} ${TEST_SRC})
    target_link_libraries(${TEST_NAME} PRIVATE tensorforge)
    add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})
endforeach()

# Benchmark executable (optional, not part of ctest by default)
option(BUILD_BENCHMARK "Build the benchmark executable" OFF)
if(BUILD_BENCHMARK)
    add_executable(benchmark tests/benchmark.cpp)
    target_link_libraries(benchmark PRIVATE tensorforge)
endif()
