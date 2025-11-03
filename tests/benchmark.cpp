#include "tensorforge/tensor.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/linalg.hpp"
#include "tensorforge/reduce.hpp"
#include "tensorforge/broadcast.hpp"
#include "tensorforge/nn.hpp"
#include "tensorforge/random.hpp"
#include <iostream>
#include <iomanip>
#include <chrono>
#include <string>
#include <functional>

using namespace tf;

struct BenchResult {
    std::string name;
    double time_ms;
    size_t iterations;
};

// Run a function repeatedly and measure average time
BenchResult bench(const std::string& name, std::function<void()> fn,
                  size_t warmup = 3, size_t iterations = 10) {
    // Warmup
    for (size_t i = 0; i < warmup; ++i) fn();

    auto t0 = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < iterations; ++i) fn();
    auto t1 = std::chrono::high_resolution_clock::now();

    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return {name, total_ms / static_cast<double>(iterations), iterations};
}

void print_header() {
    std::cout << "\n";
    std::cout << std::left << std::setw(45) << "Benchmark"
              << std::right << std::setw(12) << "Time (ms)"
              << std::setw(12) << "Iters" << "\n";
    std::cout << std::string(69, '-') << "\n";
}

void print_result(const BenchResult& r) {
    std::cout << std::left << std::setw(45) << r.name
              << std::right << std::setw(12) << std::fixed << std::setprecision(3) << r.time_ms
              << std::setw(12) << r.iterations << "\n";
}

int main() {
    manual_seed(42);

    std::cout << "=== TensorForge Performance Benchmarks ===\n";

    // ========== Matrix Multiplication ==========
    print_header();
    std::cout << "  Matrix Multiplication\n";

    {
        Tensor a = randn({128, 128}), b = randn({128, 128});
        print_result(bench("matmul 128x128 @ 128x128", [&]() { matmul(a, b); }));
    }
    {
        Tensor a = randn({256, 256}), b = randn({256, 256});
        print_result(bench("matmul 256x256 @ 256x256", [&]() { matmul(a, b); }));
    }
    {
        Tensor a = randn({512, 512}), b = randn({512, 512});
        print_result(bench("matmul 512x512 @ 512x512", [&]() { matmul(a, b); }, 2, 5));
    }

    // ========== Element-wise Operations ==========
    print_header();
    std::cout << "  Element-wise Operations (1M elements)\n";

    {
        Tensor a = randn({1000, 1000}), b = randn({1000, 1000});
        print_result(bench("add 1M elements", [&]() { add(a, b); }));
    }
    {
        Tensor a = randn({1000, 1000}), b = randn({1000, 1000});
        print_result(bench("mul 1M elements", [&]() { mul(a, b); }));
    }
    {
        Tensor a = randn({1000, 1000});
        print_result(bench("relu 1M elements", [&]() { relu(a); }));
    }
    {
        Tensor a = randn({1000, 1000});
        print_result(bench("sigmoid 1M elements", [&]() { sigmoid(a); }));
    }

    // ========== Softmax ==========
    print_header();
    std::cout << "  Softmax\n";

    {
        Tensor a = randn({1000, 100});
        print_result(bench("softmax [1000, 100]", [&]() { nn::softmax(a); }));
    }
    {
        Tensor a = randn({10000, 10});
        print_result(bench("softmax [10000, 10]", [&]() { nn::softmax(a); }));
    }

    // ========== Broadcasting ==========
    print_header();
    std::cout << "  Broadcasting\n";

    {
        Tensor a = randn({1000, 100}), b = randn({100});
        print_result(bench("broadcast_add [1000,100]+[100]", [&]() { broadcast_add(a, b); }));
    }

    // ========== Axis Reduction ==========
    print_header();
    std::cout << "  Axis Reductions\n";

    {
        Tensor a = randn({1000, 100});
        print_result(bench("sum axis=1 [1000,100]", [&]() { sum(a, 1); }));
    }
    {
        Tensor a = randn({1000, 100});
        print_result(bench("mean axis=1 [1000,100]", [&]() { mean(a, 1); }));
    }
    {
        Tensor a = randn({1000, 100});
        print_result(bench("max axis=1 [1000,100]", [&]() { max(a, 1); }));
    }

    // ========== Conv1d ==========
    print_header();
    std::cout << "  Conv1d\n";

    {
        nn::Conv1d conv(16, 32, 3, 1, 0, true);
        Tensor input = randn({32, 16, 100});
        print_result(bench("conv1d [32,16,100] k=3 -> [32,32,98]", [&]() { conv.forward(input); }));
    }
    {
        nn::Conv1d conv(16, 32, 5, 1, 2, true);
        Tensor input = randn({16, 16, 50});
        print_result(bench("conv1d [16,16,50] k=5 pad=2 -> [16,32,50]", [&]() { conv.forward(input); }));
    }

    // ========== In-place Operations ==========
    print_header();
    std::cout << "  In-place Operations (1M elements)\n";

    {
        Tensor a = randn({1000, 1000});
        print_result(bench("inplace += scalar 1M", [&]() { a += 1.0f; }));
    }
    {
        Tensor a = randn({1000, 1000}), b = randn({1000, 1000});
        print_result(bench("inplace += tensor 1M", [&]() { a += b; }));
    }

    std::cout << "\n=== Benchmark Complete ===\n";
    return 0;
}
