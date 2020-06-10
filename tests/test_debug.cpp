#include "test_framework.hpp"
#include "tensorforge/debug.hpp"
#include "tensorforge/ops.hpp"
#include <limits>

using namespace tf;

// ===== has_nan: without NaN =====
TEST(debug_has_nan_false) {
    Tensor t = Tensor::from_vector({1, 2, 3, 4}, {4});
    ASSERT_FALSE(debug::has_nan(t));
}

// ===== has_nan: with NaN =====
TEST(debug_has_nan_true) {
    Tensor t = Tensor::from_vector({1, 2, 3, 4}, {4});
    t.at_flat(2) = std::numeric_limits<float>::quiet_NaN();
    ASSERT_TRUE(debug::has_nan(t));
}

// ===== has_inf: without Inf =====
TEST(debug_has_inf_false) {
    Tensor t = Tensor::from_vector({1, 2, 3}, {3});
    ASSERT_FALSE(debug::has_inf(t));
}

// ===== has_inf: with Inf =====
TEST(debug_has_inf_true) {
    Tensor t = Tensor::from_vector({1, 2, 3}, {3});
    t.at_flat(1) = std::numeric_limits<float>::infinity();
    ASSERT_TRUE(debug::has_inf(t));
}

// ===== is_finite: all finite =====
TEST(debug_is_finite_true) {
    Tensor t = Tensor::from_vector({1, 2, 3, 4, 5}, {5});
    ASSERT_TRUE(debug::is_finite(t));
}

// ===== is_finite: mixed =====
TEST(debug_is_finite_false_nan) {
    Tensor t = Tensor::from_vector({1, 2, 3}, {3});
    t.at_flat(0) = std::numeric_limits<float>::quiet_NaN();
    ASSERT_FALSE(debug::is_finite(t));
}

TEST(debug_is_finite_false_inf) {
    Tensor t = Tensor::from_vector({1, 2, 3}, {3});
    t.at_flat(0) = std::numeric_limits<float>::infinity();
    ASSERT_FALSE(debug::is_finite(t));
}

// ===== compare: identical tensors =====
TEST(debug_compare_identical) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4}, {4});
    Tensor b = Tensor::from_vector({1, 2, 3, 4}, {4});
    auto report = debug::compare(a, b);
    ASSERT_TRUE(report.equal);
    ASSERT_EQ(report.num_different, size_t(0));
    ASSERT_NEAR(report.max_diff, 0.0f, 1e-7f);
    ASSERT_NEAR(report.mean_diff, 0.0f, 1e-7f);
}

// ===== compare: different tensors =====
TEST(debug_compare_different) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4}, {4});
    Tensor b = Tensor::from_vector({1.1f, 2.0f, 3.0f, 4.5f}, {4});
    auto report = debug::compare(a, b, 0.05f);
    ASSERT_FALSE(report.equal);
    ASSERT_TRUE(report.num_different > 0);
    ASSERT_GT(report.max_diff, 0.05f);
}

// ===== summary: non-empty string =====
TEST(debug_summary_nonempty) {
    Tensor t = Tensor::from_vector({1, 2, 3}, {3});
    std::string s = debug::summary(t);
    ASSERT_TRUE(s.size() > 0);
    // Should contain shape info
    ASSERT_TRUE(s.find("Shape") != std::string::npos);
}

// ===== memory_bytes: correct size =====
TEST(debug_memory_bytes) {
    Tensor t = Tensor::zeros({10, 20});
    size_t bytes = debug::memory_bytes(t);
    ASSERT_EQ(bytes, size_t(10 * 20 * sizeof(float)));
}

// ===== format_tensor: non-empty string =====
TEST(debug_format_tensor_nonempty) {
    Tensor t = Tensor::from_vector({1.5f, 2.5f, 3.5f}, {3});
    std::string s = debug::format_tensor(t);
    ASSERT_TRUE(s.size() > 0);
    ASSERT_TRUE(s.find("Tensor") != std::string::npos);
}

// ===== format_tensor 2d =====
TEST(debug_format_tensor_2d) {
    Tensor t = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
    std::string s = debug::format_tensor(t, 2, 6);
    ASSERT_TRUE(s.size() > 0);
}

// ===== compare: shape mismatch =====
TEST(debug_compare_shape_mismatch) {
    Tensor a = Tensor::zeros({3});
    Tensor b = Tensor::zeros({4});
    auto report = debug::compare(a, b);
    ASSERT_FALSE(report.equal);
}

RUN_TESTS()
