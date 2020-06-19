#include "test_framework.hpp"
#include "tensorforge/ops.hpp"
#include <limits>

using namespace tf;

TEST(logical_and_basic) {
    Tensor a = Tensor::from_vector({1, 0, 1, 0}, {4});
    Tensor b = Tensor::from_vector({1, 1, 0, 0}, {4});
    Tensor r = logical_and(a, b);
    ASSERT_NEAR(r.at_flat(0), 1.0f, 1e-5); // T AND T = T
    ASSERT_NEAR(r.at_flat(1), 0.0f, 1e-5); // F AND T = F
    ASSERT_NEAR(r.at_flat(2), 0.0f, 1e-5); // T AND F = F
    ASSERT_NEAR(r.at_flat(3), 0.0f, 1e-5); // F AND F = F
}

TEST(logical_or_basic) {
    Tensor a = Tensor::from_vector({1, 0, 1, 0}, {4});
    Tensor b = Tensor::from_vector({1, 1, 0, 0}, {4});
    Tensor r = logical_or(a, b);
    ASSERT_NEAR(r.at_flat(0), 1.0f, 1e-5); // T OR T = T
    ASSERT_NEAR(r.at_flat(1), 1.0f, 1e-5); // F OR T = T
    ASSERT_NEAR(r.at_flat(2), 1.0f, 1e-5); // T OR F = T
    ASSERT_NEAR(r.at_flat(3), 0.0f, 1e-5); // F OR F = F
}

TEST(logical_not_basic) {
    Tensor a = Tensor::from_vector({1, 0, 3.5f, 0}, {4});
    Tensor r = logical_not(a);
    ASSERT_NEAR(r.at_flat(0), 0.0f, 1e-5); // NOT T = F
    ASSERT_NEAR(r.at_flat(1), 1.0f, 1e-5); // NOT F = T
    ASSERT_NEAR(r.at_flat(2), 0.0f, 1e-5); // NOT 3.5 (truthy) = F
    ASSERT_NEAR(r.at_flat(3), 1.0f, 1e-5); // NOT F = T
}

TEST(logical_xor_basic) {
    Tensor a = Tensor::from_vector({1, 0, 1, 0}, {4});
    Tensor b = Tensor::from_vector({1, 1, 0, 0}, {4});
    Tensor r = logical_xor(a, b);
    ASSERT_NEAR(r.at_flat(0), 0.0f, 1e-5); // T XOR T = F
    ASSERT_NEAR(r.at_flat(1), 1.0f, 1e-5); // F XOR T = T
    ASSERT_NEAR(r.at_flat(2), 1.0f, 1e-5); // T XOR F = T
    ASSERT_NEAR(r.at_flat(3), 0.0f, 1e-5); // F XOR F = F
}

TEST(isnan_basic) {
    float nan_val = std::numeric_limits<float>::quiet_NaN();
    Tensor a = Tensor::from_vector({1.0f, nan_val, 0.0f, nan_val}, {4});
    Tensor r = isnan(a);
    ASSERT_NEAR(r.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(r.at_flat(1), 1.0f, 1e-5);
    ASSERT_NEAR(r.at_flat(2), 0.0f, 1e-5);
    ASSERT_NEAR(r.at_flat(3), 1.0f, 1e-5);
}

TEST(isinf_basic) {
    float inf_val = std::numeric_limits<float>::infinity();
    Tensor a = Tensor::from_vector({1.0f, inf_val, -inf_val, 0.0f}, {4});
    Tensor r = isinf(a);
    ASSERT_NEAR(r.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(r.at_flat(1), 1.0f, 1e-5);
    ASSERT_NEAR(r.at_flat(2), 1.0f, 1e-5);
    ASSERT_NEAR(r.at_flat(3), 0.0f, 1e-5);
}

TEST(isfinite_basic) {
    float inf_val = std::numeric_limits<float>::infinity();
    float nan_val = std::numeric_limits<float>::quiet_NaN();
    Tensor a = Tensor::from_vector({1.0f, inf_val, nan_val, -2.0f}, {4});
    Tensor r = isfinite(a);
    ASSERT_NEAR(r.at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(r.at_flat(1), 0.0f, 1e-5);
    ASSERT_NEAR(r.at_flat(2), 0.0f, 1e-5);
    ASSERT_NEAR(r.at_flat(3), 1.0f, 1e-5);
}

TEST(logical_shape_mismatch) {
    Tensor a = Tensor::ones({3});
    Tensor b = Tensor::ones({4});
    ASSERT_THROW(logical_and(a, b), std::invalid_argument);
    ASSERT_THROW(logical_or(a, b), std::invalid_argument);
    ASSERT_THROW(logical_xor(a, b), std::invalid_argument);
}

RUN_TESTS()
