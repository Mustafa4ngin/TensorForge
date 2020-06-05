#include "test_framework.hpp"
#include "tensorforge/tensor.hpp"

using namespace tf;

// ===== Tensor += Tensor =====
TEST(operator_plus_eq_tensor) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
    Tensor b = Tensor::from_vector({10, 20, 30, 40}, {2, 2});
    a += b;
    ASSERT_NEAR(a.at_flat(0), 11.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(1), 22.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(2), 33.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(3), 44.0f, 1e-5f);
}

// ===== Tensor -= Tensor =====
TEST(operator_minus_eq_tensor) {
    Tensor a = Tensor::from_vector({10, 20, 30}, {3});
    Tensor b = Tensor::from_vector({1, 2, 3}, {3});
    a -= b;
    ASSERT_NEAR(a.at_flat(0), 9.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(1), 18.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(2), 27.0f, 1e-5f);
}

// ===== Tensor *= Tensor =====
TEST(operator_mul_eq_tensor) {
    Tensor a = Tensor::from_vector({2, 3, 4, 5}, {4});
    Tensor b = Tensor::from_vector({10, 10, 10, 10}, {4});
    a *= b;
    ASSERT_NEAR(a.at_flat(0), 20.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(1), 30.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(2), 40.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(3), 50.0f, 1e-5f);
}

// ===== Tensor /= Tensor =====
TEST(operator_div_eq_tensor) {
    Tensor a = Tensor::from_vector({10, 20, 30}, {3});
    Tensor b = Tensor::from_vector({2, 4, 5}, {3});
    a /= b;
    ASSERT_NEAR(a.at_flat(0), 5.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(1), 5.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(2), 6.0f, 1e-5f);
}

// ===== Scalar += =====
TEST(operator_plus_eq_scalar) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    a += 10.0f;
    ASSERT_NEAR(a.at_flat(0), 11.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(1), 12.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(2), 13.0f, 1e-5f);
}

// ===== Scalar -= =====
TEST(operator_minus_eq_scalar) {
    Tensor a = Tensor::from_vector({10, 20, 30}, {3});
    a -= 5.0f;
    ASSERT_NEAR(a.at_flat(0), 5.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(1), 15.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(2), 25.0f, 1e-5f);
}

// ===== Scalar *= =====
TEST(operator_mul_eq_scalar) {
    Tensor a = Tensor::from_vector({2, 3, 4}, {3});
    a *= 3.0f;
    ASSERT_NEAR(a.at_flat(0), 6.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(1), 9.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(2), 12.0f, 1e-5f);
}

// ===== Scalar /= =====
TEST(operator_div_eq_scalar) {
    Tensor a = Tensor::from_vector({10, 20, 30}, {3});
    a /= 2.0f;
    ASSERT_NEAR(a.at_flat(0), 5.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(1), 10.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(2), 15.0f, 1e-5f);
}

// ===== Chained operations =====
TEST(operator_chained_inplace) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    // (a += 1) then *= 2  =>  [2, 3, 4] * 2 = [4, 6, 8]
    (a += 1.0f) *= 2.0f;
    ASSERT_NEAR(a.at_flat(0), 4.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(1), 6.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(2), 8.0f, 1e-5f);
}

// ===== Verify in-place modification =====
TEST(operator_inplace_modifies_original) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4}, {4});
    float* ptr_before = a.data_ptr();
    a += 100.0f;
    float* ptr_after = a.data_ptr();
    // Same underlying storage pointer
    ASSERT_TRUE(ptr_before == ptr_after);
    ASSERT_NEAR(a.at_flat(0), 101.0f, 1e-5f);
    ASSERT_NEAR(a.at_flat(3), 104.0f, 1e-5f);
}

// ===== Shape mismatch throws =====
TEST(operator_shape_mismatch_throws) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    Tensor b = Tensor::from_vector({1, 2, 3, 4}, {4});
    ASSERT_THROW(a += b, std::invalid_argument);
    ASSERT_THROW(a -= b, std::invalid_argument);
    ASSERT_THROW(a *= b, std::invalid_argument);
    ASSERT_THROW(a /= b, std::invalid_argument);
}

// ===== 2D tensor in-place =====
TEST(operator_inplace_2d) {
    Tensor a = Tensor::ones({3, 3});
    Tensor b = Tensor::full({3, 3}, 2.0f);
    a *= b;
    for (size_t i = 0; i < 9; ++i) {
        ASSERT_NEAR(a.at_flat(i), 2.0f, 1e-5f);
    }
    a /= b;
    for (size_t i = 0; i < 9; ++i) {
        ASSERT_NEAR(a.at_flat(i), 1.0f, 1e-5f);
    }
}

RUN_TESTS()
