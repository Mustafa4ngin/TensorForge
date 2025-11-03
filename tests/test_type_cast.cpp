#include "test_framework.hpp"
#include "tensorforge/tensor.hpp"

using namespace tf;

TEST(to_dtype_same_type_returns_clone) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
    Tensor b = a.to_dtype(DType::Float32);
    ASSERT_EQ(b.dtype(), DType::Float32);
    ASSERT_EQ(b.shape(), a.shape());
    ASSERT_NEAR(b.at({0, 0}), 1.0f, 1e-5);
    ASSERT_NEAR(b.at({1, 1}), 4.0f, 1e-5);
    // Ensure it's a clone (modifying b doesn't affect a)
    b.at_flat(0) = 99.0f;
    ASSERT_NEAR(a.at_flat(0), 1.0f, 1e-5);
}

TEST(to_dtype_float64_preserves_shape_and_data) {
    Tensor a = Tensor::from_vector({10, 20, 30}, {3});
    Tensor b = a.to_dtype(DType::Float64);
    ASSERT_EQ(b.dtype(), DType::Float64);
    ASSERT_EQ(b.numel(), size_t(3));
    ASSERT_EQ(b.shape(), a.shape());
    // Data is still stored as float internally, values should be preserved
    ASSERT_NEAR(b.at_flat(0), 10.0f, 1e-5);
    ASSERT_NEAR(b.at_flat(2), 30.0f, 1e-5);
}

TEST(to_float32_returns_float32_clone) {
    Tensor a = Tensor::full({3, 3}, 7.5f);
    Tensor b = a.to_float32();
    ASSERT_EQ(b.dtype(), DType::Float32);
    ASSERT_EQ(b.numel(), a.numel());
    for (size_t i = 0; i < b.numel(); ++i) {
        ASSERT_NEAR(b.at_flat(i), 7.5f, 1e-5);
    }
    // Ensure independence
    b.fill_(0.0f);
    ASSERT_NEAR(a.at_flat(0), 7.5f, 1e-5);
}

TEST(to_float64_returns_float64) {
    Tensor a = Tensor::ones({4, 2});
    Tensor b = a.to_float64();
    ASSERT_EQ(b.dtype(), DType::Float64);
    ASSERT_EQ(b.ndim(), size_t(2));
    ASSERT_EQ(b.dim(0), size_t(4));
    ASSERT_EQ(b.dim(1), size_t(2));
    for (size_t i = 0; i < b.numel(); ++i) {
        ASSERT_NEAR(b.at_flat(i), 1.0f, 1e-5);
    }
}

TEST(to_dtype_roundtrip) {
    Tensor a = Tensor::from_vector({1.5f, 2.5f, 3.5f, 4.5f}, {4});
    Tensor b = a.to_dtype(DType::Float64);
    Tensor c = b.to_dtype(DType::Float32);
    ASSERT_EQ(c.dtype(), DType::Float32);
    ASSERT_EQ(c.numel(), a.numel());
    for (size_t i = 0; i < a.numel(); ++i) {
        ASSERT_NEAR(c.at_flat(i), a.at_flat(i), 1e-5);
    }
}

RUN_TESTS()
