#include "test_framework.hpp"
#include "tensorforge/tensor.hpp"
#include "tensorforge/random.hpp"

using namespace tf;

TEST(rand_like_shape_and_range) {
    manual_seed(123);
    Tensor a = Tensor::ones({3, 4});
    Tensor r = Tensor::rand_like(a);
    ASSERT_EQ(r.shape(), a.shape());
    ASSERT_EQ(r.dtype(), a.dtype());
    for (size_t i = 0; i < r.numel(); ++i) {
        ASSERT_GE(r.at_flat(i), 0.0f);
        ASSERT_LT(r.at_flat(i), 1.0f);
    }
}

TEST(randn_like_shape_and_dtype) {
    manual_seed(456);
    Tensor a = Tensor::zeros({5, 2});
    Tensor r = Tensor::randn_like(a);
    ASSERT_EQ(r.shape(), a.shape());
    ASSERT_EQ(r.dtype(), a.dtype());
    // Check that at least one value is non-zero (extremely likely with normal dist)
    bool has_nonzero = false;
    for (size_t i = 0; i < r.numel(); ++i) {
        if (std::abs(r.at_flat(i)) > 1e-9f) has_nonzero = true;
    }
    ASSERT_TRUE(has_nonzero);
}

TEST(empty_allocates_correct_shape) {
    Tensor e = Tensor::empty({4, 3});
    ASSERT_EQ(e.ndim(), size_t(2));
    ASSERT_EQ(e.dim(0), size_t(4));
    ASSERT_EQ(e.dim(1), size_t(3));
    ASSERT_EQ(e.numel(), size_t(12));
    ASSERT_EQ(e.dtype(), DType::Float32);
    // We can write to it without error
    e.fill_(42.0f);
    ASSERT_NEAR(e.at_flat(0), 42.0f, 1e-5);
}

TEST(empty_with_dtype) {
    Tensor e = Tensor::empty({2, 2}, DType::Float64);
    ASSERT_EQ(e.dtype(), DType::Float64);
    ASSERT_EQ(e.numel(), size_t(4));
}

TEST(logspace_base10) {
    Tensor t = Tensor::logspace(0, 3, 4); // 10^0, 10^1, 10^2, 10^3
    ASSERT_EQ(t.numel(), size_t(4));
    ASSERT_NEAR(t.at_flat(0), 1.0f, 1e-3);
    ASSERT_NEAR(t.at_flat(1), 10.0f, 1e-2);
    ASSERT_NEAR(t.at_flat(2), 100.0f, 1e-1);
    ASSERT_NEAR(t.at_flat(3), 1000.0f, 1.0f);
}

TEST(logspace_base2) {
    Tensor t = Tensor::logspace(0, 4, 5, 2.0f); // 2^0..2^4
    ASSERT_EQ(t.numel(), size_t(5));
    ASSERT_NEAR(t.at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(t.at_flat(1), 2.0f, 1e-4);
    ASSERT_NEAR(t.at_flat(2), 4.0f, 1e-3);
    ASSERT_NEAR(t.at_flat(3), 8.0f, 1e-2);
    ASSERT_NEAR(t.at_flat(4), 16.0f, 1e-2);
}

RUN_TESTS()
