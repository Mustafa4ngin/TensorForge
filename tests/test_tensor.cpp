#include "test_framework.hpp"
#include "tensorforge/tensor.hpp"

using namespace tf;

TEST(tensor_zeros) {
    Tensor t = Tensor::zeros({3, 4});
    ASSERT_EQ(t.ndim(), size_t(2));
    ASSERT_EQ(t.numel(), size_t(12));
    for (size_t i = 0; i < 12; ++i) {
        ASSERT_NEAR(t.at_flat(i), 0.0f, 1e-9);
    }
}

TEST(tensor_ones) {
    Tensor t = Tensor::ones({2, 3});
    for (size_t i = 0; i < 6; ++i) {
        ASSERT_NEAR(t.at_flat(i), 1.0f, 1e-9);
    }
}

TEST(tensor_full) {
    Tensor t = Tensor::full({2, 2}, 3.14f);
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_NEAR(t.at_flat(i), 3.14f, 1e-5);
    }
}

TEST(tensor_arange) {
    Tensor t = Tensor::arange(0, 5, 1);
    ASSERT_EQ(t.numel(), size_t(5));
    ASSERT_NEAR(t.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(t.at_flat(4), 4.0f, 1e-5);
}

TEST(tensor_arange_step) {
    Tensor t = Tensor::arange(0, 1, 0.25f);
    ASSERT_EQ(t.numel(), size_t(4));
    ASSERT_NEAR(t.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(t.at_flat(1), 0.25f, 1e-5);
    ASSERT_NEAR(t.at_flat(3), 0.75f, 1e-5);
}

TEST(tensor_linspace) {
    Tensor t = Tensor::linspace(0, 1, 5);
    ASSERT_EQ(t.numel(), size_t(5));
    ASSERT_NEAR(t.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(t.at_flat(2), 0.5f, 1e-5);
    ASSERT_NEAR(t.at_flat(4), 1.0f, 1e-5);
}

TEST(tensor_eye) {
    Tensor t = Tensor::eye(3);
    ASSERT_NEAR(t.at({0, 0}), 1.0f, 1e-9);
    ASSERT_NEAR(t.at({1, 1}), 1.0f, 1e-9);
    ASSERT_NEAR(t.at({2, 2}), 1.0f, 1e-9);
    ASSERT_NEAR(t.at({0, 1}), 0.0f, 1e-9);
    ASSERT_NEAR(t.at({1, 0}), 0.0f, 1e-9);
}

TEST(tensor_from_vector) {
    std::vector<float> data = {1, 2, 3, 4, 5, 6};
    Tensor t = Tensor::from_vector(data, {2, 3});
    ASSERT_NEAR(t.at({0, 0}), 1.0f, 1e-9);
    ASSERT_NEAR(t.at({0, 2}), 3.0f, 1e-9);
    ASSERT_NEAR(t.at({1, 0}), 4.0f, 1e-9);
    ASSERT_NEAR(t.at({1, 2}), 6.0f, 1e-9);
}

TEST(tensor_from_vector_mismatch) {
    std::vector<float> data = {1, 2, 3};
    ASSERT_THROW(Tensor::from_vector(data, {2, 3}), std::invalid_argument);
}

TEST(tensor_scalar) {
    Tensor t = Tensor::scalar(42.0f);
    ASSERT_EQ(t.ndim(), size_t(0));
    ASSERT_EQ(t.numel(), size_t(1));
    ASSERT_NEAR(t.item(), 42.0f, 1e-5);
}

TEST(tensor_item_non_scalar) {
    Tensor t = Tensor::ones({2, 3});
    ASSERT_THROW(t.item(), std::runtime_error);
}

TEST(tensor_reshape) {
    Tensor t = Tensor::arange(0, 12, 1);
    Tensor r = t.reshape({3, 4});
    ASSERT_EQ(r.ndim(), size_t(2));
    ASSERT_EQ(r.dim(0), size_t(3));
    ASSERT_EQ(r.dim(1), size_t(4));
    ASSERT_NEAR(r.at({0, 0}), 0.0f, 1e-5);
    ASSERT_NEAR(r.at({2, 3}), 11.0f, 1e-5);
}

TEST(tensor_flatten) {
    Tensor t = Tensor::ones({2, 3, 4});
    Tensor f = t.flatten();
    ASSERT_EQ(f.ndim(), size_t(1));
    ASSERT_EQ(f.numel(), size_t(24));
}

TEST(tensor_squeeze) {
    Tensor t = Tensor::ones({1, 3, 1, 4});
    Tensor s = t.squeeze();
    ASSERT_EQ(s.ndim(), size_t(2));
    ASSERT_EQ(s.dim(0), size_t(3));
    ASSERT_EQ(s.dim(1), size_t(4));
}

TEST(tensor_unsqueeze) {
    Tensor t = Tensor::ones({3, 4});
    Tensor u = t.unsqueeze(0);
    ASSERT_EQ(u.ndim(), size_t(3));
    ASSERT_EQ(u.dim(0), size_t(1));
    ASSERT_EQ(u.dim(1), size_t(3));
    ASSERT_EQ(u.dim(2), size_t(4));
}

TEST(tensor_clone) {
    Tensor t = Tensor::full({2, 2}, 5.0f);
    Tensor c = t.clone();
    c.at_flat(0) = 99.0f;
    ASSERT_NEAR(t.at_flat(0), 5.0f, 1e-9);
    ASSERT_NEAR(c.at_flat(0), 99.0f, 1e-9);
}

TEST(tensor_fill) {
    Tensor t = Tensor::zeros({3, 3});
    t.fill_(7.0f);
    for (size_t i = 0; i < 9; ++i) {
        ASSERT_NEAR(t.at_flat(i), 7.0f, 1e-9);
    }
}

TEST(tensor_allclose_same) {
    Tensor a = Tensor::ones({3, 3});
    Tensor b = Tensor::ones({3, 3});
    ASSERT_TRUE(a.allclose(b));
}

TEST(tensor_allclose_different) {
    Tensor a = Tensor::ones({3, 3});
    Tensor b = Tensor::full({3, 3}, 1.1f);
    ASSERT_FALSE(a.allclose(b, 1e-5f, 1e-8f));
}

TEST(tensor_allclose_within_tolerance) {
    Tensor a = Tensor::full({2}, 1.0f);
    Tensor b = Tensor::full({2}, 1.0f + 1e-7f);
    ASSERT_TRUE(a.allclose(b, 1e-5f, 1e-6f));
}

TEST(tensor_requires_grad) {
    Tensor t = Tensor::ones({3, 3});
    ASSERT_FALSE(t.requires_grad());
    t.set_requires_grad(true);
    ASSERT_TRUE(t.requires_grad());
}

TEST(tensor_zero_grad) {
    Tensor t = Tensor::ones({2, 2});
    t.set_requires_grad(true);
    t.grad().fill_(5.0f);
    t.zero_grad();
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_NEAR(t.grad().at_flat(i), 0.0f, 1e-9);
    }
}

TEST(tensor_to_string) {
    Tensor t = Tensor::ones({2, 3});
    std::string s = t.to_string();
    ASSERT_TRUE(s.find("Tensor") != std::string::npos);
    ASSERT_TRUE(s.find("2") != std::string::npos);
    ASSERT_TRUE(s.find("3") != std::string::npos);
}

TEST(tensor_at_out_of_range) {
    Tensor t = Tensor::zeros({2, 3});
    ASSERT_THROW(t.at({5, 0}), std::out_of_range);
    ASSERT_THROW(t.at({0, 5}), std::out_of_range);
}

TEST(tensor_flat_index_out_of_range) {
    Tensor t = Tensor::zeros({3});
    ASSERT_THROW(t.at_flat(10), std::out_of_range);
}

TEST(tensor_contiguous) {
    Tensor t = Tensor::ones({3, 4});
    ASSERT_TRUE(t.is_contiguous());
    Tensor c = t.contiguous();
    ASSERT_TRUE(c.is_contiguous());
}

TEST(tensor_3d_indexing) {
    Tensor t = Tensor::zeros({2, 3, 4});
    t.at({1, 2, 3}) = 42.0f;
    ASSERT_NEAR(t.at({1, 2, 3}), 42.0f, 1e-9);
    ASSERT_NEAR(t.at({0, 0, 0}), 0.0f, 1e-9);
}

TEST(tensor_reshape_preserves_data) {
    std::vector<float> data = {1, 2, 3, 4, 5, 6, 7, 8};
    Tensor t = Tensor::from_vector(data, {2, 4});
    Tensor r = t.reshape({4, 2});
    ASSERT_NEAR(r.at({0, 0}), 1.0f, 1e-9);
    ASSERT_NEAR(r.at({0, 1}), 2.0f, 1e-9);
    ASSERT_NEAR(r.at({3, 1}), 8.0f, 1e-9);
}

RUN_TESTS()
