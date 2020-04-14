#include "test_framework.hpp"
#include "tensorforge/broadcast.hpp"

using namespace tf;

TEST(broadcast_same_shape) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
    Tensor b = Tensor::from_vector({5, 6, 7, 8}, {2, 2});
    Tensor c = broadcast_add(a, b);
    ASSERT_NEAR(c.at({0,0}), 6.0f, 1e-5);
    ASSERT_NEAR(c.at({1,1}), 12.0f, 1e-5);
}

TEST(broadcast_scalar_to_vector) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    Tensor b = Tensor::scalar(10.0f);
    Tensor c = broadcast_add(a, b);
    ASSERT_EQ(c.dim(0), size_t(3));
    ASSERT_NEAR(c.at_flat(0), 11.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 13.0f, 1e-5);
}

TEST(broadcast_row_to_matrix) {
    // [2,3] + [1,3] -> broadcast row to each row
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    Tensor b = Tensor::from_vector({10, 20, 30}, {1, 3});
    Tensor c = broadcast_add(a, b);
    ASSERT_EQ(c.dim(0), size_t(2));
    ASSERT_EQ(c.dim(1), size_t(3));
    ASSERT_NEAR(c.at({0,0}), 11.0f, 1e-5);
    ASSERT_NEAR(c.at({0,2}), 33.0f, 1e-5);
    ASSERT_NEAR(c.at({1,0}), 14.0f, 1e-5);
    ASSERT_NEAR(c.at({1,2}), 36.0f, 1e-5);
}

TEST(broadcast_col_to_matrix) {
    // [2,3] + [2,1] -> broadcast col to each column
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    Tensor b = Tensor::from_vector({10, 20}, {2, 1});
    Tensor c = broadcast_add(a, b);
    ASSERT_NEAR(c.at({0,0}), 11.0f, 1e-5);
    ASSERT_NEAR(c.at({0,2}), 13.0f, 1e-5);
    ASSERT_NEAR(c.at({1,0}), 24.0f, 1e-5);
}

TEST(broadcast_1d_to_2d) {
    // [3] + [2,3] -> prepend dimension
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    Tensor b = Tensor::from_vector({10, 20, 30, 40, 50, 60}, {2, 3});
    Tensor c = broadcast_add(a, b);
    ASSERT_EQ(c.dim(0), size_t(2));
    ASSERT_EQ(c.dim(1), size_t(3));
    ASSERT_NEAR(c.at({0,0}), 11.0f, 1e-5);
    ASSERT_NEAR(c.at({1,2}), 63.0f, 1e-5);
}

TEST(broadcast_mul) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    Tensor b = Tensor::from_vector({2, 3, 4}, {3});
    Tensor c = broadcast_mul(a, b);
    ASSERT_NEAR(c.at({0,0}), 2.0f, 1e-5);
    ASSERT_NEAR(c.at({0,1}), 6.0f, 1e-5);
    ASSERT_NEAR(c.at({1,2}), 24.0f, 1e-5);
}

TEST(broadcast_sub) {
    Tensor a = Tensor::from_vector({10, 20, 30}, {3});
    Tensor b = Tensor::scalar(5.0f);
    Tensor c = broadcast_sub(a, b);
    ASSERT_NEAR(c.at_flat(0), 5.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 25.0f, 1e-5);
}

TEST(broadcast_div) {
    Tensor a = Tensor::from_vector({10, 20, 30, 40}, {2, 2});
    Tensor b = Tensor::from_vector({10, 20}, {2, 1});
    Tensor c = broadcast_div(a, b);
    ASSERT_NEAR(c.at({0,0}), 1.0f, 1e-5);
    ASSERT_NEAR(c.at({0,1}), 2.0f, 1e-5);
    ASSERT_NEAR(c.at({1,0}), 1.5f, 1e-5);
    ASSERT_NEAR(c.at({1,1}), 2.0f, 1e-5);
}

TEST(broadcast_3d) {
    // [2,1,4] + [3,1] -> [2,3,4]
    Tensor a = Tensor::ones({2, 1, 4});
    Tensor b = Tensor::full({3, 1}, 2.0f);
    Tensor c = broadcast_add(a, b);
    ASSERT_EQ(c.dim(0), size_t(2));
    ASSERT_EQ(c.dim(1), size_t(3));
    ASSERT_EQ(c.dim(2), size_t(4));
    ASSERT_NEAR(c.at({0,0,0}), 3.0f, 1e-5);
    ASSERT_NEAR(c.at({1,2,3}), 3.0f, 1e-5);
}

TEST(broadcast_to_basic) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {1, 3});
    Tensor b = broadcast_to(a, {4, 3});
    ASSERT_EQ(b.dim(0), size_t(4));
    ASSERT_EQ(b.dim(1), size_t(3));
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_NEAR(b.at({i, 0}), 1.0f, 1e-5);
        ASSERT_NEAR(b.at({i, 1}), 2.0f, 1e-5);
        ASSERT_NEAR(b.at({i, 2}), 3.0f, 1e-5);
    }
}

TEST(broadcast_to_scalar) {
    Tensor a = Tensor::scalar(5.0f);
    Tensor b = broadcast_to(a, {3, 4});
    ASSERT_EQ(b.dim(0), size_t(3));
    ASSERT_EQ(b.dim(1), size_t(4));
    for (size_t i = 0; i < 12; ++i) {
        ASSERT_NEAR(b.at_flat(i), 5.0f, 1e-5);
    }
}

TEST(unbroadcast_identity) {
    Tensor grad = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
    Tensor result = unbroadcast(grad, {2, 2});
    ASSERT_TRUE(result.allclose(grad));
}

TEST(unbroadcast_sum_rows) {
    // grad [2,3] -> original [1,3]: sum over rows
    Tensor grad = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    Tensor result = unbroadcast(grad, {1, 3});
    ASSERT_EQ(result.dim(0), size_t(1));
    ASSERT_EQ(result.dim(1), size_t(3));
    ASSERT_NEAR(result.at({0,0}), 5.0f, 1e-5); // 1+4
    ASSERT_NEAR(result.at({0,1}), 7.0f, 1e-5); // 2+5
    ASSERT_NEAR(result.at({0,2}), 9.0f, 1e-5); // 3+6
}

TEST(unbroadcast_sum_cols) {
    // grad [2,3] -> original [2,1]: sum over columns
    Tensor grad = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    Tensor result = unbroadcast(grad, {2, 1});
    ASSERT_NEAR(result.at({0,0}), 6.0f, 1e-5);  // 1+2+3
    ASSERT_NEAR(result.at({1,0}), 15.0f, 1e-5); // 4+5+6
}

TEST(unbroadcast_to_scalar) {
    Tensor grad = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    Shape scalar_shape({});
    Tensor result = unbroadcast(grad, scalar_shape);
    ASSERT_EQ(result.numel(), size_t(1));
    ASSERT_NEAR(result.at_flat(0), 21.0f, 1e-5);
}

TEST(unbroadcast_prepended_dim) {
    // grad [3,4] -> original [4]: sum over prepended dim
    Tensor grad = Tensor::ones({3, 4});
    Tensor result = unbroadcast(grad, {4});
    ASSERT_EQ(result.numel(), size_t(4));
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_NEAR(result.at_flat(i), 3.0f, 1e-5);
    }
}

TEST(broadcast_custom_binary) {
    Tensor a = Tensor::from_vector({2, 4, 6}, {3});
    Tensor b = Tensor::from_vector({1, 2, 3}, {3, 1});
    // a: [3], b: [3,1] -> [3,3]
    Tensor c = broadcast_binary(a, b,
        [](float x, float y) { return x * y; });
    ASSERT_EQ(c.dim(0), size_t(3));
    ASSERT_EQ(c.dim(1), size_t(3));
    ASSERT_NEAR(c.at({0,0}), 2.0f, 1e-5);  // 2*1
    ASSERT_NEAR(c.at({1,1}), 8.0f, 1e-5);  // 4*2
    ASSERT_NEAR(c.at({2,2}), 18.0f, 1e-5); // 6*3
}

TEST(broadcast_incompatible) {
    Tensor a = Tensor::ones({3, 4});
    Tensor b = Tensor::ones({3, 5});
    ASSERT_THROW(broadcast_add(a, b), std::invalid_argument);
}

RUN_TESTS()
