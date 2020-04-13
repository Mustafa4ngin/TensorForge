#include "test_framework.hpp"
#include "tensorforge/ops.hpp"
#include <cmath>

using namespace tf;

TEST(ops_add) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
    Tensor b = Tensor::from_vector({5, 6, 7, 8}, {2, 2});
    Tensor c = add(a, b);
    ASSERT_NEAR(c.at({0,0}), 6.0f, 1e-5);
    ASSERT_NEAR(c.at({1,1}), 12.0f, 1e-5);
}

TEST(ops_sub) {
    Tensor a = Tensor::from_vector({10, 20, 30}, {3});
    Tensor b = Tensor::from_vector({1, 2, 3}, {3});
    Tensor c = sub(a, b);
    ASSERT_NEAR(c.at_flat(0), 9.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 27.0f, 1e-5);
}

TEST(ops_mul) {
    Tensor a = Tensor::from_vector({2, 3, 4}, {3});
    Tensor b = Tensor::from_vector({5, 6, 7}, {3});
    Tensor c = mul(a, b);
    ASSERT_NEAR(c.at_flat(0), 10.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), 18.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 28.0f, 1e-5);
}

TEST(ops_div) {
    Tensor a = Tensor::from_vector({10, 20, 30}, {3});
    Tensor b = Tensor::from_vector({2, 5, 10}, {3});
    Tensor c = div(a, b);
    ASSERT_NEAR(c.at_flat(0), 5.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), 4.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 3.0f, 1e-5);
}

TEST(ops_pow) {
    Tensor a = Tensor::from_vector({2, 3, 4}, {3});
    Tensor c = pow(a, 2.0f);
    ASSERT_NEAR(c.at_flat(0), 4.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), 9.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 16.0f, 1e-5);
}

TEST(ops_scalar_add) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    Tensor c = add(a, 10.0f);
    ASSERT_NEAR(c.at_flat(0), 11.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 13.0f, 1e-5);
}

TEST(ops_scalar_mul) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    Tensor c = mul(a, 3.0f);
    ASSERT_NEAR(c.at_flat(0), 3.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 9.0f, 1e-5);
}

TEST(ops_scalar_left) {
    Tensor a = Tensor::from_vector({2, 4}, {2});
    Tensor c = sub(10.0f, a);
    ASSERT_NEAR(c.at_flat(0), 8.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), 6.0f, 1e-5);
}

TEST(ops_neg) {
    Tensor a = Tensor::from_vector({1, -2, 3}, {3});
    Tensor c = neg(a);
    ASSERT_NEAR(c.at_flat(0), -1.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), 2.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), -3.0f, 1e-5);
}

TEST(ops_abs) {
    Tensor a = Tensor::from_vector({-3, 0, 5, -1}, {4});
    Tensor c = abs(a);
    ASSERT_NEAR(c.at_flat(0), 3.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), 0.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 5.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(3), 1.0f, 1e-5);
}

TEST(ops_sqrt) {
    Tensor a = Tensor::from_vector({4, 9, 16}, {3});
    Tensor c = sqrt(a);
    ASSERT_NEAR(c.at_flat(0), 2.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), 3.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 4.0f, 1e-5);
}

TEST(ops_exp) {
    Tensor a = Tensor::from_vector({0, 1, 2}, {3});
    Tensor c = exp(a);
    ASSERT_NEAR(c.at_flat(0), 1.0f, 1e-4);
    ASSERT_NEAR(c.at_flat(1), std::exp(1.0f), 1e-4);
    ASSERT_NEAR(c.at_flat(2), std::exp(2.0f), 1e-4);
}

TEST(ops_log) {
    Tensor a = Tensor::from_vector({1, std::exp(1.0f), std::exp(2.0f)}, {3});
    Tensor c = log(a);
    ASSERT_NEAR(c.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), 1.0f, 1e-4);
    ASSERT_NEAR(c.at_flat(2), 2.0f, 1e-4);
}

TEST(ops_log2) {
    Tensor a = Tensor::from_vector({1, 2, 4, 8}, {4});
    Tensor c = log2(a);
    ASSERT_NEAR(c.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), 1.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 2.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(3), 3.0f, 1e-5);
}

TEST(ops_sin_cos) {
    Tensor a = Tensor::from_vector({0, 3.14159265f/2, 3.14159265f}, {3});
    Tensor s = sin(a);
    Tensor c = cos(a);
    ASSERT_NEAR(s.at_flat(0), 0.0f, 1e-4);
    ASSERT_NEAR(s.at_flat(1), 1.0f, 1e-4);
    ASSERT_NEAR(c.at_flat(0), 1.0f, 1e-4);
    ASSERT_NEAR(c.at_flat(2), -1.0f, 1e-4);
}

TEST(ops_tanh) {
    Tensor a = Tensor::from_vector({0, 1, -1, 100}, {4});
    Tensor c = tanh(a);
    ASSERT_NEAR(c.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(3), 1.0f, 1e-5);
}

TEST(ops_sigmoid) {
    Tensor a = Tensor::from_vector({0, 100, -100}, {3});
    Tensor c = sigmoid(a);
    ASSERT_NEAR(c.at_flat(0), 0.5f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), 1.0f, 1e-3);
    ASSERT_NEAR(c.at_flat(2), 0.0f, 1e-3);
}

TEST(ops_relu) {
    Tensor a = Tensor::from_vector({-2, -1, 0, 1, 2}, {5});
    Tensor c = relu(a);
    ASSERT_NEAR(c.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), 0.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 0.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(3), 1.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(4), 2.0f, 1e-5);
}

TEST(ops_leaky_relu) {
    Tensor a = Tensor::from_vector({-2, -1, 0, 1, 2}, {5});
    Tensor c = leaky_relu(a, 0.1f);
    ASSERT_NEAR(c.at_flat(0), -0.2f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), -0.1f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 0.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(3), 1.0f, 1e-5);
}

TEST(ops_clamp) {
    Tensor a = Tensor::from_vector({-5, -1, 0, 3, 10}, {5});
    Tensor c = clamp(a, -2.0f, 5.0f);
    ASSERT_NEAR(c.at_flat(0), -2.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), -1.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 0.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(3), 3.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(4), 5.0f, 1e-5);
}

TEST(ops_sign) {
    Tensor a = Tensor::from_vector({-3, 0, 5}, {3});
    Tensor c = sign(a);
    ASSERT_NEAR(c.at_flat(0), -1.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), 0.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 1.0f, 1e-5);
}

TEST(ops_reciprocal) {
    Tensor a = Tensor::from_vector({2, 4, 0.5f}, {3});
    Tensor c = reciprocal(a);
    ASSERT_NEAR(c.at_flat(0), 0.5f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), 0.25f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 2.0f, 1e-5);
}

TEST(ops_square) {
    Tensor a = Tensor::from_vector({-3, 0, 4}, {3});
    Tensor c = square(a);
    ASSERT_NEAR(c.at_flat(0), 9.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), 0.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 16.0f, 1e-5);
}

TEST(ops_eq) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    Tensor b = Tensor::from_vector({1, 5, 3}, {3});
    Tensor c = eq(a, b);
    ASSERT_NEAR(c.at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), 0.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 1.0f, 1e-5);
}

TEST(ops_gt_lt) {
    Tensor a = Tensor::from_vector({1, 5, 3}, {3});
    Tensor b = Tensor::from_vector({2, 3, 3}, {3});
    Tensor g = gt(a, b);
    Tensor l = lt(a, b);
    ASSERT_NEAR(g.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(g.at_flat(1), 1.0f, 1e-5);
    ASSERT_NEAR(l.at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(l.at_flat(2), 0.0f, 1e-5);
}

TEST(ops_ge_le) {
    Tensor a = Tensor::from_vector({1, 3, 5}, {3});
    Tensor b = Tensor::from_vector({2, 3, 4}, {3});
    Tensor g = ge(a, b);
    Tensor l = le(a, b);
    ASSERT_NEAR(g.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(g.at_flat(1), 1.0f, 1e-5);
    ASSERT_NEAR(g.at_flat(2), 1.0f, 1e-5);
    ASSERT_NEAR(l.at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(l.at_flat(1), 1.0f, 1e-5);
    ASSERT_NEAR(l.at_flat(2), 0.0f, 1e-5);
}

TEST(ops_operator_overloads) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    Tensor b = Tensor::from_vector({4, 5, 6}, {3});
    Tensor c = a + b;
    Tensor d = a * b;
    Tensor e = -a;
    ASSERT_NEAR(c.at_flat(0), 5.0f, 1e-5);
    ASSERT_NEAR(d.at_flat(2), 18.0f, 1e-5);
    ASSERT_NEAR(e.at_flat(0), -1.0f, 1e-5);
}

TEST(ops_shape_mismatch) {
    Tensor a = Tensor::ones({2, 3});
    Tensor b = Tensor::ones({3, 2});
    ASSERT_THROW(add(a, b), std::invalid_argument);
}

TEST(ops_2d_operations) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    Tensor b = Tensor::full({2, 3}, 2.0f);
    Tensor c = mul(a, b);
    ASSERT_NEAR(c.at({0,0}), 2.0f, 1e-5);
    ASSERT_NEAR(c.at({1,2}), 12.0f, 1e-5);
}

TEST(ops_chain) {
    Tensor a = Tensor::from_vector({1, 4, 9}, {3});
    Tensor result = add(sqrt(a), Tensor::ones({3}));
    ASSERT_NEAR(result.at_flat(0), 2.0f, 1e-5);
    ASSERT_NEAR(result.at_flat(1), 3.0f, 1e-5);
    ASSERT_NEAR(result.at_flat(2), 4.0f, 1e-5);
}

TEST(ops_scalar_div) {
    Tensor a = Tensor::from_vector({10, 20, 30}, {3});
    Tensor c = div(a, 10.0f);
    ASSERT_NEAR(c.at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), 2.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 3.0f, 1e-5);
}

RUN_TESTS()
