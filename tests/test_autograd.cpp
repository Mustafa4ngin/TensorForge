#include "test_framework.hpp"
#include "tensorforge/autograd.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/reduce.hpp"
#include "tensorforge/random.hpp"
#include <cmath>

using namespace tf;
namespace ag = tf::autograd;

TEST(autograd_add_grad) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    a.set_requires_grad(true);
    Tensor b = Tensor::from_vector({4, 5, 6}, {3});
    b.set_requires_grad(true);

    Tensor c = ag::add(a, b);
    Tensor loss = ag::sum(c);
    loss.backward();

    // d(sum(a+b))/da = [1,1,1], d(sum(a+b))/db = [1,1,1]
    for (size_t i = 0; i < 3; ++i) {
        ASSERT_NEAR(a.grad().at_flat(i), 1.0f, 1e-5);
        ASSERT_NEAR(b.grad().at_flat(i), 1.0f, 1e-5);
    }
}

TEST(autograd_mul_grad) {
    Tensor a = Tensor::from_vector({2, 3}, {2});
    a.set_requires_grad(true);
    Tensor b = Tensor::from_vector({4, 5}, {2});
    b.set_requires_grad(true);

    Tensor c = ag::mul(a, b);
    Tensor loss = ag::sum(c);
    loss.backward();

    // d(sum(a*b))/da = b, d/db = a
    ASSERT_NEAR(a.grad().at_flat(0), 4.0f, 1e-5);
    ASSERT_NEAR(a.grad().at_flat(1), 5.0f, 1e-5);
    ASSERT_NEAR(b.grad().at_flat(0), 2.0f, 1e-5);
    ASSERT_NEAR(b.grad().at_flat(1), 3.0f, 1e-5);
}

TEST(autograd_sub_grad) {
    Tensor a = Tensor::from_vector({5, 10}, {2});
    a.set_requires_grad(true);
    Tensor b = Tensor::from_vector({1, 2}, {2});
    b.set_requires_grad(true);

    Tensor c = ag::sub(a, b);
    Tensor loss = ag::sum(c);
    loss.backward();

    ASSERT_NEAR(a.grad().at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(b.grad().at_flat(0), -1.0f, 1e-5);
}

TEST(autograd_square_grad) {
    Tensor a = Tensor::from_vector({3, 4}, {2});
    a.set_requires_grad(true);

    Tensor c = ag::square(a);
    Tensor loss = ag::sum(c);
    loss.backward();

    // d(a^2)/da = 2a
    ASSERT_NEAR(a.grad().at_flat(0), 6.0f, 1e-5);
    ASSERT_NEAR(a.grad().at_flat(1), 8.0f, 1e-5);
}

TEST(autograd_exp_grad) {
    Tensor a = Tensor::from_vector({0, 1}, {2});
    a.set_requires_grad(true);

    Tensor c = ag::exp(a);
    Tensor loss = ag::sum(c);
    loss.backward();

    // d(exp(a))/da = exp(a)
    ASSERT_NEAR(a.grad().at_flat(0), 1.0f, 1e-4);
    ASSERT_NEAR(a.grad().at_flat(1), std::exp(1.0f), 1e-4);
}

TEST(autograd_log_grad) {
    Tensor a = Tensor::from_vector({1, 2, 4}, {3});
    a.set_requires_grad(true);

    Tensor c = ag::log(a);
    Tensor loss = ag::sum(c);
    loss.backward();

    // d(log(a))/da = 1/a
    ASSERT_NEAR(a.grad().at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(a.grad().at_flat(1), 0.5f, 1e-5);
    ASSERT_NEAR(a.grad().at_flat(2), 0.25f, 1e-5);
}

TEST(autograd_relu_grad) {
    Tensor a = Tensor::from_vector({-2, 0, 3}, {3});
    a.set_requires_grad(true);

    Tensor c = ag::relu(a);
    Tensor loss = ag::sum(c);
    loss.backward();

    ASSERT_NEAR(a.grad().at_flat(0), 0.0f, 1e-5); // negative -> 0
    ASSERT_NEAR(a.grad().at_flat(1), 0.0f, 1e-5); // zero -> 0
    ASSERT_NEAR(a.grad().at_flat(2), 1.0f, 1e-5); // positive -> 1
}

TEST(autograd_sigmoid_grad) {
    Tensor a = Tensor::from_vector({0.0f}, {1});
    a.set_requires_grad(true);

    Tensor c = ag::sigmoid(a);
    Tensor loss = ag::sum(c);
    loss.backward();

    // sigmoid(0) = 0.5, derivative = 0.5 * 0.5 = 0.25
    ASSERT_NEAR(a.grad().at_flat(0), 0.25f, 1e-5);
}

TEST(autograd_tanh_grad) {
    Tensor a = Tensor::from_vector({0.0f}, {1});
    a.set_requires_grad(true);

    Tensor c = ag::tanh(a);
    Tensor loss = ag::sum(c);
    loss.backward();

    // tanh(0) = 0, derivative = 1 - 0^2 = 1
    ASSERT_NEAR(a.grad().at_flat(0), 1.0f, 1e-5);
}

TEST(autograd_mean_grad) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4}, {4});
    a.set_requires_grad(true);

    Tensor loss = ag::mean(a);
    loss.backward();

    // d(mean)/da_i = 1/n
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_NEAR(a.grad().at_flat(i), 0.25f, 1e-5);
    }
}

TEST(autograd_chain_rule) {
    // f(x) = sum(exp(x^2)), df/dx = 2x * exp(x^2)
    Tensor x = Tensor::from_vector({1, 2}, {2});
    x.set_requires_grad(true);

    Tensor sq = ag::square(x);
    Tensor e = ag::exp(sq);
    Tensor loss = ag::sum(e);
    loss.backward();

    // df/dx = 2x * exp(x^2)
    float expected_0 = 2.0f * 1.0f * std::exp(1.0f);
    float expected_1 = 2.0f * 2.0f * std::exp(4.0f);
    ASSERT_NEAR(x.grad().at_flat(0), expected_0, 1e-3);
    ASSERT_NEAR(x.grad().at_flat(1), expected_1, 1e-1);
}

TEST(autograd_neg_grad) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    a.set_requires_grad(true);

    Tensor c = ag::neg(a);
    Tensor loss = ag::sum(c);
    loss.backward();

    for (size_t i = 0; i < 3; ++i) {
        ASSERT_NEAR(a.grad().at_flat(i), -1.0f, 1e-5);
    }
}

TEST(autograd_matmul_grad) {
    Tensor A = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
    A.set_requires_grad(true);
    Tensor B = Tensor::from_vector({5, 6, 7, 8}, {2, 2});
    B.set_requires_grad(true);

    Tensor C = ag::matmul(A, B);
    Tensor loss = ag::sum(C);
    loss.backward();

    // dL/dA = ones @ B^T
    // B^T = [[5,7],[6,8]]
    // dL/dA = [[5+7, 6+8],[5+7, 6+8]] = [[12,14],[12,14]] -- hmm wait
    // Actually dL/dA = grad_output @ B^T, grad_output = ones(2,2)
    // ones(2,2) @ [[5,7],[6,8]] = [[11,15],[11,15]]
    ASSERT_NEAR(A.grad().at({0,0}), 11.0f, 1e-4);
    ASSERT_NEAR(A.grad().at({0,1}), 15.0f, 1e-4);
}

TEST(autograd_pow_grad) {
    Tensor a = Tensor::from_vector({2, 3}, {2});
    a.set_requires_grad(true);

    Tensor c = ag::pow(a, 3.0f);
    Tensor loss = ag::sum(c);
    loss.backward();

    // d(a^3)/da = 3*a^2
    ASSERT_NEAR(a.grad().at_flat(0), 12.0f, 1e-4); // 3*4
    ASSERT_NEAR(a.grad().at_flat(1), 27.0f, 1e-4); // 3*9
}

TEST(autograd_mul_scalar_grad) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    a.set_requires_grad(true);

    Tensor c = ag::mul_scalar(a, 5.0f);
    Tensor loss = ag::sum(c);
    loss.backward();

    for (size_t i = 0; i < 3; ++i) {
        ASSERT_NEAR(a.grad().at_flat(i), 5.0f, 1e-5);
    }
}

TEST(autograd_add_scalar_grad) {
    Tensor a = Tensor::from_vector({1, 2}, {2});
    a.set_requires_grad(true);

    Tensor c = ag::add_scalar(a, 10.0f);
    Tensor loss = ag::sum(c);
    loss.backward();

    ASSERT_NEAR(a.grad().at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(a.grad().at_flat(1), 1.0f, 1e-5);
}

TEST(autograd_zero_grad) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    a.set_requires_grad(true);

    // First backward
    Tensor c1 = ag::square(a);
    Tensor l1 = ag::sum(c1);
    l1.backward();
    ASSERT_NEAR(a.grad().at_flat(0), 2.0f, 1e-5);

    // Zero grad then re-compute
    a.zero_grad();
    ASSERT_NEAR(a.grad().at_flat(0), 0.0f, 1e-5);
}

TEST(autograd_no_grad_passthrough) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    // NOT setting requires_grad
    Tensor b = Tensor::from_vector({4, 5, 6}, {3});

    Tensor c = ag::add(a, b);
    // Should work fine, just no gradient tracking
    ASSERT_NEAR(c.at_flat(0), 5.0f, 1e-5);
    ASSERT_FALSE(c.requires_grad());
}

TEST(autograd_sqrt_grad) {
    Tensor a = Tensor::from_vector({4, 9, 16}, {3});
    a.set_requires_grad(true);

    Tensor c = ag::sqrt(a);
    Tensor loss = ag::sum(c);
    loss.backward();

    // d(sqrt(a))/da = 0.5/sqrt(a)
    ASSERT_NEAR(a.grad().at_flat(0), 0.25f, 1e-5);  // 0.5/2
    ASSERT_NEAR(a.grad().at_flat(1), 1.0f/6.0f, 1e-5); // 0.5/3
    ASSERT_NEAR(a.grad().at_flat(2), 0.125f, 1e-5); // 0.5/4
}

TEST(autograd_complex_graph) {
    // f(x) = mean(relu(x*2 + 1))
    Tensor x = Tensor::from_vector({-1, 0, 1, 2}, {4});
    x.set_requires_grad(true);

    Tensor two = Tensor::full({4}, 2.0f);
    Tensor t1 = ag::mul(x, two);
    Tensor one = Tensor::full({4}, 1.0f);
    Tensor t2 = ag::add(t1, one);
    Tensor t3 = ag::relu(t2);
    Tensor loss = ag::mean(t3);
    loss.backward();

    // x*2+1 = [-1, 1, 3, 5]
    // relu = [0, 1, 3, 5]
    // mean = 9/4 = 2.25
    ASSERT_NEAR(loss.item(), 2.25f, 1e-5);

    // Gradient: d(mean(relu(2x+1)))/dx
    // For x[0]=-1: 2x+1=-1 < 0, relu grad = 0, so grad = 0
    // For x[1]=0:  2x+1=1 > 0, relu grad = 1, chain = 2 * 1 * 1/4 = 0.5
    // For x[2]=1:  2x+1=3 > 0, grad = 0.5
    // For x[3]=2:  2x+1=5 > 0, grad = 0.5
    ASSERT_NEAR(x.grad().at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(x.grad().at_flat(1), 0.5f, 1e-5);
    ASSERT_NEAR(x.grad().at_flat(2), 0.5f, 1e-5);
    ASSERT_NEAR(x.grad().at_flat(3), 0.5f, 1e-5);
}

// Volume test for autograd flagship (many ops, shapes, grad checks)
TEST(autograd_volume_stress) {
    for (int s = 1; s <= 8; ++s) {
        size_t n = s * 2;
        Tensor a = ::tf::randn({n});
        a.set_requires_grad(true);
        Tensor b = ::tf::randn({n});
        b.set_requires_grad(true);
        Tensor mul_ab = ag::mul_scalar(a, 2.0f);
        Tensor c = ag::add(mul_ab, b);
        Tensor relu_c = ag::relu(c);
        Tensor l = ag::mean(relu_c);
        l.backward();
        ASSERT_TRUE(a.has_grad());
        ASSERT_TRUE(b.has_grad());
        // basic grad non zero for some
        bool has_nonzero = false;
        const float* ga = a.grad().data_ptr();
        for (size_t i=0; i<n; ++i) if (std::abs(ga[i]) > 1e-6f) { has_nonzero=true; break; }
        ASSERT_TRUE(has_nonzero);
        // reset for next
        a.zero_grad(); b.zero_grad();
    }
    // more for matmul grad etc
    for (int m=2; m<=5; ++m) {
        Tensor A = ::tf::randn({(size_t)m, (size_t)m+1}); A.set_requires_grad(true);
        Tensor B = ::tf::randn({(size_t)m+1, (size_t)m}); B.set_requires_grad(true);
        Tensor C = ag::matmul(A, B);
        Tensor L = ag::sum(C);
        L.backward();
        ASSERT_TRUE(A.has_grad());
        ASSERT_EQ(A.grad().dim(0), size_t(m));
    }
}

RUN_TESTS()
