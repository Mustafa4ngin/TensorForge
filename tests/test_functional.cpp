#include "test_framework.hpp"
#include "tensorforge/functional.hpp"
#include "tensorforge/random.hpp"
#include <cmath>

using namespace tf;
namespace F = tf::nn::functional;

TEST(functional_relu) {
    Tensor x = Tensor::from_vector({-2, -1, 0, 1, 2}, {5});
    Tensor y = F::relu(x);
    ASSERT_NEAR(y.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(y.at_flat(3), 1.0f, 1e-5);
    ASSERT_NEAR(y.at_flat(4), 2.0f, 1e-5);
}

TEST(functional_sigmoid) {
    Tensor x = Tensor::from_vector({0.0f}, {1});
    Tensor y = F::sigmoid(x);
    ASSERT_NEAR(y.at_flat(0), 0.5f, 1e-5);
}

TEST(functional_gelu) {
    Tensor x = Tensor::from_vector({0.0f, 1.0f, -1.0f}, {3});
    Tensor y = F::gelu(x);
    ASSERT_NEAR(y.at_flat(0), 0.0f, 1e-3);
    ASSERT_TRUE(y.at_flat(1) > 0.8f);
}

TEST(functional_silu) {
    Tensor x = Tensor::from_vector({0.0f}, {1});
    Tensor y = F::silu(x);
    ASSERT_NEAR(y.at_flat(0), 0.0f, 1e-5);
}

TEST(functional_elu) {
    Tensor x = Tensor::from_vector({-1.0f, 0.0f, 1.0f}, {3});
    Tensor y = F::elu(x, 1.0f);
    ASSERT_TRUE(y.at_flat(0) < 0.0f);
    ASSERT_NEAR(y.at_flat(1), 0.0f, 1e-5);
    ASSERT_NEAR(y.at_flat(2), 1.0f, 1e-5);
}

TEST(functional_softmax) {
    Tensor x = Tensor::from_vector({1, 2, 3}, {3});
    Tensor y = F::softmax(x);
    float s = 0;
    for (size_t i = 0; i < 3; ++i) s += y.at_flat(i);
    ASSERT_NEAR(s, 1.0f, 1e-5);
}

TEST(functional_dropout_eval) {
    Tensor x = Tensor::ones({100});
    Tensor y = F::dropout(x, 0.5f, false);
    for (size_t i = 0; i < 100; ++i) {
        ASSERT_NEAR(y.at_flat(i), 1.0f, 1e-5);
    }
}

TEST(functional_dropout_train) {
    manual_seed(42);
    Tensor x = Tensor::ones({1000});
    Tensor y = F::dropout(x, 0.5f, true);
    int zeros = 0;
    for (size_t i = 0; i < 1000; ++i) {
        if (y.at_flat(i) == 0.0f) zeros++;
    }
    ASSERT_TRUE(zeros > 350);
    ASSERT_TRUE(zeros < 650);
}

TEST(functional_linear) {
    Tensor input = Tensor::ones({2, 3});
    Tensor weight = Tensor::ones({4, 3}); // [out, in]
    Tensor bias = Tensor::full({4}, 1.0f);
    Tensor out = F::linear(input, weight, bias);
    ASSERT_EQ(out.dim(0), size_t(2));
    ASSERT_EQ(out.dim(1), size_t(4));
    ASSERT_NEAR(out.at({0,0}), 4.0f, 1e-5); // 3*1 + 1
}

TEST(functional_linear_no_bias) {
    Tensor input = Tensor::ones({2, 3});
    Tensor weight = Tensor::full({4, 3}, 2.0f);
    Tensor out = F::linear(input, weight);
    ASSERT_NEAR(out.at({0,0}), 6.0f, 1e-5);
}

TEST(functional_normalize) {
    Tensor x = Tensor::from_vector({3, 4}, {2});
    Tensor y = F::normalize(x, 2.0f, -1);
    ASSERT_NEAR(y.at_flat(0), 0.6f, 1e-5);
    ASSERT_NEAR(y.at_flat(1), 0.8f, 1e-5);
}

TEST(functional_one_hot) {
    Tensor idx = Tensor::from_vector({0, 2, 1}, {3});
    Tensor oh = F::one_hot(idx, 3);
    ASSERT_EQ(oh.dim(0), size_t(3));
    ASSERT_EQ(oh.dim(1), size_t(3));
    ASSERT_NEAR(oh.at({0,0}), 1.0f, 1e-5);
    ASSERT_NEAR(oh.at({0,1}), 0.0f, 1e-5);
    ASSERT_NEAR(oh.at({1,2}), 1.0f, 1e-5);
    ASSERT_NEAR(oh.at({2,1}), 1.0f, 1e-5);
}

TEST(functional_cosine_similarity_1d) {
    Tensor a = Tensor::from_vector({1, 0, 0}, {3});
    Tensor b = Tensor::from_vector({0, 1, 0}, {3});
    Tensor cs = F::cosine_similarity(a, b);
    ASSERT_NEAR(cs.item(), 0.0f, 1e-5);
}

TEST(functional_cosine_similarity_same) {
    Tensor a = Tensor::from_vector({3, 4}, {2});
    Tensor cs = F::cosine_similarity(a, a);
    ASSERT_NEAR(cs.item(), 1.0f, 1e-5);
}

TEST(functional_pairwise_distance) {
    Tensor a = Tensor::from_vector({0, 0, 3, 4}, {2, 2});
    Tensor b = Tensor::zeros({2, 2});
    Tensor d = F::pairwise_distance(a, b, 2.0f);
    ASSERT_NEAR(d.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(d.at_flat(1), 5.0f, 1e-4);
}

TEST(functional_scaled_softmax) {
    Tensor x = Tensor::from_vector({1, 2, 3}, {3});
    Tensor y1 = F::scaled_softmax(x, 1.0f);
    Tensor y2 = F::scaled_softmax(x, 100.0f); // high temp -> uniform
    // High temperature should make distribution more uniform
    float range1 = y1.at_flat(2) - y1.at_flat(0);
    float range2 = y2.at_flat(2) - y2.at_flat(0);
    ASSERT_TRUE(range2 < range1);
}

TEST(functional_hard_sigmoid) {
    Tensor x = Tensor::from_vector({-10, 0, 10}, {3});
    Tensor y = F::hard_sigmoid(x);
    ASSERT_NEAR(y.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(y.at_flat(1), 0.5f, 1e-5);
    ASSERT_NEAR(y.at_flat(2), 1.0f, 1e-5);
}

TEST(functional_hard_swish) {
    Tensor x = Tensor::from_vector({0.0f}, {1});
    Tensor y = F::hard_swish(x);
    ASSERT_NEAR(y.at_flat(0), 0.0f, 1e-5);
}

RUN_TESTS()
