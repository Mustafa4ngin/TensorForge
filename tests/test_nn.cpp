#include "test_framework.hpp"
#include "tensorforge/nn.hpp"
#include "tensorforge/random.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/reduce.hpp"
#include <cmath>

using namespace tf;
using namespace tf::nn;

TEST(nn_linear_shape) {
    manual_seed(42);
    Linear layer(4, 3);
    Tensor x = Tensor::ones({2, 4});
    Tensor y = layer.forward(x);
    ASSERT_EQ(y.dim(0), size_t(2));
    ASSERT_EQ(y.dim(1), size_t(3));
}

TEST(nn_linear_no_bias) {
    manual_seed(42);
    Linear layer(3, 2, false);
    Tensor x = Tensor::ones({1, 3});
    Tensor y = layer.forward(x);
    ASSERT_EQ(y.dim(0), size_t(1));
    ASSERT_EQ(y.dim(1), size_t(2));
}

TEST(nn_linear_params) {
    Linear layer(4, 3, true);
    auto params = layer.parameters();
    ASSERT_EQ(params.size(), size_t(2));
    ASSERT_EQ(params[0]->numel(), size_t(12)); // weight: 3x4
    ASSERT_EQ(params[1]->numel(), size_t(3));  // bias: 3
}

TEST(nn_linear_identity) {
    Linear layer(2, 2, false);
    layer.weight = Tensor::eye(2);
    layer.weight.set_requires_grad(true);
    Tensor x = Tensor::from_vector({3, 5}, {1, 2});
    Tensor y = layer.forward(x);
    ASSERT_NEAR(y.at({0, 0}), 3.0f, 1e-5);
    ASSERT_NEAR(y.at({0, 1}), 5.0f, 1e-5);
}

TEST(nn_relu_forward) {
    ReLU relu;
    Tensor x = Tensor::from_vector({-2, -1, 0, 1, 2}, {5});
    Tensor y = relu.forward(x);
    ASSERT_NEAR(y.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(y.at_flat(1), 0.0f, 1e-5);
    ASSERT_NEAR(y.at_flat(2), 0.0f, 1e-5);
    ASSERT_NEAR(y.at_flat(3), 1.0f, 1e-5);
    ASSERT_NEAR(y.at_flat(4), 2.0f, 1e-5);
}

TEST(nn_sigmoid_forward) {
    Sigmoid sig;
    Tensor x = Tensor::from_vector({0.0f}, {1});
    Tensor y = sig.forward(x);
    ASSERT_NEAR(y.at_flat(0), 0.5f, 1e-5);
}

TEST(nn_tanh_forward) {
    Tanh tanh_layer;
    Tensor x = Tensor::from_vector({0.0f, 100.0f, -100.0f}, {3});
    Tensor y = tanh_layer.forward(x);
    ASSERT_NEAR(y.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(y.at_flat(1), 1.0f, 1e-3);
    ASSERT_NEAR(y.at_flat(2), -1.0f, 1e-3);
}

TEST(nn_leaky_relu_forward) {
    LeakyReLU lrelu(0.1f);
    Tensor x = Tensor::from_vector({-10, -1, 0, 1, 10}, {5});
    Tensor y = lrelu.forward(x);
    ASSERT_NEAR(y.at_flat(0), -1.0f, 1e-5);
    ASSERT_NEAR(y.at_flat(3), 1.0f, 1e-5);
}

TEST(nn_softmax_1d) {
    Tensor x = Tensor::from_vector({1, 2, 3}, {3});
    Tensor y = softmax(x);
    // Should sum to 1
    float s = 0;
    for (size_t i = 0; i < 3; ++i) s += y.at_flat(i);
    ASSERT_NEAR(s, 1.0f, 1e-5);
    // Values should be ordered
    ASSERT_TRUE(y.at_flat(0) < y.at_flat(1));
    ASSERT_TRUE(y.at_flat(1) < y.at_flat(2));
}

TEST(nn_softmax_2d) {
    Tensor x = Tensor::from_vector({1, 2, 3, 4, 1, 2}, {2, 3});
    Tensor y = softmax(x);
    // Each row should sum to 1
    for (size_t b = 0; b < 2; ++b) {
        float s = 0;
        for (size_t j = 0; j < 3; ++j) s += y.at({b, j});
        ASSERT_NEAR(s, 1.0f, 1e-5);
    }
}

TEST(nn_softmax_numerical_stability) {
    Tensor x = Tensor::from_vector({1000, 1001, 1002}, {3});
    Tensor y = softmax(x);
    float s = 0;
    for (size_t i = 0; i < 3; ++i) s += y.at_flat(i);
    ASSERT_NEAR(s, 1.0f, 1e-4);
}

TEST(nn_log_softmax) {
    Tensor x = Tensor::from_vector({1, 2, 3}, {3});
    Tensor lsm = log_softmax(x);
    Tensor sm = softmax(x);
    for (size_t i = 0; i < 3; ++i) {
        ASSERT_NEAR(lsm.at_flat(i), std::log(sm.at_flat(i)), 1e-5);
    }
}

TEST(nn_dropout_eval) {
    manual_seed(42);
    Dropout drop(0.5f);
    drop.eval();
    Tensor x = Tensor::ones({100});
    Tensor y = drop.forward(x);
    // In eval mode, no dropout
    for (size_t i = 0; i < 100; ++i) {
        ASSERT_NEAR(y.at_flat(i), 1.0f, 1e-5);
    }
}

TEST(nn_dropout_train) {
    manual_seed(42);
    Dropout drop(0.5f);
    drop.train();
    Tensor x = Tensor::ones({1000});
    Tensor y = drop.forward(x);
    // Some should be zero, some scaled by 2
    int zeros = 0;
    for (size_t i = 0; i < 1000; ++i) {
        if (y.at_flat(i) == 0.0f) zeros++;
    }
    // Should be roughly 50% zeros (within 10% margin)
    ASSERT_TRUE(zeros > 350);
    ASSERT_TRUE(zeros < 650);
}

TEST(nn_dropout_invalid_p) {
    ASSERT_THROW(Dropout(-0.1f), std::invalid_argument);
    ASSERT_THROW(Dropout(1.5f), std::invalid_argument);
}

TEST(nn_batchnorm_shape) {
    manual_seed(42);
    BatchNorm1d bn(4);
    Tensor x = randn({8, 4});
    Tensor y = bn.forward(x);
    ASSERT_EQ(y.dim(0), size_t(8));
    ASSERT_EQ(y.dim(1), size_t(4));
}

TEST(nn_batchnorm_normalize) {
    BatchNorm1d bn(2);
    // Create data with known statistics
    Tensor x = Tensor::from_vector({
        1, 10,
        3, 20,
        5, 30,
        7, 40
    }, {4, 2});
    Tensor y = bn.forward(x);
    // After normalization, mean should be ~0 (offset by beta=0)
    // and variance ~1 (scaled by gamma=1)
    float mean0 = 0, mean1 = 0;
    for (size_t i = 0; i < 4; ++i) {
        mean0 += y.at({i, 0});
        mean1 += y.at({i, 1});
    }
    mean0 /= 4; mean1 /= 4;
    ASSERT_NEAR(mean0, 0.0f, 1e-4);
    ASSERT_NEAR(mean1, 0.0f, 1e-4);
}

TEST(nn_batchnorm_params) {
    BatchNorm1d bn(4);
    auto params = bn.parameters();
    ASSERT_EQ(params.size(), size_t(2)); // gamma, beta
}

TEST(nn_batchnorm_eval_mode) {
    BatchNorm1d bn(2);
    // Train to update running stats
    Tensor x1 = Tensor::from_vector({1, 10, 3, 20, 5, 30, 7, 40}, {4, 2});
    bn.forward(x1);

    // Switch to eval mode
    bn.eval();
    Tensor x2 = Tensor::from_vector({4, 25, 4, 25}, {2, 2});
    Tensor y = bn.forward(x2);
    // Should use running stats, not batch stats
    ASSERT_EQ(y.dim(0), size_t(2));
    ASSERT_EQ(y.dim(1), size_t(2));
}

TEST(nn_sequential) {
    manual_seed(42);
    Sequential model;
    model.add(std::make_shared<Linear>(4, 8));
    model.add(std::make_shared<ReLU>());
    model.add(std::make_shared<Linear>(8, 2));

    Tensor x = randn({3, 4});
    Tensor y = model.forward(x);
    ASSERT_EQ(y.dim(0), size_t(3));
    ASSERT_EQ(y.dim(1), size_t(2));
}

TEST(nn_sequential_params) {
    Sequential model;
    model.add(std::make_shared<Linear>(4, 8));
    model.add(std::make_shared<ReLU>());
    model.add(std::make_shared<Linear>(8, 2));
    model.add(std::make_shared<Sigmoid>());

    auto params = model.parameters();
    // Linear(4,8): weight(32) + bias(8) = 2 params
    // Linear(8,2): weight(16) + bias(2) = 2 params
    ASSERT_EQ(params.size(), size_t(4));
}

TEST(nn_sequential_size) {
    Sequential model;
    model.add(std::make_shared<Linear>(3, 4));
    model.add(std::make_shared<ReLU>());
    ASSERT_EQ(model.size(), size_t(2));
}

TEST(nn_zero_grad) {
    Linear layer(2, 2);
    layer.weight.grad().fill_(5.0f);
    layer.zero_grad();
    ASSERT_NEAR(layer.weight.grad().at_flat(0), 0.0f, 1e-5);
}

TEST(nn_train_eval_mode) {
    Sequential model;
    model.add(std::make_shared<Dropout>(0.5f));
    model.add(std::make_shared<BatchNorm1d>(3));

    model.train();
    ASSERT_TRUE(model.is_training());

    model.eval();
    ASSERT_FALSE(model.is_training());
}

TEST(nn_linear_batch) {
    manual_seed(42);
    Linear layer(3, 5);
    Tensor x = randn({10, 3});
    Tensor y = layer.forward(x);
    ASSERT_EQ(y.dim(0), size_t(10));
    ASSERT_EQ(y.dim(1), size_t(5));
}

RUN_TESTS()
