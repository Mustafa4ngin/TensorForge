#include "test_framework.hpp"
#include "tensorforge/tensor.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/reduce.hpp"
#include "tensorforge/linalg.hpp"
#include "tensorforge/broadcast.hpp"
#include "tensorforge/autograd.hpp"
#include "tensorforge/nn.hpp"
#include "tensorforge/optimizer.hpp"
#include "tensorforge/loss.hpp"
#include "tensorforge/random.hpp"
#include "tensorforge/serialize.hpp"
#include "tensorforge/memory_pool.hpp"
#include <cmath>

using namespace tf;
namespace ag = tf::autograd;

// ====== End-to-end training loop: learn y = 2x + 1 ======
TEST(integration_linear_regression) {
    manual_seed(42);

    // Generate training data: y = 2x + 1
    Tensor X = Tensor::from_vector({1, 2, 3, 4, 5, 6, 7, 8}, {8, 1});
    Tensor Y = Tensor::from_vector({3, 5, 7, 9, 11, 13, 15, 17}, {8, 1});

    nn::Linear model(1, 1);
    optim::SGD optimizer(model.parameters(), 0.01f);

    float initial_loss = 0;
    float final_loss = 0;

    for (int epoch = 0; epoch < 200; ++epoch) {
        optimizer.zero_grad();
        Tensor pred = model.forward(X);
        Tensor loss_t = loss::mse_loss(pred, Y);

        if (epoch == 0) initial_loss = loss_t.item();
        if (epoch == 199) final_loss = loss_t.item();

        // Manual backward for MSE
        float n = static_cast<float>(pred.numel());
        Tensor grad = tf::mul(tf::sub(pred, Y), 2.0f / n);

        // Backward through linear: dL/dW = X^T @ grad, dL/db = sum(grad)
        Tensor Xt = tf::transpose(X);
        Tensor dW = tf::matmul(Xt, grad);
        dW = dW.reshape({model.weight.shape().dims()});

        float db = 0;
        const float* gp = grad.data_ptr();
        for (size_t i = 0; i < grad.numel(); ++i) db += gp[i];

        // Accumulate gradients
        float* wp = model.weight.grad().data_ptr();
        const float* dwp = dW.data_ptr();
        for (size_t i = 0; i < model.weight.numel(); ++i) {
            wp[i] += dwp[i];
        }
        model.bias.grad().at_flat(0) += db;

        optimizer.step();
    }

    // Loss should decrease significantly
    ASSERT_TRUE(final_loss < initial_loss * 0.1f);
}

// ====== Multi-layer network: XOR problem ======
TEST(integration_xor_network) {
    manual_seed(42);

    // XOR dataset
    Tensor X = Tensor::from_vector({0,0, 0,1, 1,0, 1,1}, {4, 2});
    Tensor Y = Tensor::from_vector({0, 1, 1, 0}, {4, 1});

    nn::Sequential model;
    model.add(std::make_shared<nn::Linear>(2, 8));
    model.add(std::make_shared<nn::ReLU>());
    model.add(std::make_shared<nn::Linear>(8, 1));
    model.add(std::make_shared<nn::Sigmoid>());

    auto params = model.parameters();
    ASSERT_TRUE(params.size() >= 4); // 2 linear layers * (weight + bias)
}

// ====== Autograd chain: gradient numerical verification ======
TEST(integration_numerical_gradient) {
    // Verify autograd gradient against numerical difference
    // f(x) = sum(x^3), df/dx = 3*x^2
    Tensor x = Tensor::from_vector({1.0f, 2.0f, 3.0f}, {3});
    x.set_requires_grad(true);

    Tensor y = ag::pow(x, 3.0f);
    Tensor loss = ag::sum(y);
    loss.backward();

    // Numerical gradient with central difference
    float eps = 1e-4f;
    for (size_t i = 0; i < 3; ++i) {
        Tensor x_plus = x.clone();
        x_plus.at_flat(i) += eps;
        Tensor x_minus = x.clone();
        x_minus.at_flat(i) -= eps;

        Tensor y_plus = tf::pow(x_plus, 3.0f);
        Tensor y_minus = tf::pow(x_minus, 3.0f);
        float num_grad = (tf::sum(y_plus).item() - tf::sum(y_minus).item()) / (2 * eps);

        ASSERT_NEAR(x.grad().at_flat(i), num_grad, 0.05f);
    }
}

// ====== Matrix operations integration ======
TEST(integration_linear_system) {
    // Solve Ax = b, then verify
    Tensor A = Tensor::from_vector({
        2, 1, -1,
        -3, -1, 2,
        -2, 1, 2
    }, {3, 3});
    Tensor b = Tensor::from_vector({8, -11, -3}, {3});

    Tensor x = solve(A, b);

    // Verify: Ax should equal b
    Tensor Ax = matvec(A, x);
    ASSERT_TRUE(Ax.allclose(b, 1e-3f, 1e-3f));

    // Also verify with inverse
    Tensor A_inv = inverse(A);
    Tensor x2 = matvec(A_inv, b);
    ASSERT_TRUE(x.allclose(x2, 1e-2f, 1e-2f));

    // Verify det(A) * det(A^-1) ≈ 1
    float d1 = det(A);
    float d2 = det(A_inv);
    ASSERT_NEAR(d1 * d2, 1.0f, 1e-2);
}

// ====== Broadcasting + autograd integration ======
TEST(integration_broadcast_autograd) {
    Tensor x = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    x.set_requires_grad(true);
    Tensor bias = Tensor::from_vector({10, 20, 30}, {3});
    bias.set_requires_grad(true);

    // y = x + bias (broadcast) then sum
    Tensor y = ag::add(x, bias);
    Tensor loss = ag::sum(y);
    loss.backward();

    // dx should be all ones
    for (size_t i = 0; i < 6; ++i) {
        ASSERT_NEAR(x.grad().at_flat(i), 1.0f, 1e-5);
    }
    // dbias should be [2, 2, 2] (summed over batch dim)
    for (size_t i = 0; i < 3; ++i) {
        ASSERT_NEAR(bias.grad().at_flat(i), 2.0f, 1e-5);
    }
}

// ====== Serialize model weights ======
TEST(integration_save_load_model) {
    manual_seed(42);
    nn::Linear layer(4, 3);

    // Save weights
    std::map<std::string, Tensor> weights;
    weights["weight"] = layer.weight.clone();
    weights["bias"] = layer.bias.clone();
    save_tensors(weights, "/tmp/tf_model_test.bin");

    // Load into new layer
    auto loaded = load_tensors("/tmp/tf_model_test.bin");
    nn::Linear layer2(4, 3);
    float* wp = layer2.weight.data_ptr();
    const float* lwp = loaded["weight"].data_ptr();
    for (size_t i = 0; i < layer2.weight.numel(); ++i) wp[i] = lwp[i];
    float* bp = layer2.bias.data_ptr();
    const float* lbp = loaded["bias"].data_ptr();
    for (size_t i = 0; i < layer2.bias.numel(); ++i) bp[i] = lbp[i];

    // Forward should match
    Tensor x = Tensor::ones({2, 4});
    Tensor y1 = layer.forward(x);
    Tensor y2 = layer2.forward(x);
    ASSERT_TRUE(y1.allclose(y2, 1e-4f, 1e-4f));

    std::remove("/tmp/tf_model_test.bin");
}

// ====== Full pipeline: generate -> train -> evaluate -> save ======
TEST(integration_full_pipeline) {
    manual_seed(42);

    // Generate synthetic regression data
    size_t n_samples = 50;
    Tensor X = rand({n_samples, 3});
    // True function: y = 0.5*x0 + 1.5*x1 - 0.8*x2 + 0.3
    Tensor w_true = Tensor::from_vector({0.5f, 1.5f, -0.8f}, {3, 1});
    Tensor Y = tf::matmul(X, w_true);
    float* yp = Y.data_ptr();
    for (size_t i = 0; i < n_samples; ++i) yp[i] += 0.3f;

    // Train a model
    nn::Linear model(3, 1, true);
    optim::Adam optimizer(model.parameters(), 0.05f);

    for (int epoch = 0; epoch < 300; ++epoch) {
        optimizer.zero_grad();
        Tensor pred = model.forward(X);
        Tensor loss_t = loss::mse_loss(pred, Y);

        float n = static_cast<float>(pred.numel());
        Tensor grad = tf::mul(tf::sub(pred, Y), 2.0f / n);

        Tensor Xt = tf::transpose(X);
        Tensor dW = tf::matmul(Xt, grad);
        dW = dW.reshape({model.weight.shape().dims()});

        float db = 0;
        const float* gp = grad.data_ptr();
        for (size_t i = 0; i < grad.numel(); ++i) db += gp[i];

        float* wp = model.weight.grad().data_ptr();
        const float* dwp = dW.data_ptr();
        for (size_t i = 0; i < model.weight.numel(); ++i) wp[i] += dwp[i];
        model.bias.grad().at_flat(0) += db;

        optimizer.step();
    }

    // Evaluate
    Tensor final_pred = model.forward(X);
    Tensor final_loss = loss::mse_loss(final_pred, Y);
    ASSERT_TRUE(final_loss.item() < 0.1f);
}

// ====== Memory pool under load ======
TEST(integration_memory_pool_stress) {
    MemoryPool& pool = MemoryPool::instance();
    pool.clear();

    std::vector<void*> ptrs;
    for (int i = 0; i < 1000; ++i) {
        size_t sz = ((i % 10) + 1) * 64;
        ptrs.push_back(pool.allocate(sz));
    }

    // Free half
    for (int i = 0; i < 500; ++i) {
        size_t sz = ((i % 10) + 1) * 64;
        pool.deallocate(ptrs[i], sz);
    }

    // Reallocate (should get cache hits)
    size_t hits_before = pool.num_cache_hits();
    for (int i = 0; i < 500; ++i) {
        size_t sz = ((i % 10) + 1) * 64;
        ptrs[i] = pool.allocate(sz);
    }
    size_t hits_after = pool.num_cache_hits();
    ASSERT_TRUE(hits_after > hits_before);

    // Clean up
    for (int i = 0; i < 1000; ++i) {
        size_t sz = ((i % 10) + 1) * 64;
        pool.deallocate(ptrs[i], sz);
    }
    pool.clear();
}

// ====== Cholesky solve ======
TEST(integration_cholesky_solve) {
    // Symmetric positive-definite system
    Tensor A = Tensor::from_vector({
        4, 2,
        2, 3
    }, {2, 2});

    Tensor L = cholesky(A);
    Tensor Lt = tf::transpose(L);
    Tensor reconstructed = tf::matmul(L, Lt);
    ASSERT_TRUE(reconstructed.allclose(A, 1e-4f, 1e-4f));

    // Verify properties of L
    ASSERT_NEAR(L.at({0, 1}), 0.0f, 1e-5); // lower triangular
    ASSERT_TRUE(L.at({0, 0}) > 0); // positive diagonal
    ASSERT_TRUE(L.at({1, 1}) > 0);
}

// ====== Batch operations ======
TEST(integration_batch_matmul) {
    manual_seed(42);
    Tensor A = randn({4, 3, 5});
    Tensor B = randn({4, 5, 2});
    Tensor C = bmm(A, B);

    ASSERT_EQ(C.dim(0), size_t(4));
    ASSERT_EQ(C.dim(1), size_t(3));
    ASSERT_EQ(C.dim(2), size_t(2));

    // Verify first batch matches manual matmul
    Tensor a0({3, 5}), b0({5, 2});
    for (size_t i = 0; i < 3; ++i)
        for (size_t j = 0; j < 5; ++j)
            a0.at({i,j}) = A.at({0,i,j});
    for (size_t i = 0; i < 5; ++i)
        for (size_t j = 0; j < 2; ++j)
            b0.at({i,j}) = B.at({0,i,j});

    Tensor c0_expected = tf::matmul(a0, b0);
    for (size_t i = 0; i < 3; ++i)
        for (size_t j = 0; j < 2; ++j)
            ASSERT_NEAR(C.at({0,i,j}), c0_expected.at({i,j}), 1e-3);
}

// ====== Softmax + cross-entropy integration ======
TEST(integration_softmax_cross_entropy) {
    // Perfect predictions should give low loss
    Tensor logits = Tensor::from_vector({
        10.0f, 0.0f, 0.0f,
        0.0f, 10.0f, 0.0f,
        0.0f, 0.0f, 10.0f
    }, {3, 3});
    Tensor targets = Tensor::from_vector({0.0f, 1.0f, 2.0f}, {3});

    Tensor l = loss::cross_entropy_loss(logits, targets);
    ASSERT_TRUE(l.item() < 0.01f);

    // Softmax should give high probability to correct class
    Tensor probs = nn::softmax(logits);
    ASSERT_TRUE(probs.at({0, 0}) > 0.99f);
    ASSERT_TRUE(probs.at({1, 1}) > 0.99f);
    ASSERT_TRUE(probs.at({2, 2}) > 0.99f);
}

// ====== Gradient clipping utility ======
TEST(integration_gradient_norm) {
    Tensor w = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    w.set_requires_grad(true);
    w.grad() = Tensor::from_vector({10, 20, 30, 40, 50, 60}, {2, 3});

    float grad_norm = norm(w.grad(), 2.0f);
    ASSERT_TRUE(grad_norm > 0.0f);

    // Clip gradient by norm
    float max_norm = 5.0f;
    if (grad_norm > max_norm) {
        float scale = max_norm / grad_norm;
        float* gp = w.grad().data_ptr();
        for (size_t i = 0; i < w.numel(); ++i) {
            gp[i] *= scale;
        }
    }

    float clipped_norm = norm(w.grad(), 2.0f);
    ASSERT_NEAR(clipped_norm, max_norm, 1e-3);
}

// ====== Benchmark: matmul performance ======
TEST(benchmark_matmul_100x100) {
    manual_seed(42);
    Tensor A = randn({100, 100});
    Tensor B = randn({100, 100});

    auto start = std::chrono::steady_clock::now();
    Tensor C = tf::matmul(A, B);
    auto end = std::chrono::steady_clock::now();

    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    ASSERT_EQ(C.dim(0), size_t(100));
    ASSERT_EQ(C.dim(1), size_t(100));
    // Just verify it runs; timing is informational
    ASSERT_TRUE(ms < 5000.0); // should be well under 5s
}

TEST(benchmark_element_ops_large) {
    manual_seed(42);
    Tensor a = randn({1000, 1000});
    Tensor b = randn({1000, 1000});

    auto start = std::chrono::steady_clock::now();
    Tensor c = tf::add(a, b);
    Tensor d = tf::mul(c, a);
    Tensor e = tf::exp(tf::neg(d));
    auto end = std::chrono::steady_clock::now();

    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    ASSERT_EQ(e.numel(), size_t(1000000));
    ASSERT_TRUE(ms < 5000.0);
}

RUN_TESTS()
