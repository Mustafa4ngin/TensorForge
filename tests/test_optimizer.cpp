#include "test_framework.hpp"
#include "tensorforge/optimizer.hpp"
#include "tensorforge/loss.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/reduce.hpp"
#include "tensorforge/random.hpp"
#include <cmath>

using namespace tf;
using namespace tf::optim;
using namespace tf::loss;

// ====== SGD Tests ======

TEST(sgd_basic_step) {
    Tensor w = Tensor::from_vector({1, 2, 3}, {3});
    w.set_requires_grad(true);
    w.grad().fill_(1.0f); // gradient is [1,1,1]

    SGD optimizer({&w}, 0.1f);
    optimizer.step();

    // w = w - lr * grad = [1,2,3] - 0.1*[1,1,1] = [0.9, 1.9, 2.9]
    ASSERT_NEAR(w.at_flat(0), 0.9f, 1e-5);
    ASSERT_NEAR(w.at_flat(1), 1.9f, 1e-5);
    ASSERT_NEAR(w.at_flat(2), 2.9f, 1e-5);
}

TEST(sgd_zero_grad) {
    Tensor w = Tensor::from_vector({1, 2}, {2});
    w.set_requires_grad(true);
    w.grad().fill_(5.0f);

    SGD optimizer({&w}, 0.1f);
    optimizer.zero_grad();

    ASSERT_NEAR(w.grad().at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(w.grad().at_flat(1), 0.0f, 1e-5);
}

TEST(sgd_momentum) {
    Tensor w = Tensor::from_vector({1, 2}, {2});
    w.set_requires_grad(true);

    SGD optimizer({&w}, 0.1f, 0.9f);

    // Step 1: grad = [1, 1]
    w.grad().fill_(1.0f);
    optimizer.step();
    // velocity = 0.9*0 + 1 = 1, w = w - 0.1*1 = [0.9, 1.9]
    ASSERT_NEAR(w.at_flat(0), 0.9f, 1e-5);

    // Step 2: grad = [1, 1] again
    w.grad().fill_(1.0f);
    optimizer.step();
    // velocity = 0.9*1 + 1 = 1.9, w = 0.9 - 0.1*1.9 = 0.71
    ASSERT_NEAR(w.at_flat(0), 0.71f, 1e-4);
}

TEST(sgd_weight_decay) {
    Tensor w = Tensor::from_vector({2.0f}, {1});
    w.set_requires_grad(true);
    w.grad().fill_(0.0f); // zero gradient

    SGD optimizer({&w}, 0.1f, 0.0f, 0.01f);
    optimizer.step();

    // w = w - lr * (grad + wd * w) = 2 - 0.1 * (0 + 0.01*2) = 2 - 0.002 = 1.998
    ASSERT_NEAR(w.at_flat(0), 1.998f, 1e-5);
}

TEST(sgd_multiple_params) {
    Tensor w1 = Tensor::from_vector({1, 2}, {2});
    w1.set_requires_grad(true);
    Tensor w2 = Tensor::from_vector({3}, {1});
    w2.set_requires_grad(true);

    SGD optimizer({&w1, &w2}, 0.5f);

    w1.grad().fill_(2.0f);
    w2.grad().fill_(4.0f);
    optimizer.step();

    ASSERT_NEAR(w1.at_flat(0), 0.0f, 1e-5); // 1 - 0.5*2
    ASSERT_NEAR(w2.at_flat(0), 1.0f, 1e-5); // 3 - 0.5*4
}

// ====== Adam Tests ======

TEST(adam_basic_step) {
    Tensor w = Tensor::from_vector({1, 2, 3}, {3});
    w.set_requires_grad(true);
    w.grad().fill_(1.0f);

    Adam optimizer({&w}, 0.01f);
    float w0_before = w.at_flat(0);
    optimizer.step();
    float w0_after = w.at_flat(0);

    // Adam should decrease w when gradient is positive
    ASSERT_TRUE(w0_after < w0_before);
    ASSERT_EQ(optimizer.step_count(), 1);
}

TEST(adam_convergence) {
    // Minimize f(x) = x^2, starting from x=5
    Tensor x = Tensor::from_vector({5.0f}, {1});
    x.set_requires_grad(true);

    Adam optimizer({&x}, 0.1f);

    for (int i = 0; i < 100; ++i) {
        x.zero_grad();
        // Gradient of x^2 is 2x
        x.grad().at_flat(0) = 2.0f * x.at_flat(0);
        optimizer.step();
    }

    // Should be close to 0
    ASSERT_TRUE(std::abs(x.at_flat(0)) < 0.5f);
}

TEST(adam_weight_decay) {
    Tensor w = Tensor::from_vector({2.0f}, {1});
    w.set_requires_grad(true);
    w.grad().fill_(0.0f);

    Adam optimizer({&w}, 0.01f, 0.9f, 0.999f, 1e-8f, 0.01f);
    float before = w.at_flat(0);
    optimizer.step();
    float after = w.at_flat(0);

    // With weight decay and zero gradient, weight should still decrease
    ASSERT_TRUE(after < before);
}

TEST(adam_bias_correction) {
    Tensor w = Tensor::from_vector({10.0f}, {1});
    w.set_requires_grad(true);
    w.grad().fill_(1.0f);

    Adam optimizer({&w}, 0.01f);

    // First few steps should have bias correction
    optimizer.step();
    ASSERT_EQ(optimizer.step_count(), 1);
    optimizer.step();
    ASSERT_EQ(optimizer.step_count(), 2);
}

// ====== StepLR Tests ======

TEST(steplr_decay) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);

    SGD sgd({&w}, 0.1f);
    StepLR scheduler(sgd, 5, 0.5f);

    ASSERT_NEAR(sgd.lr(), 0.1f, 1e-7);

    for (int i = 0; i < 5; ++i) scheduler.step();
    // After 5 steps, lr should be halved
    ASSERT_NEAR(sgd.lr(), 0.05f, 1e-7);
}

TEST(cosine_annealing) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    SGD sgd({&w}, 0.1f);
    CosineAnnealingLR sched(sgd, 10, 0.0f);
    float first = sgd.lr();
    for (int i=0; i<5; ++i) sched.step();
    ASSERT_TRUE(sgd.lr() < first && sgd.lr() > 0.0f);
}

TEST(exponential_lr) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    SGD sgd({&w}, 0.1f);
    ExponentialLR sched(sgd, 0.9f);
    sched.step();
    ASSERT_NEAR(sgd.lr(), 0.1f * 0.9f, 1e-7);
}

TEST(reduce_on_plateau) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    SGD sgd({&w}, 0.1f);
    ReduceLROnPlateau sched(sgd, "min", 0.5f, 2, 1e-4f, 0, 0.0f, 1e-8f);
    sched.step(1.0f);
    sched.step(1.0f);  // no improve
    sched.step(1.0f);
    // after patience, should reduce
    ASSERT_TRUE(sgd.lr() <= 0.05f);
}

// ====== Loss Tests ======

TEST(loss_mse_zero) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    Tensor b = Tensor::from_vector({1, 2, 3}, {3});
    Tensor l = mse_loss(a, b);
    ASSERT_NEAR(l.item(), 0.0f, 1e-5);
}

TEST(loss_mse_nonzero) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    Tensor b = Tensor::from_vector({2, 4, 6}, {3});
    Tensor l = mse_loss(a, b);
    // (1+4+9)/3 = 14/3 ≈ 4.667
    ASSERT_NEAR(l.item(), 14.0f / 3.0f, 1e-4);
}

TEST(loss_mae) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    Tensor b = Tensor::from_vector({2, 4, 6}, {3});
    Tensor l = mae_loss(a, b);
    // (1+2+3)/3 = 2
    ASSERT_NEAR(l.item(), 2.0f, 1e-5);
}

TEST(loss_huber_l2_region) {
    // Within delta, should be like MSE/2
    Tensor a = Tensor::from_vector({1.0f}, {1});
    Tensor b = Tensor::from_vector({1.5f}, {1});
    Tensor l = huber_loss(a, b, 1.0f);
    // |diff| = 0.5 < delta=1, loss = 0.5 * 0.25 = 0.125
    ASSERT_NEAR(l.item(), 0.125f, 1e-5);
}

TEST(loss_huber_l1_region) {
    Tensor a = Tensor::from_vector({0.0f}, {1});
    Tensor b = Tensor::from_vector({3.0f}, {1});
    Tensor l = huber_loss(a, b, 1.0f);
    // |diff| = 3 > delta=1, loss = 1*(3-0.5) = 2.5
    ASSERT_NEAR(l.item(), 2.5f, 1e-5);
}

TEST(loss_bce) {
    Tensor pred = Tensor::from_vector({0.9f, 0.1f}, {2});
    Tensor target = Tensor::from_vector({1.0f, 0.0f}, {2});
    Tensor l = binary_cross_entropy(pred, target);
    // Should be small since predictions are close to targets
    ASSERT_TRUE(l.item() < 0.2f);
}

TEST(loss_bce_perfect) {
    Tensor pred = Tensor::from_vector({0.9999f, 0.0001f}, {2});
    Tensor target = Tensor::from_vector({1.0f, 0.0f}, {2});
    Tensor l = binary_cross_entropy(pred, target);
    ASSERT_TRUE(l.item() < 0.01f);
}

TEST(loss_cross_entropy) {
    // 2 samples, 3 classes
    Tensor logits = Tensor::from_vector({
        2.0f, 1.0f, 0.1f,  // sample 0: class 0 has highest logit
        0.1f, 3.0f, 0.2f   // sample 1: class 1 has highest logit
    }, {2, 3});
    Tensor targets = Tensor::from_vector({0.0f, 1.0f}, {2});
    Tensor l = cross_entropy_loss(logits, targets);
    // Loss should be small since predictions match targets
    ASSERT_TRUE(l.item() < 1.0f);
}

TEST(loss_cross_entropy_wrong) {
    Tensor logits = Tensor::from_vector({
        0.1f, 0.1f, 2.0f,  // class 2 predicted
        0.1f, 0.1f, 2.0f   // class 2 predicted
    }, {2, 3});
    Tensor targets = Tensor::from_vector({0.0f, 0.0f}, {2});
    Tensor l = cross_entropy_loss(logits, targets);
    // Loss should be higher since prediction is wrong
    ASSERT_TRUE(l.item() > 1.0f);
}

TEST(loss_hinge) {
    Tensor pred = Tensor::from_vector({2.0f, -1.0f, 0.5f}, {3});
    Tensor target = Tensor::from_vector({1.0f, -1.0f, 1.0f}, {3});
    Tensor l = hinge_loss(pred, target);
    // max(0, 1-2*1)=0, max(0, 1-(-1)*(-1))=0, max(0, 1-0.5)=0.5
    // mean = 0.5/3
    ASSERT_NEAR(l.item(), 0.5f / 3.0f, 1e-5);
}

TEST(loss_cosine_similarity) {
    Tensor a = Tensor::from_vector({1, 0, 0}, {3});
    Tensor b = Tensor::from_vector({1, 0, 0}, {3});
    float sim = cosine_similarity(a, b);
    ASSERT_NEAR(sim, 1.0f, 1e-5);
}

TEST(loss_cosine_orthogonal) {
    Tensor a = Tensor::from_vector({1, 0}, {2});
    Tensor b = Tensor::from_vector({0, 1}, {2});
    float sim = cosine_similarity(a, b);
    ASSERT_NEAR(sim, 0.0f, 1e-5);
}

TEST(loss_shape_mismatch) {
    Tensor a = Tensor::ones({2, 3});
    Tensor b = Tensor::ones({3, 2});
    ASSERT_THROW(mse_loss(a, b), std::invalid_argument);
}

TEST(optimizer_num_params) {
    Tensor w1 = Tensor::ones({2, 3});
    Tensor w2 = Tensor::ones({3});
    SGD optimizer({&w1, &w2}, 0.01f);
    ASSERT_EQ(optimizer.num_params(), size_t(2));
}

RUN_TESTS()
