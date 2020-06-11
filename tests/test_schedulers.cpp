#include "test_framework.hpp"
#include "tensorforge/training.hpp"
#include "tensorforge/optimizer.hpp"
#include "tensorforge/loss.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/reduce.hpp"
#include "tensorforge/random.hpp"
#include <cmath>

using namespace tf;
using namespace tf::training;
using namespace tf::optim;

// ====== OneCycleLR Tests ======

TEST(onecyclelr_warmup_phase) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    SGD sgd({&w}, 0.1f);

    // max_lr=0.1, total_steps=100, pct_start=0.3, div_factor=25
    // initial_lr = 0.1/25 = 0.004
    OneCycleLR scheduler(sgd, 0.1f, 100, 0.3f, 25.0f, 1e4f);
    ASSERT_NEAR(scheduler.current_lr(), 0.004f, 1e-5);

    // After warmup (30 steps), should reach max_lr
    for (int i = 0; i < 30; ++i) scheduler.step();
    ASSERT_NEAR(scheduler.current_lr(), 0.1f, 1e-3);
}

TEST(onecyclelr_decay_phase) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    SGD sgd({&w}, 0.1f);

    OneCycleLR scheduler(sgd, 0.1f, 100, 0.3f, 25.0f, 1e4f);

    // Run full schedule
    float max_seen = 0.0f;
    for (int i = 0; i < 100; ++i) {
        scheduler.step();
        float lr = scheduler.current_lr();
        if (lr > max_seen) max_seen = lr;
    }

    // Max should have been approximately max_lr
    ASSERT_NEAR(max_seen, 0.1f, 1e-3);

    // At end, should be near min_lr
    float min_lr = 0.004f / 1e4f;
    ASSERT_NEAR(scheduler.current_lr(), min_lr, min_lr * 0.5f);
    ASSERT_TRUE(scheduler.is_done());
}

TEST(onecyclelr_warmup_then_decay_pattern) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    SGD sgd({&w}, 0.1f);

    OneCycleLR scheduler(sgd, 0.5f, 50, 0.2f, 10.0f, 1e4f);
    // initial_lr = 0.5/10 = 0.05

    float prev_lr = scheduler.current_lr();
    // During warmup (first 10 steps), LR should increase
    for (int i = 0; i < 10; ++i) {
        scheduler.step();
        float lr = scheduler.current_lr();
        ASSERT_GE(lr, prev_lr - 1e-6f);
        prev_lr = lr;
    }

    // During decay (remaining 40 steps), LR should generally decrease
    float peak_lr = scheduler.current_lr();
    for (int i = 0; i < 40; ++i) {
        scheduler.step();
    }
    ASSERT_TRUE(scheduler.current_lr() < peak_lr);
}

// ====== CyclicLR Tests ======

TEST(cycliclr_oscillation) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    SGD sgd({&w}, 0.001f);

    CyclicLR scheduler(sgd, 0.001f, 0.01f, 10, 10);
    // step_size_up=10, step_size_down=10, cycle=20

    // Ascending to max
    for (int i = 0; i < 10; ++i) scheduler.step();
    ASSERT_NEAR(scheduler.current_lr(), 0.01f, 1e-4);

    // Descending back to base
    for (int i = 0; i < 10; ++i) scheduler.step();
    ASSERT_NEAR(scheduler.current_lr(), 0.001f, 1e-4);

    // Should repeat: ascending again
    for (int i = 0; i < 10; ++i) scheduler.step();
    ASSERT_NEAR(scheduler.current_lr(), 0.01f, 1e-4);
}

TEST(cycliclr_stays_in_range) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    SGD sgd({&w}, 0.01f);

    CyclicLR scheduler(sgd, 0.01f, 0.1f, 5, 5);

    for (int i = 0; i < 100; ++i) {
        scheduler.step();
        float lr = scheduler.current_lr();
        ASSERT_GE(lr, 0.01f - 1e-5f);
        ASSERT_TRUE(lr <= 0.1f + 1e-5f);
    }
}

TEST(cycliclr_asymmetric) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    SGD sgd({&w}, 0.01f);

    // Faster up, slower down
    CyclicLR scheduler(sgd, 0.01f, 0.1f, 5, 15);

    // After 5 steps up
    for (int i = 0; i < 5; ++i) scheduler.step();
    ASSERT_NEAR(scheduler.current_lr(), 0.1f, 1e-4);

    // After 15 steps down
    for (int i = 0; i < 15; ++i) scheduler.step();
    ASSERT_NEAR(scheduler.current_lr(), 0.01f, 1e-4);
}

// ====== PolynomialLR Tests ======

TEST(polynomiallr_linear_decay) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    SGD sgd({&w}, 0.1f);

    PolynomialLR scheduler(sgd, 10, 1.0f, 0.0f);

    // After 5/10 steps with power=1 (linear): lr = 0.1 * (1-0.5)^1 = 0.05
    for (int i = 0; i < 5; ++i) scheduler.step();
    ASSERT_NEAR(scheduler.current_lr(), 0.05f, 1e-4);

    // After 10 steps: lr = 0.1*(1-1)^1 + 0 = 0
    for (int i = 0; i < 5; ++i) scheduler.step();
    ASSERT_NEAR(scheduler.current_lr(), 0.0f, 1e-4);
}

TEST(polynomiallr_quadratic_decay) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    SGD sgd({&w}, 0.1f);

    PolynomialLR scheduler(sgd, 10, 2.0f, 0.0f);

    // After 5/10 steps with power=2: lr = 0.1 * (1-0.5)^2 = 0.025
    for (int i = 0; i < 5; ++i) scheduler.step();
    ASSERT_NEAR(scheduler.current_lr(), 0.025f, 1e-4);
}

TEST(polynomiallr_with_end_lr) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    SGD sgd({&w}, 0.1f);

    PolynomialLR scheduler(sgd, 10, 1.0f, 0.01f);

    // After all steps: lr = (0.1-0.01)*(1-1)^1 + 0.01 = 0.01
    for (int i = 0; i < 10; ++i) scheduler.step();
    ASSERT_NEAR(scheduler.current_lr(), 0.01f, 1e-4);
}

TEST(polynomiallr_monotonic_decrease) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    SGD sgd({&w}, 0.1f);

    PolynomialLR scheduler(sgd, 20, 1.5f, 0.0f);

    float prev_lr = 0.1f;
    for (int i = 0; i < 20; ++i) {
        scheduler.step();
        float lr = scheduler.current_lr();
        ASSERT_TRUE(lr <= prev_lr + 1e-6f);
        prev_lr = lr;
    }
}

// ====== AdamW Tests ======

TEST(adamw_basic_step) {
    Tensor w = Tensor::from_vector({1, 2, 3}, {3});
    w.set_requires_grad(true);
    w.grad().fill_(1.0f);

    AdamW optimizer({&w}, 0.01f, 0.9f, 0.999f, 1e-8f, 0.01f);
    float w0_before = w.at_flat(0);
    optimizer.step();

    // AdamW should decrease w when gradient is positive
    ASSERT_TRUE(w.at_flat(0) < w0_before);
    ASSERT_EQ(optimizer.step_count(), 1);
}

TEST(adamw_weight_decay_effect) {
    // With zero gradient, AdamW weight decay should still shrink parameters
    Tensor w = Tensor::from_vector({2.0f}, {1});
    w.set_requires_grad(true);
    w.grad().fill_(0.0f);

    AdamW optimizer({&w}, 0.01f, 0.9f, 0.999f, 1e-8f, 0.1f);
    float before = w.at_flat(0);
    optimizer.step();
    float after = w.at_flat(0);

    // Weight should decay: w *= (1 - lr * wd) = 2 * (1 - 0.01*0.1) = 2*0.999 = 1.998
    ASSERT_TRUE(after < before);
    ASSERT_NEAR(after, 2.0f * (1.0f - 0.01f * 0.1f), 1e-4);
}

TEST(adamw_convergence_simple) {
    // Minimize f(x) = x^2
    Tensor x = Tensor::from_vector({5.0f}, {1});
    x.set_requires_grad(true);

    AdamW optimizer({&x}, 0.1f, 0.9f, 0.999f, 1e-8f, 0.0f);

    for (int i = 0; i < 50; ++i) {
        x.zero_grad();
        x.grad().at_flat(0) = 2.0f * x.at_flat(0);
        optimizer.step();
    }

    ASSERT_TRUE(std::abs(x.at_flat(0)) < 1.0f);
}

TEST(adamw_decoupled_vs_adam) {
    // Verify AdamW applies weight decay differently than Adam
    Tensor w1 = Tensor::from_vector({3.0f}, {1});
    w1.set_requires_grad(true);
    w1.grad().at_flat(0) = 1.0f;

    Tensor w2 = Tensor::from_vector({3.0f}, {1});
    w2.set_requires_grad(true);
    w2.grad().at_flat(0) = 1.0f;

    // Adam with L2 regularization
    Adam adam({&w1}, 0.01f, 0.9f, 0.999f, 1e-8f, 0.1f);
    // AdamW with decoupled weight decay
    AdamW adamw({&w2}, 0.01f, 0.9f, 0.999f, 1e-8f, 0.1f);

    adam.step();
    adamw.step();

    // They should produce different results because weight decay is applied differently
    ASSERT_TRUE(std::abs(w1.at_flat(0) - w2.at_flat(0)) > 1e-6f);
}

RUN_TESTS()
