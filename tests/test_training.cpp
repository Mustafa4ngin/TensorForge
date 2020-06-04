#include "test_framework.hpp"
#include "tensorforge/training.hpp"
#include "tensorforge/loss.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/reduce.hpp"
#include <cmath>

using namespace tf;
using namespace tf::training;
using namespace tf::loss;

// ====== Gradient Clipping Tests ======

TEST(clip_grad_norm_clips) {
    // Gradient vector [3, 4, 0] has L2 norm = 5
    Tensor w = Tensor::from_vector({1, 2, 3}, {3});
    w.set_requires_grad(true);
    w.grad().at_flat(0) = 3.0f;
    w.grad().at_flat(1) = 4.0f;
    w.grad().at_flat(2) = 0.0f;

    std::vector<Tensor*> params = {&w};
    float norm = clip_grad_norm(params, 2.5f);

    // Original norm should be 5
    ASSERT_NEAR(norm, 5.0f, 1e-4);

    // After clipping, recompute norm — should be ~2.5
    float clipped_sq = 0.0f;
    for (size_t i = 0; i < w.grad().numel(); ++i) {
        float g = w.grad().at_flat(i);
        clipped_sq += g * g;
    }
    ASSERT_NEAR(std::sqrt(clipped_sq), 2.5f, 0.02f);
}

TEST(clip_grad_norm_no_clip) {
    // Gradient [1, 0] has norm = 1, max_norm = 5 → no clipping
    Tensor w = Tensor::from_vector({1, 2}, {2});
    w.set_requires_grad(true);
    w.grad().at_flat(0) = 1.0f;
    w.grad().at_flat(1) = 0.0f;

    std::vector<Tensor*> params = {&w};
    float norm = clip_grad_norm(params, 5.0f);

    ASSERT_NEAR(norm, 1.0f, 1e-5);
    // Gradients unchanged
    ASSERT_NEAR(w.grad().at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(w.grad().at_flat(1), 0.0f, 1e-5);
}

TEST(clip_grad_norm_multi_param) {
    // Two params: [3,0] norm=3 and [0,4] norm=4, total norm=5
    Tensor w1 = Tensor::from_vector({1, 2}, {2});
    w1.set_requires_grad(true);
    w1.grad().at_flat(0) = 3.0f;
    w1.grad().at_flat(1) = 0.0f;

    Tensor w2 = Tensor::from_vector({3, 4}, {2});
    w2.set_requires_grad(true);
    w2.grad().at_flat(0) = 0.0f;
    w2.grad().at_flat(1) = 4.0f;

    std::vector<Tensor*> params = {&w1, &w2};
    float norm = clip_grad_norm(params, 2.5f);

    ASSERT_NEAR(norm, 5.0f, 1e-4);
    // Verify all gradients scaled proportionally
    float clipped_sq = 0.0f;
    for (auto* p : params) {
        for (size_t i = 0; i < p->grad().numel(); ++i) {
            float g = p->grad().at_flat(i);
            clipped_sq += g * g;
        }
    }
    ASSERT_NEAR(std::sqrt(clipped_sq), 2.5f, 0.02f);
}

TEST(clip_grad_value_clamps) {
    Tensor w = Tensor::from_vector({1, 2, 3, 4}, {4});
    w.set_requires_grad(true);
    w.grad().at_flat(0) = 5.0f;
    w.grad().at_flat(1) = -3.0f;
    w.grad().at_flat(2) = 0.5f;
    w.grad().at_flat(3) = -0.1f;

    std::vector<Tensor*> params = {&w};
    clip_grad_value(params, 1.0f);

    ASSERT_NEAR(w.grad().at_flat(0), 1.0f, 1e-5);   // clamped from 5
    ASSERT_NEAR(w.grad().at_flat(1), -1.0f, 1e-5);   // clamped from -3
    ASSERT_NEAR(w.grad().at_flat(2), 0.5f, 1e-5);    // unchanged
    ASSERT_NEAR(w.grad().at_flat(3), -0.1f, 1e-5);   // unchanged
}

// ====== Learning Rate Scheduler Tests ======

TEST(cosine_annealing_lr_decay) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    optim::SGD sgd({&w}, 0.1f);

    CosineAnnealingLR scheduler(sgd, 10, 0.0f);
    ASSERT_NEAR(scheduler.current_lr(), 0.1f, 1e-7);

    // At T_max/2 (epoch 5): lr = 0 + 0.1*(1+cos(pi*5/10))/2 = 0.05
    for (int i = 0; i < 5; ++i) scheduler.step();
    ASSERT_NEAR(scheduler.current_lr(), 0.05f, 1e-4);
}

TEST(cosine_annealing_lr_reaches_min) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    optim::SGD sgd({&w}, 0.1f);

    CosineAnnealingLR scheduler(sgd, 10, 0.01f);

    // At epoch T_max: lr = eta_min + (base-eta_min)*(1+cos(pi))/2 = 0.01
    for (int i = 0; i < 10; ++i) scheduler.step();
    ASSERT_NEAR(scheduler.current_lr(), 0.01f, 1e-4);
    ASSERT_EQ(scheduler.last_epoch(), 10);
}

TEST(exponential_lr_decay) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    optim::SGD sgd({&w}, 0.1f);

    ExponentialLR scheduler(sgd, 0.9f);

    scheduler.step();
    ASSERT_NEAR(scheduler.current_lr(), 0.09f, 1e-5);

    scheduler.step();
    ASSERT_NEAR(scheduler.current_lr(), 0.081f, 1e-5);

    scheduler.step();
    ASSERT_NEAR(scheduler.current_lr(), 0.0729f, 1e-5);
}

TEST(warmup_lr_linear) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    optim::SGD sgd({&w}, 0.1f);

    WarmupLR scheduler(sgd, 5, 0.1f);
    // Initial lr = 0.1 * 0.1 = 0.01
    ASSERT_NEAR(scheduler.current_lr(), 0.01f, 1e-5);

    scheduler.step(); // step 1: factor = 0.1 + 0.9*1/5 = 0.28
    ASSERT_NEAR(scheduler.current_lr(), 0.028f, 1e-4);

    // After all warmup steps, should reach base_lr
    for (int i = 0; i < 4; ++i) scheduler.step();
    ASSERT_NEAR(scheduler.current_lr(), 0.1f, 1e-5);
}

TEST(warmup_lr_done_flag) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    optim::SGD sgd({&w}, 0.1f);

    WarmupLR scheduler(sgd, 3, 0.1f);
    ASSERT_FALSE(scheduler.is_warmup_done());

    scheduler.step();
    scheduler.step();
    ASSERT_FALSE(scheduler.is_warmup_done());

    scheduler.step();
    ASSERT_TRUE(scheduler.is_warmup_done());
}

TEST(reduce_on_plateau_patience) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    optim::SGD sgd({&w}, 0.1f);

    ReduceOnPlateau scheduler(sgd, 0.5f, 3, 1e-6f);

    scheduler.step(10.0f);  // best = 10
    scheduler.step(8.0f);   // best = 8, bad = 0
    ASSERT_NEAR(scheduler.current_lr(), 0.1f, 1e-7);

    scheduler.step(9.0f);   // bad = 1
    scheduler.step(9.0f);   // bad = 2
    ASSERT_NEAR(scheduler.current_lr(), 0.1f, 1e-7);
    ASSERT_EQ(scheduler.num_bad_epochs(), 2);

    scheduler.step(9.0f);   // bad = 3 → reduce
    ASSERT_NEAR(scheduler.current_lr(), 0.05f, 1e-5);
}

TEST(reduce_on_plateau_resets_on_improvement) {
    Tensor w = Tensor::from_vector({1.0f}, {1});
    w.set_requires_grad(true);
    optim::SGD sgd({&w}, 0.1f);

    ReduceOnPlateau scheduler(sgd, 0.5f, 3, 1e-6f);

    scheduler.step(10.0f);
    scheduler.step(11.0f);  // bad 1
    scheduler.step(11.0f);  // bad 2
    scheduler.step(5.0f);   // improvement! bad resets to 0
    ASSERT_EQ(scheduler.num_bad_epochs(), 0);
    ASSERT_NEAR(scheduler.current_lr(), 0.1f, 1e-7);
}

// ====== Metrics Tests ======

TEST(accuracy_perfect) {
    // 3 samples, 3 classes — all correctly predicted
    Tensor preds = Tensor::from_vector({
        0.9f, 0.05f, 0.05f,  // argmax=0
        0.1f, 0.8f, 0.1f,    // argmax=1
        0.05f, 0.1f, 0.85f   // argmax=2
    }, {3, 3});
    Tensor targets = Tensor::from_vector({0, 1, 2}, {3});

    float acc = metrics::accuracy(preds, targets);
    ASSERT_NEAR(acc, 1.0f, 1e-5);
}

TEST(accuracy_partial) {
    // 4 samples, 3 classes — 2 correct
    Tensor preds = Tensor::from_vector({
        0.9f, 0.05f, 0.05f,  // argmax=0 → correct (target=0)
        0.1f, 0.8f, 0.1f,    // argmax=1 → wrong  (target=2)
        0.8f, 0.1f, 0.1f,    // argmax=0 → wrong  (target=1)
        0.1f, 0.1f, 0.8f     // argmax=2 → correct (target=2)
    }, {4, 3});
    Tensor targets = Tensor::from_vector({0, 2, 1, 2}, {4});

    float acc = metrics::accuracy(preds, targets);
    ASSERT_NEAR(acc, 0.5f, 1e-5);
}

TEST(binary_accuracy_threshold) {
    Tensor preds = Tensor::from_vector({0.9f, 0.3f, 0.7f, 0.1f}, {4});
    Tensor targets = Tensor::from_vector({1.0f, 0.0f, 1.0f, 0.0f}, {4});

    float acc = metrics::binary_accuracy(preds, targets, 0.5f);
    ASSERT_NEAR(acc, 1.0f, 1e-5);  // all correct with threshold 0.5
}

TEST(binary_accuracy_partial) {
    Tensor preds = Tensor::from_vector({0.9f, 0.6f, 0.7f, 0.1f}, {4});
    Tensor targets = Tensor::from_vector({1.0f, 0.0f, 1.0f, 0.0f}, {4});

    float acc = metrics::binary_accuracy(preds, targets, 0.5f);
    // pred: [1,1,1,0], target: [1,0,1,0] → 3/4 correct
    ASSERT_NEAR(acc, 0.75f, 1e-5);
}

TEST(mse_metric) {
    Tensor preds = Tensor::from_vector({1, 2, 3}, {3});
    Tensor targets = Tensor::from_vector({2, 4, 6}, {3});
    float mse = metrics::mean_squared_error(preds, targets);
    // (1+4+9)/3 = 14/3
    ASSERT_NEAR(mse, 14.0f / 3.0f, 1e-4);
}

TEST(mae_metric) {
    Tensor preds = Tensor::from_vector({1, 2, 3}, {3});
    Tensor targets = Tensor::from_vector({2, 4, 6}, {3});
    float mae = metrics::mean_absolute_error(preds, targets);
    // (1+2+3)/3 = 2
    ASSERT_NEAR(mae, 2.0f, 1e-5);
}

TEST(r_squared_perfect) {
    Tensor preds = Tensor::from_vector({1, 2, 3, 4, 5}, {5});
    Tensor targets = Tensor::from_vector({1, 2, 3, 4, 5}, {5});
    float r2 = metrics::r_squared(preds, targets);
    ASSERT_NEAR(r2, 1.0f, 1e-5);
}

TEST(r_squared_partial) {
    Tensor preds = Tensor::from_vector({1.1f, 2.2f, 2.8f, 4.1f}, {4});
    Tensor targets = Tensor::from_vector({1.0f, 2.0f, 3.0f, 4.0f}, {4});
    float r2 = metrics::r_squared(preds, targets);
    // R² should be close to 1 but not exact
    ASSERT_TRUE(r2 > 0.9f);
    ASSERT_TRUE(r2 < 1.0f);
}

TEST(top_k_accuracy_top1) {
    Tensor logits = Tensor::from_vector({
        0.1f, 0.8f, 0.1f,   // top1=1 → correct (target=1)
        0.7f, 0.2f, 0.1f,   // top1=0 → wrong   (target=2)
    }, {2, 3});
    Tensor targets = Tensor::from_vector({1, 2}, {2});

    float acc = metrics::top_k_accuracy(logits, targets, 1);
    ASSERT_NEAR(acc, 0.5f, 1e-5);
}

TEST(top_k_accuracy_top2) {
    Tensor logits = Tensor::from_vector({
        0.1f, 0.8f, 0.1f,   // top2={1,0} → target=1 ✓
        0.7f, 0.2f, 0.1f,   // top2={0,1} → target=2 ✗
        0.3f, 0.3f, 0.4f,   // top2={2,0or1} → target=2 ✓
    }, {3, 3});
    Tensor targets = Tensor::from_vector({1, 2, 2}, {3});

    float acc = metrics::top_k_accuracy(logits, targets, 2);
    // 2 out of 3 correct
    ASSERT_NEAR(acc, 2.0f / 3.0f, 1e-4);
}

// ====== Early Stopping Tests ======

TEST(early_stopping_triggers) {
    EarlyStopping es(3, 0.0f);

    ASSERT_FALSE(es.step(10.0f)); // best=10
    ASSERT_FALSE(es.step(9.0f));  // best=9
    ASSERT_FALSE(es.step(10.0f)); // wait=1
    ASSERT_FALSE(es.step(10.0f)); // wait=2
    ASSERT_TRUE(es.step(10.0f));  // wait=3 → stop

    ASSERT_TRUE(es.should_stop());
    ASSERT_NEAR(es.best_metric(), 9.0f, 1e-5);
}

TEST(early_stopping_no_trigger) {
    EarlyStopping es(3, 0.0f);

    es.step(10.0f);
    es.step(9.0f);
    es.step(8.0f);
    es.step(7.0f);

    ASSERT_FALSE(es.should_stop());
    ASSERT_EQ(es.wait_count(), 0);
}

TEST(early_stopping_min_delta) {
    EarlyStopping es(2, 0.5f);  // needs improvement > 0.5

    ASSERT_FALSE(es.step(10.0f)); // best=10
    ASSERT_FALSE(es.step(9.8f));  // 10-9.8=0.2 < delta → wait=1
    ASSERT_TRUE(es.step(9.7f));   // wait=2 → stop
}

// ====== Advanced Loss Tests ======

TEST(kl_divergence_known) {
    // P = [0.5, 0.5], log(Q) = [log(0.5), log(0.5)]
    // KL(P||Q) = sum(P * (log(P) - log(Q))) = sum(0.5*(log(0.5)-log(0.5))) = 0
    float lhalf = std::log(0.5f);
    Tensor pred_lp = Tensor::from_vector({lhalf, lhalf}, {2});
    Tensor target_p = Tensor::from_vector({0.5f, 0.5f}, {2});

    Tensor kl = kl_divergence(pred_lp, target_p);
    ASSERT_NEAR(kl.item(), 0.0f, 1e-5);
}

TEST(kl_divergence_nonzero) {
    // P = [0.8, 0.2], log(Q) = [log(0.5), log(0.5)]
    // KL = 0.8*(log(0.8)-log(0.5)) + 0.2*(log(0.2)-log(0.5))
    //    = 0.8*log(1.6) + 0.2*log(0.4)
    float lhalf = std::log(0.5f);
    Tensor pred_lp = Tensor::from_vector({lhalf, lhalf}, {2});
    Tensor target_p = Tensor::from_vector({0.8f, 0.2f}, {2});

    float expected = 0.8f * std::log(1.6f) + 0.2f * std::log(0.4f);
    expected /= 2.0f; // mean over 2 elements

    Tensor kl = kl_divergence(pred_lp, target_p);
    ASSERT_NEAR(kl.item(), expected, 1e-4);
}

TEST(focal_loss_shape) {
    Tensor pred = Tensor::from_vector({0.9f, 0.1f, 0.7f, 0.3f}, {4});
    Tensor target = Tensor::from_vector({1.0f, 0.0f, 1.0f, 0.0f}, {4});

    Tensor fl = focal_loss(pred, target, 0.25f, 2.0f);
    // Result should be a scalar
    ASSERT_TRUE(fl.is_scalar());
    // Loss should be positive
    ASSERT_TRUE(fl.item() > 0.0f);
}

TEST(focal_loss_vs_bce) {
    // Focal loss with gamma=0 should be similar to weighted BCE
    Tensor pred = Tensor::from_vector({0.8f, 0.2f}, {2});
    Tensor target = Tensor::from_vector({1.0f, 0.0f}, {2});

    Tensor fl = focal_loss(pred, target, 0.5f, 0.0f);
    // With alpha=0.5 and gamma=0, focal loss = -0.5*log(p_t), averaged
    // For correct predictions: p_t = [0.8, 0.8]
    // fl = mean(-0.5*log(0.8)) = -0.5*log(0.8) ≈ 0.1116
    float expected = -0.5f * std::log(0.8f);
    ASSERT_NEAR(fl.item(), expected, 1e-4);
}

TEST(label_smooth_cross_entropy_basic) {
    Tensor logits = Tensor::from_vector({
        2.0f, 1.0f, 0.1f,
        0.1f, 3.0f, 0.2f
    }, {2, 3});
    Tensor targets = Tensor::from_vector({0.0f, 1.0f}, {2});

    Tensor ls_loss = label_smooth_cross_entropy(logits, targets, 0.1f);
    Tensor ce_loss = cross_entropy_loss(logits, targets);

    // Label smoothed loss should be >= standard CE loss
    ASSERT_TRUE(ls_loss.item() >= ce_loss.item() - 0.01f);
    // Both should be positive
    ASSERT_TRUE(ls_loss.item() > 0.0f);
}

TEST(label_smooth_zero_smoothing) {
    // With smoothing=0, should be same as standard cross entropy
    Tensor logits = Tensor::from_vector({
        2.0f, 1.0f, 0.1f,
        0.1f, 3.0f, 0.2f
    }, {2, 3});
    Tensor targets = Tensor::from_vector({0.0f, 1.0f}, {2});

    Tensor ls_loss = label_smooth_cross_entropy(logits, targets, 0.0f);
    Tensor ce_loss = cross_entropy_loss(logits, targets);

    ASSERT_NEAR(ls_loss.item(), ce_loss.item(), 1e-4);
}

RUN_TESTS()
