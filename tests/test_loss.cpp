#include "test_framework.hpp"
#include "tensorforge/loss.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/nn.hpp"
#include "tensorforge/random.hpp"
#include <cmath>

using namespace tf;
using namespace tf::loss;

TEST(one_hot_basic) {
    Tensor idx = Tensor::from_vector({0, 2, 1}, {3});
    Tensor oh = one_hot(idx, 4);
    ASSERT_EQ(oh.dim(0), 3u);
    ASSERT_EQ(oh.dim(1), 4u);
    ASSERT_NEAR(oh.at({0,0}), 1.0f, 1e-6f);
    ASSERT_NEAR(oh.at({1,2}), 1.0f, 1e-6f);
    ASSERT_NEAR(oh.at({2,1}), 1.0f, 1e-6f);
}

TEST(cross_entropy_basic) {
    // simple logits [2,3], targets [0,2]
    Tensor logits = Tensor::from_vector({10.f, 1.f, 1.f, 1.f, 1.f, 10.f}, {2,3});
    Tensor targets = Tensor::from_vector({0.f, 2.f}, {2});
    Tensor loss = cross_entropy_loss(logits, targets);
    // should be low (correct class has high logit)
    ASSERT_TRUE(loss.data_ptr()[0] < 0.1f);
}

TEST(cross_entropy_module) {
    CrossEntropyLoss ce("mean", 0.0f, -100);
    Tensor logits = Tensor::from_vector({5.f, -1.f, -1.f, -1.f, 5.f, -1.f}, {2,3});
    Tensor targets = Tensor::from_vector({0.f, 1.f}, {2});
    Tensor l = ce.forward(logits, targets);
    ASSERT_TRUE(l.data_ptr()[0] < 1.0f);
}

TEST(label_smooth_runs) {
    Tensor logits = tf::randn({4, 5});  // free function (consistent with lib API)
    Tensor t = Tensor::from_vector({0.f, 2.f, 1.f, 4.f}, {4});
    Tensor l = label_smooth_cross_entropy(logits, t, 0.1f);
    ASSERT_TRUE(l.numel() == 1);
}

TEST(nll_and_onehot_roundtrip) {
    Tensor idx = Tensor::from_vector({1, 0}, {2});
    Tensor oh = one_hot(idx, 3);
    // fake log_probs that are one-hot like
    Tensor lp = Tensor::zeros({2,3});
    // set log(1) for correct
    lp.data_ptr()[1] = 0.0f; // log(1) for class 1
    lp.data_ptr()[3] = 0.0f;
    Tensor l = nll_loss(lp, idx);
    ASSERT_NEAR(l.data_ptr()[0], 0.0f, 1e-5f);
}

TEST(mse_mae_huber) {
    Tensor p = Tensor::from_vector({1,2,3}, {3});
    Tensor t = Tensor::from_vector({1,2,4}, {3});
    Tensor m1 = mse_loss(p, t);
    Tensor m2 = mae_loss(p, t);
    Tensor h = huber_loss(p, t, 0.5f);
    ASSERT_TRUE(m1.numel()==1 && m2.numel()==1 && h.numel()==1);
}

RUN_TESTS()
