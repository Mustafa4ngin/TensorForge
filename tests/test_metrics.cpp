#include "test_framework.hpp"
#include "tensorforge/metrics.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/random.hpp"

using namespace tf;
using namespace tf::metrics;

TEST(accuracy_basic) {
    Tensor p = Tensor::from_vector({0.9,0.1, 0.1,0.9}, {2,2});
    Tensor t = Tensor::from_vector({0,1}, {2});
    ASSERT_NEAR(accuracy(p, t), 1.0f, 1e-6f);
}

TEST(topk_acc) {
    Tensor logits = Tensor::from_vector({0.1,0.8,0.05,0.05, 0.9,0.05,0.03,0.02}, {2,4});
    Tensor tgt = Tensor::from_vector({1,0}, {2});
    ASSERT_NEAR(topk_accuracy(logits, tgt, 2), 1.0f, 1e-6f);
}

TEST(precision_recall_f1) {
    Tensor p = Tensor::from_vector({0,1,1,1}, {4});  // better data for positive pr/rc
    Tensor t = Tensor::from_vector({0,1,1,1}, {4});
    float pr = precision(p, t, 2);
    float rc = recall(p, t, 2);
    float f1 = f1_score(p, t, 2);
    ASSERT_TRUE(pr > 0 && rc > 0 && f1 > 0);
}

TEST(confusion) {
    Tensor p = Tensor::from_vector({0,1,0}, {3});
    Tensor t = Tensor::from_vector({0,1,1}, {3});
    Tensor cm = confusion_matrix(p, t, 2);
    ASSERT_EQ(cm.dim(0), 2u);
    // p0 t0, p1 t1, p0 t1 -> cm[0,0]=1, cm[1,1]=1, cm[1,0]=1
    ASSERT_NEAR(cm.at({0,0}), 1.0f, 1e-6f);
}

TEST(regression) {
    Tensor pr = Tensor::from_vector({1,2,3}, {3});
    Tensor tg = Tensor::from_vector({1,2,4}, {3});
    ASSERT_NEAR(mse(pr, tg), 1.0f/3, 1e-5f);
    ASSERT_NEAR(mae(pr, tg), 1.0f/3, 1e-5f);
    ASSERT_NEAR(rmse(pr, tg), std::sqrt(1.0f/3), 1e-5f);
    float r2 = r2_score(pr, tg);
    ASSERT_TRUE(r2 < 1.0f);
}

TEST(cross_ent_metric) {
    Tensor log = Tensor::from_vector({10,0,0, 0,10,0}, {2,3});
    Tensor tg = Tensor::from_vector({0,1}, {2});
    float ce = cross_entropy(log, tg);
    ASSERT_TRUE(ce < 0.1f);
}

TEST(map) {
    Tensor sc = Tensor::from_vector({0.9,0.8,0.7,0.1}, {4});
    Tensor lb = Tensor::from_vector({1,0,1,0}, {4});
    float m = mean_average_precision(sc, lb);
    ASSERT_TRUE(m > 0.5f);
}

RUN_TESTS()
