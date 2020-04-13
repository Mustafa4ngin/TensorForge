#include "test_framework.hpp"
#include "tensorforge/reduce.hpp"

using namespace tf;

TEST(reduce_sum_full) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    Tensor s = sum(a);
    ASSERT_NEAR(s.item(), 21.0f, 1e-5);
}

TEST(reduce_mean_full) {
    Tensor a = Tensor::from_vector({2, 4, 6, 8}, {4});
    Tensor m = mean(a);
    ASSERT_NEAR(m.item(), 5.0f, 1e-5);
}

TEST(reduce_max_full) {
    Tensor a = Tensor::from_vector({3, 1, 4, 1, 5, 9}, {6});
    Tensor m = max(a);
    ASSERT_NEAR(m.item(), 9.0f, 1e-5);
}

TEST(reduce_min_full) {
    Tensor a = Tensor::from_vector({3, 1, 4, 1, 5, 9}, {6});
    Tensor m = min(a);
    ASSERT_NEAR(m.item(), 1.0f, 1e-5);
}

TEST(reduce_prod) {
    Tensor a = Tensor::from_vector({2, 3, 4}, {3});
    Tensor p = prod(a);
    ASSERT_NEAR(p.item(), 24.0f, 1e-5);
}

TEST(reduce_variance) {
    Tensor a = Tensor::from_vector({2, 4, 4, 4, 5, 5, 7, 9}, {8});
    float v = variance(a);
    ASSERT_NEAR(v, 4.0f, 1e-4);
}

TEST(reduce_std_dev) {
    Tensor a = Tensor::from_vector({2, 4, 4, 4, 5, 5, 7, 9}, {8});
    float sd = std_dev(a);
    ASSERT_NEAR(sd, 2.0f, 1e-4);
}

TEST(reduce_sum_axis0) {
    // [[1, 2, 3],
    //  [4, 5, 6]]  -> sum axis=0 -> [5, 7, 9]
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    Tensor s = sum(a, 0);
    ASSERT_EQ(s.ndim(), size_t(1));
    ASSERT_EQ(s.numel(), size_t(3));
    ASSERT_NEAR(s.at_flat(0), 5.0f, 1e-5);
    ASSERT_NEAR(s.at_flat(1), 7.0f, 1e-5);
    ASSERT_NEAR(s.at_flat(2), 9.0f, 1e-5);
}

TEST(reduce_sum_axis1) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    Tensor s = sum(a, 1);
    ASSERT_EQ(s.numel(), size_t(2));
    ASSERT_NEAR(s.at_flat(0), 6.0f, 1e-5);
    ASSERT_NEAR(s.at_flat(1), 15.0f, 1e-5);
}

TEST(reduce_sum_keepdim) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    Tensor s = sum(a, 1, true);
    ASSERT_EQ(s.ndim(), size_t(2));
    ASSERT_EQ(s.dim(0), size_t(2));
    ASSERT_EQ(s.dim(1), size_t(1));
    ASSERT_NEAR(s.at({0, 0}), 6.0f, 1e-5);
    ASSERT_NEAR(s.at({1, 0}), 15.0f, 1e-5);
}

TEST(reduce_mean_axis) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    Tensor m = mean(a, 1);
    ASSERT_NEAR(m.at_flat(0), 2.0f, 1e-5);
    ASSERT_NEAR(m.at_flat(1), 5.0f, 1e-5);
}

TEST(reduce_max_axis) {
    Tensor a = Tensor::from_vector({1, 5, 3, 4, 2, 6}, {2, 3});
    Tensor m = max(a, 1);
    ASSERT_NEAR(m.at_flat(0), 5.0f, 1e-5);
    ASSERT_NEAR(m.at_flat(1), 6.0f, 1e-5);
}

TEST(reduce_min_axis) {
    Tensor a = Tensor::from_vector({1, 5, 3, 4, 2, 6}, {2, 3});
    Tensor m = min(a, 1);
    ASSERT_NEAR(m.at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(m.at_flat(1), 2.0f, 1e-5);
}

TEST(reduce_argmax_full) {
    Tensor a = Tensor::from_vector({3, 1, 9, 2, 7}, {5});
    Tensor idx = argmax(a);
    ASSERT_NEAR(idx.item(), 2.0f, 1e-5);
}

TEST(reduce_argmin_full) {
    Tensor a = Tensor::from_vector({3, 1, 9, 2, 7}, {5});
    Tensor idx = argmin(a);
    ASSERT_NEAR(idx.item(), 1.0f, 1e-5);
}

TEST(reduce_argmax_axis) {
    Tensor a = Tensor::from_vector({1, 5, 3, 4, 2, 6}, {2, 3});
    Tensor idx = argmax(a, 1);
    ASSERT_NEAR(idx.at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(idx.at_flat(1), 2.0f, 1e-5);
}

TEST(reduce_argmin_axis) {
    Tensor a = Tensor::from_vector({1, 5, 3, 4, 2, 6}, {2, 3});
    Tensor idx = argmin(a, 1);
    ASSERT_NEAR(idx.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(idx.at_flat(1), 1.0f, 1e-5);
}

TEST(reduce_norm_l2) {
    Tensor a = Tensor::from_vector({3, 4}, {2});
    float n = norm(a, 2.0f);
    ASSERT_NEAR(n, 5.0f, 1e-5);
}

TEST(reduce_norm_l1) {
    Tensor a = Tensor::from_vector({-3, 4, -5}, {3});
    float n = norm(a, 1.0f);
    ASSERT_NEAR(n, 12.0f, 1e-5);
}

TEST(reduce_norm_inf) {
    Tensor a = Tensor::from_vector({-3, 4, -5}, {3});
    float n = norm(a, std::numeric_limits<float>::infinity());
    ASSERT_NEAR(n, 5.0f, 1e-5);
}

TEST(reduce_norm_axis) {
    Tensor a = Tensor::from_vector({3, 4, 5, 12}, {2, 2});
    Tensor n = norm(a, 2.0f, 1);
    ASSERT_NEAR(n.at_flat(0), 5.0f, 1e-4);
    ASSERT_NEAR(n.at_flat(1), 13.0f, 1e-4);
}

TEST(reduce_all_true) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    ASSERT_TRUE(all(a));
}

TEST(reduce_all_false) {
    Tensor a = Tensor::from_vector({1, 0, 3}, {3});
    ASSERT_FALSE(all(a));
}

TEST(reduce_any_true) {
    Tensor a = Tensor::from_vector({0, 0, 3}, {3});
    ASSERT_TRUE(any(a));
}

TEST(reduce_any_false) {
    Tensor a = Tensor::zeros({5});
    ASSERT_FALSE(any(a));
}

TEST(reduce_count_nonzero) {
    Tensor a = Tensor::from_vector({0, 1, 0, 3, 5, 0}, {6});
    ASSERT_EQ(count_nonzero(a), size_t(3));
}

TEST(reduce_sum_kahan_stability) {
    // Test Kahan summation with many small values
    Tensor a = Tensor::full({10000}, 0.0001f);
    Tensor s = sum(a);
    ASSERT_NEAR(s.item(), 1.0f, 1e-3);
}

TEST(reduce_3d_axis) {
    // shape [2, 3, 4], sum over axis=1 -> [2, 4]
    std::vector<float> data(24);
    for (int i = 0; i < 24; ++i) data[i] = static_cast<float>(i);
    Tensor a = Tensor::from_vector(data, {2, 3, 4});
    Tensor s = sum(a, 1);
    ASSERT_EQ(s.ndim(), size_t(2));
    ASSERT_EQ(s.dim(0), size_t(2));
    ASSERT_EQ(s.dim(1), size_t(4));
    // s[0,0] = data[0]+data[4]+data[8] = 0+4+8 = 12
    ASSERT_NEAR(s.at({0, 0}), 12.0f, 1e-5);
}

TEST(reduce_negative_axis) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    Tensor s = sum(a, -1);
    ASSERT_NEAR(s.at_flat(0), 6.0f, 1e-5);
    ASSERT_NEAR(s.at_flat(1), 15.0f, 1e-5);
}

RUN_TESTS()
