#include "test_framework.hpp"
#include "tensorforge/stats.hpp"
#include "tensorforge/random.hpp"
#include <cmath>

using namespace tf;

// ── median tests ──

TEST(median_odd) {
    Tensor a = Tensor::from_vector({5, 1, 3}, {3});
    float m = median(a);
    ASSERT_NEAR(m, 3.0f, 1e-5);
}

TEST(median_even) {
    Tensor a = Tensor::from_vector({4, 1, 3, 2}, {4});
    float m = median(a);
    ASSERT_NEAR(m, 2.5f, 1e-5);
}

TEST(median_single) {
    Tensor a = Tensor::from_vector({42}, {1});
    float m = median(a);
    ASSERT_NEAR(m, 42.0f, 1e-5);
}

// ── percentile tests ──

TEST(percentile_0) {
    Tensor a = Tensor::from_vector({10, 20, 30, 40, 50}, {5});
    float p = percentile(a, 0.0f);
    ASSERT_NEAR(p, 10.0f, 1e-5);
}

TEST(percentile_50) {
    Tensor a = Tensor::from_vector({10, 20, 30, 40, 50}, {5});
    float p = percentile(a, 50.0f);
    ASSERT_NEAR(p, 30.0f, 1e-5);
}

TEST(percentile_100) {
    Tensor a = Tensor::from_vector({10, 20, 30, 40, 50}, {5});
    float p = percentile(a, 100.0f);
    ASSERT_NEAR(p, 50.0f, 1e-5);
}

TEST(percentile_25) {
    Tensor a = Tensor::from_vector({10, 20, 30, 40, 50}, {5});
    float p = percentile(a, 25.0f);
    ASSERT_NEAR(p, 20.0f, 1e-5);
}

// ── histogram tests ──

TEST(histogram_uniform) {
    Tensor a = Tensor::from_vector({0.5f, 1.5f, 2.5f, 3.5f}, {4});
    Tensor h = histogram(a, 4, 0.0f, 4.0f);
    ASSERT_EQ(h.dim(0), size_t(4));
    ASSERT_NEAR(h.at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(h.at_flat(1), 1.0f, 1e-5);
    ASSERT_NEAR(h.at_flat(2), 1.0f, 1e-5);
    ASSERT_NEAR(h.at_flat(3), 1.0f, 1e-5);
}

TEST(histogram_clustered) {
    Tensor a = Tensor::from_vector({0.1f, 0.2f, 0.3f, 0.9f}, {4});
    Tensor h = histogram(a, 2, 0.0f, 1.0f);
    ASSERT_EQ(h.dim(0), size_t(2));
    ASSERT_NEAR(h.at_flat(0), 3.0f, 1e-5);
    ASSERT_NEAR(h.at_flat(1), 1.0f, 1e-5);
}

// ── sort tests ──

TEST(sort_ascending) {
    Tensor a = Tensor::from_vector({3, 1, 4, 1, 5}, {5});
    Tensor s = sort(a, false);
    ASSERT_NEAR(s.at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(s.at_flat(1), 1.0f, 1e-5);
    ASSERT_NEAR(s.at_flat(2), 3.0f, 1e-5);
    ASSERT_NEAR(s.at_flat(3), 4.0f, 1e-5);
    ASSERT_NEAR(s.at_flat(4), 5.0f, 1e-5);
}

TEST(sort_descending) {
    Tensor a = Tensor::from_vector({3, 1, 4, 1, 5}, {5});
    Tensor s = sort(a, true);
    ASSERT_NEAR(s.at_flat(0), 5.0f, 1e-5);
    ASSERT_NEAR(s.at_flat(1), 4.0f, 1e-5);
    ASSERT_NEAR(s.at_flat(2), 3.0f, 1e-5);
    ASSERT_NEAR(s.at_flat(3), 1.0f, 1e-5);
    ASSERT_NEAR(s.at_flat(4), 1.0f, 1e-5);
}

// ── argsort tests ──

TEST(argsort_basic) {
    Tensor a = Tensor::from_vector({30, 10, 20}, {3});
    Tensor idx = argsort(a, false);
    // Sorted order: 10(1), 20(2), 30(0)
    ASSERT_NEAR(idx.at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(idx.at_flat(1), 2.0f, 1e-5);
    ASSERT_NEAR(idx.at_flat(2), 0.0f, 1e-5);
}

TEST(argsort_descending) {
    Tensor a = Tensor::from_vector({30, 10, 20}, {3});
    Tensor idx = argsort(a, true);
    // Descending: 30(0), 20(2), 10(1)
    ASSERT_NEAR(idx.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(idx.at_flat(1), 2.0f, 1e-5);
    ASSERT_NEAR(idx.at_flat(2), 1.0f, 1e-5);
}

// ── unique tests ──

TEST(unique_removes_dups) {
    Tensor a = Tensor::from_vector({3, 1, 2, 1, 3, 2}, {6});
    Tensor u = unique(a);
    ASSERT_EQ(u.numel(), size_t(3));
    // Sorted unique: 1, 2, 3
    ASSERT_NEAR(u.at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(u.at_flat(1), 2.0f, 1e-5);
    ASSERT_NEAR(u.at_flat(2), 3.0f, 1e-5);
}

TEST(unique_already_unique) {
    Tensor a = Tensor::from_vector({5, 3, 1}, {3});
    Tensor u = unique(a);
    ASSERT_EQ(u.numel(), size_t(3));
}

// ── diff tests ──

TEST(diff_basic) {
    Tensor a = Tensor::from_vector({1, 3, 6, 10}, {4});
    Tensor d = diff(a);
    ASSERT_EQ(d.numel(), size_t(3));
    ASSERT_NEAR(d.at_flat(0), 2.0f, 1e-5);
    ASSERT_NEAR(d.at_flat(1), 3.0f, 1e-5);
    ASSERT_NEAR(d.at_flat(2), 4.0f, 1e-5);
}

TEST(diff_length) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5}, {5});
    Tensor d = diff(a);
    ASSERT_EQ(d.numel(), size_t(4)); // n-1
}

// ── covariance/correlation tests ──

TEST(covariance_identical) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5}, {5});
    float cov = covariance(a, a);
    // Variance of {1..5} = 2.5 (sample variance)
    ASSERT_NEAR(cov, 2.5f, 1e-4);
}

TEST(correlation_identical) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5}, {5});
    float corr = correlation(a, a);
    ASSERT_NEAR(corr, 1.0f, 1e-4);
}

TEST(correlation_negative) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5}, {5});
    Tensor b = Tensor::from_vector({5, 4, 3, 2, 1}, {5});
    float corr = correlation(a, b);
    ASSERT_NEAR(corr, -1.0f, 1e-4);
}

TEST(correlation_uncorrelated) {
    // Orthogonal-ish vectors
    Tensor a = Tensor::from_vector({1, -1, 1, -1}, {4});
    Tensor b = Tensor::from_vector({1, 1, -1, -1}, {4});
    float corr = correlation(a, b);
    ASSERT_NEAR(corr, 0.0f, 1e-4);
}

// ── mode_index tests ──

TEST(mode_index_basic) {
    Tensor a = Tensor::from_vector({1, 2, 2, 3}, {4});
    size_t idx = mode_index(a);
    // Most frequent is 2, first occurrence at index 1
    ASSERT_EQ(idx, size_t(1));
}

TEST(mode_index_all_same) {
    Tensor a = Tensor::from_vector({7, 7, 7}, {3});
    size_t idx = mode_index(a);
    ASSERT_EQ(idx, size_t(0));
}

TEST(stats_new_funcs_volume) {
    for (int i=0; i<20; ++i) {
        Tensor a = ::tf::randn({5 + i%10});
        Tensor zs = zscore(a);
        ASSERT_EQ(zs.numel(), a.numel());
        Tensor rs = robust_scale(a);
        ASSERT_EQ(rs.numel(), a.numel());
        // skew/kurt may be nan for small, just call
        float sk = skewness(a);
        float ku = kurtosis(a);
        (void)sk; (void)ku;
        float r = range(a);
        float iq = iqr(a);
        (void)r; (void)iq;
    }
}

RUN_TESTS()
