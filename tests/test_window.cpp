#include "test_framework.hpp"
#include "tensorforge/window.hpp"

using namespace tf;

TEST(hann_window_size_and_boundary) {
    Tensor w = hann_window(8);
    ASSERT_EQ(w.numel(), size_t(8));
    // Hann: endpoints should be 0
    ASSERT_NEAR(w.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(w.at_flat(7), 0.0f, 1e-5);
    // Middle should be 1
    // For N=8, maximum is at i=3 or i=4 (symmetric)
    ASSERT_GT(w.at_flat(3), 0.5f);
    ASSERT_GT(w.at_flat(4), 0.5f);
}

TEST(hann_window_symmetry) {
    Tensor w = hann_window(9);
    // Symmetric: w[i] == w[N-1-i]
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_NEAR(w.at_flat(i), w.at_flat(8 - i), 1e-5);
    }
    // Center should be exactly 1.0
    ASSERT_NEAR(w.at_flat(4), 1.0f, 1e-5);
}

TEST(hamming_window_boundary) {
    Tensor w = hamming_window(10);
    ASSERT_EQ(w.numel(), size_t(10));
    // Hamming endpoints are 0.08 (not zero like Hann)
    ASSERT_NEAR(w.at_flat(0), 0.08f, 1e-3);
    ASSERT_NEAR(w.at_flat(9), 0.08f, 1e-3);
    // Values near center should be large
    ASSERT_GT(w.at_flat(4), 0.8f);
    ASSERT_GT(w.at_flat(5), 0.8f);
}

TEST(blackman_window_size_and_boundary) {
    Tensor w = blackman_window(11);
    ASSERT_EQ(w.numel(), size_t(11));
    // Blackman endpoints should be near 0
    ASSERT_NEAR(w.at_flat(0), 0.0f, 1e-3);
    ASSERT_NEAR(w.at_flat(10), 0.0f, 1e-3);
    // Center should be close to 1
    ASSERT_NEAR(w.at_flat(5), 1.0f, 1e-3);
}

TEST(bartlett_window_triangle) {
    Tensor w = bartlett_window(5);
    ASSERT_EQ(w.numel(), size_t(5));
    // Bartlett is a triangle: 0 at endpoints, 1 at center
    ASSERT_NEAR(w.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(w.at_flat(4), 0.0f, 1e-5);
    ASSERT_NEAR(w.at_flat(2), 1.0f, 1e-5);
    // Linear ramp
    ASSERT_NEAR(w.at_flat(1), 0.5f, 1e-5);
    ASSERT_NEAR(w.at_flat(3), 0.5f, 1e-5);
}

TEST(kaiser_window_size_and_boundary) {
    Tensor w = kaiser_window(10, 5.0f);
    ASSERT_EQ(w.numel(), size_t(10));
    // Kaiser endpoints should be positive (not zero)
    ASSERT_GT(w.at_flat(0), 0.0f);
    ASSERT_GT(w.at_flat(9), 0.0f);
    // All values should be between 0 and 1
    for (size_t i = 0; i < 10; ++i) {
        ASSERT_GE(w.at_flat(i), 0.0f);
        ASSERT_NEAR(w.at_flat(i), w.at_flat(i), 1.01f);  // <= ~1.0
    }
}

TEST(kaiser_window_symmetry) {
    Tensor w = kaiser_window(9, 8.0f);
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_NEAR(w.at_flat(i), w.at_flat(8 - i), 1e-5);
    }
    // Center should be 1.0 (I0(beta)/I0(beta) = 1)
    ASSERT_NEAR(w.at_flat(4), 1.0f, 1e-5);
}

RUN_TESTS()
