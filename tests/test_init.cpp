#include "test_framework.hpp"
#include "tensorforge/init.hpp"
#include "tensorforge/linalg.hpp"
#include "tensorforge/random.hpp"
#include "tensorforge/reduce.hpp"
#include <cmath>

using namespace tf;
using namespace tf::init;

// ====== zeros_ ======
TEST(init_zeros) {
    Tensor t = Tensor::ones({3, 4});
    zeros_(t);
    for (size_t i = 0; i < t.numel(); ++i) {
        ASSERT_NEAR(t.at_flat(i), 0.0f, 1e-7);
    }
}

// ====== ones_ ======
TEST(init_ones) {
    Tensor t = Tensor::zeros({2, 5});
    ones_(t);
    for (size_t i = 0; i < t.numel(); ++i) {
        ASSERT_NEAR(t.at_flat(i), 1.0f, 1e-7);
    }
}

// ====== constant_ ======
TEST(init_constant) {
    Tensor t({4, 3});
    constant_(t, 3.14f);
    for (size_t i = 0; i < t.numel(); ++i) {
        ASSERT_NEAR(t.at_flat(i), 3.14f, 1e-5);
    }
}

// ====== uniform_ ======
TEST(init_uniform_in_range) {
    manual_seed(42);
    Tensor t({100, 100});
    uniform_(t, -2.0f, 2.0f);
    for (size_t i = 0; i < t.numel(); ++i) {
        ASSERT_GE(t.at_flat(i), -2.0f);
        ASSERT_LT(t.at_flat(i), 2.0f);
    }
}

TEST(init_uniform_default_range) {
    manual_seed(42);
    Tensor t({50, 50});
    uniform_(t);
    for (size_t i = 0; i < t.numel(); ++i) {
        ASSERT_GE(t.at_flat(i), 0.0f);
        ASSERT_LT(t.at_flat(i), 1.0f);
    }
}

// ====== normal_ ======
TEST(init_normal_reasonable_stats) {
    manual_seed(42);
    Tensor t({1000});
    normal_(t, 0.0f, 1.0f);

    // Compute empirical mean
    float sum = 0.0f;
    for (size_t i = 0; i < t.numel(); ++i) sum += t.at_flat(i);
    float m = sum / static_cast<float>(t.numel());
    ASSERT_NEAR(m, 0.0f, 0.15f);

    // Compute empirical std
    float var_sum = 0.0f;
    for (size_t i = 0; i < t.numel(); ++i) {
        float d = t.at_flat(i) - m;
        var_sum += d * d;
    }
    float s = std::sqrt(var_sum / static_cast<float>(t.numel()));
    ASSERT_NEAR(s, 1.0f, 0.15f);
}

TEST(init_normal_custom_params) {
    manual_seed(42);
    Tensor t({2000});
    normal_(t, 5.0f, 2.0f);

    float sum = 0.0f;
    for (size_t i = 0; i < t.numel(); ++i) sum += t.at_flat(i);
    float m = sum / static_cast<float>(t.numel());
    ASSERT_NEAR(m, 5.0f, 0.2f);
}

// ====== kaiming_uniform_ ======
TEST(init_kaiming_uniform_bound) {
    manual_seed(42);
    size_t fan_in = 256;
    Tensor t({128, 256});
    kaiming_uniform_(t, fan_in);

    float bound = std::sqrt(6.0f / static_cast<float>(fan_in));
    for (size_t i = 0; i < t.numel(); ++i) {
        ASSERT_GE(t.at_flat(i), -bound);
        ASSERT_LT(t.at_flat(i), bound);
    }
}

// ====== kaiming_normal_ ======
TEST(init_kaiming_normal_std) {
    manual_seed(42);
    size_t fan_in = 100;
    Tensor t({50, 100});
    kaiming_normal_(t, fan_in);

    float expected_std = std::sqrt(2.0f / static_cast<float>(fan_in));

    // Compute empirical std
    float sum = 0.0f;
    for (size_t i = 0; i < t.numel(); ++i) sum += t.at_flat(i);
    float m = sum / static_cast<float>(t.numel());

    float var_sum = 0.0f;
    for (size_t i = 0; i < t.numel(); ++i) {
        float d = t.at_flat(i) - m;
        var_sum += d * d;
    }
    float s = std::sqrt(var_sum / static_cast<float>(t.numel()));
    ASSERT_NEAR(s, expected_std, 0.03f);
}

// ====== xavier_uniform_ ======
TEST(init_xavier_uniform_bound) {
    manual_seed(42);
    size_t fan_in = 128, fan_out = 64;
    Tensor t({64, 128});
    xavier_uniform_(t, fan_in, fan_out);

    float bound = std::sqrt(6.0f / static_cast<float>(fan_in + fan_out));
    for (size_t i = 0; i < t.numel(); ++i) {
        ASSERT_GE(t.at_flat(i), -bound);
        ASSERT_LT(t.at_flat(i), bound);
    }
}

// ====== xavier_normal_ ======
TEST(init_xavier_normal_std) {
    manual_seed(42);
    size_t fan_in = 200, fan_out = 100;
    Tensor t({100, 200});
    xavier_normal_(t, fan_in, fan_out);

    float expected_std = std::sqrt(2.0f / static_cast<float>(fan_in + fan_out));

    float sum = 0.0f;
    for (size_t i = 0; i < t.numel(); ++i) sum += t.at_flat(i);
    float m = sum / static_cast<float>(t.numel());

    float var_sum = 0.0f;
    for (size_t i = 0; i < t.numel(); ++i) {
        float d = t.at_flat(i) - m;
        var_sum += d * d;
    }
    float s = std::sqrt(var_sum / static_cast<float>(t.numel()));
    ASSERT_NEAR(s, expected_std, 0.02f);
}

// ====== orthogonal_ ======
TEST(init_orthogonal_QtQ_identity) {
    manual_seed(42);
    Tensor t({4, 4});
    orthogonal_(t);

    // Q^T * Q should approximate identity
    Tensor Qt = tf::transpose(t);
    Tensor QtQ = tf::matmul(Qt, t);

    for (size_t i = 0; i < 4; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            float expected = (i == j) ? 1.0f : 0.0f;
            ASSERT_NEAR(QtQ.at({i, j}), expected, 1e-3);
        }
    }
}

TEST(init_orthogonal_rectangular) {
    manual_seed(42);
    // More rows than cols: Q should still have orthonormal columns
    Tensor t({6, 4});
    orthogonal_(t);

    Tensor Qt = tf::transpose(t);
    Tensor QtQ = tf::matmul(Qt, t);

    for (size_t i = 0; i < 4; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            float expected = (i == j) ? 1.0f : 0.0f;
            ASSERT_NEAR(QtQ.at({i, j}), expected, 1e-3);
        }
    }
}

// ====== eye_ ======
TEST(init_eye_square) {
    Tensor t({4, 4});
    eye_(t);

    for (size_t i = 0; i < 4; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            float expected = (i == j) ? 1.0f : 0.0f;
            ASSERT_NEAR(t.at({i, j}), expected, 1e-7);
        }
    }
}

TEST(init_eye_rectangular) {
    Tensor t({3, 5});
    eye_(t);

    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 5; ++j) {
            float expected = (i == j) ? 1.0f : 0.0f;
            ASSERT_NEAR(t.at({i, j}), expected, 1e-7);
        }
    }
}

// ====== calculate_fan ======
TEST(init_calculate_fan_2d) {
    Tensor t({64, 128});
    auto [fan_in, fan_out] = calculate_fan(t);
    ASSERT_EQ(fan_in, size_t(128));
    ASSERT_EQ(fan_out, size_t(64));
}

TEST(init_calculate_fan_3d) {
    // 3D conv-like: [out_channels, in_channels, kernel_size]
    Tensor t({32, 16, 3});
    auto [fan_in, fan_out] = calculate_fan(t);
    // fan_in = 16 * 3 = 48, fan_out = 32 * 3 = 96
    ASSERT_EQ(fan_in, size_t(48));
    ASSERT_EQ(fan_out, size_t(96));
}

RUN_TESTS()
