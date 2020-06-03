#include "test_framework.hpp"
#include "tensorforge/nn.hpp"
#include "tensorforge/random.hpp"
#include <cmath>

using namespace tf;
using namespace tf::nn;

// === LayerNorm Tests ===

TEST(layernorm_shape_preservation) {
    LayerNorm ln(4);
    Tensor x = Tensor::from_vector({1, 2, 3, 4, 5, 6, 7, 8}, {2, 4});
    Tensor y = ln.forward(x);
    ASSERT_EQ(y.ndim(), size_t(2));
    ASSERT_EQ(y.dim(0), size_t(2));
    ASSERT_EQ(y.dim(1), size_t(4));
}

TEST(layernorm_near_zero_mean) {
    LayerNorm ln(4);
    Tensor x = Tensor::from_vector({10, 20, 30, 40, 1, 3, 5, 7}, {2, 4});
    Tensor y = ln.forward(x);
    // Each row should have near-zero mean after normalization (gamma=1, beta=0)
    for (size_t b = 0; b < 2; ++b) {
        float mean = 0.0f;
        for (size_t j = 0; j < 4; ++j) {
            mean += y.at({b, j});
        }
        mean /= 4.0f;
        ASSERT_NEAR(mean, 0.0f, 1e-4);
    }
}

TEST(layernorm_unit_variance) {
    LayerNorm ln(4);
    Tensor x = Tensor::from_vector({2, 4, 6, 8}, {1, 4});
    Tensor y = ln.forward(x);
    // After normalization with gamma=1, variance should be ~1
    float mean = 0.0f;
    for (size_t j = 0; j < 4; ++j) mean += y.at({0, j});
    mean /= 4.0f;
    float var = 0.0f;
    for (size_t j = 0; j < 4; ++j) {
        float d = y.at({0, j}) - mean;
        var += d * d;
    }
    var /= 4.0f;
    ASSERT_NEAR(var, 1.0f, 1e-3);
}

TEST(layernorm_params) {
    LayerNorm ln(8);
    auto params = ln.parameters();
    ASSERT_EQ(params.size(), size_t(2)); // gamma, beta
    ASSERT_EQ(params[0]->numel(), size_t(8));
    ASSERT_EQ(params[1]->numel(), size_t(8));
}

// === Embedding Tests ===

TEST(embedding_output_shape) {
    manual_seed(42);
    Embedding emb(10, 4);
    Tensor indices = Tensor::from_vector({0, 3, 7}, {3});
    Tensor y = emb.forward(indices);
    ASSERT_EQ(y.ndim(), size_t(2));
    ASSERT_EQ(y.dim(0), size_t(3));
    ASSERT_EQ(y.dim(1), size_t(4));
}

TEST(embedding_index_lookup) {
    manual_seed(123);
    Embedding emb(5, 3);
    // Look up index 2 — output row should match weight row 2
    Tensor indices = Tensor::from_vector({2}, {1});
    Tensor y = emb.forward(indices);
    const float* wp = emb.weight.data_ptr();
    for (size_t j = 0; j < 3; ++j) {
        ASSERT_NEAR(y.at({0, j}), wp[2 * 3 + j], 1e-6);
    }
}

TEST(embedding_duplicate_indices) {
    manual_seed(99);
    Embedding emb(5, 2);
    // Same index repeated — rows should be identical
    Tensor indices = Tensor::from_vector({1, 1, 1}, {3});
    Tensor y = emb.forward(indices);
    for (size_t j = 0; j < 2; ++j) {
        ASSERT_NEAR(y.at({0, j}), y.at({1, j}), 1e-6);
        ASSERT_NEAR(y.at({1, j}), y.at({2, j}), 1e-6);
    }
}

TEST(embedding_out_of_range) {
    manual_seed(42);
    Embedding emb(5, 3);
    Tensor indices = Tensor::from_vector({10}, {1}); // 10 >= 5
    ASSERT_THROW(emb.forward(indices), std::out_of_range);
}

TEST(embedding_params) {
    Embedding emb(10, 8);
    auto params = emb.parameters();
    ASSERT_EQ(params.size(), size_t(1));
    ASSERT_EQ(params[0]->numel(), size_t(80)); // 10 * 8
}

// === Conv1d Tests ===

TEST(conv1d_output_shape) {
    manual_seed(42);
    Conv1d conv(3, 8, 3, 1, 0);
    Tensor x = Tensor::ones({2, 3, 10});
    Tensor y = conv.forward(x);
    ASSERT_EQ(y.ndim(), size_t(3));
    ASSERT_EQ(y.dim(0), size_t(2));  // batch
    ASSERT_EQ(y.dim(1), size_t(8));  // out_channels
    // out_length = (10 + 0 - 3) / 1 + 1 = 8
    ASSERT_EQ(y.dim(2), size_t(8));
}

TEST(conv1d_with_padding) {
    manual_seed(42);
    // padding=1: out_length = (10 + 2*1 - 3) / 1 + 1 = 10
    Conv1d conv(3, 4, 3, 1, 1);
    Tensor x = Tensor::ones({1, 3, 10});
    Tensor y = conv.forward(x);
    ASSERT_EQ(y.dim(2), size_t(10));
}

TEST(conv1d_with_stride) {
    manual_seed(42);
    // stride=2: out_length = (10 + 0 - 3) / 2 + 1 = 4
    Conv1d conv(2, 4, 3, 2, 0);
    Tensor x = Tensor::ones({1, 2, 10});
    Tensor y = conv.forward(x);
    ASSERT_EQ(y.dim(2), size_t(4));
}

TEST(conv1d_kernel1_acts_linear) {
    // kernel_size=1 with no bias: each output position is a linear combination
    // of in_channels at that position
    Conv1d conv(2, 1, 1, 1, 0, false);
    // Set weight manually: [1, 2, 1] — just [out=1, in=2, k=1]
    conv.weight = Tensor::from_vector({1.0f, 2.0f}, {1, 2, 1});
    conv.weight.set_requires_grad(true);

    // Input: [1, 2, 3] — batch=1, 2 channels, length=3
    Tensor x = Tensor::from_vector({
        1, 2, 3,  // channel 0
        4, 5, 6   // channel 1
    }, {1, 2, 3});
    Tensor y = conv.forward(x);
    // output[0,0,t] = 1*x[0,0,t] + 2*x[0,1,t]
    ASSERT_NEAR(y.at({0, 0, 0}), 1.0f * 1.0f + 2.0f * 4.0f, 1e-5); // 9
    ASSERT_NEAR(y.at({0, 0, 1}), 1.0f * 2.0f + 2.0f * 5.0f, 1e-5); // 12
    ASSERT_NEAR(y.at({0, 0, 2}), 1.0f * 3.0f + 2.0f * 6.0f, 1e-5); // 15
}

TEST(conv1d_params_with_bias) {
    Conv1d conv(3, 8, 5);
    auto params = conv.parameters();
    ASSERT_EQ(params.size(), size_t(2)); // weight + bias
    ASSERT_EQ(params[0]->numel(), size_t(8 * 3 * 5)); // weight: 120
    ASSERT_EQ(params[1]->numel(), size_t(8));          // bias: 8
}

TEST(conv1d_params_no_bias) {
    Conv1d conv(3, 8, 5, 1, 0, false);
    auto params = conv.parameters();
    ASSERT_EQ(params.size(), size_t(1));
}

// === MaxPool1d Tests ===

TEST(maxpool1d_correct_max) {
    MaxPool1d pool(3);
    // Input: [1, 1, 6]
    Tensor x = Tensor::from_vector({1, 5, 3, 2, 8, 4}, {1, 1, 6});
    Tensor y = pool.forward(x);
    // kernel=3, stride=3 (default): positions [0,1,2] -> max=5, [3,4,5] -> max=8
    ASSERT_EQ(y.dim(2), size_t(2));
    ASSERT_NEAR(y.at({0, 0, 0}), 5.0f, 1e-5);
    ASSERT_NEAR(y.at({0, 0, 1}), 8.0f, 1e-5);
}

TEST(maxpool1d_stride_less_than_kernel) {
    MaxPool1d pool(3, 1);
    // Input: [1, 1, 5]
    Tensor x = Tensor::from_vector({1, 4, 2, 7, 3}, {1, 1, 5});
    Tensor y = pool.forward(x);
    // out_length = (5 - 3) / 1 + 1 = 3
    ASSERT_EQ(y.dim(2), size_t(3));
    ASSERT_NEAR(y.at({0, 0, 0}), 4.0f, 1e-5); // max(1,4,2)
    ASSERT_NEAR(y.at({0, 0, 1}), 7.0f, 1e-5); // max(4,2,7)
    ASSERT_NEAR(y.at({0, 0, 2}), 7.0f, 1e-5); // max(2,7,3)
}

// === AvgPool1d Tests ===

TEST(avgpool1d_correct_average) {
    AvgPool1d pool(3);
    // Input: [1, 1, 6]
    Tensor x = Tensor::from_vector({3, 6, 9, 12, 15, 18}, {1, 1, 6});
    Tensor y = pool.forward(x);
    // kernel=3, stride=3: [3,6,9]->6.0, [12,15,18]->15.0
    ASSERT_EQ(y.dim(2), size_t(2));
    ASSERT_NEAR(y.at({0, 0, 0}), 6.0f, 1e-5);
    ASSERT_NEAR(y.at({0, 0, 1}), 15.0f, 1e-5);
}

TEST(avgpool1d_multi_channel) {
    AvgPool1d pool(2, 1);
    // Input: [1, 2, 4]
    Tensor x = Tensor::from_vector({
        1, 2, 3, 4,  // channel 0
        10, 20, 30, 40  // channel 1
    }, {1, 2, 4});
    Tensor y = pool.forward(x);
    // out_length = (4 - 2) / 1 + 1 = 3
    ASSERT_EQ(y.dim(2), size_t(3));
    // channel 0: avg(1,2)=1.5, avg(2,3)=2.5, avg(3,4)=3.5
    ASSERT_NEAR(y.at({0, 0, 0}), 1.5f, 1e-5);
    ASSERT_NEAR(y.at({0, 0, 1}), 2.5f, 1e-5);
    ASSERT_NEAR(y.at({0, 0, 2}), 3.5f, 1e-5);
    // channel 1: avg(10,20)=15, avg(20,30)=25, avg(30,40)=35
    ASSERT_NEAR(y.at({0, 1, 0}), 15.0f, 1e-5);
    ASSERT_NEAR(y.at({0, 1, 1}), 25.0f, 1e-5);
    ASSERT_NEAR(y.at({0, 1, 2}), 35.0f, 1e-5);
}

// === RMSNorm Tests ===

TEST(rmsnorm_shape_preservation) {
    RMSNorm rn(4);
    Tensor x = Tensor::from_vector({1, 2, 3, 4, 5, 6, 7, 8}, {2, 4});
    Tensor y = rn.forward(x);
    ASSERT_EQ(y.ndim(), size_t(2));
    ASSERT_EQ(y.dim(0), size_t(2));
    ASSERT_EQ(y.dim(1), size_t(4));
}

TEST(rmsnorm_positive_scaling) {
    RMSNorm rn(3);
    Tensor x = Tensor::from_vector({2, 4, 6}, {1, 3});
    Tensor y = rn.forward(x);
    // weight = [1,1,1], so output = x / rms(x)
    // rms = sqrt((4 + 16 + 36)/3) = sqrt(56/3) ≈ 4.3205
    float ms = (4.0f + 16.0f + 36.0f) / 3.0f;
    float inv_rms = 1.0f / std::sqrt(ms + 1e-6f);
    ASSERT_NEAR(y.at({0, 0}), 2.0f * inv_rms, 1e-4);
    ASSERT_NEAR(y.at({0, 1}), 4.0f * inv_rms, 1e-4);
    ASSERT_NEAR(y.at({0, 2}), 6.0f * inv_rms, 1e-4);
    // All outputs should be positive since inputs are positive
    ASSERT_TRUE(y.at({0, 0}) > 0.0f);
    ASSERT_TRUE(y.at({0, 1}) > 0.0f);
    ASSERT_TRUE(y.at({0, 2}) > 0.0f);
}

TEST(rmsnorm_params) {
    RMSNorm rn(16);
    auto params = rn.parameters();
    ASSERT_EQ(params.size(), size_t(1));
    ASSERT_EQ(params[0]->numel(), size_t(16));
}

TEST(rmsnorm_uniform_input) {
    // For uniform input (all same value c), rms = |c|
    // so output = c * weight / |c| = sign(c) * weight = weight (for c > 0)
    RMSNorm rn(4);
    Tensor x = Tensor::from_vector({3, 3, 3, 3}, {1, 4});
    Tensor y = rn.forward(x);
    // rms = sqrt(9 + eps) ≈ 3, output ≈ 3 * 1 / 3 = 1
    for (size_t j = 0; j < 4; ++j) {
        ASSERT_NEAR(y.at({0, j}), 1.0f, 1e-3);
    }
}

RUN_TESTS()
