#include "test_framework.hpp"
#include "tensorforge/nn.hpp"
#include "tensorforge/random.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/reduce.hpp"
#include <cmath>

using namespace tf;
using namespace tf::nn;

TEST(mha_output_shape) {
    manual_seed(42);
    MultiHeadAttention mha(8, 2); // embed=8, heads=2
    Tensor x = randn({2, 4, 8});  // batch=2, seq=4, embed=8
    Tensor y = mha.forward(x);
    ASSERT_EQ(y.ndim(), size_t(3));
    ASSERT_EQ(y.dim(0), size_t(2));
    ASSERT_EQ(y.dim(1), size_t(4));
    ASSERT_EQ(y.dim(2), size_t(8));
}

TEST(mha_self_attention_nonzero) {
    manual_seed(42);
    MultiHeadAttention mha(4, 1);
    Tensor x = randn({1, 3, 4}); // batch=1, seq=3, embed=4
    Tensor y = mha.forward(x);
    // Output should be non-zero
    float abs_sum = 0;
    for (size_t i = 0; i < y.numel(); ++i) {
        abs_sum += std::abs(y.at_flat(i));
    }
    ASSERT_TRUE(abs_sum > 1e-5);
}

TEST(mha_parameter_count) {
    MultiHeadAttention mha(8, 2);
    auto params = mha.parameters();
    // 4 linear layers: W_q, W_k, W_v, W_o, each with weight + bias = 2
    ASSERT_EQ(params.size(), size_t(8));
    // Each weight is [8, 8] = 64 elements, each bias is [8] = 8 elements
    size_t total = 0;
    for (auto* p : params) {
        total += p->numel();
    }
    ASSERT_EQ(total, size_t(4 * (64 + 8))); // 288
}

TEST(mha_single_head) {
    manual_seed(42);
    MultiHeadAttention mha(4, 1); // 1 head, head_dim = 4
    Tensor x = Tensor::ones({1, 2, 4});
    Tensor y = mha.forward(x);
    ASSERT_EQ(y.dim(0), size_t(1));
    ASSERT_EQ(y.dim(1), size_t(2));
    ASSERT_EQ(y.dim(2), size_t(4));
}

TEST(mha_cross_attention_shapes) {
    manual_seed(42);
    MultiHeadAttention mha(8, 2);
    Tensor q = randn({2, 3, 8}); // seq_q=3
    Tensor k = randn({2, 5, 8}); // seq_k=5
    Tensor v = randn({2, 5, 8}); // seq_v=5
    Tensor y = mha.forward(q, k, v);
    ASSERT_EQ(y.dim(0), size_t(2));
    ASSERT_EQ(y.dim(1), size_t(3)); // output seq = seq_q
    ASSERT_EQ(y.dim(2), size_t(8));
}

TEST(mha_embed_divisibility) {
    ASSERT_THROW(MultiHeadAttention(7, 2), std::invalid_argument);
}

TEST(mha_name) {
    MultiHeadAttention mha(4, 1);
    ASSERT_TRUE(mha.name() == "MultiHeadAttention");
}

TEST(mha_multiple_heads) {
    manual_seed(42);
    MultiHeadAttention mha(12, 3); // embed=12, heads=3, head_dim=4
    Tensor x = randn({1, 4, 12});
    Tensor y = mha.forward(x);
    ASSERT_EQ(y.dim(0), size_t(1));
    ASSERT_EQ(y.dim(1), size_t(4));
    ASSERT_EQ(y.dim(2), size_t(12));
}

RUN_TESTS()
