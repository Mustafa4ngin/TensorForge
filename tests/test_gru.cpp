#include "test_framework.hpp"
#include "tensorforge/nn.hpp"
#include "tensorforge/random.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/reduce.hpp"
#include <cmath>

using namespace tf;
using namespace tf::nn;

TEST(gru_output_shape) {
    manual_seed(42);
    GRUCell gru(4, 8);
    Tensor x = Tensor::zeros({2, 4});
    Tensor h = Tensor::zeros({2, 8});
    Tensor out = gru.forward(x, h);
    ASSERT_EQ(out.ndim(), size_t(2));
    ASSERT_EQ(out.dim(0), size_t(2));
    ASSERT_EQ(out.dim(1), size_t(8));
}

TEST(gru_zero_input_zero_hidden) {
    manual_seed(42);
    GRUCell gru(3, 4);
    Tensor x = Tensor::zeros({1, 3});
    Tensor h = Tensor::zeros({1, 4});
    Tensor out = gru.forward(x, h);
    // With zero biases, zero input, zero hidden: output should be zero
    // sigmoid(0)=0.5, tanh(0)=0, h'=(1-0.5)*0 + 0.5*0 = 0
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_NEAR(out.at({0, i}), 0.0f, 1e-5);
    }
}

TEST(gru_multiple_steps_differ) {
    manual_seed(42);
    GRUCell gru(3, 4);
    Tensor x = randn({1, 3});
    Tensor h = Tensor::zeros({1, 4});
    Tensor h1 = gru.forward(x, h);
    Tensor h2 = gru.forward(x, h1);
    // Outputs should differ because hidden state changed
    bool different = false;
    for (size_t i = 0; i < 4; ++i) {
        if (std::abs(h1.at({0, i}) - h2.at({0, i})) > 1e-6) {
            different = true;
            break;
        }
    }
    ASSERT_TRUE(different);
}

TEST(gru_parameter_count) {
    GRUCell gru(4, 8);
    auto params = gru.parameters();
    ASSERT_EQ(params.size(), size_t(12)); // 6 weights + 6 biases
}

TEST(gru_reset_hidden) {
    manual_seed(42);
    GRUCell gru(3, 4);
    Tensor x = randn({1, 3});

    // Run forward using internal state
    Tensor h1 = gru.forward(x);
    Tensor h2 = gru.forward(x); // uses h1 as hidden

    // Reset hidden
    gru.reset_hidden();

    // Run again -- first output should match h1
    Tensor h3 = gru.forward(x);
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_NEAR(h1.at({0, i}), h3.at({0, i}), 1e-5);
    }
}

TEST(gru_nonzero_input) {
    manual_seed(42);
    GRUCell gru(3, 4);
    Tensor x = Tensor::ones({2, 3});
    Tensor h = Tensor::zeros({2, 4});
    Tensor out = gru.forward(x, h);
    // Output should be non-zero with non-zero input
    float abs_sum = 0;
    for (size_t i = 0; i < out.numel(); ++i) {
        abs_sum += std::abs(out.at_flat(i));
    }
    ASSERT_TRUE(abs_sum > 1e-5);
}

TEST(gru_hidden_state_update) {
    manual_seed(42);
    GRUCell gru(2, 3);
    Tensor x1 = randn({1, 2});
    Tensor x2 = randn({1, 2});

    Tensor h1 = gru.forward(x1); // from zero hidden
    Tensor h2 = gru.forward(x2); // from h1

    // h2 should differ from h1 (different input + different hidden state)
    bool different = false;
    for (size_t i = 0; i < 3; ++i) {
        if (std::abs(h1.at({0, i}) - h2.at({0, i})) > 1e-6) {
            different = true;
            break;
        }
    }
    ASSERT_TRUE(different);
}

TEST(gru_weight_shapes) {
    GRUCell gru(4, 8);
    ASSERT_EQ(gru.W_ir.dim(0), size_t(8)); // hidden_size
    ASSERT_EQ(gru.W_ir.dim(1), size_t(4)); // input_size
    ASSERT_EQ(gru.W_hr.dim(0), size_t(8)); // hidden_size
    ASSERT_EQ(gru.W_hr.dim(1), size_t(8)); // hidden_size
    ASSERT_EQ(gru.b_ir.dim(0), size_t(8)); // hidden_size
    ASSERT_EQ(gru.b_hn.dim(0), size_t(8)); // hidden_size
}

TEST(gru_batch_independence) {
    manual_seed(42);
    GRUCell gru(3, 4);
    // Single sample
    Tensor x1 = Tensor::from_vector({1.0f, 2.0f, 3.0f}, {1, 3});
    Tensor h1 = Tensor::zeros({1, 4});
    Tensor out1 = gru.forward(x1, h1);

    // Same sample in a batch of 2
    Tensor x2 = Tensor::from_vector({1.0f, 2.0f, 3.0f, 0.0f, 0.0f, 0.0f}, {2, 3});
    Tensor h2 = Tensor::zeros({2, 4});
    Tensor out2 = gru.forward(x2, h2);

    // First row of batch should match single-sample output
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_NEAR(out1.at({0, i}), out2.at({0, i}), 1e-5);
    }
}

TEST(gru_name) {
    GRUCell gru(2, 3);
    ASSERT_TRUE(gru.name() == "GRUCell");
}

RUN_TESTS()
