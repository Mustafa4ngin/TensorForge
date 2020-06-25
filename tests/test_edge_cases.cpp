#include "test_framework.hpp"
#include "tensorforge/tensorforge.hpp"
#include <limits>
#include <cmath>

using namespace tf;

// ======== 1. Zero-size tensor handling ========
TEST(edge_zero_size_tensor) {
    Tensor t = Tensor::zeros({0});
    ASSERT_EQ(t.numel(), size_t(0));
    ASSERT_TRUE(t.is_empty());
    // Clone should work
    Tensor c = t.clone();
    ASSERT_EQ(c.numel(), size_t(0));
    ASSERT_TRUE(c.is_empty());
}

// ======== 2. Scalar tensor operations ========
TEST(edge_scalar_operations) {
    Tensor s1 = Tensor::scalar(3.0f);
    Tensor s2 = Tensor::scalar(4.0f);
    ASSERT_TRUE(s1.is_scalar());
    ASSERT_EQ(s1.ndim(), size_t(0));
    ASSERT_EQ(s1.numel(), size_t(1));
    ASSERT_NEAR(s1.item(), 3.0f, 1e-5);

    // Operations on scalars
    Tensor sum_s = tf::add(s1, s2);
    ASSERT_NEAR(sum_s.item(), 7.0f, 1e-5);
    Tensor prod_s = tf::mul(s1, s2);
    ASSERT_NEAR(prod_s.item(), 12.0f, 1e-5);
}

// ======== 3. Very large values ========
TEST(edge_very_large_values) {
    float big = 1e30f;
    Tensor a = Tensor::full({4}, big);
    Tensor b = Tensor::full({4}, big);
    Tensor c = tf::add(a, b);
    ASSERT_NEAR(c.at_flat(0), 2e30f, 1e25f);

    // Sigmoid should saturate to 1 for large positive, 0 for large negative
    Tensor pos = Tensor::full({2}, 1000.0f);
    Tensor neg = Tensor::full({2}, -1000.0f);
    Tensor sp = tf::sigmoid(pos);
    Tensor sn = tf::sigmoid(neg);
    ASSERT_NEAR(sp.at_flat(0), 1.0f, 1e-3);
    ASSERT_NEAR(sn.at_flat(0), 0.0f, 1e-3);

    // isfinite should detect infinity
    float inf_val = std::numeric_limits<float>::infinity();
    Tensor inf_t = Tensor::from_vector({inf_val, -inf_val, 1.0f}, {3});
    Tensor fin = tf::isfinite(inf_t);
    ASSERT_NEAR(fin.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(fin.at_flat(1), 0.0f, 1e-5);
    ASSERT_NEAR(fin.at_flat(2), 1.0f, 1e-5);
}

// ======== 4. Negative axis indexing in reductions ========
TEST(edge_negative_axis_reduction) {
    Tensor t = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    // axis=-1 should be equivalent to axis=1 (last dim)
    Tensor s_neg = tf::sum(t, -1);
    Tensor s_pos = tf::sum(t, 1);
    ASSERT_EQ(s_neg.shape(), s_pos.shape());
    for (size_t i = 0; i < s_neg.numel(); ++i) {
        ASSERT_NEAR(s_neg.at_flat(i), s_pos.at_flat(i), 1e-5);
    }
    // Sum along axis 0: [1+4, 2+5, 3+6] = [5, 7, 9]
    Tensor s0 = tf::sum(t, 0);
    ASSERT_NEAR(s0.at_flat(0), 5.0f, 1e-5);
    ASSERT_NEAR(s0.at_flat(1), 7.0f, 1e-5);
    ASSERT_NEAR(s0.at_flat(2), 9.0f, 1e-5);
}

// ======== 5. Shape compatibility edge cases ========
TEST(edge_shape_compatibility) {
    // Reshape preserving numel
    Tensor t = Tensor::arange(0, 24, 1);
    Tensor r1 = t.reshape({2, 3, 4});
    ASSERT_EQ(r1.ndim(), size_t(3));
    ASSERT_EQ(r1.dim(0), size_t(2));
    ASSERT_EQ(r1.dim(1), size_t(3));
    ASSERT_EQ(r1.dim(2), size_t(4));

    // Squeeze/unsqueeze roundtrip
    Tensor r2 = r1.unsqueeze(0);  // [1, 2, 3, 4]
    ASSERT_EQ(r2.ndim(), size_t(4));
    ASSERT_EQ(r2.dim(0), size_t(1));
    Tensor r3 = r2.squeeze();     // back to [2, 3, 4]
    ASSERT_EQ(r3.ndim(), size_t(3));
    ASSERT_EQ(r3.numel(), size_t(24));

    // Shape mismatch should throw
    Tensor a = Tensor::ones({2, 3});
    Tensor b = Tensor::ones({3, 2});
    ASSERT_THROW(tf::add(a, b), std::invalid_argument);
}

// ======== 6. Chained autograd operations ========
TEST(edge_chained_autograd) {
    Tensor x = Tensor::from_vector({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2});
    x.set_requires_grad(true);

    // y = relu(x) then sum -> scalar
    Tensor y = autograd::relu(x);
    Tensor z = autograd::sum(y);
    z.backward();

    // For relu with all positive inputs, grad should be all 1.0
    ASSERT_TRUE(x.has_grad());
    for (size_t i = 0; i < x.numel(); ++i) {
        ASSERT_NEAR(x.grad().at_flat(i), 1.0f, 1e-5);
    }
}

// ======== 7. Autograd exp -> sum chain ========
TEST(edge_autograd_exp_chain) {
    Tensor x = Tensor::from_vector({0.0f, 1.0f}, {2});
    x.set_requires_grad(true);

    Tensor y = autograd::exp(x);
    Tensor z = autograd::sum(y);
    z.backward();

    // d(sum(exp(x)))/dx = exp(x)
    ASSERT_NEAR(x.grad().at_flat(0), std::exp(0.0f), 1e-4);
    ASSERT_NEAR(x.grad().at_flat(1), std::exp(1.0f), 1e-4);
}

// ======== 8. Memory pool stress test ========
TEST(edge_memory_pool_stress) {
    // Allocate and deallocate many tensors rapidly
    for (int i = 0; i < 200; ++i) {
        Tensor t = Tensor::ones({32, 32});
        t.fill_(static_cast<float>(i));
        ASSERT_NEAR(t.at_flat(0), static_cast<float>(i), 1e-5);
    }
    // If we get here without crash, memory management is fine
    auto& pool = MemoryPool::instance();
    ASSERT_GE(pool.num_allocations(), size_t(0));
}

// ======== 9. Sequential model with multiple layer types ========
TEST(edge_sequential_all_layers) {
    manual_seed(42);
    auto model = std::make_shared<nn::Sequential>(
        std::make_shared<nn::Linear>(4, 8),
        std::make_shared<nn::ReLU>(),
        std::make_shared<nn::Linear>(8, 4),
        std::make_shared<nn::Sigmoid>()
    );

    Tensor input = rand({2, 4});
    Tensor output = model->forward(input);
    ASSERT_EQ(output.dim(0), size_t(2));
    ASSERT_EQ(output.dim(1), size_t(4));

    // After sigmoid, all values should be in [0, 1]
    for (size_t i = 0; i < output.numel(); ++i) {
        ASSERT_GE(output.at_flat(i), 0.0f);
        float val = output.at_flat(i);
        ASSERT_TRUE(val <= 1.0f + 1e-5f);
    }

    // Parameter count check
    auto params = model->parameters();
    ASSERT_GT(params.size(), size_t(0));
}

// ======== 10. Loss function: perfect prediction ========
TEST(edge_loss_perfect_prediction) {
    Tensor pred = Tensor::from_vector({1.0f, 2.0f, 3.0f}, {3});
    Tensor target = Tensor::from_vector({1.0f, 2.0f, 3.0f}, {3});

    Tensor mse = loss::mse_loss(pred, target);
    ASSERT_NEAR(mse.item(), 0.0f, 1e-7);

    Tensor mae = loss::mae_loss(pred, target);
    ASSERT_NEAR(mae.item(), 0.0f, 1e-7);

    Tensor huber = loss::huber_loss(pred, target);
    ASSERT_NEAR(huber.item(), 0.0f, 1e-7);
}

// ======== 11. Loss function: all wrong predictions ========
TEST(edge_loss_all_wrong) {
    Tensor pred = Tensor::full({4}, 10.0f);
    Tensor target = Tensor::full({4}, 0.0f);

    // MSE = mean((10-0)^2) = 100
    Tensor mse = loss::mse_loss(pred, target);
    ASSERT_NEAR(mse.item(), 100.0f, 1e-3);

    // MAE = mean(|10-0|) = 10
    Tensor mae = loss::mae_loss(pred, target);
    ASSERT_NEAR(mae.item(), 10.0f, 1e-3);
}

// ======== 12. DataLoader with batch_size > dataset ========
TEST(edge_dataloader_large_batch) {
    Tensor X = Tensor::ones({5, 3});
    Tensor y = Tensor::zeros({5, 1});

    data::DataLoader loader(X, y, /*batch_size=*/100, /*shuffle=*/false);
    ASSERT_TRUE(loader.has_next());
    auto batch = loader.next();
    // Should return all 5 samples even though batch_size=100
    ASSERT_EQ(batch.data.dim(0), size_t(5));
    ASSERT_EQ(batch.target.dim(0), size_t(5));
    ASSERT_FALSE(loader.has_next());
}

// ======== 13. Tensor dtype conversion roundtrip ========
TEST(edge_dtype_conversion_roundtrip) {
    Tensor a = Tensor::from_vector({1.5f, -2.5f, 3.14f, 0.0f}, {4});
    Tensor b = a.to_float64().to_float32();
    ASSERT_EQ(b.dtype(), DType::Float32);
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_NEAR(b.at_flat(i), a.at_flat(i), 1e-5);
    }
}

// ======== 14. Window function single element ========
TEST(edge_window_single_element) {
    Tensor h = hann_window(1);
    ASSERT_EQ(h.numel(), size_t(1));
    ASSERT_NEAR(h.at_flat(0), 1.0f, 1e-5);

    Tensor k = kaiser_window(1, 5.0f);
    ASSERT_EQ(k.numel(), size_t(1));
    ASSERT_NEAR(k.at_flat(0), 1.0f, 1e-5);
}

// ======== 15. Distance self-distance is zero ========
TEST(edge_distance_self_zero) {
    Tensor a = Tensor::from_vector({1.0f, 2.0f, 3.0f}, {3});
    ASSERT_NEAR(distance::euclidean(a, a), 0.0f, 1e-7);
    ASSERT_NEAR(distance::manhattan(a, a), 0.0f, 1e-7);
    ASSERT_NEAR(distance::chebyshev(a, a), 0.0f, 1e-7);
}

// ======== 16. Lerp boundary values ========
TEST(edge_lerp_extrapolation) {
    Tensor a = Tensor::from_vector({0.0f, 0.0f}, {2});
    Tensor b = Tensor::from_vector({10.0f, 20.0f}, {2});

    // t=0 -> a, t=1 -> b
    Tensor r0 = lerp(a, b, 0.0f);
    Tensor r1 = lerp(a, b, 1.0f);
    ASSERT_NEAR(r0.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(r0.at_flat(1), 0.0f, 1e-5);
    ASSERT_NEAR(r1.at_flat(0), 10.0f, 1e-5);
    ASSERT_NEAR(r1.at_flat(1), 20.0f, 1e-5);

    // Extrapolation: t=2 -> a + 2*(b-a) = 2*b - a
    Tensor r2 = lerp(a, b, 2.0f);
    ASSERT_NEAR(r2.at_flat(0), 20.0f, 1e-5);
    ASSERT_NEAR(r2.at_flat(1), 40.0f, 1e-5);
}

// ======== 17. Logspace single step ========
TEST(edge_logspace_single_step) {
    Tensor t = Tensor::logspace(2, 2, 1); // single point: 10^2 = 100
    ASSERT_EQ(t.numel(), size_t(1));
    ASSERT_NEAR(t.at_flat(0), 100.0f, 1e-2);
}

RUN_TESTS()
