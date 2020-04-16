#include "test_framework.hpp"
#include "tensorforge/serialize.hpp"
#include "tensorforge/random.hpp"
#include <cstdio>

using namespace tf;

TEST(serialize_save_load_1d) {
    Tensor t = Tensor::from_vector({1, 2, 3, 4, 5}, {5});
    save_tensor(t, "/tmp/tf_test_1d.bin");
    Tensor loaded = load_tensor("/tmp/tf_test_1d.bin");
    ASSERT_TRUE(t.allclose(loaded));
    ASSERT_EQ(loaded.ndim(), size_t(1));
    ASSERT_EQ(loaded.dim(0), size_t(5));
    std::remove("/tmp/tf_test_1d.bin");
}

TEST(serialize_save_load_2d) {
    Tensor t = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    save_tensor(t, "/tmp/tf_test_2d.bin");
    Tensor loaded = load_tensor("/tmp/tf_test_2d.bin");
    ASSERT_TRUE(t.allclose(loaded));
    ASSERT_EQ(loaded.dim(0), size_t(2));
    ASSERT_EQ(loaded.dim(1), size_t(3));
    std::remove("/tmp/tf_test_2d.bin");
}

TEST(serialize_save_load_3d) {
    manual_seed(42);
    Tensor t = randn({2, 3, 4});
    save_tensor(t, "/tmp/tf_test_3d.bin");
    Tensor loaded = load_tensor("/tmp/tf_test_3d.bin");
    ASSERT_TRUE(t.allclose(loaded));
    std::remove("/tmp/tf_test_3d.bin");
}

TEST(serialize_save_load_scalar) {
    Tensor t = Tensor::scalar(42.0f);
    save_tensor(t, "/tmp/tf_test_scalar.bin");
    Tensor loaded = load_tensor("/tmp/tf_test_scalar.bin");
    ASSERT_NEAR(loaded.item(), 42.0f, 1e-5);
    std::remove("/tmp/tf_test_scalar.bin");
}

TEST(serialize_bad_file) {
    ASSERT_THROW(load_tensor("/tmp/nonexistent_file_12345.bin"), std::runtime_error);
}

TEST(serialize_dict_save_load) {
    std::map<std::string, Tensor> tensors;
    tensors["weight"] = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
    tensors["bias"] = Tensor::from_vector({5, 6}, {2});

    save_tensors(tensors, "/tmp/tf_test_dict.bin");
    auto loaded = load_tensors("/tmp/tf_test_dict.bin");

    ASSERT_EQ(loaded.size(), size_t(2));
    ASSERT_TRUE(loaded.count("weight") > 0);
    ASSERT_TRUE(loaded.count("bias") > 0);
    ASSERT_TRUE(tensors["weight"].allclose(loaded["weight"]));
    ASSERT_TRUE(tensors["bias"].allclose(loaded["bias"]));
    std::remove("/tmp/tf_test_dict.bin");
}

TEST(serialize_dict_many) {
    std::map<std::string, Tensor> tensors;
    manual_seed(42);
    for (int i = 0; i < 10; ++i) {
        tensors["layer_" + std::to_string(i)] = randn({5, 5});
    }

    save_tensors(tensors, "/tmp/tf_test_dict_many.bin");
    auto loaded = load_tensors("/tmp/tf_test_dict_many.bin");

    ASSERT_EQ(loaded.size(), size_t(10));
    for (int i = 0; i < 10; ++i) {
        std::string key = "layer_" + std::to_string(i);
        ASSERT_TRUE(tensors[key].allclose(loaded[key]));
    }
    std::remove("/tmp/tf_test_dict_many.bin");
}

TEST(serialize_csv_1d) {
    Tensor t = Tensor::from_vector({1.5f, 2.5f, 3.5f}, {3});
    to_csv(t, "/tmp/tf_test.csv");
    // Just verify it doesn't crash; file content checked manually
    std::remove("/tmp/tf_test.csv");
}

TEST(serialize_csv_2d) {
    Tensor t = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    to_csv(t, "/tmp/tf_test_2d.csv");
    std::remove("/tmp/tf_test_2d.csv");
}

TEST(serialize_large_tensor) {
    manual_seed(42);
    Tensor t = randn({100, 100});
    save_tensor(t, "/tmp/tf_test_large.bin");
    Tensor loaded = load_tensor("/tmp/tf_test_large.bin");
    ASSERT_TRUE(t.allclose(loaded));
    std::remove("/tmp/tf_test_large.bin");
}

// ====== Random Tests ======

TEST(random_seed_determinism) {
    manual_seed(123);
    Tensor a = randn({10});
    manual_seed(123);
    Tensor b = randn({10});
    ASSERT_TRUE(a.allclose(b));
}

TEST(random_randn_stats) {
    manual_seed(42);
    Tensor t = randn({10000});
    const float* p = t.data_ptr();
    float sum = 0;
    for (size_t i = 0; i < 10000; ++i) sum += p[i];
    float mean = sum / 10000.0f;
    // Should be approximately 0
    ASSERT_TRUE(std::abs(mean) < 0.05f);
}

TEST(random_rand_range) {
    manual_seed(42);
    Tensor t = rand({1000});
    const float* p = t.data_ptr();
    for (size_t i = 0; i < 1000; ++i) {
        ASSERT_TRUE(p[i] >= 0.0f);
        ASSERT_TRUE(p[i] < 1.0f);
    }
}

TEST(random_randint) {
    manual_seed(42);
    Tensor t = randint(0, 10, {100});
    const float* p = t.data_ptr();
    for (size_t i = 0; i < 100; ++i) {
        ASSERT_TRUE(p[i] >= 0.0f);
        ASSERT_TRUE(p[i] < 10.0f);
    }
}

TEST(random_kaiming_stats) {
    manual_seed(42);
    Tensor t = kaiming_normal(100, {100, 100});
    const float* p = t.data_ptr();
    float sum = 0, sum_sq = 0;
    size_t n = t.numel();
    for (size_t i = 0; i < n; ++i) {
        sum += p[i];
        sum_sq += p[i] * p[i];
    }
    float mean = sum / n;
    float var = sum_sq / n - mean * mean;
    // Kaiming normal: std = sqrt(2/fan_in) = sqrt(2/100) ≈ 0.1414
    // var ≈ 0.02
    ASSERT_TRUE(std::abs(mean) < 0.05f);
    ASSERT_TRUE(var > 0.01f && var < 0.04f);
}

TEST(random_xavier_uniform) {
    manual_seed(42);
    Tensor t = xavier_uniform(100, 100, {100, 100});
    const float* p = t.data_ptr();
    float bound = std::sqrt(6.0f / 200.0f);
    for (size_t i = 0; i < t.numel(); ++i) {
        ASSERT_TRUE(p[i] >= -bound - 1e-5f);
        ASSERT_TRUE(p[i] <= bound + 1e-5f);
    }
}

TEST(random_different_seeds) {
    manual_seed(1);
    Tensor a = randn({10});
    manual_seed(2);
    Tensor b = randn({10});
    ASSERT_FALSE(a.allclose(b));
}

RUN_TESTS()
