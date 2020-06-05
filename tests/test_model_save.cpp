#include "test_framework.hpp"
#include "tensorforge/serialize.hpp"
#include <cstdio>

using namespace tf;

// ===== Single tensor save/load roundtrip =====
TEST(model_save_load_single_tensor) {
    Tensor t = Tensor::from_vector({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3});
    std::map<std::string, Tensor> dict;
    dict["weights"] = t;
    save_model(dict, "/tmp/tf_model_single.bin");
    auto loaded = load_model("/tmp/tf_model_single.bin");
    ASSERT_EQ(loaded.size(), size_t(1));
    ASSERT_TRUE(loaded.count("weights") > 0);
    ASSERT_TRUE(t.allclose(loaded["weights"]));
    std::remove("/tmp/tf_model_single.bin");
}

// ===== make_state_dict naming =====
TEST(model_make_state_dict_naming) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    Tensor b = Tensor::from_vector({4, 5}, {2});
    Tensor c = Tensor::from_vector({6}, {1});
    auto dict = make_state_dict({&a, &b, &c});
    ASSERT_EQ(dict.size(), size_t(3));
    ASSERT_TRUE(dict.count("param_0") > 0);
    ASSERT_TRUE(dict.count("param_1") > 0);
    ASSERT_TRUE(dict.count("param_2") > 0);
    ASSERT_TRUE(a.allclose(dict["param_0"]));
    ASSERT_TRUE(b.allclose(dict["param_1"]));
    ASSERT_TRUE(c.allclose(dict["param_2"]));
}

// ===== Save and load multiple parameters =====
TEST(model_save_load_multi_params) {
    Tensor w1 = Tensor::from_vector({0.1f, 0.2f, 0.3f, 0.4f}, {2, 2});
    Tensor b1 = Tensor::from_vector({0.5f, 0.6f}, {2});
    Tensor w2 = Tensor::from_vector({0.7f, 0.8f, 0.9f, 1.0f}, {2, 2});
    Tensor b2 = Tensor::from_vector({1.1f, 1.2f}, {2});

    std::map<std::string, Tensor> dict;
    dict["layer0.weight"] = w1;
    dict["layer0.bias"] = b1;
    dict["layer1.weight"] = w2;
    dict["layer1.bias"] = b2;

    save_model(dict, "/tmp/tf_model_multi.bin");
    auto loaded = load_model("/tmp/tf_model_multi.bin");

    ASSERT_EQ(loaded.size(), size_t(4));
    ASSERT_TRUE(w1.allclose(loaded["layer0.weight"]));
    ASSERT_TRUE(b1.allclose(loaded["layer0.bias"]));
    ASSERT_TRUE(w2.allclose(loaded["layer1.weight"]));
    ASSERT_TRUE(b2.allclose(loaded["layer1.bias"]));
    std::remove("/tmp/tf_model_multi.bin");
}

// ===== Values preserved exactly =====
TEST(model_values_preserved) {
    Tensor t = Tensor::from_vector({3.14159f, 2.71828f, 1.41421f}, {3});
    auto dict = make_state_dict({&t});
    save_model(dict, "/tmp/tf_model_vals.bin");
    auto loaded = load_model("/tmp/tf_model_vals.bin");
    ASSERT_NEAR(loaded["param_0"].at_flat(0), 3.14159f, 1e-5f);
    ASSERT_NEAR(loaded["param_0"].at_flat(1), 2.71828f, 1e-5f);
    ASSERT_NEAR(loaded["param_0"].at_flat(2), 1.41421f, 1e-5f);
    std::remove("/tmp/tf_model_vals.bin");
}

// ===== Empty state dict =====
TEST(model_empty_state_dict) {
    std::map<std::string, Tensor> empty;
    save_model(empty, "/tmp/tf_model_empty.bin");
    auto loaded = load_model("/tmp/tf_model_empty.bin");
    ASSERT_EQ(loaded.size(), size_t(0));
    std::remove("/tmp/tf_model_empty.bin");
}

// ===== make_state_dict empty params =====
TEST(model_make_state_dict_empty) {
    auto dict = make_state_dict({});
    ASSERT_EQ(dict.size(), size_t(0));
}

// ===== Roundtrip preserves shapes =====
TEST(model_shape_preserved) {
    Tensor a = Tensor::ones({5, 3, 2});
    std::map<std::string, Tensor> dict;
    dict["conv_weight"] = a;
    save_model(dict, "/tmp/tf_model_shape.bin");
    auto loaded = load_model("/tmp/tf_model_shape.bin");
    ASSERT_EQ(loaded["conv_weight"].ndim(), size_t(3));
    ASSERT_EQ(loaded["conv_weight"].dim(0), size_t(5));
    ASSERT_EQ(loaded["conv_weight"].dim(1), size_t(3));
    ASSERT_EQ(loaded["conv_weight"].dim(2), size_t(2));
    std::remove("/tmp/tf_model_shape.bin");
}

RUN_TESTS()
