#include "test_framework.hpp"
#include "tensorforge/interpolate.hpp"

using namespace tf;

TEST(interp_basic) {
    // Known points: (0,0), (1,2), (2,4) => y = 2x
    Tensor xp = Tensor::from_vector({0, 1, 2}, {3});
    Tensor fp = Tensor::from_vector({0, 2, 4}, {3});
    Tensor x = Tensor::from_vector({0.5f, 1.5f}, {2});
    Tensor y = interp(x, xp, fp);
    ASSERT_NEAR(y.at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(y.at_flat(1), 3.0f, 1e-5);
}

TEST(interp_boundary_clamp) {
    Tensor xp = Tensor::from_vector({0, 1, 2}, {3});
    Tensor fp = Tensor::from_vector({10, 20, 30}, {3});
    Tensor x = Tensor::from_vector({-1.0f, 5.0f}, {2});
    Tensor y = interp(x, xp, fp);
    // Below range -> clamp to first value
    ASSERT_NEAR(y.at_flat(0), 10.0f, 1e-5);
    // Above range -> clamp to last value
    ASSERT_NEAR(y.at_flat(1), 30.0f, 1e-5);
}

TEST(lerp_scalar_weight) {
    Tensor a = Tensor::from_vector({0, 10, 20}, {3});
    Tensor b = Tensor::from_vector({10, 20, 30}, {3});
    Tensor c = lerp(a, b, 0.5f);
    ASSERT_NEAR(c.at_flat(0), 5.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), 15.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(2), 25.0f, 1e-5);
}

TEST(lerp_tensor_weight) {
    Tensor a = Tensor::from_vector({0, 0}, {2});
    Tensor b = Tensor::from_vector({10, 20}, {2});
    Tensor t = Tensor::from_vector({0.0f, 1.0f}, {2});
    Tensor c = lerp(a, b, t);
    ASSERT_NEAR(c.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(c.at_flat(1), 20.0f, 1e-5);
}

TEST(linspace_tensor_basic) {
    Tensor start = Tensor::from_vector({0, 10}, {2});
    Tensor end = Tensor::from_vector({1, 20}, {2});
    Tensor result = linspace_tensor(start, end, 3);
    // Shape should be [3, 2]
    ASSERT_EQ(result.dim(0), size_t(3));
    ASSERT_EQ(result.dim(1), size_t(2));
    // result[0] = start
    ASSERT_NEAR(result.at({0, 0}), 0.0f, 1e-5);
    ASSERT_NEAR(result.at({0, 1}), 10.0f, 1e-5);
    // result[1] = midpoint
    ASSERT_NEAR(result.at({1, 0}), 0.5f, 1e-5);
    ASSERT_NEAR(result.at({1, 1}), 15.0f, 1e-5);
    // result[2] = end
    ASSERT_NEAR(result.at({2, 0}), 1.0f, 1e-5);
    ASSERT_NEAR(result.at({2, 1}), 20.0f, 1e-5);
}

TEST(lerp_endpoints) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    Tensor b = Tensor::from_vector({4, 5, 6}, {3});
    // t=0 should give a, t=1 should give b
    Tensor c0 = lerp(a, b, 0.0f);
    Tensor c1 = lerp(a, b, 1.0f);
    for (size_t i = 0; i < 3; ++i) {
        ASSERT_NEAR(c0.at_flat(i), a.at_flat(i), 1e-5);
        ASSERT_NEAR(c1.at_flat(i), b.at_flat(i), 1e-5);
    }
}

RUN_TESTS()
