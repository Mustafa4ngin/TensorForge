#include "test_framework.hpp"
#include "tensorforge/distance.hpp"

using namespace tf;

TEST(euclidean_basic) {
    Tensor a = Tensor::from_vector({0, 0, 0}, {3});
    Tensor b = Tensor::from_vector({3, 4, 0}, {3});
    float d = distance::euclidean(a, b);
    ASSERT_NEAR(d, 5.0f, 1e-5);
}

TEST(euclidean_same_point) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    float d = distance::euclidean(a, a);
    ASSERT_NEAR(d, 0.0f, 1e-5);
}

TEST(manhattan_basic) {
    Tensor a = Tensor::from_vector({0, 0}, {2});
    Tensor b = Tensor::from_vector({3, 4}, {2});
    float d = distance::manhattan(a, b);
    ASSERT_NEAR(d, 7.0f, 1e-5);
}

TEST(chebyshev_basic) {
    Tensor a = Tensor::from_vector({0, 0, 0}, {3});
    Tensor b = Tensor::from_vector({1, 5, 3}, {3});
    float d = distance::chebyshev(a, b);
    ASSERT_NEAR(d, 5.0f, 1e-5);
}

TEST(cdist_basic) {
    // x1: 2 points in 2D, x2: 3 points in 2D
    Tensor x1 = Tensor::from_vector({0, 0, 1, 0}, {2, 2});
    Tensor x2 = Tensor::from_vector({0, 0, 1, 0, 0, 1}, {3, 2});
    Tensor d = distance::cdist(x1, x2);
    ASSERT_EQ(d.dim(0), size_t(2));
    ASSERT_EQ(d.dim(1), size_t(3));
    // d[0,0] = dist((0,0), (0,0)) = 0
    ASSERT_NEAR(d.at({0, 0}), 0.0f, 1e-5);
    // d[0,1] = dist((0,0), (1,0)) = 1
    ASSERT_NEAR(d.at({0, 1}), 1.0f, 1e-5);
    // d[0,2] = dist((0,0), (0,1)) = 1
    ASSERT_NEAR(d.at({0, 2}), 1.0f, 1e-5);
    // d[1,0] = dist((1,0), (0,0)) = 1
    ASSERT_NEAR(d.at({1, 0}), 1.0f, 1e-5);
    // d[1,1] = dist((1,0), (1,0)) = 0
    ASSERT_NEAR(d.at({1, 1}), 0.0f, 1e-5);
}

TEST(cdist_manhattan) {
    Tensor x1 = Tensor::from_vector({0, 0, 1, 1}, {2, 2});
    Tensor x2 = Tensor::from_vector({2, 3}, {1, 2});
    Tensor d = distance::cdist(x1, x2, 1.0f);
    ASSERT_EQ(d.dim(0), size_t(2));
    ASSERT_EQ(d.dim(1), size_t(1));
    // d[0,0] = |0-2| + |0-3| = 5
    ASSERT_NEAR(d.at({0, 0}), 5.0f, 1e-5);
    // d[1,0] = |1-2| + |1-3| = 3
    ASSERT_NEAR(d.at({1, 0}), 3.0f, 1e-5);
}

TEST(pdist_basic) {
    // 3 points in 2D: (0,0), (3,0), (0,4)
    Tensor x = Tensor::from_vector({0, 0, 3, 0, 0, 4}, {3, 2});
    Tensor d = distance::pdist(x);
    ASSERT_EQ(d.numel(), size_t(3)); // 3*(3-1)/2 = 3
    // d[0] = dist(0,1) = 3
    ASSERT_NEAR(d.at_flat(0), 3.0f, 1e-5);
    // d[1] = dist(0,2) = 4
    ASSERT_NEAR(d.at_flat(1), 4.0f, 1e-5);
    // d[2] = dist(1,2) = sqrt(9+16) = 5
    ASSERT_NEAR(d.at_flat(2), 5.0f, 1e-5);
}

TEST(distance_shape_mismatch) {
    Tensor a = Tensor::ones({3});
    Tensor b = Tensor::ones({4});
    ASSERT_THROW(distance::euclidean(a, b), std::invalid_argument);
    ASSERT_THROW(distance::manhattan(a, b), std::invalid_argument);
    ASSERT_THROW(distance::chebyshev(a, b), std::invalid_argument);
}

RUN_TESTS()
