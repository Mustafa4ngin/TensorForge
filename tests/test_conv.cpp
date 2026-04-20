#include "test_framework.hpp"
#include "tensorforge/conv.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/random.hpp"
#include <cmath>

using namespace tf;
using namespace tf::nn;

TEST(conv2d_basic_shape) {
    Conv2d conv(3, 8, 3, 3, 1, 1, true);
    Tensor x = randn({2, 3, 10, 10});
    Tensor y = conv.forward(x);
    ASSERT_EQ(y.dim(0), size_t(2));
    ASSERT_EQ(y.dim(1), size_t(8));
    ASSERT_EQ(y.dim(2), size_t(10));
    ASSERT_EQ(y.dim(3), size_t(10));
    auto p = conv.parameters();
    ASSERT_EQ(p.size(), 2u);
}

TEST(conv2d_stride_pad) {
    Conv2d conv(1, 1, 3, 3, 2, 1, false);
    Tensor x = Tensor::ones({1, 1, 5, 5});
    Tensor y = conv.forward(x);
    ASSERT_EQ(y.dim(2), size_t(3));
    ASSERT_EQ(y.dim(3), size_t(3));
}

TEST(conv2d_known_allones) {
    Conv2d conv(1, 1, 2, 2, 1, 0, false);
    // set weight to all 1s
    float* wp = conv.weight.data_ptr();
    for (size_t i=0; i<conv.weight.numel(); ++i) wp[i] = 1.0f;
    Tensor x = Tensor::ones({1, 1, 3, 3});
    Tensor y = conv.forward(x);
    // 2x2 ones conv on 3x3 ones: top-left covers 4 ones -> 4
    ASSERT_NEAR(y.at({0,0,0,0}), 4.0f, 1e-5f);
    ASSERT_NEAR(y.at({0,0,1,1}), 4.0f, 1e-5f);
}

TEST(maxpool2d_basic) {
    MaxPool2d pool(2, 2, 2, 0);
    Tensor x = Tensor::from_vector({1,2,3,4, 5,6,7,8}, {1,1,2,4}); // wait reshape
    // better simple
    Tensor xx = Tensor::ones({1,1,4,4});
    Tensor y = pool.forward(xx);
    ASSERT_EQ(y.dim(2), size_t(2));
    ASSERT_EQ(y.dim(3), size_t(2));
    ASSERT_NEAR(y.at_flat(0), 1.0f, 1e-5f);
}

TEST(avgpool2d_basic) {
    AvgPool2d pool(2, 2, 2);
    Tensor x = Tensor::from_vector({1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16}, {1,1,4,4});
    Tensor y = pool.forward(x);
    ASSERT_EQ(y.dim(2), size_t(2));
    // first avg (1+2+5+6)/4 = 3.5
    ASSERT_NEAR(y.at({0,0,0,0}), 3.5f, 1e-4f);
}

TEST(conv2d_parameters_grad) {
    Conv2d conv(2, 3, 3, 3, 1, 1, true);
    Tensor x = randn({1,2,5,5});
    x.set_requires_grad(true);
    Tensor y = conv.forward(x);
    // just check runs and has params
    auto ps = conv.parameters();
    ASSERT_EQ(ps.size(), 2u);
    ASSERT_TRUE(conv.weight.requires_grad());
}

RUN_TESTS()
