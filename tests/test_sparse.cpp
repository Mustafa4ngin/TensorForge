#include "test_framework.hpp"
#include "tensorforge/sparse.hpp"
#include "tensorforge/ops.hpp"

using namespace tf;

TEST(sparse_to_dense_basic) {
    SparseTensor sp;
    sp.indices = Tensor::from_vector({0,1, 0,1}, {2,2});
    sp.values = Tensor::from_vector({1.0f, 2.0f}, {2});
    sp.shape = {3,3};
    Tensor d = sp.to_dense();
    ASSERT_EQ(d.dim(0), 3u);
    ASSERT_NEAR(d.at({0,0}), 1.0f, 1e-5f);
    ASSERT_NEAR(d.at({1,1}), 2.0f, 1e-5f);
}

TEST(spmm_basic) {
    SparseTensor sp;
    sp.indices = Tensor::from_vector({0,1, 0,1}, {2,2});
    sp.values = Tensor::from_vector({2.0f, 3.0f}, {2});
    sp.shape = {2,2};
    Tensor dense = Tensor::from_vector({1,0, 0,1}, {2,2});
    Tensor out = spmm(sp, dense);
    ASSERT_NEAR(out.at({0,0}), 2.0f, 1e-5f);
    ASSERT_NEAR(out.at({1,1}), 3.0f, 1e-5f);
}

RUN_TESTS()
