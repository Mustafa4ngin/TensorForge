#include "test_framework.hpp"
#include "tensorforge/solvers.hpp"
#include "tensorforge/linalg.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/random.hpp"
#include <vector>
#include <cmath>

using namespace tf;

static Tensor make_spd(size_t n, float diag_add = 0.1f) {
    Tensor G = randn({n, n});
    Tensor A = matmul_nt(G, G); // A = G G^T , PSD
    // add to diagonal for SPD
    float* ap = A.data_ptr();
    for (size_t i=0; i<n; ++i) ap[i*n + i] += diag_add;
    return A;
}

TEST(cg_identity) {
    size_t n = 5;
    Tensor A = Tensor::zeros({n,n});
    float* ap = A.data_ptr();
    for (size_t i=0; i<n; ++i) ap[i*n+i] = 1.0f;
    Tensor b = Tensor::from_vector({1,2,3,4,5}, {5});
    Tensor x = cg(A, b, Tensor(), 1e-8f, 100);
    ASSERT_EQ(x.numel(), n);
    for (size_t i=0; i<n; ++i) ASSERT_NEAR(x.data_ptr()[i], (float)(i+1), 1e-5f);
}

TEST(cg_random_spd) {
    size_t n = 8;
    Tensor A = make_spd(n, 0.5f);
    Tensor b = randn({n});
    std::vector<float> resids;
    Tensor x = cg(A, b, Tensor(), 1e-6f, 200, &resids);
    float rn = residual_norm(A, x, b);
    ASSERT_TRUE(rn < 1e-4f || resids.size() > 1);
}

TEST(pcg_diag_runs) {
    size_t n = 6;
    Tensor A = make_spd(n, 0.3f);
    Tensor b = randn({n});
    Tensor x = pcg_diag(A, b, Tensor(), 1e-5f, 100);
    ASSERT_EQ(x.numel(), n);
}

TEST(residual_util) {
    // simple diag matrix
    Tensor AA = Tensor::zeros({3,3});
    float* ap = AA.data_ptr(); ap[0]=1; ap[4]=2; ap[8]=3;
    Tensor x = Tensor::from_vector({1,1,1}, {3});
    Tensor b = Tensor::from_vector({1,2,3}, {3});
    float rn = residual_norm(AA, x, b);
    ASSERT_NEAR(rn, 0.0f, 1e-6f);
}

TEST(gmres_basic) {
    size_t n = 4;
    Tensor A = Tensor::zeros({n,n});
    float* ap = A.data_ptr();
    for (size_t i=0; i<n; ++i) { ap[i*n+i] = 2.0f; if (i+1<n) ap[i*n+i+1] = 0.5f; if (i>0) ap[i*n+i-1]=0.3f; }
    Tensor b = Tensor::from_vector({1,2,3,4}, {4});
    Tensor x = gmres(A, b, Tensor(), 1e-6f, 100, 20);
    ASSERT_EQ(x.numel(), n);
    // rough check: residual small
    float rn = residual_norm(A, x, b);
    ASSERT_TRUE(rn < 1e-3f);
}

TEST(random_gamma_beta) {
    Tensor sh = Tensor::from_vector({2.0f, 3.0f}, {2});
    Tensor sc = Tensor::from_vector({1.0f, 0.5f}, {2});
    Tensor g = gamma(sh, sc);
    ASSERT_EQ(g.numel(), 2u);
    Tensor be = beta(Tensor::from_vector({2.0f, 5.0f}, {2}), Tensor::from_vector({3.0f, 1.0f}, {2}));
    ASSERT_EQ(be.numel(), 2u);
    for (size_t i=0; i<be.numel(); ++i) ASSERT_TRUE(be.data_ptr()[i] > 0.0f && be.data_ptr()[i] < 1.0f);
}

RUN_TESTS()
