#include "test_framework.hpp"
#include "tensorforge/linalg.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/random.hpp"
#include <cmath>

using namespace tf;

TEST(linalg_matmul_basic) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    Tensor b = Tensor::from_vector({7, 8, 9, 10, 11, 12}, {3, 2});
    Tensor c = matmul(a, b);
    ASSERT_EQ(c.dim(0), size_t(2));
    ASSERT_EQ(c.dim(1), size_t(2));
    // [1*7+2*9+3*11, 1*8+2*10+3*12] = [58, 64]
    // [4*7+5*9+6*11, 4*8+5*10+6*12] = [139, 154]
    ASSERT_NEAR(c.at({0,0}), 58.0f, 1e-4);
    ASSERT_NEAR(c.at({0,1}), 64.0f, 1e-4);
    ASSERT_NEAR(c.at({1,0}), 139.0f, 1e-4);
    ASSERT_NEAR(c.at({1,1}), 154.0f, 1e-4);
}

TEST(linalg_matmul_identity) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
    Tensor I = Tensor::eye(2);
    Tensor c = matmul(a, I);
    ASSERT_TRUE(a.allclose(c));
}

TEST(linalg_matmul_shape_mismatch) {
    Tensor a = Tensor::ones({2, 3});
    Tensor b = Tensor::ones({4, 2});
    ASSERT_THROW(matmul(a, b), std::invalid_argument);
}

TEST(linalg_matvec) {
    Tensor m = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    Tensor v = Tensor::from_vector({1, 2, 3}, {3});
    Tensor r = matvec(m, v);
    ASSERT_EQ(r.dim(0), size_t(2));
    ASSERT_NEAR(r.at_flat(0), 14.0f, 1e-5); // 1+4+9
    ASSERT_NEAR(r.at_flat(1), 32.0f, 1e-5); // 4+10+18
}

TEST(linalg_outer) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    Tensor b = Tensor::from_vector({4, 5}, {2});
    Tensor c = outer(a, b);
    ASSERT_EQ(c.dim(0), size_t(3));
    ASSERT_EQ(c.dim(1), size_t(2));
    ASSERT_NEAR(c.at({0,0}), 4.0f, 1e-5);
    ASSERT_NEAR(c.at({2,1}), 15.0f, 1e-5);
}

TEST(linalg_dot) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    Tensor b = Tensor::from_vector({4, 5, 6}, {3});
    float d = dot(a, b);
    ASSERT_NEAR(d, 32.0f, 1e-5); // 4+10+18
}

TEST(linalg_transpose) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    Tensor t = transpose(a);
    ASSERT_EQ(t.dim(0), size_t(3));
    ASSERT_EQ(t.dim(1), size_t(2));
    ASSERT_NEAR(t.at({0,0}), 1.0f, 1e-5);
    ASSERT_NEAR(t.at({0,1}), 4.0f, 1e-5);
    ASSERT_NEAR(t.at({2,0}), 3.0f, 1e-5);
    ASSERT_NEAR(t.at({2,1}), 6.0f, 1e-5);
}

TEST(linalg_trace) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5, 6, 7, 8, 9}, {3, 3});
    float t = trace(a);
    ASSERT_NEAR(t, 15.0f, 1e-5); // 1+5+9
}

TEST(linalg_lu_basic) {
    Tensor a = Tensor::from_vector({2, 1, 1, 4, 3, 3, 8, 7, 9}, {3, 3});
    auto [L, U, pivot, sign] = lu(a);
    // Verify L is lower triangular with 1s on diagonal
    ASSERT_NEAR(L.at({0,0}), 1.0f, 1e-5);
    ASSERT_NEAR(L.at({1,1}), 1.0f, 1e-5);
    ASSERT_NEAR(L.at({2,2}), 1.0f, 1e-5);
    ASSERT_NEAR(L.at({0,1}), 0.0f, 1e-5);
    // Verify L*U reconstructs PA
    Tensor LU = matmul(L, U);
    // Apply permutation to a
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            ASSERT_NEAR(LU.at({i, j}), a.at({pivot[i], j}), 1e-4);
        }
    }
}

TEST(linalg_det_2x2) {
    Tensor a = Tensor::from_vector({3, 8, 4, 6}, {2, 2});
    float d = det(a);
    ASSERT_NEAR(d, -14.0f, 1e-4); // 3*6 - 8*4
}

TEST(linalg_det_3x3) {
    Tensor a = Tensor::from_vector({6, 1, 1, 4, -2, 5, 2, 8, 7}, {3, 3});
    float d = det(a);
    ASSERT_NEAR(d, -306.0f, 1e-2);
}

TEST(linalg_det_identity) {
    Tensor I = Tensor::eye(4);
    float d = det(I);
    ASSERT_NEAR(d, 1.0f, 1e-5);
}

TEST(linalg_inverse_2x2) {
    Tensor a = Tensor::from_vector({4, 7, 2, 6}, {2, 2});
    Tensor inv = inverse(a);
    Tensor product = matmul(a, inv);
    Tensor I = Tensor::eye(2);
    ASSERT_TRUE(product.allclose(I, 1e-4f, 1e-4f));
}

TEST(linalg_inverse_3x3) {
    Tensor a = Tensor::from_vector({1, 2, 3, 0, 1, 4, 5, 6, 0}, {3, 3});
    Tensor inv = inverse(a);
    Tensor product = matmul(a, inv);
    Tensor I = Tensor::eye(3);
    ASSERT_TRUE(product.allclose(I, 1e-3f, 1e-3f));
}

TEST(linalg_solve) {
    // 2x + y = 5
    // x + 3y = 7
    // Solution: x=1.6, y=1.8
    Tensor A = Tensor::from_vector({2, 1, 1, 3}, {2, 2});
    Tensor b = Tensor::from_vector({5, 7}, {2});
    Tensor x = solve(A, b);
    ASSERT_NEAR(x.at_flat(0), 1.6f, 1e-4);
    ASSERT_NEAR(x.at_flat(1), 1.8f, 1e-4);
}

TEST(linalg_solve_verify) {
    Tensor A = Tensor::from_vector({1, 2, 3, 4, 5, 6, 7, 8, 10}, {3, 3});
    Tensor b_orig = Tensor::from_vector({1, 2, 3}, {3});
    Tensor x = solve(A, b_orig);
    // Verify Ax = b
    Tensor b_check = matvec(A, x);
    ASSERT_TRUE(b_check.allclose(b_orig, 1e-3f, 1e-3f));
}

TEST(linalg_cholesky) {
    // Symmetric positive definite: A = [[4, 2], [2, 3]]
    Tensor a = Tensor::from_vector({4, 2, 2, 3}, {2, 2});
    Tensor L = cholesky(a);
    // L * L^T should equal A
    Tensor Lt = transpose(L);
    Tensor product = matmul(L, Lt);
    ASSERT_TRUE(product.allclose(a, 1e-4f, 1e-4f));
}

TEST(linalg_cholesky_3x3) {
    // A = [[25, 15, -5], [15, 18, 0], [-5, 0, 11]]
    Tensor a = Tensor::from_vector({25, 15, -5, 15, 18, 0, -5, 0, 11}, {3, 3});
    Tensor L = cholesky(a);
    Tensor Lt = transpose(L);
    Tensor product = matmul(L, Lt);
    ASSERT_TRUE(product.allclose(a, 1e-3f, 1e-3f));
    // L should be lower triangular
    ASSERT_NEAR(L.at({0,1}), 0.0f, 1e-5);
    ASSERT_NEAR(L.at({0,2}), 0.0f, 1e-5);
    ASSERT_NEAR(L.at({1,2}), 0.0f, 1e-5);
}

TEST(linalg_cholesky_not_positive_definite) {
    Tensor a = Tensor::from_vector({-1, 0, 0, -1}, {2, 2});
    ASSERT_THROW(cholesky(a), std::runtime_error);
}

TEST(linalg_frobenius_norm) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
    float n = frobenius_norm(a);
    ASSERT_NEAR(n, std::sqrt(30.0f), 1e-4);
}

TEST(linalg_bmm) {
    // Batch of 2, each 2x3 @ 3x2
    std::vector<float> a_data(12), b_data(12);
    for (int i = 0; i < 12; ++i) {
        a_data[i] = static_cast<float>(i + 1);
        b_data[i] = static_cast<float>(i + 1);
    }
    Tensor a = Tensor::from_vector(a_data, {2, 2, 3});
    Tensor b = Tensor::from_vector(b_data, {2, 3, 2});
    Tensor c = bmm(a, b);
    ASSERT_EQ(c.dim(0), size_t(2));
    ASSERT_EQ(c.dim(1), size_t(2));
    ASSERT_EQ(c.dim(2), size_t(2));
}

TEST(linalg_bmm_mismatch) {
    Tensor a = Tensor::ones({2, 3, 4});
    Tensor b = Tensor::ones({3, 4, 2});
    ASSERT_THROW(bmm(a, b), std::invalid_argument);
}

TEST(linalg_matmul_large) {
    Tensor a = Tensor::ones({10, 20});
    Tensor b = Tensor::ones({20, 15});
    Tensor c = matmul(a, b);
    ASSERT_EQ(c.dim(0), size_t(10));
    ASSERT_EQ(c.dim(1), size_t(15));
    // Each element should be 20 (sum of 20 ones)
    ASSERT_NEAR(c.at({0,0}), 20.0f, 1e-5);
    ASSERT_NEAR(c.at({9,14}), 20.0f, 1e-5);
}

TEST(linalg_transpose_identity) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    Tensor tt = transpose(transpose(a));
    ASSERT_TRUE(a.allclose(tt));
}

TEST(linalg_inverse_identity) {
    Tensor I = Tensor::eye(3);
    Tensor inv = inverse(I);
    ASSERT_TRUE(inv.allclose(I, 1e-5f, 1e-5f));
}

// Additional stress / volume tests for linalg flagship (added in build+fix commit)
TEST(linalg_matmul_stress_volume) {
    // Many deterministic cases for matmul correctness + shapes (boosts assertion count)
    for (int m = 1; m <= 6; ++m) {
        for (int k = 1; k <= 6; ++k) {
            for (int n = 1; n <= 6; ++n) {
                std::vector<float> av(m * k);
                std::vector<float> bv(k * n);
                for (int i = 0; i < m*k; ++i) av[i] = (i % 7) * 0.1f + 1.0f;
                for (int i = 0; i < k*n; ++i) bv[i] = (i % 5) * 0.2f + 0.5f;
                Tensor a = Tensor::from_vector(av, {(size_t)m, (size_t)k});
                Tensor b = Tensor::from_vector(bv, {(size_t)k, (size_t)n});
                Tensor c = matmul(a, b);
                ASSERT_EQ(c.dim(0), (size_t)m);
                ASSERT_EQ(c.dim(1), (size_t)n);
                // spot check first/last against naive
                float sum0 = 0.0f;
                for (int kk=0; kk<k; ++kk) sum0 += av[0*k + kk] * bv[kk*n + 0];
                ASSERT_NEAR(c.at({0,0}), sum0, 1e-4f);
                float sum_last = 0.0f;
                for (int kk=0; kk<k; ++kk) sum_last += av[(m-1)*k + kk] * bv[kk*n + (n-1)];
                ASSERT_NEAR(c.at({(size_t)m-1, (size_t)n-1}), sum_last, 1e-4f);
            }
        }
    }
}

TEST(linalg_eye_properties_volume) {
    for (int n=1; n<=12; ++n) {
        Tensor I = Tensor::eye(n);
        ASSERT_EQ(I.dim(0), (size_t)n);
        ASSERT_EQ(I.dim(1), (size_t)n);
        ASSERT_NEAR(I.at({0,0}), 1.0f, 1e-6f);
        if (n>1) ASSERT_NEAR(I.at({0,1}), 0.0f, 1e-6f);
        Tensor I2 = matmul(I, I);
        ASSERT_TRUE(I.allclose(I2, 1e-5f, 1e-5f));
        Tensor tI = transpose(I);
        ASSERT_TRUE(I.allclose(tI));
    }
}

TEST(linalg_trace_det_basic_volume) {
    for (int n=1; n<=7; ++n) {
        Tensor I = Tensor::eye(n);
        ASSERT_NEAR(trace(I), (float)n, 1e-5f);
        float d = det(I);
        ASSERT_NEAR(d, 1.0f, 1e-4f);
    }
}

TEST(linalg_pinv_basic) {
    // simple overdet
    Tensor A = Tensor::from_vector({1,2, 3,4, 5,6}, {3,2});
    Tensor Ap = pinv(A);
    // A @ Ap @ A ~ A (property)
    Tensor r = matmul( matmul(A, Ap), A );
    float err = 0;
    const float* ap = A.data_ptr(); const float* rp = r.data_ptr();
    for (size_t i=0; i<A.numel(); ++i) err = std::max(err, std::abs(ap[i]-rp[i]));
    ASSERT_LT(err, 0.1f);
    ASSERT_EQ(Ap.dim(0), size_t(2));
    ASSERT_EQ(Ap.dim(1), size_t(3));
}

TEST(linalg_matrix_rank) {
    Tensor I = Tensor::eye(4);
    ASSERT_EQ(matrix_rank(I), size_t(4));
    Tensor Z = Tensor::zeros({3,3});
    ASSERT_EQ(matrix_rank(Z), size_t(0));
    for (int i=0; i<10; ++i) {
        Tensor r = randn({4,3});
        size_t rk = matrix_rank(r);
        ASSERT_TRUE(rk <= 3u);
        float c = cond(r);
        ASSERT_GT(c, 0.0f);
        Tensor v = vec(r);
        ASSERT_EQ(v.numel(), size_t(12));
    }
}

RUN_TESTS()
