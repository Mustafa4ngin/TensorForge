#include "test_framework.hpp"
#include "tensorforge/linalg.hpp"
#include <cmath>

using namespace tf;

// ── QR decomposition tests ──

TEST(qr_reconstruction) {
    // A = [1 1; 1 0; 0 1] (3x2)
    Tensor A = Tensor::from_vector({1, 1, 1, 0, 0, 1}, {3, 2});
    auto [Q, R] = qr(A);

    // Verify Q*R ≈ A
    Tensor QR = matmul(Q, R);
    ASSERT_EQ(QR.dim(0), size_t(3));
    ASSERT_EQ(QR.dim(1), size_t(2));
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 2; ++j) {
            ASSERT_NEAR(QR.at({i, j}), A.at({i, j}), 1e-4);
        }
    }
}

TEST(qr_orthogonal) {
    Tensor A = Tensor::from_vector({12, -51, 4, 6, 167, -68, -4, 24, -41}, {3, 3});
    auto [Q, R] = qr(A);

    // Verify Q^T * Q ≈ I
    Tensor Qt = transpose(Q);
    Tensor QtQ = matmul(Qt, Q);
    Tensor I = Tensor::eye(3);
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            ASSERT_NEAR(QtQ.at({i, j}), I.at({i, j}), 1e-4);
        }
    }
}

TEST(qr_upper_triangular) {
    Tensor A = Tensor::from_vector({1, 2, 3, 4, 5, 6, 7, 8, 10}, {3, 3});
    auto [Q, R] = qr(A);

    // R should be upper triangular: below diagonal must be 0
    ASSERT_NEAR(R.at({1, 0}), 0.0f, 1e-5);
    ASSERT_NEAR(R.at({2, 0}), 0.0f, 1e-5);
    ASSERT_NEAR(R.at({2, 1}), 0.0f, 1e-5);
}

TEST(qr_square_reconstruction) {
    Tensor A = Tensor::from_vector({2, -1, 0, -1, 2, -1, 0, -1, 2}, {3, 3});
    auto [Q, R] = qr(A);
    Tensor QR = matmul(Q, R);
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            ASSERT_NEAR(QR.at({i, j}), A.at({i, j}), 1e-4);
        }
    }
}

// ── Eigenvalue decomposition tests ──

TEST(eig_symmetric_diagonal) {
    // Diagonal matrix: eigenvalues are the diagonal entries
    Tensor A = Tensor::from_vector({3, 0, 0, 0, 1, 0, 0, 0, 2}, {3, 3});
    auto [vals, vecs] = eig_symmetric(A);
    // Eigenvalues should be sorted: 1, 2, 3
    ASSERT_NEAR(vals.at_flat(0), 1.0f, 1e-4);
    ASSERT_NEAR(vals.at_flat(1), 2.0f, 1e-4);
    ASSERT_NEAR(vals.at_flat(2), 3.0f, 1e-4);
}

TEST(eig_symmetric_verify) {
    // Symmetric matrix
    Tensor A = Tensor::from_vector({4, 1, 1, 3}, {2, 2});
    auto [vals, vecs] = eig_symmetric(A);

    // Verify A*v = lambda*v for each eigenpair
    for (size_t i = 0; i < 2; ++i) {
        float lambda = vals.at_flat(i);
        // Extract eigenvector column i
        Tensor v({2});
        v.at_flat(0) = vecs.at({0, i});
        v.at_flat(1) = vecs.at({1, i});
        Tensor Av = matvec(A, v);
        for (size_t j = 0; j < 2; ++j) {
            ASSERT_NEAR(Av.at_flat(j), lambda * v.at_flat(j), 1e-3);
        }
    }
}

TEST(eig_symmetric_sorted) {
    Tensor A = Tensor::from_vector({2, 1, 1, 1, 3, 1, 1, 1, 4}, {3, 3});
    auto [vals, vecs] = eig_symmetric(A);
    // Eigenvalues must be in ascending order
    ASSERT_TRUE(vals.at_flat(0) <= vals.at_flat(1));
    ASSERT_TRUE(vals.at_flat(1) <= vals.at_flat(2));
}

TEST(eig_symmetric_identity) {
    Tensor I = Tensor::eye(3);
    auto [vals, vecs] = eig_symmetric(I);
    // All eigenvalues should be 1
    for (size_t i = 0; i < 3; ++i) {
        ASSERT_NEAR(vals.at_flat(i), 1.0f, 1e-5);
    }
}

// ── spectral_norm tests ──

TEST(spectral_norm_identity) {
    Tensor I = Tensor::eye(3);
    float sn = spectral_norm(I);
    ASSERT_NEAR(sn, 1.0f, 1e-4);
}

TEST(spectral_norm_scaled) {
    // 5*I should have spectral norm 5
    Tensor A = Tensor::eye(3);
    float* ap = A.data_ptr();
    for (size_t i = 0; i < 3; ++i) ap[i * 3 + i] = 5.0f;
    float sn = spectral_norm(A);
    ASSERT_NEAR(sn, 5.0f, 1e-3);
}

// ── matrix_power tests ──

TEST(matrix_power_squared) {
    Tensor A = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
    Tensor A2 = matrix_power(A, 2);
    Tensor expected = matmul(A, A);
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_NEAR(A2.at_flat(i), expected.at_flat(i), 1e-4);
    }
}

TEST(matrix_power_zero) {
    Tensor A = Tensor::from_vector({5, 6, 7, 8}, {2, 2});
    Tensor A0 = matrix_power(A, 0);
    Tensor I = Tensor::eye(2);
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_NEAR(A0.at_flat(i), I.at_flat(i), 1e-5);
    }
}

TEST(matrix_power_negative) {
    // A^(-1) should be the inverse
    Tensor A = Tensor::from_vector({4, 7, 2, 6}, {2, 2});
    Tensor Am1 = matrix_power(A, -1);
    Tensor inv = inverse(A);
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_NEAR(Am1.at_flat(i), inv.at_flat(i), 1e-3);
    }
}

TEST(matrix_power_one) {
    Tensor A = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
    Tensor A1 = matrix_power(A, 1);
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_NEAR(A1.at_flat(i), A.at_flat(i), 1e-5);
    }
}

TEST(matrix_power_cubed) {
    Tensor A = Tensor::from_vector({1, 1, 0, 1}, {2, 2});
    Tensor A3 = matrix_power(A, 3);
    // [[1,1],[0,1]]^3 = [[1,3],[0,1]]
    ASSERT_NEAR(A3.at({0, 0}), 1.0f, 1e-5);
    ASSERT_NEAR(A3.at({0, 1}), 3.0f, 1e-5);
    ASSERT_NEAR(A3.at({1, 0}), 0.0f, 1e-5);
    ASSERT_NEAR(A3.at({1, 1}), 1.0f, 1e-5);
}

// ── Kronecker product tests ──

TEST(kron_small) {
    // [[1,2],[3,4]] kron [[0,5],[6,7]]
    // = [[0,5,0,10],[6,7,12,14],[0,15,0,20],[18,21,24,28]]
    Tensor A = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
    Tensor B = Tensor::from_vector({0, 5, 6, 7}, {2, 2});
    Tensor K = kron(A, B);

    ASSERT_EQ(K.dim(0), size_t(4));
    ASSERT_EQ(K.dim(1), size_t(4));

    ASSERT_NEAR(K.at({0, 0}), 0.0f, 1e-5);
    ASSERT_NEAR(K.at({0, 1}), 5.0f, 1e-5);
    ASSERT_NEAR(K.at({0, 2}), 0.0f, 1e-5);
    ASSERT_NEAR(K.at({0, 3}), 10.0f, 1e-5);
    ASSERT_NEAR(K.at({1, 0}), 6.0f, 1e-5);
    ASSERT_NEAR(K.at({1, 1}), 7.0f, 1e-5);
    ASSERT_NEAR(K.at({1, 2}), 12.0f, 1e-5);
    ASSERT_NEAR(K.at({1, 3}), 14.0f, 1e-5);
    ASSERT_NEAR(K.at({2, 0}), 0.0f, 1e-5);
    ASSERT_NEAR(K.at({2, 1}), 15.0f, 1e-5);
    ASSERT_NEAR(K.at({2, 2}), 0.0f, 1e-5);
    ASSERT_NEAR(K.at({2, 3}), 20.0f, 1e-5);
    ASSERT_NEAR(K.at({3, 0}), 18.0f, 1e-5);
    ASSERT_NEAR(K.at({3, 1}), 21.0f, 1e-5);
    ASSERT_NEAR(K.at({3, 2}), 24.0f, 1e-5);
    ASSERT_NEAR(K.at({3, 3}), 28.0f, 1e-5);
}

TEST(kron_identity) {
    // I_2 kron I_3 = I_6
    Tensor I2 = Tensor::eye(2);
    Tensor I3 = Tensor::eye(3);
    Tensor K = kron(I2, I3);
    ASSERT_EQ(K.dim(0), size_t(6));
    ASSERT_EQ(K.dim(1), size_t(6));
    Tensor I6 = Tensor::eye(6);
    for (size_t i = 0; i < 6; ++i) {
        for (size_t j = 0; j < 6; ++j) {
            ASSERT_NEAR(K.at({i, j}), I6.at({i, j}), 1e-5);
        }
    }
}

TEST(kron_rectangular) {
    Tensor A = Tensor::from_vector({1, 2}, {1, 2});
    Tensor B = Tensor::from_vector({3, 4, 5, 6}, {2, 2});
    Tensor K = kron(A, B);
    // Result: [1*2, 2*2] = [2, 4]
    ASSERT_EQ(K.dim(0), size_t(2));
    ASSERT_EQ(K.dim(1), size_t(4));
    // Row 0: 1*[3,4], 2*[3,4] = [3,4,6,8]
    ASSERT_NEAR(K.at({0, 0}), 3.0f, 1e-5);
    ASSERT_NEAR(K.at({0, 1}), 4.0f, 1e-5);
    ASSERT_NEAR(K.at({0, 2}), 6.0f, 1e-5);
    ASSERT_NEAR(K.at({0, 3}), 8.0f, 1e-5);
    // Row 1: 1*[5,6], 2*[5,6] = [5,6,10,12]
    ASSERT_NEAR(K.at({1, 0}), 5.0f, 1e-5);
    ASSERT_NEAR(K.at({1, 1}), 6.0f, 1e-5);
    ASSERT_NEAR(K.at({1, 2}), 10.0f, 1e-5);
    ASSERT_NEAR(K.at({1, 3}), 12.0f, 1e-5);
}

RUN_TESTS()
