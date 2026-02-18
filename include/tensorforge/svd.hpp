#pragma once

#include "tensorforge/tensor.hpp"

namespace tf {

/**
 * Result of Singular Value Decomposition A = U * S * V^T
 * U: m x m (or m x k), S: vector of singular values (min(m,n)), Vt: n x n (or k x n)
 * Full economy SVD for general m x n matrix.
 */
struct SVDResult {
    Tensor U;   // left singular vectors
    Tensor S;   // singular values (1D tensor)
    Tensor Vt;  // transpose of right singular vectors
};

/**
 * Compute SVD of a 2D tensor A (m x n).
 * Uses eigendecomposition of A^T A (or AA^T for tall) + reconstruction for U/V.
 * Returns full factors with S sorted descending.
 * For numerical stability small singular values clamped.
 */
SVDResult svd(const Tensor& a, bool full_matrices = true);

} // namespace tf
