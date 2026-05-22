#include "tensorforge/sparse.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/linalg.hpp"
#include <stdexcept>
#include <algorithm>
// =============================================================================
// sparse.cpp - Part of TensorForge high quality core
// =============================================================================
// Detailed implementation with focus on correctness, edge cases, and integration
// with the rest of the library (autograd, nn, tests).
// See corresponding .hpp for API and math background.
// =============================================================================


namespace tf {

Tensor SparseTensor::to_dense() const {
    if (shape.size() != 2) throw std::invalid_argument("to_dense 2D only for now");
    size_t H = shape[0], W = shape[1];
    Tensor d = Tensor::zeros({H, W});
    float* dp = d.data_ptr();
    const float* ip = indices.data_ptr();
    const float* vp = values.data_ptr();
    size_t nn = values.numel();
    for (size_t i = 0; i < nn; ++i) {
        size_t r = static_cast<size_t>(ip[i]);
        size_t c = static_cast<size_t>(ip[nn + i]);
        if (r < H && c < W) {
            dp[r * W + c] += vp[i];
        }
    }
    return d;
}

Tensor spmm(const SparseTensor& sp, const Tensor& dense) {
    if (sp.shape.size() != 2 || dense.ndim() != 2) throw std::invalid_argument("spmm 2D@2D");
    if (sp.shape[1] != dense.dim(0)) throw std::invalid_argument("spmm inner dim mismatch");
    size_t M = sp.shape[0], K = sp.shape[1], N = dense.dim(1);
    Tensor out = Tensor::zeros({M, N});
    float* op = out.data_ptr();
    const float* ip = sp.indices.data_ptr();
    const float* vp = sp.values.data_ptr();
    const float* dp = dense.data_ptr();
    size_t nnz = sp.values.numel();
    for (size_t i = 0; i < nnz; ++i) {
        size_t r = static_cast<size_t>(ip[i]);
        size_t k = static_cast<size_t>(ip[nnz + i]);
        float v = vp[i];
        for (size_t n = 0; n < N; ++n) {
            op[r * N + n] += v * dp[k * N + n];
        }
    }
    return out;
}

} // namespace tf
