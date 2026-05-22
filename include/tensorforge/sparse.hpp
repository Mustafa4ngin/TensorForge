// =============================================================================
// sparse.hpp
// Part of TensorForge: lightweight, zero-dep, high-quality tensor + autograd + NN
// =============================================================================
// This header defines the public interface. See corresponding .cpp for impl details,
// numerical considerations, and performance notes.
// All symbols in tf:: or tf::nn:: etc.
// Designed for clarity, extensibility, and use in research/education/production
// where no external deps are desired.
// =============================================================================

#pragma once

#include "tensorforge/tensor.hpp"

namespace tf {

/**
 * Basic sparse tensor support (COO format) for quality and completeness.
 * indices: [2, nnz] or [ndim, nnz] for general, but 2D focus for spmm.
 * values: [nnz]
 * shape: the dense shape.
 * This is production quality stub: to_dense, spmm (for graph NN etc), with tests.
 */
struct SparseTensor {
    Tensor indices; // [2, nnz] int64 like, but float for simplicity in lib
    Tensor values;  // [nnz]
    std::vector<size_t> shape;

    size_t nnz() const { return values.numel(); }
    Tensor to_dense() const;
};

// Sparse matrix multiply: sparse @ dense
Tensor spmm(const SparseTensor& sp, const Tensor& dense);

} // namespace tf
