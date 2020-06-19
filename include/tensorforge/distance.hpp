#pragma once
#include "tensorforge/tensor.hpp"

namespace tf {
namespace distance {

Tensor cdist(const Tensor& x1, const Tensor& x2, float p = 2.0f); // pairwise distances [M,D] x [N,D] -> [M,N]
Tensor pdist(const Tensor& x, float p = 2.0f); // condensed pairwise distances [N,D] -> [N*(N-1)/2]
float euclidean(const Tensor& a, const Tensor& b);
float manhattan(const Tensor& a, const Tensor& b);
float chebyshev(const Tensor& a, const Tensor& b);

} // namespace distance
} // namespace tf
