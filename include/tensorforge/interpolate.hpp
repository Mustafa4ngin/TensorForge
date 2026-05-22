// =============================================================================
// interpolate.hpp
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

Tensor interp(const Tensor& x, const Tensor& xp, const Tensor& fp); // 1D linear interp
Tensor linspace_tensor(const Tensor& start, const Tensor& end, size_t steps); // element-wise linspace
Tensor lerp(const Tensor& a, const Tensor& b, float t); // linear interpolation: a + t*(b-a)
Tensor lerp(const Tensor& a, const Tensor& b, const Tensor& t); // per-element weight

} // namespace tf
