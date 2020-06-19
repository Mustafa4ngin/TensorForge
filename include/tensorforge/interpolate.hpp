#pragma once
#include "tensorforge/tensor.hpp"

namespace tf {

Tensor interp(const Tensor& x, const Tensor& xp, const Tensor& fp); // 1D linear interp
Tensor linspace_tensor(const Tensor& start, const Tensor& end, size_t steps); // element-wise linspace
Tensor lerp(const Tensor& a, const Tensor& b, float t); // linear interpolation: a + t*(b-a)
Tensor lerp(const Tensor& a, const Tensor& b, const Tensor& t); // per-element weight

} // namespace tf
