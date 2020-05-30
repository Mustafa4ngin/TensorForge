#pragma once

#include "tensorforge/tensor.hpp"

namespace tf {

float median(const Tensor& a);
float percentile(const Tensor& a, float p);
Tensor histogram(const Tensor& a, size_t bins, float min_val, float max_val);
size_t mode_index(const Tensor& a);
Tensor sort(const Tensor& a, bool descending = false);
Tensor argsort(const Tensor& a, bool descending = false);
Tensor unique(const Tensor& a);
Tensor diff(const Tensor& a);
float covariance(const Tensor& a, const Tensor& b);
float correlation(const Tensor& a, const Tensor& b);

} // namespace tf
