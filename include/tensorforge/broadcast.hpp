#pragma once

#include "tensorforge/tensor.hpp"
#include <functional>

namespace tf {

// Broadcast a tensor to a target shape (creates a new contiguous tensor)
Tensor broadcast_to(const Tensor& a, const Shape& target);

// Broadcasting binary operations (handles shape mismatch via broadcast)
Tensor broadcast_add(const Tensor& a, const Tensor& b);
Tensor broadcast_sub(const Tensor& a, const Tensor& b);
Tensor broadcast_mul(const Tensor& a, const Tensor& b);
Tensor broadcast_div(const Tensor& a, const Tensor& b);

// Generic broadcasting binary op
Tensor broadcast_binary(const Tensor& a, const Tensor& b,
                        std::function<float(float, float)> fn);

// Reduce a gradient tensor back to the original shape by summing broadcast dims
Tensor unbroadcast(const Tensor& grad, const Shape& original_shape);

} // namespace tf
