#pragma once

#include "tensorforge/tensor.hpp"
#include <cmath>
#include <utility>

namespace tf {
namespace init {

// Initialize tensor in-place with various schemes
void zeros_(Tensor& t);
void ones_(Tensor& t);
void constant_(Tensor& t, float val);
void uniform_(Tensor& t, float low = 0.0f, float high = 1.0f);
void normal_(Tensor& t, float mean = 0.0f, float std = 1.0f);
void kaiming_uniform_(Tensor& t, size_t fan_in);
void kaiming_normal_(Tensor& t, size_t fan_in);
void xavier_uniform_(Tensor& t, size_t fan_in, size_t fan_out);
void xavier_normal_(Tensor& t, size_t fan_in, size_t fan_out);
void orthogonal_(Tensor& t);
void eye_(Tensor& t);

// Calculate fan_in and fan_out from tensor shape
std::pair<size_t, size_t> calculate_fan(const Tensor& t);

} // namespace init
} // namespace tf
