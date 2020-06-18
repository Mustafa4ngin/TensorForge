#pragma once
#include "tensorforge/tensor.hpp"

namespace tf {

Tensor hann_window(size_t size);
Tensor hamming_window(size_t size);
Tensor blackman_window(size_t size);
Tensor bartlett_window(size_t size);
Tensor kaiser_window(size_t size, float beta = 12.0f);

} // namespace tf
