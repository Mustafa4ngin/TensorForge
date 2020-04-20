#pragma once

#include "tensorforge/tensor.hpp"

namespace tf {
namespace loss {

// Mean Squared Error: (1/n) * sum((pred - target)^2)
Tensor mse_loss(const Tensor& pred, const Tensor& target);

// Mean Absolute Error: (1/n) * sum(|pred - target|)
Tensor mae_loss(const Tensor& pred, const Tensor& target);

// Huber loss: smooth L1 that transitions from L2 to L1 at delta
Tensor huber_loss(const Tensor& pred, const Tensor& target, float delta = 1.0f);

// Binary Cross-Entropy: -(1/n) * sum(t*log(p) + (1-t)*log(1-p))
Tensor binary_cross_entropy(const Tensor& pred, const Tensor& target);

// Cross-Entropy with log-softmax: -sum(target * log_softmax(pred)) / batch
Tensor cross_entropy_loss(const Tensor& logits, const Tensor& target_indices);

// Hinge loss: (1/n) * sum(max(0, 1 - y*pred))
Tensor hinge_loss(const Tensor& pred, const Tensor& target);

// Cosine similarity loss
float cosine_similarity(const Tensor& a, const Tensor& b);

// Smooth L1 loss (equivalent to Huber with delta=1)
Tensor smooth_l1_loss(const Tensor& pred, const Tensor& target);

} // namespace loss
} // namespace tf
