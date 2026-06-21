#pragma once

#include "tensorforge/tensor.hpp"
#include <vector>
#include <string>

namespace tf {
namespace metrics {

/**
 * High-quality ML metrics module for TensorForge.
 * Focus on correctness, numerical stability, support for multi-class, batching.
 * All functions are pure, documented, with clear error handling.
 * Used for evaluation in training loops (pairs with dataloader, loss, optim).
 */

// Accuracy: fraction of correct predictions. Supports top-k.
[[nodiscard]] float accuracy(const Tensor& pred, const Tensor& target, int topk = 1);

// Binary or multi-class precision (macro avg for multi).
[[nodiscard]] float precision(const Tensor& pred, const Tensor& target, int num_classes = 2);

// Recall (macro for multi).
float recall(const Tensor& pred, const Tensor& target, int num_classes = 2);

// F1 score (macro for multi).
float f1_score(const Tensor& pred, const Tensor& target, int num_classes = 2);

// Confusion matrix [num_classes, num_classes]. Rows=true, cols=pred.
Tensor confusion_matrix(const Tensor& pred, const Tensor& target, int num_classes);

// Regression metrics
float mse(const Tensor& pred, const Tensor& target);
float mae(const Tensor& pred, const Tensor& target);
float rmse(const Tensor& pred, const Tensor& target);
float r2_score(const Tensor& pred, const Tensor& target);

// Cross-entropy as metric (mean over batch, stable).
float cross_entropy(const Tensor& logits, const Tensor& target);

// Top-k accuracy (k>1 for ImageNet style).
float topk_accuracy(const Tensor& logits, const Tensor& target, int k);

// Mean average precision for ranking (simple 1D version).
float mean_average_precision(const Tensor& scores, const Tensor& labels);

} // namespace metrics
} // namespace tf
