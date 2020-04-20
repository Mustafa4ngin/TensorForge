#include "tensorforge/loss.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/reduce.hpp"
#include "tensorforge/nn.hpp"
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace tf {
namespace loss {

Tensor mse_loss(const Tensor& pred, const Tensor& target) {
    if (pred.shape() != target.shape()) {
        throw std::invalid_argument("MSE: shape mismatch");
    }
    Tensor diff = tf::sub(pred, target);
    Tensor sq = tf::square(diff);
    return tf::mean(sq);
}

Tensor mae_loss(const Tensor& pred, const Tensor& target) {
    if (pred.shape() != target.shape()) {
        throw std::invalid_argument("MAE: shape mismatch");
    }
    Tensor diff = tf::sub(pred, target);
    Tensor a = tf::abs(diff);
    return tf::mean(a);
}

Tensor huber_loss(const Tensor& pred, const Tensor& target, float delta) {
    if (pred.shape() != target.shape()) {
        throw std::invalid_argument("Huber: shape mismatch");
    }
    Tensor result(pred.shape());
    const float* pp = pred.data_ptr();
    const float* tp = target.data_ptr();
    float* rp = result.data_ptr();

    for (size_t i = 0; i < pred.numel(); ++i) {
        float diff = pp[i] - tp[i];
        float abs_diff = std::abs(diff);
        if (abs_diff <= delta) {
            rp[i] = 0.5f * diff * diff;
        } else {
            rp[i] = delta * (abs_diff - 0.5f * delta);
        }
    }
    return tf::mean(result);
}

Tensor binary_cross_entropy(const Tensor& pred, const Tensor& target) {
    if (pred.shape() != target.shape()) {
        throw std::invalid_argument("BCE: shape mismatch");
    }
    Tensor result(pred.shape());
    const float* pp = pred.data_ptr();
    const float* tp = target.data_ptr();
    float* rp = result.data_ptr();
    const float eps = 1e-7f;

    for (size_t i = 0; i < pred.numel(); ++i) {
        float p = std::max(eps, std::min(1.0f - eps, pp[i]));
        rp[i] = -(tp[i] * std::log(p) + (1.0f - tp[i]) * std::log(1.0f - p));
    }
    return tf::mean(result);
}

Tensor cross_entropy_loss(const Tensor& logits, const Tensor& target_indices) {
    if (logits.ndim() != 2) {
        throw std::invalid_argument("cross_entropy: logits must be [batch, classes]");
    }
    if (target_indices.ndim() != 1) {
        throw std::invalid_argument("cross_entropy: targets must be 1D");
    }
    size_t batch = logits.dim(0);
    size_t classes = logits.dim(1);
    if (target_indices.dim(0) != batch) {
        throw std::invalid_argument("cross_entropy: batch size mismatch");
    }

    // Compute log-softmax
    Tensor lsm = nn::log_softmax(logits);
    const float* lp = lsm.data_ptr();
    const float* tp = target_indices.data_ptr();

    float total_loss = 0;
    for (size_t i = 0; i < batch; ++i) {
        int cls = static_cast<int>(tp[i]);
        if (cls < 0 || cls >= static_cast<int>(classes)) {
            throw std::out_of_range("cross_entropy: target index out of range");
        }
        total_loss -= lp[i * classes + cls];
    }

    return Tensor::scalar(total_loss / static_cast<float>(batch));
}

Tensor hinge_loss(const Tensor& pred, const Tensor& target) {
    if (pred.shape() != target.shape()) {
        throw std::invalid_argument("Hinge: shape mismatch");
    }
    Tensor result(pred.shape());
    const float* pp = pred.data_ptr();
    const float* tp = target.data_ptr();
    float* rp = result.data_ptr();

    for (size_t i = 0; i < pred.numel(); ++i) {
        rp[i] = std::max(0.0f, 1.0f - tp[i] * pp[i]);
    }
    return tf::mean(result);
}

float cosine_similarity(const Tensor& a, const Tensor& b) {
    if (a.shape() != b.shape() || a.ndim() != 1) {
        throw std::invalid_argument("cosine_similarity requires 1D tensors of same shape");
    }
    const float* ap = a.data_ptr();
    const float* bp = b.data_ptr();
    float dot = 0, norm_a = 0, norm_b = 0;
    for (size_t i = 0; i < a.numel(); ++i) {
        dot += ap[i] * bp[i];
        norm_a += ap[i] * ap[i];
        norm_b += bp[i] * bp[i];
    }
    return dot / (std::sqrt(norm_a) * std::sqrt(norm_b) + 1e-8f);
}

Tensor smooth_l1_loss(const Tensor& pred, const Tensor& target) {
    return huber_loss(pred, target, 1.0f);
}

} // namespace loss
} // namespace tf
