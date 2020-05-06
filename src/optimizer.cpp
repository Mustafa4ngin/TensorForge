#include "tensorforge/optimizer.hpp"
#include <cmath>

namespace tf {
namespace optim {

void Optimizer::zero_grad() {
    for (auto* p : params_) {
        p->zero_grad();
    }
}

// ==================== SGD ====================

SGD::SGD(std::vector<Tensor*> params, float lr, float momentum, float weight_decay)
    : lr_(lr), momentum_(momentum), weight_decay_(weight_decay) {
    params_ = std::move(params);
    if (momentum_ > 0.0f) {
        velocity_.reserve(params_.size());
        for (auto* p : params_) {
            velocity_.push_back(Tensor::zeros(p->shape()));
        }
    }
}

void SGD::step() {
    for (size_t i = 0; i < params_.size(); ++i) {
        Tensor* p = params_[i];
        if (!p->has_grad()) continue;

        float* pp = p->data_ptr();
        const float* gp = p->grad().data_ptr();
        size_t n = p->numel();

        if (momentum_ > 0.0f) {
            float* vp = velocity_[i].data_ptr();
            for (size_t j = 0; j < n; ++j) {
                float g = gp[j];
                if (weight_decay_ > 0.0f) {
                    g += weight_decay_ * pp[j];
                }
                vp[j] = momentum_ * vp[j] + g;
                pp[j] -= lr_ * vp[j];
            }
        } else {
            for (size_t j = 0; j < n; ++j) {
                float g = gp[j];
                if (weight_decay_ > 0.0f) {
                    g += weight_decay_ * pp[j];
                }
                pp[j] -= lr_ * g;
            }
        }
    }
}

// ==================== Adam ====================

Adam::Adam(std::vector<Tensor*> params, float lr,
           float beta1, float beta2, float eps, float weight_decay)
    : lr_(lr), beta1_(beta1), beta2_(beta2),
      eps_(eps), weight_decay_(weight_decay) {
    params_ = std::move(params);
    m_.reserve(params_.size());
    v_.reserve(params_.size());
    for (auto* p : params_) {
        m_.push_back(Tensor::zeros(p->shape()));
        v_.push_back(Tensor::zeros(p->shape()));
    }
}

void Adam::step() {
    t_++;
    float bias_corr1 = 1.0f - std::pow(beta1_, static_cast<float>(t_));
    float bias_corr2 = 1.0f - std::pow(beta2_, static_cast<float>(t_));

    for (size_t i = 0; i < params_.size(); ++i) {
        Tensor* p = params_[i];
        if (!p->has_grad()) continue;

        float* pp = p->data_ptr();
        const float* gp = p->grad().data_ptr();
        float* mp = m_[i].data_ptr();
        float* vp = v_[i].data_ptr();
        size_t n = p->numel();

        for (size_t j = 0; j < n; ++j) {
            float g = gp[j];
            if (weight_decay_ > 0.0f) {
                g += weight_decay_ * pp[j];
            }

            // Update biased first and second moment estimates
            mp[j] = beta1_ * mp[j] + (1.0f - beta1_) * g;
            vp[j] = beta2_ * vp[j] + (1.0f - beta2_) * g * g;

            // Bias-corrected estimates
            float m_hat = mp[j] / bias_corr1;
            float v_hat = vp[j] / bias_corr2;

            // Update parameter
            pp[j] -= lr_ * m_hat / (std::sqrt(v_hat) + eps_);
        }
    }
}

// ==================== StepLR ====================

StepLR::StepLR(Optimizer& optimizer, int step_size, float gamma)
    : optimizer_(optimizer), step_size_(step_size), gamma_(gamma) {
    // Store base LR from the first parameter
    if (auto* sgd = dynamic_cast<SGD*>(&optimizer_)) {
        base_lr_ = sgd->lr();
    } else if (auto* adam = dynamic_cast<Adam*>(&optimizer_)) {
        base_lr_ = adam->lr();
    }
}

void StepLR::step() {
    epoch_++;
    if (epoch_ % step_size_ == 0) {
        float new_lr = base_lr_ * std::pow(gamma_, static_cast<float>(epoch_ / step_size_));
        if (auto* sgd = dynamic_cast<SGD*>(&optimizer_)) {
            sgd->set_lr(new_lr);
        } else if (auto* adam = dynamic_cast<Adam*>(&optimizer_)) {
            adam->set_lr(new_lr);
        }
    }
}

float StepLR::current_lr() const {
    if (auto* sgd = dynamic_cast<SGD*>(&optimizer_)) {
        return sgd->lr();
    } else if (auto* adam = dynamic_cast<Adam*>(&optimizer_)) {
        return adam->lr();
    }
    return 0.0f;
}

} // namespace optim
} // namespace tf
