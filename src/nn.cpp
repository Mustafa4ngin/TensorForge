#include "tensorforge/nn.hpp"
#include "tensorforge/autograd.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/linalg.hpp"
#include "tensorforge/reduce.hpp"
#include "tensorforge/random.hpp"
#include <cmath>
#include <algorithm>

namespace tf {
namespace nn {

// Module
void Module::zero_grad() {
    for (auto* p : parameters()) {
        p->zero_grad();
    }
}

// Linear
Linear::Linear(size_t in_features, size_t out_features, bool use_bias)
    : use_bias_(use_bias), in_features_(in_features), out_features_(out_features) {
    weight = kaiming_uniform(in_features, out_features, {out_features, in_features});
    weight.set_requires_grad(true);
    if (use_bias) {
        float bound = 1.0f / std::sqrt(static_cast<float>(in_features));
        bias = Tensor(Shape({out_features}));
        auto& eng = RandomEngine::instance();
        float* bp = bias.data_ptr();
        std::uniform_real_distribution<float> dist(-bound, bound);
        for (size_t i = 0; i < out_features; ++i) {
            bp[i] = dist(eng.generator());
        }
        bias.set_requires_grad(true);
    }
}

Tensor Linear::forward(Tensor& input) {
    // input: [batch, in_features] or [in_features]
    // weight: [out_features, in_features]
    // output: [batch, out_features] or [out_features]
    // Use matmul_nt to compute input @ weight^T without materializing transpose
    Tensor out = autograd::matmul_nt(input, weight);

    if (use_bias_) {
        out = autograd::add(out, bias);
    }
    return out;
}

std::vector<Tensor*> Linear::parameters() {
    if (use_bias_) return {&weight, &bias};
    return {&weight};
}

// ReLU
Tensor ReLU::forward(Tensor& input) {
    return autograd::relu(input);
}

// Sigmoid
Tensor Sigmoid::forward(Tensor& input) {
    return autograd::sigmoid(input);
}

// Tanh
Tensor Tanh::forward(Tensor& input) {
    return autograd::tanh(input);
}

// LeakyReLU
LeakyReLU::LeakyReLU(float negative_slope) : negative_slope_(negative_slope) {}

Tensor LeakyReLU::forward(Tensor& input) {
    Tensor result(input.shape());
    const float* ip = input.data_ptr();
    float* rp = result.data_ptr();
    for (size_t i = 0; i < input.numel(); ++i) {
        rp[i] = ip[i] > 0.0f ? ip[i] : negative_slope_ * ip[i];
    }
    result.set_requires_grad(input.requires_grad());
    return result;
}

// Softmax
Tensor softmax(const Tensor& input, int axis) {
    if (input.ndim() == 1) {
        // 1D softmax
        const float* ip = input.data_ptr();
        float max_val = ip[0];
        for (size_t i = 1; i < input.numel(); ++i) {
            max_val = std::max(max_val, ip[i]);
        }
        Tensor result(input.shape());
        float* rp = result.data_ptr();
        float sum = 0;
        for (size_t i = 0; i < input.numel(); ++i) {
            rp[i] = std::exp(ip[i] - max_val);
            sum += rp[i];
        }
        for (size_t i = 0; i < input.numel(); ++i) {
            rp[i] /= sum;
        }
        return result;
    }

    // 2D softmax along last axis
    if (input.ndim() != 2) {
        throw std::invalid_argument("softmax only supports 1D and 2D tensors");
    }
    size_t batch = input.dim(0);
    size_t features = input.dim(1);
    Tensor result(input.shape());
    const float* ip = input.data_ptr();
    float* rp = result.data_ptr();

    for (size_t b = 0; b < batch; ++b) {
        const float* row = ip + b * features;
        float* out_row = rp + b * features;
        float max_val = row[0];
        for (size_t j = 1; j < features; ++j) {
            max_val = std::max(max_val, row[j]);
        }
        float sum = 0;
        for (size_t j = 0; j < features; ++j) {
            out_row[j] = std::exp(row[j] - max_val);
            sum += out_row[j];
        }
        for (size_t j = 0; j < features; ++j) {
            out_row[j] /= sum;
        }
    }
    return result;
}

Tensor log_softmax(const Tensor& input, int axis) {
    // Direct computation: log_softmax(x) = x - max(x) - log(sum(exp(x - max(x))))
    // Numerically stable and avoids 2x computation of softmax + log
    if (input.ndim() == 1) {
        const float* ip = input.data_ptr();
        size_t n = input.numel();
        float max_val = ip[0];
        for (size_t i = 1; i < n; ++i) max_val = std::max(max_val, ip[i]);

        float log_sum_exp = 0;
        for (size_t i = 0; i < n; ++i) log_sum_exp += std::exp(ip[i] - max_val);
        log_sum_exp = std::log(log_sum_exp);

        Tensor result(input.shape());
        float* rp = result.data_ptr();
        for (size_t i = 0; i < n; ++i) {
            rp[i] = ip[i] - max_val - log_sum_exp;
        }
        return result;
    }

    if (input.ndim() != 2) {
        throw std::invalid_argument("log_softmax only supports 1D and 2D tensors");
    }
    size_t batch = input.dim(0);
    size_t features = input.dim(1);
    Tensor result(input.shape());
    const float* ip = input.data_ptr();
    float* rp = result.data_ptr();

    for (size_t b = 0; b < batch; ++b) {
        const float* row = ip + b * features;
        float* out_row = rp + b * features;

        float max_val = row[0];
        for (size_t j = 1; j < features; ++j) max_val = std::max(max_val, row[j]);

        float log_sum_exp = 0;
        for (size_t j = 0; j < features; ++j) log_sum_exp += std::exp(row[j] - max_val);
        log_sum_exp = std::log(log_sum_exp);

        for (size_t j = 0; j < features; ++j) {
            out_row[j] = row[j] - max_val - log_sum_exp;
        }
    }
    return result;
}

Tensor Softmax::forward(Tensor& input) {
    return softmax(input);
}

// Dropout
Dropout::Dropout(float p) : p_(p) {
    if (p < 0 || p > 1) {
        throw std::invalid_argument("Dropout probability must be in [0, 1]");
    }
}

Tensor Dropout::forward(Tensor& input) {
    if (!training_ || p_ == 0.0f) return input;

    Tensor result(input.shape());
    const float* ip = input.data_ptr();
    float* rp = result.data_ptr();
    auto& eng = RandomEngine::instance();
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float scale = 1.0f / (1.0f - p_);

    for (size_t i = 0; i < input.numel(); ++i) {
        if (dist(eng.generator()) >= p_) {
            rp[i] = ip[i] * scale;
        } else {
            rp[i] = 0.0f;
        }
    }
    return result;
}

// BatchNorm1d
BatchNorm1d::BatchNorm1d(size_t num_features, float eps, float momentum)
    : eps_(eps), momentum_(momentum), num_features_(num_features) {
    gamma = Tensor::ones({num_features});
    gamma.set_requires_grad(true);
    beta = Tensor::zeros({num_features});
    beta.set_requires_grad(true);
    running_mean = Tensor::zeros({num_features});
    running_var = Tensor::ones({num_features});
}

Tensor BatchNorm1d::forward(Tensor& input) {
    if (input.ndim() != 2 || input.dim(1) != num_features_) {
        throw std::invalid_argument("BatchNorm1d expects [batch, features] input");
    }
    size_t batch = input.dim(0);
    size_t feat = input.dim(1);

    Tensor result(input.shape());
    const float* ip = input.data_ptr();
    float* rp = result.data_ptr();
    const float* gp = gamma.data_ptr();
    const float* bp = beta.data_ptr();

    if (training_) {
        // Compute batch mean and variance
        std::vector<float> batch_mean(feat, 0.0f);
        std::vector<float> batch_var(feat, 0.0f);

        for (size_t j = 0; j < feat; ++j) {
            float sum = 0;
            for (size_t i = 0; i < batch; ++i) {
                sum += ip[i * feat + j];
            }
            batch_mean[j] = sum / static_cast<float>(batch);
        }

        for (size_t j = 0; j < feat; ++j) {
            float sum = 0;
            for (size_t i = 0; i < batch; ++i) {
                float d = ip[i * feat + j] - batch_mean[j];
                sum += d * d;
            }
            batch_var[j] = sum / static_cast<float>(batch);
        }

        // Precompute inverse standard deviation once per feature
        std::vector<float> inv_std(feat);
        for (size_t j = 0; j < feat; ++j) {
            inv_std[j] = 1.0f / std::sqrt(batch_var[j] + eps_);
        }

        // Normalize using precomputed inv_std (avoids sqrt per element)
        for (size_t i = 0; i < batch; ++i) {
            for (size_t j = 0; j < feat; ++j) {
                float x_hat = (ip[i * feat + j] - batch_mean[j]) * inv_std[j];
                rp[i * feat + j] = gp[j] * x_hat + bp[j];
            }
        }

        // Update running stats
        float* rm = running_mean.data_ptr();
        float* rv = running_var.data_ptr();
        for (size_t j = 0; j < feat; ++j) {
            rm[j] = (1.0f - momentum_) * rm[j] + momentum_ * batch_mean[j];
            rv[j] = (1.0f - momentum_) * rv[j] + momentum_ * batch_var[j];
        }
    } else {
        const float* rm = running_mean.data_ptr();
        const float* rv = running_var.data_ptr();
        for (size_t i = 0; i < batch; ++i) {
            for (size_t j = 0; j < feat; ++j) {
                float x_hat = (ip[i * feat + j] - rm[j]) /
                              std::sqrt(rv[j] + eps_);
                rp[i * feat + j] = gp[j] * x_hat + bp[j];
            }
        }
    }
    return result;
}

std::vector<Tensor*> BatchNorm1d::parameters() {
    return {&gamma, &beta};
}

// Sequential
void Sequential::add(std::shared_ptr<Module> module) {
    modules_.push_back(std::move(module));
    params_dirty_ = true;
}

Tensor Sequential::forward(Tensor& input) {
    Tensor x = input;
    for (auto& mod : modules_) {
        x = mod->forward(x);
    }
    return x;
}

std::vector<Tensor*> Sequential::parameters() {
    if (params_dirty_) {
        cached_params_.clear();
        for (auto& mod : modules_) {
            auto mod_params = mod->parameters();
            cached_params_.insert(cached_params_.end(), mod_params.begin(), mod_params.end());
        }
        params_dirty_ = false;
    }
    return cached_params_;
}

size_t Sequential::total_parameters() const {
    size_t total = 0;
    for (auto& mod : modules_) {
        for (auto* p : mod->parameters()) {
            total += p->numel();
        }
    }
    return total;
}

void Sequential::train() {
    Module::train();
    for (auto& mod : modules_) mod->train();
}

void Sequential::eval() {
    Module::eval();
    for (auto& mod : modules_) mod->eval();
}

ELU::ELU(float alpha) : alpha_(alpha) {}

Tensor ELU::forward(Tensor& input) {
    Tensor result(input.shape());
    const float* ip = input.data_ptr();
    float* rp = result.data_ptr();
    for (size_t i = 0; i < input.numel(); ++i) {
        rp[i] = ip[i] > 0.0f ? ip[i] : alpha_ * (std::exp(ip[i]) - 1.0f);
    }
    return result;
}

Tensor Flatten::forward(Tensor& input) {
    return input.flatten();
}

} // namespace nn
} // namespace tf
