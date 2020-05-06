#pragma once

#include "tensorforge/tensor.hpp"
#include <vector>
#include <cmath>
#include <memory>

namespace tf {
namespace optim {

class Optimizer {
public:
    virtual ~Optimizer() = default;
    virtual void step() = 0;
    virtual void zero_grad();
    size_t num_params() const { return params_.size(); }
protected:
    std::vector<Tensor*> params_;
};

// SGD with optional momentum and weight decay
class SGD : public Optimizer {
public:
    SGD(std::vector<Tensor*> params, float lr,
        float momentum = 0.0f, float weight_decay = 0.0f);
    void step() override;

    float lr() const { return lr_; }
    void set_lr(float lr) { lr_ = lr; }

private:
    float lr_;
    float momentum_;
    float weight_decay_;
    std::vector<Tensor> velocity_;  // momentum buffers
};

// Adam optimizer with bias correction and optional weight decay
class Adam : public Optimizer {
public:
    Adam(std::vector<Tensor*> params, float lr = 1e-3f,
         float beta1 = 0.9f, float beta2 = 0.999f,
         float eps = 1e-8f, float weight_decay = 0.0f);
    void step() override;

    float lr() const { return lr_; }
    void set_lr(float lr) { lr_ = lr; }
    int step_count() const { return t_; }

private:
    float lr_, beta1_, beta2_, eps_, weight_decay_;
    int t_ = 0;
    std::vector<Tensor> m_;  // first moment
    std::vector<Tensor> v_;  // second moment
};

// Learning rate scheduler
class StepLR {
public:
    StepLR(Optimizer& optimizer, int step_size, float gamma = 0.1f);
    void step();
    int last_epoch() const { return epoch_; }
    float current_lr() const;
private:
    Optimizer& optimizer_;
    int step_size_;
    float gamma_;
    int epoch_ = 0;
    float base_lr_;
};

} // namespace optim
} // namespace tf
