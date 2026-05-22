// =============================================================================
// conv.hpp
// Part of TensorForge: lightweight, zero-dep, high-quality tensor + autograd + NN
// =============================================================================
// This header defines the public interface. See corresponding .cpp for impl details,
// numerical considerations, and performance notes.
// All symbols in tf:: or tf::nn:: etc.
// Designed for clarity, extensibility, and use in research/education/production
// where no external deps are desired.
// =============================================================================


/**
 * @file conv.hpp
 * 2D convolution and pooling for TensorForge.
 * High quality implementation with full support for common DL use cases.
 * All layers support parameters() for optim, and integrate with autograd where ops allow.
 */
#pragma once

#include "tensorforge/tensor.hpp"
#include "tensorforge/nn.hpp"

namespace tf {
namespace nn {

/**
 * 2D Convolution layer.
 * input: [N, in_channels, H, W]
 * output: [N, out_channels, H_out, W_out]
 * weight: [out_channels, in_channels, kH, kW]
 * Supports stride, padding (same on all sides), bias.
 * For autograd, forward is implemented using im2col + matmul so gradients flow.
 */
class Conv2d : public Module {
public:
    Conv2d(size_t in_channels, size_t out_channels,
           size_t kernel_h, size_t kernel_w,
           size_t stride = 1, size_t padding = 0,
           bool use_bias = true);

    Tensor forward(Tensor& input) override;
    std::vector<Tensor*> parameters() override;
    std::string name() const override { return "Conv2d"; }

    Tensor weight; // [out_c, in_c, kH, kW]
    Tensor bias;   // [out_c] or empty
    size_t in_channels_, out_channels_, kernel_h_, kernel_w_, stride_, padding_;
    bool use_bias_;
};

/**
 * 2D Max Pooling.
 */
class MaxPool2d : public Module {
public:
    MaxPool2d(size_t kernel_h, size_t kernel_w, size_t stride = 0, size_t padding = 0);
    Tensor forward(Tensor& input) override;
    std::vector<Tensor*> parameters() override { return {}; }
    std::string name() const override { return "MaxPool2d"; }

    size_t kernel_h_, kernel_w_, stride_, padding_;
};

/**
 * 2D Average Pooling.
 */
class AvgPool2d : public Module {
public:
    AvgPool2d(size_t kernel_h, size_t kernel_w, size_t stride = 0, size_t padding = 0);
    Tensor forward(Tensor& input) override;
    std::vector<Tensor*> parameters() override { return {}; }
    std::string name() const override { return "AvgPool2d"; }

    size_t kernel_h_, kernel_w_, stride_, padding_;
};

// Helper for im2col (used by Conv2d forward for efficiency and autograd compatibility)
Tensor im2col(const Tensor& x, size_t kH, size_t kW, size_t stride, size_t pad);

} // namespace nn
} // namespace tf
