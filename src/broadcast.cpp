#include "tensorforge/broadcast.hpp"
#include <stdexcept>
#include <algorithm>

namespace tf {

namespace {

// Convert flat index in the broadcast shape to a flat index in the original tensor
// Dimensions of size 1 in the original are "broadcast" (wrapped around)
size_t broadcast_index(size_t flat, const Shape& broadcast_shape,
                       const Shape& original_shape) {
    const auto& bdims = broadcast_shape.dims();
    const auto& odims = original_shape.dims();
    const auto& ostrides = original_shape.strides();

    size_t ndim = bdims.size();
    size_t orig_ndim = odims.size();
    size_t offset_diff = ndim - orig_ndim;

    size_t result = 0;
    size_t remaining = flat;

    // Decompose flat index into broadcast coordinates, then map to original
    for (size_t i = 0; i < ndim; ++i) {
        size_t coord = 0;
        if (i < ndim - 1) {
            size_t stride = 1;
            for (size_t j = i + 1; j < ndim; ++j) stride *= bdims[j];
            coord = remaining / stride;
            remaining %= stride;
        } else {
            coord = remaining;
        }

        // Map to original tensor's dimension
        if (i >= offset_diff) {
            size_t orig_i = i - offset_diff;
            size_t orig_coord = (odims[orig_i] == 1) ? 0 : coord;
            result += orig_coord * ostrides[orig_i];
        }
    }
    return result;
}

} // anonymous namespace

Tensor broadcast_to(const Tensor& a, const Shape& target) {
    if (a.shape() == target) return a.clone();

    if (!Shape::are_broadcastable(a.shape(), target)) {
        throw std::invalid_argument(
            "Cannot broadcast shape " + a.shape().to_string() +
            " to " + target.to_string());
    }

    // Verify target is the broadcast result
    Shape expected = Shape::broadcast_shapes(a.shape(), target);
    if (expected != target) {
        throw std::invalid_argument(
            "Target shape " + target.to_string() +
            " is not a valid broadcast of " + a.shape().to_string());
    }

    Tensor result(target);
    const float* ap = a.data_ptr();
    float* rp = result.data_ptr();

    for (size_t i = 0; i < result.numel(); ++i) {
        size_t src_idx = broadcast_index(i, target, a.shape());
        rp[i] = ap[src_idx];
    }
    return result;
}

Tensor broadcast_binary(const Tensor& a, const Tensor& b,
                        std::function<float(float, float)> fn) {
    if (a.shape() == b.shape()) {
        // No broadcasting needed
        Tensor result(a.shape());
        const float* ap = a.data_ptr();
        const float* bp = b.data_ptr();
        float* rp = result.data_ptr();
        for (size_t i = 0; i < a.numel(); ++i) {
            rp[i] = fn(ap[i], bp[i]);
        }
        return result;
    }

    Shape out_shape = Shape::broadcast_shapes(a.shape(), b.shape());
    Tensor result(out_shape);
    const float* ap = a.data_ptr();
    const float* bp = b.data_ptr();
    float* rp = result.data_ptr();

    for (size_t i = 0; i < result.numel(); ++i) {
        size_t ai = broadcast_index(i, out_shape, a.shape());
        size_t bi = broadcast_index(i, out_shape, b.shape());
        rp[i] = fn(ap[ai], bp[bi]);
    }
    return result;
}

Tensor broadcast_add(const Tensor& a, const Tensor& b) {
    return broadcast_binary(a, b, [](float x, float y) { return x + y; });
}

Tensor broadcast_sub(const Tensor& a, const Tensor& b) {
    return broadcast_binary(a, b, [](float x, float y) { return x - y; });
}

Tensor broadcast_mul(const Tensor& a, const Tensor& b) {
    return broadcast_binary(a, b, [](float x, float y) { return x * y; });
}

Tensor broadcast_div(const Tensor& a, const Tensor& b) {
    return broadcast_binary(a, b, [](float x, float y) { return x / y; });
}

Tensor unbroadcast(const Tensor& grad, const Shape& original_shape) {
    if (grad.shape() == original_shape) return grad.clone();

    // Sum over dimensions that were broadcast
    Tensor result = Tensor::zeros(original_shape);
    const float* gp = grad.data_ptr();
    float* rp = result.data_ptr();

    const auto& gdims = grad.shape().dims();
    const auto& odims = original_shape.dims();
    size_t grad_ndim = gdims.size();
    size_t orig_ndim = odims.size();

    for (size_t i = 0; i < grad.numel(); ++i) {
        size_t orig_idx = broadcast_index(i, grad.shape(), original_shape);
        rp[orig_idx] += gp[i];
    }
    return result;
}

} // namespace tf
