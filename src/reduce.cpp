#include "tensorforge/reduce.hpp"
#include <cmath>
#include <limits>
#include <algorithm>
#include <stdexcept>
#include <numeric>

namespace tf {

namespace {

int resolve_axis(int axis, size_t ndim) {
    int r = axis < 0 ? axis + static_cast<int>(ndim) : axis;
    if (r < 0 || r >= static_cast<int>(ndim)) {
        throw std::out_of_range("Reduction axis out of range");
    }
    return r;
}

// Compute output shape for axis reduction
Shape reduced_shape(const Shape& input, int axis, bool keepdim) {
    int r = resolve_axis(axis, input.ndim());
    std::vector<size_t> dims;
    for (size_t i = 0; i < input.ndim(); ++i) {
        if (static_cast<int>(i) == r) {
            if (keepdim) dims.push_back(1);
        } else {
            dims.push_back(input.dims()[i]);
        }
    }
    if (dims.empty()) dims.push_back(1);
    return Shape(std::move(dims));
}

// Decompose a flat index into multi-dimensional indices
void flat_to_indices(size_t flat, const std::vector<size_t>& dims,
                     std::vector<size_t>& indices) {
    indices.resize(dims.size());
    for (int i = static_cast<int>(dims.size()) - 1; i >= 0; --i) {
        indices[i] = flat % dims[i];
        flat /= dims[i];
    }
}

// Convert multi-dimensional indices back to flat, skipping a specific axis
size_t output_flat_index(const std::vector<size_t>& indices, int skip_axis,
                         const Shape& out_shape, bool keepdim) {
    const auto& out_dims = out_shape.dims();
    const auto& out_strides = out_shape.strides();
    size_t idx = 0;
    size_t out_i = 0;
    for (size_t i = 0; i < indices.size(); ++i) {
        if (static_cast<int>(i) == skip_axis) {
            if (keepdim) out_i++;
            continue;
        }
        idx += indices[i] * out_strides[out_i];
        out_i++;
    }
    return idx;
}

} // anonymous namespace

// ===================== Full reductions =====================

Tensor sum(const Tensor& a) {
    float s = 0;
    const float* p = a.data_ptr();
    // Kahan summation for numerical stability
    float c = 0;
    for (size_t i = 0; i < a.numel(); ++i) {
        float y = p[i] - c;
        float t = s + y;
        c = (t - s) - y;
        s = t;
    }
    return Tensor::scalar(s);
}

Tensor mean(const Tensor& a) {
    float s = sum(a).item();
    return Tensor::scalar(s / static_cast<float>(a.numel()));
}

Tensor max(const Tensor& a) {
    if (a.numel() == 0) throw std::runtime_error("max on empty tensor");
    const float* p = a.data_ptr();
    float m = p[0];
    for (size_t i = 1; i < a.numel(); ++i) {
        if (p[i] > m) m = p[i];
    }
    return Tensor::scalar(m);
}

Tensor min(const Tensor& a) {
    if (a.numel() == 0) throw std::runtime_error("min on empty tensor");
    const float* p = a.data_ptr();
    float m = p[0];
    for (size_t i = 1; i < a.numel(); ++i) {
        if (p[i] < m) m = p[i];
    }
    return Tensor::scalar(m);
}

Tensor prod(const Tensor& a) {
    const float* p = a.data_ptr();
    float result = 1.0f;
    for (size_t i = 0; i < a.numel(); ++i) {
        result *= p[i];
    }
    return Tensor::scalar(result);
}

float variance(const Tensor& a) {
    float m = mean(a).item();
    const float* p = a.data_ptr();
    float var = 0;
    for (size_t i = 0; i < a.numel(); ++i) {
        float diff = p[i] - m;
        var += diff * diff;
    }
    return var / static_cast<float>(a.numel());
}

float std_dev(const Tensor& a) {
    return std::sqrt(variance(a));
}

// ===================== Axis reductions =====================

Tensor sum(const Tensor& a, int axis, bool keepdim) {
    int r = resolve_axis(axis, a.ndim());
    Shape out_shape = reduced_shape(a.shape(), axis, keepdim);
    Tensor result = Tensor::zeros(out_shape);

    const auto& dims = a.shape().dims();
    const auto& strides = a.shape().strides();
    const float* ap = a.data_ptr();
    float* rp = result.data_ptr();

    std::vector<size_t> indices;
    for (size_t i = 0; i < a.numel(); ++i) {
        flat_to_indices(i, dims, indices);
        size_t out_idx = output_flat_index(indices, r, out_shape, keepdim);
        rp[out_idx] += ap[i];
    }
    return result;
}

Tensor mean(const Tensor& a, int axis, bool keepdim) {
    int r = resolve_axis(axis, a.ndim());
    Tensor s = sum(a, axis, keepdim);
    float count = static_cast<float>(a.shape().dims()[r]);
    float* p = s.data_ptr();
    for (size_t i = 0; i < s.numel(); ++i) {
        p[i] /= count;
    }
    return s;
}

Tensor max(const Tensor& a, int axis, bool keepdim) {
    int r = resolve_axis(axis, a.ndim());
    Shape out_shape = reduced_shape(a.shape(), axis, keepdim);
    Tensor result = Tensor::full(out_shape, -std::numeric_limits<float>::infinity());

    const auto& dims = a.shape().dims();
    const float* ap = a.data_ptr();
    float* rp = result.data_ptr();

    std::vector<size_t> indices;
    for (size_t i = 0; i < a.numel(); ++i) {
        flat_to_indices(i, dims, indices);
        size_t out_idx = output_flat_index(indices, r, out_shape, keepdim);
        if (ap[i] > rp[out_idx]) rp[out_idx] = ap[i];
    }
    return result;
}

Tensor min(const Tensor& a, int axis, bool keepdim) {
    int r = resolve_axis(axis, a.ndim());
    Shape out_shape = reduced_shape(a.shape(), axis, keepdim);
    Tensor result = Tensor::full(out_shape, std::numeric_limits<float>::infinity());

    const auto& dims = a.shape().dims();
    const float* ap = a.data_ptr();
    float* rp = result.data_ptr();

    std::vector<size_t> indices;
    for (size_t i = 0; i < a.numel(); ++i) {
        flat_to_indices(i, dims, indices);
        size_t out_idx = output_flat_index(indices, r, out_shape, keepdim);
        if (ap[i] < rp[out_idx]) rp[out_idx] = ap[i];
    }
    return result;
}

// ===================== Argmax/Argmin =====================

Tensor argmax(const Tensor& a) {
    if (a.numel() == 0) throw std::runtime_error("argmax on empty tensor");
    const float* p = a.data_ptr();
    size_t best = 0;
    for (size_t i = 1; i < a.numel(); ++i) {
        if (p[i] > p[best]) best = i;
    }
    return Tensor::scalar(static_cast<float>(best));
}

Tensor argmin(const Tensor& a) {
    if (a.numel() == 0) throw std::runtime_error("argmin on empty tensor");
    const float* p = a.data_ptr();
    size_t best = 0;
    for (size_t i = 1; i < a.numel(); ++i) {
        if (p[i] < p[best]) best = i;
    }
    return Tensor::scalar(static_cast<float>(best));
}

Tensor argmax(const Tensor& a, int axis) {
    int r = resolve_axis(axis, a.ndim());
    Shape out_shape = reduced_shape(a.shape(), axis, false);
    Tensor result = Tensor::zeros(out_shape);
    Tensor max_vals = Tensor::full(out_shape, -std::numeric_limits<float>::infinity());

    const auto& dims = a.shape().dims();
    const float* ap = a.data_ptr();
    float* rp = result.data_ptr();
    float* mp = max_vals.data_ptr();

    std::vector<size_t> indices;
    for (size_t i = 0; i < a.numel(); ++i) {
        flat_to_indices(i, dims, indices);
        size_t out_idx = output_flat_index(indices, r, out_shape, false);
        if (ap[i] > mp[out_idx]) {
            mp[out_idx] = ap[i];
            rp[out_idx] = static_cast<float>(indices[r]);
        }
    }
    return result;
}

Tensor argmin(const Tensor& a, int axis) {
    int r = resolve_axis(axis, a.ndim());
    Shape out_shape = reduced_shape(a.shape(), axis, false);
    Tensor result = Tensor::zeros(out_shape);
    Tensor min_vals = Tensor::full(out_shape, std::numeric_limits<float>::infinity());

    const auto& dims = a.shape().dims();
    const float* ap = a.data_ptr();
    float* rp = result.data_ptr();
    float* mp = min_vals.data_ptr();

    std::vector<size_t> indices;
    for (size_t i = 0; i < a.numel(); ++i) {
        flat_to_indices(i, dims, indices);
        size_t out_idx = output_flat_index(indices, r, out_shape, false);
        if (ap[i] < mp[out_idx]) {
            mp[out_idx] = ap[i];
            rp[out_idx] = static_cast<float>(indices[r]);
        }
    }
    return result;
}

// ===================== Norm =====================

float norm(const Tensor& a, float p) {
    const float* ap = a.data_ptr();
    if (p == 0.0f) {
        float count = 0;
        for (size_t i = 0; i < a.numel(); ++i) {
            if (ap[i] != 0.0f) count += 1.0f;
        }
        return count;
    }
    if (p == std::numeric_limits<float>::infinity()) {
        float m = 0;
        for (size_t i = 0; i < a.numel(); ++i) {
            m = std::max(m, std::abs(ap[i]));
        }
        return m;
    }
    float s = 0;
    for (size_t i = 0; i < a.numel(); ++i) {
        s += std::pow(std::abs(ap[i]), p);
    }
    return std::pow(s, 1.0f / p);
}

Tensor norm(const Tensor& a, float p, int axis, bool keepdim) {
    int r = resolve_axis(axis, a.ndim());
    Shape out_shape = reduced_shape(a.shape(), axis, keepdim);
    Tensor result = Tensor::zeros(out_shape);

    const auto& dims = a.shape().dims();
    const float* ap = a.data_ptr();
    float* rp = result.data_ptr();

    std::vector<size_t> indices;
    for (size_t i = 0; i < a.numel(); ++i) {
        flat_to_indices(i, dims, indices);
        size_t out_idx = output_flat_index(indices, r, out_shape, keepdim);
        rp[out_idx] += std::pow(std::abs(ap[i]), p);
    }

    for (size_t i = 0; i < result.numel(); ++i) {
        rp[i] = std::pow(rp[i], 1.0f / p);
    }
    return result;
}

// ===================== Logical =====================

bool all(const Tensor& a) {
    const float* p = a.data_ptr();
    for (size_t i = 0; i < a.numel(); ++i) {
        if (p[i] == 0.0f) return false;
    }
    return true;
}

bool any(const Tensor& a) {
    const float* p = a.data_ptr();
    for (size_t i = 0; i < a.numel(); ++i) {
        if (p[i] != 0.0f) return true;
    }
    return false;
}

size_t count_nonzero(const Tensor& a) {
    const float* p = a.data_ptr();
    size_t count = 0;
    for (size_t i = 0; i < a.numel(); ++i) {
        if (p[i] != 0.0f) count++;
    }
    return count;
}

Tensor cumsum(const Tensor& a) {
    Tensor result(a.shape());
    const float* ap = a.data_ptr();
    float* rp = result.data_ptr();
    float running = 0;
    for (size_t i = 0; i < a.numel(); ++i) {
        running += ap[i];
        rp[i] = running;
    }
    return result;
}

Tensor cumprod(const Tensor& a) {
    Tensor result(a.shape());
    const float* ap = a.data_ptr();
    float* rp = result.data_ptr();
    float running = 1.0f;
    for (size_t i = 0; i < a.numel(); ++i) {
        running *= ap[i];
        rp[i] = running;
    }
    return result;
}

TopKResult topk(const Tensor& a, size_t k) {
    if (a.ndim() != 1) {
        throw std::invalid_argument("topk requires 1D tensor");
    }
    if (k > a.numel()) k = a.numel();

    std::vector<std::pair<float, size_t>> indexed(a.numel());
    const float* ap = a.data_ptr();
    for (size_t i = 0; i < a.numel(); ++i) {
        indexed[i] = {ap[i], i};
    }
    std::partial_sort(indexed.begin(), indexed.begin() + k, indexed.end(),
        [](const auto& x, const auto& y) { return x.first > y.first; });

    Tensor values({k});
    Tensor indices({k});
    float* vp = values.data_ptr();
    float* ip = indices.data_ptr();
    for (size_t i = 0; i < k; ++i) {
        vp[i] = indexed[i].first;
        ip[i] = static_cast<float>(indexed[i].second);
    }
    return {values, indices};
}

} // namespace tf
