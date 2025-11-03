#include "tensorforge/metrics.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/reduce.hpp"
#include "tensorforge/linalg.hpp"
#include "tensorforge/nn.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace tf {
namespace metrics {

static void check_same_shape(const Tensor& a, const Tensor& b, const char* msg) {
    if (a.shape() != b.shape()) throw std::invalid_argument(msg);
}

static Tensor argmax_last(const Tensor& x) {
    // Simple argmax over last dim, return indices as float tensor for ease
    if (x.ndim() == 0) return Tensor::zeros({1});
    size_t last = x.dim(x.ndim()-1);
    size_t outer = x.numel() / last;
    Tensor idx({outer});
    float* ip = idx.data_ptr();
    const float* xp = x.data_ptr();
    for (size_t o=0; o<outer; ++o) {
        float mx = xp[o*last]; size_t mi=0;
        for (size_t j=1; j<last; ++j) {
            if (xp[o*last + j] > mx) { mx = xp[o*last + j]; mi = j; }
        }
        ip[o] = static_cast<float>(mi);
    }
    return idx;
}

float accuracy(const Tensor& pred, const Tensor& target, int topk) {
    // allow classification: logits [N,C] or [B,N,C] vs target [N] or [B,N]
    if (pred.ndim() == target.ndim() + 1 || pred.ndim() == target.ndim()) {
        // ok
    } else {
        check_same_shape(pred, target, "accuracy: shape mismatch");
    }
    if (topk == 1) {
        Tensor p = argmax_last(pred);
        Tensor t = target; // assume integer-like labels
        size_t n = p.numel();
        const float* pp = p.data_ptr();
        const float* tp = t.data_ptr();
        size_t correct = 0;
        for (size_t i=0; i<n; ++i) if (static_cast<int>(pp[i]) == static_cast<int>(tp[i])) ++correct;
        return static_cast<float>(correct) / n;
    }
    // topk: for each sample, check if target in topk preds
    size_t last = pred.dim(pred.ndim()-1);
    size_t outer = pred.numel() / last;
    const float* pp = pred.data_ptr();
    const float* tp = target.data_ptr();
    size_t correct = 0;
    for (size_t o=0; o<outer; ++o) {
        std::vector<std::pair<float, int>> v;
        for (size_t j=0; j<last; ++j) v.emplace_back(pp[o*last+j], j);
        std::partial_sort(v.begin(), v.begin()+std::min(static_cast<size_t>(topk), v.size()), v.end(), std::greater<>());
        int tgt = static_cast<int>(tp[o]);
        bool hit = false;
        for (int k=0; k<topk && k < static_cast<int>(v.size()); ++k) if (v[k].second == tgt) { hit=true; break; }
        if (hit) ++correct;
    }
    return static_cast<float>(correct) / outer;
}

float precision(const Tensor& pred, const Tensor& target, int num_classes) {
    Tensor cm = confusion_matrix(pred, target, num_classes);
    float sum = 0; int cnt = 0;
    const float* cp = cm.data_ptr();
    for (int i=0; i<num_classes; ++i) {
        float col = 0, tp = cp[i*num_classes + i];
        for (int j=0; j<num_classes; ++j) col += cp[j*num_classes + i];
        if (col > 0) { sum += tp / col; ++cnt; }
    }
    return cnt ? sum / cnt : 0.0f;
}

float recall(const Tensor& pred, const Tensor& target, int num_classes) {
    Tensor cm = confusion_matrix(pred, target, num_classes);
    float sum = 0; int cnt = 0;
    const float* cp = cm.data_ptr();
    for (int i=0; i<num_classes; ++i) {
        float row = 0, tp = cp[i*num_classes + i];
        for (int j=0; j<num_classes; ++j) row += cp[i*num_classes + j];
        if (row > 0) { sum += tp / row; ++cnt; }
    }
    return cnt ? sum / cnt : 0.0f;
}

float f1_score(const Tensor& pred, const Tensor& target, int num_classes) {
    float p = precision(pred, target, num_classes);
    float r = recall(pred, target, num_classes);
    return (p + r > 0) ? 2 * p * r / (p + r) : 0.0f;
}

Tensor confusion_matrix(const Tensor& pred, const Tensor& target, int num_classes) {
    Tensor cm = Tensor::zeros({static_cast<size_t>(num_classes), static_cast<size_t>(num_classes)});
    float* cp = cm.data_ptr();
    Tensor p = (pred.ndim() == target.ndim() ? pred : argmax_last(pred));
    const float* pp = p.data_ptr();
    const float* tp = target.data_ptr();
    for (size_t i=0; i<p.numel(); ++i) {
        int pi = std::max(0, std::min(num_classes-1, static_cast<int>(pp[i])));
        int ti = std::max(0, std::min(num_classes-1, static_cast<int>(tp[i])));
        cp[ti * num_classes + pi] += 1.0f;
    }
    return cm;
}

float mse(const Tensor& pred, const Tensor& target) {
    check_same_shape(pred, target, "mse shape mismatch");
    Tensor diff = ::tf::sub(pred, target);
    Tensor sq = ::tf::mul(diff, diff);
    return ::tf::mean(sq).data_ptr()[0];
}

float mae(const Tensor& pred, const Tensor& target) {
    check_same_shape(pred, target, "mae shape mismatch");
    Tensor diff = ::tf::sub(pred, target);
    Tensor ad = ::tf::abs(diff);
    return ::tf::mean(ad).data_ptr()[0];
}

float rmse(const Tensor& pred, const Tensor& target) {
    return std::sqrt(mse(pred, target));
}

float r2_score(const Tensor& pred, const Tensor& target) {
    check_same_shape(pred, target, "r2 shape mismatch");
    float m = ::tf::mean(target).data_ptr()[0];
    Tensor diff = ::tf::sub(target, m); // y - mean
    Tensor ss_tot = ::tf::mul(diff, diff);
    float tot = ::tf::sum(ss_tot).data_ptr()[0];
    Tensor res = ::tf::sub(target, pred);
    Tensor ss_res = ::tf::mul(res, res);
    float resv = ::tf::sum(ss_res).data_ptr()[0];
    return (tot > 0) ? 1.0f - resv / tot : 0.0f;
}

float cross_entropy(const Tensor& logits, const Tensor& target) {
    // reuse loss logic but as metric (mean)
    Tensor lsm = ::tf::nn::log_softmax(logits, -1);
    // assume target indices
    size_t n = target.numel();
    const float* lp = lsm.data_ptr();
    const float* tp = target.data_ptr();
    size_t cls = logits.dim(logits.ndim()-1);
    float sum = 0;
    for (size_t i=0; i<n; ++i) {
        int t = static_cast<int>(tp[i]);
        if (t>=0 && static_cast<size_t>(t)<cls) sum -= lp[i*cls + t];
    }
    return sum / n;
}

float topk_accuracy(const Tensor& logits, const Tensor& target, int k) {
    return accuracy(logits, target, k);
}

float mean_average_precision(const Tensor& scores, const Tensor& labels) {
    // simple 1D ranking version
    size_t n = scores.numel();
    std::vector<std::pair<float, float>> v;
    const float* sp = scores.data_ptr();
    const float* lp = labels.data_ptr();
    for (size_t i=0; i<n; ++i) v.emplace_back(sp[i], lp[i]);
    std::sort(v.rbegin(), v.rend());
    float ap = 0, rel = 0;
    for (size_t i=0; i<n; ++i) {
        if (v[i].second > 0) {
            rel += 1;
            ap += rel / (i+1);
        }
    }
    return rel > 0 ? ap / rel : 0.0f;
}

} // namespace metrics
} // namespace tf
