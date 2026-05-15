#include "tensorforge/transformer.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/nn.hpp"
#include "tensorforge/random.hpp"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <random>

namespace tf {
namespace nn {

// ================== PositionalEncoding ==================
PositionalEncoding::PositionalEncoding(size_t embed_dim, size_t max_len, float dropout)
    : embed_dim_(embed_dim), max_len_(max_len), dropout_(dropout), training_(true) {
    if (embed_dim == 0) throw std::invalid_argument("PositionalEncoding: embed_dim must be > 0");
    pe_ = Tensor::zeros({1, max_len, embed_dim});

    float* p = pe_.data_ptr();
    for (size_t pos = 0; pos < max_len; ++pos) {
        for (size_t i = 0; i < embed_dim; i += 2) {
            float div = std::pow(10000.0f, static_cast<float>(i) / embed_dim);
            float ang = static_cast<float>(pos) / div;
            p[pos * embed_dim + i] = std::sin(ang);
            if (i + 1 < embed_dim) {
                p[pos * embed_dim + i + 1] = std::cos(ang);
            }
        }
    }
}

Tensor PositionalEncoding::forward(Tensor& input) {
    if (input.ndim() != 3) {
        throw std::invalid_argument("PositionalEncoding expects [batch, seq_len, embed_dim]");
    }
    size_t batch = input.dim(0);
    size_t seq = input.dim(1);
    size_t dim = input.dim(2);
    if (dim != embed_dim_) {
        throw std::invalid_argument("PositionalEncoding embed_dim mismatch");
    }
    if (seq > max_len_) {
        throw std::invalid_argument("PositionalEncoding: seq_len > max_len");
    }

    // Slice precomputed PE for this seq
    Tensor pe_slice = Tensor::zeros({1, seq, embed_dim_});
    float* dst = pe_slice.data_ptr();
    const float* src = pe_.data_ptr();
    for (size_t s = 0; s < seq; ++s) {
        for (size_t d = 0; d < embed_dim_; ++d) {
            dst[s * embed_dim_ + d] = src[s * embed_dim_ + d];
        }
    }

    // Broadcast add
    Tensor out = Tensor::zeros(input.shape());
    const float* ip = input.data_ptr();
    float* op = out.data_ptr();
    for (size_t b = 0; b < batch; ++b) {
        for (size_t s = 0; s < seq; ++s) {
            for (size_t d = 0; d < embed_dim_; ++d) {
                op[(b * seq + s) * embed_dim_ + d] = ip[(b * seq + s) * embed_dim_ + d] + dst[s * embed_dim_ + d];
            }
        }
    }

    if (training_ && dropout_ > 0.0f) {
        // Apply dropout (same mask for simplicity, or per-element)
        float* opd = out.data_ptr();
        auto& eng = RandomEngine::instance();
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        float scale = 1.0f / (1.0f - dropout_);
        for (size_t i = 0; i < out.numel(); ++i) {
            if (dist(eng.generator()) < dropout_) {
                opd[i] = 0.0f;
            } else {
                opd[i] *= scale;
            }
        }
    }
    return out;
}

// ================== TransformerEncoderLayer ==================
TransformerEncoderLayer::TransformerEncoderLayer(size_t d_model, size_t nhead,
                                                 size_t dim_feedforward,
                                                 float dropout,
                                                 float layer_norm_eps)
    : self_attn(d_model, nhead),
      linear1(d_model, dim_feedforward ? dim_feedforward : 4 * d_model),
      linear2(dim_feedforward ? dim_feedforward : 4 * d_model, d_model),
      norm1(d_model, layer_norm_eps),
      norm2(d_model, layer_norm_eps),
      dropout1(dropout),
      dropout2(dropout),
      d_model_(d_model), nhead_(nhead),
      dim_feedforward_(dim_feedforward ? dim_feedforward : 4 * d_model),
      dropout_p_(dropout), layer_norm_eps_(layer_norm_eps) {}

Tensor TransformerEncoderLayer::forward(Tensor& src) {
    return forward_masked(src, Tensor(), Tensor());
}

Tensor TransformerEncoderLayer::forward_masked(Tensor& src, const Tensor& /*src_mask*/, const Tensor& /*src_key_padding_mask*/) {
    if (src.ndim() != 3) {
        throw std::invalid_argument("TransformerEncoderLayer expects [batch, seq, d_model]");
    }
    // Pre-norm (modern, stable)
    Tensor normed1 = norm1.forward(src);
    Tensor attn_out = self_attn.forward(normed1);  // self-attention
    Tensor dropped1 = dropout1.forward(attn_out);
    Tensor res1 = ::tf::add(src, dropped1);  // residual

    Tensor normed2 = norm2.forward(res1);
    // FFN: linear1 -> gelu -> linear2
    Tensor ff1 = linear1.forward(normed2);
    Tensor act = ::tf::gelu(ff1);
    Tensor ff2 = linear2.forward(act);
    Tensor dropped2 = dropout2.forward(ff2);
    Tensor res2 = ::tf::add(res1, dropped2);

    return res2;
}

std::vector<Tensor*> TransformerEncoderLayer::parameters() {
    std::vector<Tensor*> p;
    auto pa = self_attn.parameters();
    auto p1 = linear1.parameters();
    auto p2 = linear2.parameters();
    auto n1 = norm1.parameters();
    auto n2 = norm2.parameters();
    p.insert(p.end(), pa.begin(), pa.end());
    p.insert(p.end(), p1.begin(), p1.end());
    p.insert(p.end(), p2.begin(), p2.end());
    p.insert(p.end(), n1.begin(), n1.end());
    p.insert(p.end(), n2.begin(), n2.end());
    return p;
}

// ================== TransformerEncoder ==================
TransformerEncoder::TransformerEncoder(size_t d_model, size_t nhead, size_t num_layers,
                                       size_t dim_feedforward, float dropout,
                                       float layer_norm_eps, bool norm_first)
    : norm(d_model, layer_norm_eps),
      norm_first_(norm_first),
      num_layers_(num_layers) {
    for (size_t i = 0; i < num_layers; ++i) {
        layers.emplace_back(std::make_shared<TransformerEncoderLayer>(
            d_model, nhead, dim_feedforward, dropout, layer_norm_eps));
    }
}

Tensor TransformerEncoder::forward(Tensor& src) {
    Tensor x = src;
    for (auto& layer : layers) {
        x = layer->forward(x);
    }
    if (norm_first_) {
        x = norm.forward(x);
    }
    return x;
}

std::vector<Tensor*> TransformerEncoder::parameters() {
    std::vector<Tensor*> p;
    for (auto& l : layers) {
        auto lp = l->parameters();
        p.insert(p.end(), lp.begin(), lp.end());
    }
    if (norm_first_) {
        auto np = norm.parameters();
        p.insert(p.end(), np.begin(), np.end());
    }
    return p;
}

} // namespace nn
} // namespace tf
