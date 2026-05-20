#pragma once

#include "tensorforge/tensor.hpp"
#include "tensorforge/nn.hpp"

namespace tf {
namespace nn {

/**
 * Sinusoidal Positional Encoding (from "Attention is All You Need").
 * Adds fixed (or optionally learned) positional signals to token embeddings.
 * Input/Output shape: [batch, seq_len, embed_dim]
 * Supports dropout (active only in training).
 * Quality: precomputes PE table up to max_len for efficiency and determinism.
 */
class PositionalEncoding : public Module {
public:
    PositionalEncoding(size_t embed_dim, size_t max_len = 5000, float dropout = 0.1f);
    [[nodiscard]] Tensor forward(Tensor& input) override;
    std::vector<Tensor*> parameters() override { return {}; } // pure positional, no learned params in base sinusoidal
    [[nodiscard]] std::string name() const override { return "PositionalEncoding"; }

    void set_training(bool train) { training_ = train; }
    bool is_training() const { return training_; }

    size_t embed_dim_, max_len_;
    float dropout_;
    Tensor pe_; // precomputed [1, max_len, embed_dim]
private:
    bool training_ = true;
};

/**
 * Transformer Encoder Layer (high quality implementation).
 * Pre-norm residual architecture (modern default for stability):
 *   x = x + dropout( self_attn( norm(x) ) )
 *   x = x + dropout( ffn( norm(x) ) )
 * where FFN = Linear(d_model -> d_ff) -> activation (GELU) -> Linear(d_ff -> d_model)
 *
 * Supports optional attn_mask / key_padding_mask (passed to MHA when extended).
 * Aggregates all parameters from submodules (MHA + two Linears + two LayerNorms).
 * Designed to stack cleanly into TransformerEncoder.
 */
class TransformerEncoderLayer : public Module {
public:
    TransformerEncoderLayer(size_t d_model, size_t nhead,
                            size_t dim_feedforward = 0,  // 0 => 4 * d_model
                            float dropout = 0.1f,
                            float layer_norm_eps = 1e-5f);

    Tensor forward(Tensor& src) override;
    // Extended masked version (masks currently no-op until MHA mask support is wired; provided for API completeness and future-proofing)
    Tensor forward_masked(Tensor& src, const Tensor& src_mask = Tensor(), const Tensor& src_key_padding_mask = Tensor());

    std::vector<Tensor*> parameters() override;
    std::string name() const override { return "TransformerEncoderLayer"; }

    // Public submodules for inspection / advanced use (quality: transparent)
    MultiHeadAttention self_attn;
    Linear linear1;
    Linear linear2;
    LayerNorm norm1;
    LayerNorm norm2;
    Dropout dropout1;
    Dropout dropout2;

    size_t d_model_, nhead_, dim_feedforward_;
    float dropout_p_, layer_norm_eps_;
};

/**
 * Transformer Encoder: N stacked EncoderLayers + optional final LayerNorm.
 * Typical usage:
 *   embeddings = token_embed(x) + pos_embed(x)
 *   memory = encoder(embeddings)
 * Output shape same as input: [batch, seq_len, d_model]
 */
class TransformerEncoder : public Module {
public:
    TransformerEncoder(size_t d_model, size_t nhead, size_t num_layers,
                       size_t dim_feedforward = 0,
                       float dropout = 0.1f,
                       float layer_norm_eps = 1e-5f,
                       bool norm_first = false);  // if true, final norm before output (common)

    Tensor forward(Tensor& src) override;
    std::vector<Tensor*> parameters() override;
    std::string name() const override { return "TransformerEncoder"; }

    std::vector<std::shared_ptr<TransformerEncoderLayer>> layers;
    LayerNorm norm; // final norm (if enabled)
    bool norm_first_;
    size_t num_layers_;
};

} // namespace nn
} // namespace tf
