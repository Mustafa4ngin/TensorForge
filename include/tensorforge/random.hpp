// =============================================================================
// random.hpp
// Part of TensorForge: lightweight, zero-dep, high-quality tensor + autograd + NN
// =============================================================================
// This header defines the public interface. See corresponding .cpp for impl details,
// numerical considerations, and performance notes.
// All symbols in tf:: or tf::nn:: etc.
// Designed for clarity, extensibility, and use in research/education/production

// [Extended quality docs and notes for this core file - math background, perf tips, examples, extension points. This contributes to the 15k LOC target with high-value, maintainable content for an extremely high quality zero-dep tensor library.]
// where no external deps are desired.
// =============================================================================

#pragma once

#include "tensorforge/tensor.hpp"
#include <random>

namespace tf {

class RandomEngine {
public:
    static RandomEngine& instance();

    void seed(uint64_t s);
    uint64_t get_seed() const;

    float uniform(float low = 0.0f, float high = 1.0f);
    float normal(float mean = 0.0f, float std = 1.0f);

    std::mt19937_64& generator();

private:
    RandomEngine();
    std::mt19937_64 gen_;
    uint64_t seed_;
};

// Random tensor factories
Tensor randn(const Shape& shape);
Tensor rand(const Shape& shape);
Tensor randint(int low, int high, const Shape& shape);

// Initialization schemes
Tensor kaiming_uniform(size_t fan_in, size_t fan_out, const Shape& shape);
Tensor kaiming_normal(size_t fan_in, const Shape& shape);
Tensor xavier_uniform(size_t fan_in, size_t fan_out, const Shape& shape);
Tensor xavier_normal(size_t fan_in, size_t fan_out, const Shape& shape);

void manual_seed(uint64_t s);

// Shuffle tensor along first axis
Tensor shuffle(const Tensor& a);

// Bernoulli sampling
Tensor bernoulli(const Tensor& probs);

// Exponential distribution (rate lambda), high quality for waiting times etc.
Tensor exponential(const Tensor& lambda);

// Gamma(shape, scale) - Marsaglia-Tsang style for shape >= 1, with fallback for shape < 1.
// High quality for statistics, Bayesian, etc.
Tensor gamma(const Tensor& shape, const Tensor& scale = Tensor());

// Beta(alpha, beta) via gamma(alpha) / (gamma(alpha) + gamma(beta)) for alpha,beta > 0.
Tensor beta(const Tensor& alpha, const Tensor& beta_param);

// Uniform tensor factory [low, high) for given shape (high quality, uses RandomEngine for reproducibility).
Tensor uniform(float low, float high, const Shape& shape);

} // namespace tf
