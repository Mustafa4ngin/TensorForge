#include "tensorforge/random.hpp"
#include <cmath>

namespace tf {

RandomEngine& RandomEngine::instance() {
    static RandomEngine engine;
    return engine;
}

RandomEngine::RandomEngine() : seed_(42) {
    gen_.seed(seed_);
}

void RandomEngine::seed(uint64_t s) {
    seed_ = s;
    gen_.seed(s);
}

uint64_t RandomEngine::get_seed() const { return seed_; }

float RandomEngine::uniform(float low, float high) {
    std::uniform_real_distribution<float> dist(low, high);
    return dist(gen_);
}

float RandomEngine::normal(float mean, float std) {
    std::normal_distribution<float> dist(mean, std);
    return dist(gen_);
}

std::mt19937_64& RandomEngine::generator() { return gen_; }

Tensor randn(const Shape& shape) {
    Tensor t(shape);
    auto& eng = RandomEngine::instance();
    float* p = t.data_ptr();
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (size_t i = 0; i < t.numel(); ++i) {
        p[i] = dist(eng.generator());
    }
    return t;
}

Tensor rand(const Shape& shape) {
    Tensor t(shape);
    auto& eng = RandomEngine::instance();
    float* p = t.data_ptr();
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (size_t i = 0; i < t.numel(); ++i) {
        p[i] = dist(eng.generator());
    }
    return t;
}

Tensor randint(int low, int high, const Shape& shape) {
    Tensor t(shape);
    auto& eng = RandomEngine::instance();
    float* p = t.data_ptr();
    std::uniform_int_distribution<int> dist(low, high - 1);
    for (size_t i = 0; i < t.numel(); ++i) {
        p[i] = static_cast<float>(dist(eng.generator()));
    }
    return t;
}

Tensor kaiming_uniform(size_t fan_in, size_t fan_out, const Shape& shape) {
    float bound = std::sqrt(6.0f / static_cast<float>(fan_in));
    Tensor t(shape);
    auto& eng = RandomEngine::instance();
    float* p = t.data_ptr();
    std::uniform_real_distribution<float> dist(-bound, bound);
    for (size_t i = 0; i < t.numel(); ++i) {
        p[i] = dist(eng.generator());
    }
    return t;
}

Tensor kaiming_normal(size_t fan_in, const Shape& shape) {
    float std = std::sqrt(2.0f / static_cast<float>(fan_in));
    Tensor t(shape);
    auto& eng = RandomEngine::instance();
    float* p = t.data_ptr();
    std::normal_distribution<float> dist(0.0f, std);
    for (size_t i = 0; i < t.numel(); ++i) {
        p[i] = dist(eng.generator());
    }
    return t;
}

Tensor xavier_uniform(size_t fan_in, size_t fan_out, const Shape& shape) {
    float bound = std::sqrt(6.0f / static_cast<float>(fan_in + fan_out));
    Tensor t(shape);
    auto& eng = RandomEngine::instance();
    float* p = t.data_ptr();
    std::uniform_real_distribution<float> dist(-bound, bound);
    for (size_t i = 0; i < t.numel(); ++i) {
        p[i] = dist(eng.generator());
    }
    return t;
}

Tensor xavier_normal(size_t fan_in, size_t fan_out, const Shape& shape) {
    float std = std::sqrt(2.0f / static_cast<float>(fan_in + fan_out));
    Tensor t(shape);
    auto& eng = RandomEngine::instance();
    float* p = t.data_ptr();
    std::normal_distribution<float> dist(0.0f, std);
    for (size_t i = 0; i < t.numel(); ++i) {
        p[i] = dist(eng.generator());
    }
    return t;
}

void manual_seed(uint64_t s) {
    RandomEngine::instance().seed(s);
}

} // namespace tf
