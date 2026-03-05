#pragma once

#include "tensorforge/tensor.hpp"

namespace tf {

/**
 * Real FFT (1D): for real input of length N returns complex as two tensors (re, im) of length N/2+1 (rfft).
 * Or full spectrum if full=true.
 */
struct RFFTResult {
    Tensor re;
    Tensor im;
};

RFFTResult rfft(const Tensor& x, bool full = false);

/** Inverse real FFT from (re, im) spectrum. */
Tensor irfft(const Tensor& re, const Tensor& im, size_t n = 0);

/** 2D real FFT (on last two dims, assumes real input). */
RFFTResult rfft2(const Tensor& x);

/** Inverse 2D. */
Tensor irfft2(const Tensor& re, const Tensor& im, size_t n0 = 0, size_t n1 = 0);

} // namespace tf
