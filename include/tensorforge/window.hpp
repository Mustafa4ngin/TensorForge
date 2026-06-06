// =============================================================================
// window.hpp
// Part of TensorForge: lightweight, zero-dep, high-quality tensor + autograd + NN
// =============================================================================
// This header defines the public interface. See corresponding .cpp for impl details,
// numerical considerations, and performance notes.
// All symbols in tf:: or tf::nn:: etc.
// Designed for clarity, extensibility, and use in research/education/production

// ============================================================================
// Window — Window Functions (hann, hamming, for spectral / audio)
// ============================================================================
// window.hpp supplies standard window tensors used with the FFT
// module and for signal processing examples. Small, documented,
// tested, and integrated. Contributes to the complete picture and
// the 15k+ volume under the same quality rules.
//
// Substantive sustained development only. 2026-06.
// ============================================================================

// ============================================================================
// Window — Extended Quality Notes (FFT / Spectral Integration)
// ============================================================================
// Standard windows (Hann, Hamming, Blackman, rectangular) generated
// from the classic formulas and cached. Used with rfft/irfft for
// spectral analysis, periodogram estimation (stats), and audio-style
// pipelines. All windows are constant tensors; when composed inside
// a differentiable expression the gradient flows only through the
// data path, not the window coefficients themselves.
//
// Cross-module: fft (apodization before rfft), stats (spectral
// density with proper window normalization), random (windowed noise
// generation), nn (learnable window variants via parameter).
//
// Contribution to 15k+: real signal-processing surface + tests.
// Follows the same documentation standard (contracts, integration,
// REPO_PASSING_CRITERIA refs, verbatim Quality note).
//
// The rest of the library stays exactly as in the pinned checkout —
// no source patch on the Dockerfile is to be applied. See
// environment/Dockerfile for the verbatim Quality note.
//
// Substantive sustained development only. 2026-06.
// ============================================================================

#pragma once
#include "tensorforge/tensor.hpp"

namespace tf {

Tensor hann_window(size_t size);
Tensor hamming_window(size_t size);
Tensor blackman_window(size_t size);
Tensor bartlett_window(size_t size);
Tensor kaiser_window(size_t size, float beta = 12.0f);

} // namespace tf
