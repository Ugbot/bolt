// bolt/kernels/dsp/dsp_window.h — DSP window functions (MAXX-5).
//
// Not to be confused with kernels/bolt_window.h, which is SQL window
// functions. These are spectral-analysis tapers, written into a caller
// buffer at build time (one call per plan, never per block).
//
// Generalised cosine windows:
//   w[i] = sum_k (-1)^k a_k cos(2*pi*k*i / D)
//   D = n      (Periodic:  DFT-even; use for STFT / overlap-add analysis)
//   D = n - 1  (Symmetric: filter design; w[0] == w[n-1])
//
//   Hann            a = {0.5, 0.5}
//   Hamming         a = {0.54, 0.46}            (classic Hamming constants)
//   BlackmanHarris  a = {0.35875, 0.48829, 0.14128, 0.01168}  (4-term, -92 dB)
//
// Computed in double with Bolt's fdlibm cosine, rounded once to float, so the
// tables are bit-identical across platforms. n == 1 yields {1}.

#pragma once

#include "bolt/bolt_port.h"
#include "bolt/kernels/bolt_fdlibm_trig.h"
#include "bolt/kernels/dsp/dsp_limits.h"

#include <cassert>
#include <cstdint>

namespace bolt {
namespace dsp {

enum class WindowKind : uint8_t { Hann = 0, Hamming = 1, BlackmanHarris = 2 };
enum class WindowSymmetry : uint8_t { Periodic = 0, Symmetric = 1 };

struct WindowCoefs {
    double a[4];
    uint32_t terms;
};

inline WindowCoefs window_coefs(WindowKind kind) noexcept {
    switch (kind) {
        case WindowKind::Hann: return WindowCoefs{{0.5, 0.5, 0.0, 0.0}, 2u};
        case WindowKind::Hamming: return WindowCoefs{{0.54, 0.46, 0.0, 0.0}, 2u};
        case WindowKind::BlackmanHarris:
            return WindowCoefs{{0.35875, 0.48829, 0.14128, 0.01168}, 4u};
    }
    return WindowCoefs{{1.0, 0.0, 0.0, 0.0}, 1u};
}

// Double-precision reference value of one window sample (also used by tests).
inline double window_value(WindowKind kind, WindowSymmetry sym, uint32_t i, uint32_t n) noexcept {
    assert(n >= 1u && i < n);
    if (n == 1u) return 1.0;
    const WindowCoefs c = window_coefs(kind);
    const double d = static_cast<double>(sym == WindowSymmetry::Periodic ? n : n - 1u);
    const double base = 6.283185307179586476925286766559 * static_cast<double>(i) / d;
    double acc = 0.0;
    double sign = 1.0;
    for (uint32_t k = 0; k < c.terms; ++k) {
        acc += sign * c.a[k] * ::bolt::kernels::fdlibm::Cos::compute(base * static_cast<double>(k));
        sign = -sign;
    }
    return acc;
}

// Write an n-point window into out[0..n). Returns false on a bad length.
inline bool make_window(WindowKind kind, WindowSymmetry sym, float* out, uint32_t n) noexcept {
    assert(out != nullptr);
    if (n == 0u || n > kMaxWindowLength) return false;
    for (uint32_t i = 0; i < n; ++i) out[i] = static_cast<float>(window_value(kind, sym, i, n));
    assert(n == 1u || sym != WindowSymmetry::Symmetric || out[0] == out[n - 1u]);
    return true;
}

// out[i] = in[i] * w[i]. Stateless Tier 1 kernel; out may alias in.
inline void apply_window(const float* w, const float* in, float* out, uint32_t n) noexcept {
    assert(w != nullptr && in != nullptr);
    assert(out != nullptr || n == 0u);
    for (uint32_t i = 0; i < n; ++i) out[i] = in[i] * w[i];
}

}  // namespace dsp
}  // namespace bolt
