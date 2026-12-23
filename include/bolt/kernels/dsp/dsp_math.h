// bolt/kernels/dsp/dsp_math.h — scalar helpers for per-sample DSP blocks (MAXX-35, MAXX-63).
//
// Moved from music-maxxing src/core/dsp/math.h. The expressions are kept as they were, so a
// render that used the old header gives the same bits: do not reorder a term here without
// re-checking the renders that depend on it (FMA contraction follows the source expression).
//
// Two flush thresholds exist on purpose. flush_denormal() (denormal.h, 1e-30) runs once per block
// on filter state. undenormal() (1e-20) runs per sample inside feedback loops, where a tail must
// reach exact zero soon after it stops being audible.
//
// db_to_lin / lin_to_db go through the C library's exp2 / log2, so they agree across platforms to
// an ulp or so, not bit for bit. sin2pi, cos2pi and fast_tanh are plain float arithmetic.

#pragma once

#include "bolt/bolt_port.h"

#include <cassert>
#include <cmath>
#include <cstdint>

namespace bolt {
namespace dsp {

inline constexpr float kFeedbackDenormalFloor = 1e-20f;

// Tiny values in feedback paths become exact zero, so tails end in silence.
BOLT_FORCE_INLINE float undenormal(float x) noexcept {
    return std::fabs(x) < kFeedbackDenormalFloor ? 0.0f : x;
}

BOLT_FORCE_INLINE float clampf(float v, float lo, float hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float db_to_lin(float db) noexcept { return std::exp2(db * (3.32192809489f / 20.0f)); }

// Floors at -240 dB.
inline float lin_to_db(float lin) noexcept {
    return 20.0f * 0.30102999566f * std::log2(lin > 1e-12f ? lin : 1e-12f);
}

// sin(2 pi phase), phase in cycles (any real). Degree-9 odd polynomial on a quarter wave, no table;
// |err| < 4e-6 (measured 3.5e-6, at the quarter points: the truncated t^11 term). Large |phase| loses
// the bits the float phase itself lost.
inline float sin2pi(float phase) noexcept {
    float p = phase - std::floor(phase);           // 0..1
    float x = p < 0.5f ? p : p - 0.5f;             // 0..0.5, sign flips in the second half
    const float sign = p < 0.5f ? 1.0f : -1.0f;
    if (x > 0.25f) x = 0.5f - x;                   // fold to 0..0.25
    const float t = x * 6.28318530717958647692f;   // 0..pi/2
    const float t2 = t * t;
    const float s = t * (1.0f + t2 * (-1.6666666e-1f + t2 * (8.3333310e-3f + t2 * (-1.9840874e-4f + t2 * 2.7525562e-6f))));
    return sign * s;
}
inline float cos2pi(float phase) noexcept { return sin2pi(phase + 0.25f); }

// Bounded tanh approximation (Pade 3/2 with a hard limit): |x| >= 3 -> +-1, odd. Just under 3 it can
// round to one ulp above 1 (1.00000012), so it is monotonic to within an ulp only.
inline float fast_tanh(float x) noexcept {
    if (x > 3.0f) return 1.0f;
    if (x < -3.0f) return -1.0f;
    const float x2 = x * x;
    return x * (27.0f + x2) / (27.0f + 9.0f * x2);
}

// One-pole DC blocker: y = x - x[-1] + r y[-1]. r from dc_block_coef.
struct DcBlock {
    float x1 = 0.0f, y1 = 0.0f;
    float process(float x, float r) noexcept {
        assert(r >= 0.0f && r < 1.0f);
        const float y = x - x1 + r * y1;
        x1 = x;
        y1 = undenormal(y);
        return y1;
    }
};

inline float dc_block_coef(float hz, float sr) noexcept {
    assert(sr > 0.0f && hz >= 0.0f);
    return 1.0f - 6.28318530717958647692f * hz / sr;
}

}  // namespace dsp
}  // namespace bolt
