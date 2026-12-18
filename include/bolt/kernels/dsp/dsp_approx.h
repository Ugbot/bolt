// bolt/kernels/dsp/dsp_approx.h — deterministic float approximations for
// per-bin DSP work (MAXX-39).
//
// The phase vocoder (stretch.h) needs one atan2 and one sin/cos pair per
// spectral peak per frame. libm results differ across platforms and C
// libraries; these polynomials are plain float arithmetic, so a given
// binary gives the same bits on every run, and every platform agrees to
// within the stated error. All are branch-free selects.
//
//   atan2_approx   |err| < 2e-5 rad   (degree-11 odd minimax on [0, 1])
//   sincos_approx  |err| < 1e-6       (Taylor to x^11 / x^12 on [-pi/2, pi/2],
//                                      input range [-pi, pi])
//
// sincos_approx(0) returns exactly (0, 1), so a zero phase rotation is an
// exact identity.

#pragma once

#include "bolt/bolt_port.h"

#include <cassert>
#include <cstdint>

namespace bolt {
namespace dsp {

inline constexpr float kApproxPi = 3.14159265358979323846f;
inline constexpr float kApproxHalfPi = 1.57079632679489661923f;

// atan2(y, x) in [-pi, pi]. atan2_approx(0, 0) == 0.
BOLT_FORCE_INLINE float atan2_approx(float y, float x) noexcept {
    const float ax = x < 0.0f ? -x : x;
    const float ay = y < 0.0f ? -y : y;
    const float mx = ax > ay ? ax : ay;
    const float mn = ax > ay ? ay : ax;
    const float a = mx > 0.0f ? mn / mx : 0.0f;
    const float s = a * a;
    float r = -0.01172120f;
    r = r * s + 0.05265332f;
    r = r * s - 0.11643287f;
    r = r * s + 0.19354346f;
    r = r * s - 0.33262347f;
    r = r * s + 0.99997726f;
    r *= a;
    r = ay > ax ? kApproxHalfPi - r : r;
    r = x < 0.0f ? kApproxPi - r : r;
    return y < 0.0f ? -r : r;
}

// sin and cos of x, x in [-pi, pi] (callers wrap first).
BOLT_FORCE_INLINE void sincos_approx(float x, float* s_out, float* c_out) noexcept {
    assert(s_out != nullptr && c_out != nullptr);
    assert(x >= -3.1416f && x <= 3.1416f);
    // Reflect into [-pi/2, pi/2]: sin(pi - x) = sin x, cos(pi - x) = -cos x.
    const bool hi = x > kApproxHalfPi;
    const bool lo = x < -kApproxHalfPi;
    const float xr = hi ? kApproxPi - x : (lo ? -kApproxPi - x : x);
    const float sign_c = (hi || lo) ? -1.0f : 1.0f;
    const float z = xr * xr;
    float s = -2.5052108e-8f;
    s = s * z + 2.7557319e-6f;
    s = s * z - 1.9841270e-4f;
    s = s * z + 8.3333333e-3f;
    s = s * z - 1.6666667e-1f;
    s = s * z * xr + xr;
    float c = 2.0876757e-9f;
    c = c * z - 2.7557319e-7f;
    c = c * z + 2.4801587e-5f;
    c = c * z - 1.3888889e-3f;
    c = c * z + 4.1666667e-2f;
    c = c * z - 0.5f;
    c = c * z + 1.0f;
    *s_out = s;
    *c_out = sign_c * c;
}

}  // namespace dsp
}  // namespace bolt
