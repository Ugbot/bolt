// bolt/nn/activation.h — elementwise kernels for bolt::nn (MAXX-105):
// exp, erf, GELU (exact, erf form), sigmoid, tanh, GLU, LayerScale,
// add / mul / scale.
//
// The transcendental functions are branch-free float approximations written
// in plain C++ (no libm call), so the loops auto-vectorise on NEON, SSE/AVX
// and MSVC, and give the same bits for the same build on every platform:
//
//   exp_f32   Cephes expf range reduction + degree-6 polynomial;
//             max rel err ~2e-7 on [-87.3, 88.3]; 0 below, +inf above,
//             NaN in gives NaN out (so do tanh, sigmoid and softmax).
//   exp2_f32  2^x for x <= 0 (or a hair above), as softmax needs: to
//             [-1/2, 1/2] and a degree-6 polynomial (Cephes exp2f); max rel
//             err ~2e-7 down to 2^-126, which anything lower gives too.
//             Above 1 gives 2: a fused x * s - max can round that far up
//             when the scores pass 2^24. NaN gives NaN.
//   erf_f32   rational minimax x*P(x^2)/Q(x^2) on [-4, 4] (the XLA/Eigen
//             float erf); abs err < 1e-7 (|erf| = 1 to float beyond 4).
//   tanh_f32  Cephes tanhf: odd polynomial for |x| < 0.625, else via exp.
//
// GELU is the exact torch.nn.GELU() form 0.5*x*(1 + erf(x/sqrt(2))), not the
// tanh approximation. Every kernel takes (in, out, n); out may alias in.
// They are serial: callers split large tensors (the model and the device
// layer parallelise across rows / channels).

#pragma once

#include "bolt/bolt_port.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace bolt {
namespace nn {

BOLT_FORCE_INLINE float exp_f32(float x) noexcept {
    const float hi = 88.3762626647949f, lo = -87.3365447505531f;
    // NaN fails both compares, so it is clamped to lo: n stays in int range
    // (a float -> int cast of NaN is UB, and the optimiser exploits it) and
    // the final select hands the NaN back.
    const float xc = x > hi ? hi : (x >= lo ? x : lo);
    const float n = std::floor(xc * 1.44269504088896341f + 0.5f);
    float r = xc - n * 0.693359375f;
    r = r - n * -2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    p = p * r * r + r + 1.0f;
    const int32_t e = (static_cast<int32_t>(n) + 127) << 23;
    float scale = 0.0f;
    std::memcpy(&scale, &e, sizeof(scale));
    const float y = p * scale;
    return x > hi ? INFINITY : (x >= lo ? y : (x < lo ? 0.0f : x));
}

BOLT_FORCE_INLINE float exp2_f32(float x) noexcept {
    const float lo = x >= -126.0f ? x : -126.0f;  // NaN too; handed back below
    const float xc = lo > 1.0f ? 1.0f : lo;
    const float n = std::floor(xc + 0.5f);
    const float r = xc - n;  // exact
    float p = 1.535336188319500e-4f;
    p = p * r + 1.339887440266574e-3f;
    p = p * r + 9.618437357674640e-3f;
    p = p * r + 5.550332471162809e-2f;
    p = p * r + 2.402264791363012e-1f;
    p = p * r + 6.931472028550421e-1f;
    p = p * r + 1.0f;
    const int32_t e = (static_cast<int32_t>(n) + 127) << 23;
    float scale = 0.0f;
    std::memcpy(&scale, &e, sizeof(scale));
    return x == x ? p * scale : x;
}

BOLT_FORCE_INLINE float erf_f32(float x) noexcept {
    const float xc = x > 4.0f ? 4.0f : (x < -4.0f ? -4.0f : x);
    const float x2 = xc * xc;
    float p = -2.72614225801306e-10f;
    p = p * x2 + 2.77068142495902e-08f;
    p = p * x2 + -2.10102402082508e-06f;
    p = p * x2 + -5.69250639462346e-05f;
    p = p * x2 + -7.34990630326855e-04f;
    p = p * x2 + -2.95459980854025e-03f;
    p = p * x2 + -1.60960333262415e-02f;
    float q = -1.45660718464996e-05f;
    q = q * x2 + -2.13374055278905e-04f;
    q = q * x2 + -1.68282697438203e-03f;
    q = q * x2 + -7.37332916720468e-03f;
    q = q * x2 + -1.42647390514189e-02f;
    const float y = xc * p / q;
    return y > 1.0f ? 1.0f : (y < -1.0f ? -1.0f : y);
}

BOLT_FORCE_INLINE float tanh_f32(float x) noexcept {
    const float ax = std::fabs(x);
    const float z = x * x;
    float p = -5.70498872745e-3f;
    p = p * z + 2.06390887954e-2f;
    p = p * z + -5.37397155531e-2f;
    p = p * z + 1.33314422036e-1f;
    p = p * z + -3.33332819422e-1f;
    const float small = x + x * z * p;
    const float big = 1.0f - 2.0f / (exp_f32(2.0f * ax) + 1.0f);
    return ax < 0.625f ? small : std::copysign(big, x);
}

BOLT_FORCE_INLINE float sigmoid_f32(float x) noexcept { return 1.0f / (1.0f + exp_f32(-x)); }

BOLT_FORCE_INLINE float gelu_f32(float x) noexcept {
    return 0.5f * x * (1.0f + erf_f32(x * 0.70710678118654752f));
}

inline void gelu(const float* in, float* out, uint64_t n) noexcept {
    assert(in != nullptr || n == 0u);
    assert(out != nullptr || n == 0u);
    BOLT_LOOP_IN_PLACE
    for (uint64_t i = 0; i < n; ++i) out[i] = gelu_f32(in[i]);
}

inline void sigmoid(const float* in, float* out, uint64_t n) noexcept {
    assert(in != nullptr || n == 0u);
    assert(out != nullptr || n == 0u);
    BOLT_LOOP_IN_PLACE
    for (uint64_t i = 0; i < n; ++i) out[i] = sigmoid_f32(in[i]);
}

inline void tanh_act(const float* in, float* out, uint64_t n) noexcept {
    assert(in != nullptr || n == 0u);
    assert(out != nullptr || n == 0u);
    BOLT_LOOP_IN_PLACE
    for (uint64_t i = 0; i < n; ++i) out[i] = tanh_f32(in[i]);
}

// GLU: out[i] = a[i] * sigmoid(b[i]). torch.nn.GLU(dim) on a channels-first
// [2C][L] tensor along dim = channels is a = x, b = x + C*L, n = C*L.
inline void glu(const float* a, const float* b, float* out, uint64_t n) noexcept {
    assert(a != nullptr && b != nullptr);
    assert(out != nullptr || n == 0u);
    BOLT_LOOP_IN_PLACE
    for (uint64_t i = 0; i < n; ++i) out[i] = a[i] * sigmoid_f32(b[i]);
}

// LayerScale over rows: out[r][c] = in[r][c] * scale[r] (channels-first,
// Demucs LayerScale(channel_last=False)).
inline void scale_rows(const float* in, const float* scale, float* out, uint32_t rows,
                       uint32_t cols) noexcept {
    assert(in != nullptr && scale != nullptr && out != nullptr);
    assert(rows > 0u && cols > 0u);
    for (uint32_t r = 0; r < rows; ++r) {
        const float s = scale[r];
        const float* ir = in + static_cast<uint64_t>(r) * cols;
        float* orow = out + static_cast<uint64_t>(r) * cols;
        BOLT_LOOP_IN_PLACE
        for (uint32_t c = 0; c < cols; ++c) orow[c] = ir[c] * s;
    }
}

// LayerScale over columns: out[r][c] = in[r][c] * scale[c] (channel_last).
inline void scale_cols(const float* in, const float* scale, float* out, uint32_t rows,
                       uint32_t cols) noexcept {
    assert(in != nullptr && scale != nullptr && out != nullptr);
    assert(rows > 0u && cols > 0u);
    for (uint32_t r = 0; r < rows; ++r) {
        const float* ir = in + static_cast<uint64_t>(r) * cols;
        float* orow = out + static_cast<uint64_t>(r) * cols;
        BOLT_LOOP_IN_PLACE
        for (uint32_t c = 0; c < cols; ++c) orow[c] = ir[c] * scale[c];
    }
}

inline void add(const float* a, const float* b, float* out, uint64_t n) noexcept {
    assert(a != nullptr && b != nullptr);
    assert(out != nullptr || n == 0u);
    BOLT_LOOP_IN_PLACE
    for (uint64_t i = 0; i < n; ++i) out[i] = a[i] + b[i];
}

inline void mul(const float* a, const float* b, float* out, uint64_t n) noexcept {
    assert(a != nullptr && b != nullptr);
    assert(out != nullptr || n == 0u);
    BOLT_LOOP_IN_PLACE
    for (uint64_t i = 0; i < n; ++i) out[i] = a[i] * b[i];
}

inline void scale(const float* in, float s, float* out, uint64_t n) noexcept {
    assert(in != nullptr || n == 0u);
    assert(out != nullptr || n == 0u);
    BOLT_LOOP_IN_PLACE
    for (uint64_t i = 0; i < n; ++i) out[i] = in[i] * s;
}

}  // namespace nn
}  // namespace bolt
