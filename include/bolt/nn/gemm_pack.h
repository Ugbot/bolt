// bolt/nn/gemm_pack.h — packing matrix panels for the GEMM kernels
// (MAXX-104).
//
// A panel of `width` lanes and k steps is k-major: out[kk * width + w]. Lanes
// past the matrix are zero. f16 is widened while packing.

#pragma once

#include "bolt/bolt_port.h"
#include "bolt/kernels/dsp/dsp_isa.h"
#include "bolt/nn/nn_half.h"

#if BOLT_DSP_HAS_NEON
#include <arm_neon.h>
#endif

#include <cassert>
#include <cstdint>

namespace bolt {
namespace nn {
namespace gemm_detail {

BOLT_FORCE_INLINE float widen(float v) noexcept { return v; }
BOLT_FORCE_INLINE float widen(uint16_t v) noexcept { return half_to_float(v); }

#if BOLT_DSP_HAS_NEON
BOLT_FORCE_INLINE float32x4_t load4(const float* p) noexcept { return vld1q_f32(p); }
BOLT_FORCE_INLINE float32x4_t load4(const uint16_t* p) noexcept { return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p))); }
#endif

// n elements, widened.
template <class T>
BOLT_FORCE_INLINE void copy_row(const T* src, float* BOLT_RESTRICT dst, uint32_t n) noexcept {
    uint32_t i = 0;
#if BOLT_DSP_HAS_NEON
    for (; i + 4u <= n; i += 4u) vst1q_f32(dst + i, load4(src + i));
#endif
    for (; i < n; ++i) dst[i] = widen(src[i]);
}

// Lanes are adjacent in memory, steps are `ld` apart.
template <class T>
inline void pack_copy(const T* src, uint64_t ld, uint32_t k, uint32_t live, uint32_t width, float* BOLT_RESTRICT out) noexcept {
    assert(live >= 1u && live <= width);
    for (uint32_t kk = 0; kk < k; ++kk) {
        float* o = out + static_cast<uint64_t>(kk) * width;
        copy_row(src + kk * ld, o, live);
        for (uint32_t w = live; w < width; ++w) o[w] = 0.0f;
    }
}

// Steps are adjacent in memory, lanes are `ld` apart.
template <class T>
inline void pack_transpose(const T* src, uint64_t ld, uint32_t k, uint32_t live, uint32_t width, float* BOLT_RESTRICT out) noexcept {
    assert(live >= 1u && live <= width);
    uint32_t kk = 0;
#if BOLT_DSP_HAS_NEON
    for (; kk + 4u <= k; kk += 4u) {
        float* o = out + static_cast<uint64_t>(kk) * width;
        uint32_t w = 0;
        for (; w + 4u <= live; w += 4u) {
            const T* s = src + w * ld + kk;
            const float32x4_t r0 = load4(s), r1 = load4(s + ld), r2 = load4(s + 2u * ld), r3 = load4(s + 3u * ld);
            const float64x2_t a = vreinterpretq_f64_f32(vtrn1q_f32(r0, r1)), b = vreinterpretq_f64_f32(vtrn2q_f32(r0, r1));
            const float64x2_t c = vreinterpretq_f64_f32(vtrn1q_f32(r2, r3)), d = vreinterpretq_f64_f32(vtrn2q_f32(r2, r3));
            vst1q_f32(o + w, vreinterpretq_f32_f64(vtrn1q_f64(a, c)));
            vst1q_f32(o + width + w, vreinterpretq_f32_f64(vtrn1q_f64(b, d)));
            vst1q_f32(o + 2u * width + w, vreinterpretq_f32_f64(vtrn2q_f64(a, c)));
            vst1q_f32(o + 3u * width + w, vreinterpretq_f32_f64(vtrn2q_f64(b, d)));
        }
        for (uint32_t i = 0; i < 4u; ++i) {
            for (uint32_t l = w; l < width; ++l) o[i * width + l] = l < live ? widen(src[l * ld + kk + i]) : 0.0f;
        }
    }
#endif
    for (; kk < k; ++kk) {
        float* o = out + static_cast<uint64_t>(kk) * width;
        for (uint32_t w = 0; w < width; ++w) o[w] = w < live ? widen(src[w * ld + kk]) : 0.0f;
    }
}

}  // namespace gemm_detail
}  // namespace nn
}  // namespace bolt
