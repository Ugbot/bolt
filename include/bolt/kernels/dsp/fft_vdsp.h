// bolt/kernels/dsp/fft_vdsp.h — optional Apple vDSP FFT backend (MAXX-5, D4).
//
// Compiled only when BOLT_DSP_HAS_VDSP is defined, which the CMake target
// bolt::dsp_vdsp does (option BOLT_DSP_WITH_VDSP, default OFF, Apple only).
// The default Bolt build never includes Accelerate: Bolt's own FFT (fft.h)
// is the reference and the default (Decision-7, zero external deps; the
// "multiple implementations, one default" rule). This backend exists to be
// benchmarked against it and as an opt-in alternative.
//
// Same plan/execute API and the same conventions as fft.h (split complex,
// forward unscaled, inverse scaled 1/N, real FFT returns N/2 + 1 bins), via
// overloads on the plan type:
//   make_vdsp_fft_plan / make_vdsp_real_fft_plan    (build time; Arena)
//   fft_forward / fft_inverse / rfft_forward / rfft_inverse (VdspFftPlan*)
//   destroy_vdsp_plan                                 (teardown)
// vDSP_create_fftsetup allocates outside the Arena at plan time (it is an
// OS object), so plans must be destroyed explicitly. Execute calls use the
// "t" (caller-temp) vDSP entry points with arena-allocated temp buffers.

#pragma once

#if defined(BOLT_DSP_HAS_VDSP) && BOLT_DSP_HAS_VDSP

#include "bolt/bolt_arena.h"
#include "bolt/kernels/dsp/dsp_limits.h"

#include <Accelerate/Accelerate.h>

#include <cassert>
#include <cstdint>

namespace bolt {
namespace dsp {

struct VdspFftPlan {
    uint32_t n;
    uint32_t log2n;
    FFTSetup setup;
    float*   tmp_re;  // n floats (vDSP temp)
    float*   tmp_im;
};

struct VdspRealFftPlan {
    uint32_t n;      // real samples
    uint32_t m;      // n / 2
    uint32_t log2n;
    uint32_t reserved;
    FFTSetup setup;
    float*   zr;     // m floats: packed split spectrum
    float*   zi;
    float*   tmp_re; // m floats (vDSP temp)
    float*   tmp_im;
};

namespace vdsp_detail {
inline uint32_t log2_pow2(uint32_t n) noexcept {
    uint32_t l = 0;
    while ((1u << l) < n) ++l;
    return ((1u << l) == n) ? l : 0u;
}
inline float* floats(::bolt::Arena* a, uint32_t n) noexcept {
    return static_cast<float*>(a->allocate(sizeof(float) * n, 64));
}
}  // namespace vdsp_detail

inline VdspFftPlan* make_vdsp_fft_plan(::bolt::Arena* arena, uint32_t n) noexcept {
    assert(arena != nullptr);
    const uint32_t l = vdsp_detail::log2_pow2(n);
    if (l < kFftMinLog2 || l > kFftMaxLog2) return nullptr;
    VdspFftPlan* p = arena->allocate_array<VdspFftPlan>(1);
    if (p == nullptr) return nullptr;
    p->n = n;
    p->log2n = l;
    p->tmp_re = vdsp_detail::floats(arena, n);
    p->tmp_im = vdsp_detail::floats(arena, n);
    if (p->tmp_re == nullptr || p->tmp_im == nullptr) return nullptr;
    p->setup = vDSP_create_fftsetup(l, kFFTRadix2);
    return p->setup != nullptr ? p : nullptr;
}

inline VdspRealFftPlan* make_vdsp_real_fft_plan(::bolt::Arena* arena, uint32_t n) noexcept {
    assert(arena != nullptr);
    const uint32_t l = vdsp_detail::log2_pow2(n);
    if (l < kRealFftMinLog2 || l > kRealFftMaxLog2) return nullptr;
    VdspRealFftPlan* p = arena->allocate_array<VdspRealFftPlan>(1);
    if (p == nullptr) return nullptr;
    p->n = n;
    p->m = n / 2u;
    p->log2n = l;
    p->reserved = 0u;
    p->zr = vdsp_detail::floats(arena, p->m);
    p->zi = vdsp_detail::floats(arena, p->m);
    p->tmp_re = vdsp_detail::floats(arena, p->m);
    p->tmp_im = vdsp_detail::floats(arena, p->m);
    if (p->zr == nullptr || p->zi == nullptr || p->tmp_re == nullptr || p->tmp_im == nullptr) {
        return nullptr;
    }
    p->setup = vDSP_create_fftsetup(l, kFFTRadix2);
    return p->setup != nullptr ? p : nullptr;
}

inline void destroy_vdsp_plan(VdspFftPlan* p) noexcept {
    if (p != nullptr && p->setup != nullptr) vDSP_destroy_fftsetup(p->setup);
    if (p != nullptr) p->setup = nullptr;
}
inline void destroy_vdsp_plan(VdspRealFftPlan* p) noexcept {
    if (p != nullptr && p->setup != nullptr) vDSP_destroy_fftsetup(p->setup);
    if (p != nullptr) p->setup = nullptr;
}

inline void fft_forward(VdspFftPlan* p, const float* in_re, const float* in_im, float* out_re,
                        float* out_im) noexcept {
    assert(p != nullptr && p->setup != nullptr);
    assert(in_re != nullptr && out_re != nullptr);
    DSPSplitComplex in{const_cast<float*>(in_re), const_cast<float*>(in_im)};
    DSPSplitComplex out{out_re, out_im};
    DSPSplitComplex tmp{p->tmp_re, p->tmp_im};
    vDSP_fft_zopt(p->setup, &in, 1, &out, 1, &tmp, p->log2n, kFFTDirection_Forward);
}

inline void fft_inverse(VdspFftPlan* p, const float* in_re, const float* in_im, float* out_re,
                        float* out_im) noexcept {
    assert(p != nullptr && p->setup != nullptr);
    assert(in_re != nullptr && out_re != nullptr);
    DSPSplitComplex in{const_cast<float*>(in_re), const_cast<float*>(in_im)};
    DSPSplitComplex out{out_re, out_im};
    DSPSplitComplex tmp{p->tmp_re, p->tmp_im};
    vDSP_fft_zopt(p->setup, &in, 1, &out, 1, &tmp, p->log2n, kFFTDirection_Inverse);
    const float k = 1.0f / static_cast<float>(p->n);
    vDSP_vsmul(out_re, 1, &k, out_re, 1, p->n);
    vDSP_vsmul(out_im, 1, &k, out_im, 1, p->n);
}

// vDSP's real FFT returns 2*X packed as {re[0]=X0, im[0]=X_{N/2}}; unpack to
// N/2 + 1 bins and remove the factor 2.
inline void rfft_forward(VdspRealFftPlan* p, const float* x, float* out_re,
                         float* out_im) noexcept {
    assert(p != nullptr && p->setup != nullptr);
    assert(x != nullptr && out_re != nullptr && out_im != nullptr);
    DSPSplitComplex z{p->zr, p->zi};
    DSPSplitComplex tmp{p->tmp_re, p->tmp_im};
    vDSP_ctoz(reinterpret_cast<const DSPComplex*>(x), 2, &z, 1, p->m);
    vDSP_fft_zript(p->setup, &z, 1, &tmp, p->log2n, kFFTDirection_Forward);
    const float half = 0.5f;
    const uint32_t m = p->m;
    const float nyq = p->zi[0] * half;
    vDSP_vsmul(p->zr, 1, &half, out_re, 1, m);
    vDSP_vsmul(p->zi, 1, &half, out_im, 1, m);
    out_im[0] = 0.0f;
    out_re[m] = nyq;
    out_im[m] = 0.0f;
}

// Pack N/2 + 1 bins into vDSP's layout, inverse, scale by 1/N, interleave.
inline void rfft_inverse(VdspRealFftPlan* p, const float* in_re, const float* in_im,
                         float* x) noexcept {
    assert(p != nullptr && p->setup != nullptr);
    assert(in_re != nullptr && in_im != nullptr && x != nullptr);
    const uint32_t m = p->m;
    for (uint32_t k = 0; k < m; ++k) {
        p->zr[k] = in_re[k];
        p->zi[k] = in_im[k];
    }
    p->zi[0] = in_re[m];
    DSPSplitComplex z{p->zr, p->zi};
    DSPSplitComplex tmp{p->tmp_re, p->tmp_im};
    vDSP_fft_zript(p->setup, &z, 1, &tmp, p->log2n, kFFTDirection_Inverse);
    const float k = 1.0f / static_cast<float>(p->n);
    vDSP_vsmul(p->zr, 1, &k, p->zr, 1, m);
    vDSP_vsmul(p->zi, 1, &k, p->zi, 1, m);
    vDSP_ztoc(&z, 1, reinterpret_cast<DSPComplex*>(x), 2, m);
}

}  // namespace dsp
}  // namespace bolt

#endif  // BOLT_DSP_HAS_VDSP
