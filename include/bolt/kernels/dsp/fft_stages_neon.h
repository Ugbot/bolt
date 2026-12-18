// bolt/kernels/dsp/fft_stages_neon.h — AArch64 NEON FFT pass kernels (MAXX-5).
//
// Same contract as FftStageOps<IsaScalar> (fft_stages_scalar.h); falls back
// to it for shapes too small for a 4-lane vector. Split complex data.
//
//   r4_pass, s == 1 (first pass): vectorised over p, 4 butterflies at once;
//     outputs y[4p + k] are written with vst4q (an in-register 4x4 transpose).
//   r4_pass, s >= 4: vectorised over q (contiguous), twiddles broadcast.
//   r2_last: vectorised over q.
//   rfft_post / rfft_pre: the mirrored operand Z[M-k] is a vector load plus a
//     lane reversal (vrev64q + vextq).
//
// Uses fused multiply-add, so results differ from the scalar path in the last
// bits (bounded by the NEON-vs-scalar test). For a given binary the result is
// bit-identical run to run.

#pragma once

#include "bolt/kernels/dsp/dsp_isa.h"
#include "bolt/kernels/dsp/fft_stages_scalar.h"

#if BOLT_DSP_HAS_NEON

#include <arm_neon.h>

#include <cassert>
#include <cstdint>

namespace bolt {
namespace dsp {
namespace neon_detail {

struct R4Out {
    float32x4_t y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
};

BOLT_FORCE_INLINE float32x4_t cmul_re(float32x4_t wr, float32x4_t wi, float32x4_t tr,
                                      float32x4_t ti) noexcept {
    return vfmsq_f32(vmulq_f32(wr, tr), wi, ti);
}
BOLT_FORCE_INLINE float32x4_t cmul_im(float32x4_t wr, float32x4_t wi, float32x4_t tr,
                                      float32x4_t ti) noexcept {
    return vfmaq_f32(vmulq_f32(wr, ti), wi, tr);
}

// Radix-4 butterfly on 4 lanes. w* are the per-lane twiddles.
BOLT_FORCE_INLINE R4Out r4_butterfly(float32x4_t ar, float32x4_t ai, float32x4_t br,
                                     float32x4_t bi, float32x4_t cr, float32x4_t ci,
                                     float32x4_t dr, float32x4_t di, const float32x4_t* w) noexcept {
    const float32x4_t apcr = vaddq_f32(ar, cr), apci = vaddq_f32(ai, ci);
    const float32x4_t amcr = vsubq_f32(ar, cr), amci = vsubq_f32(ai, ci);
    const float32x4_t bpdr = vaddq_f32(br, dr), bpdi = vaddq_f32(bi, di);
    const float32x4_t bmdr = vsubq_f32(br, dr), bmdi = vsubq_f32(bi, di);
    const float32x4_t t1r = vaddq_f32(amcr, bmdi), t1i = vsubq_f32(amci, bmdr);
    const float32x4_t t2r = vsubq_f32(apcr, bpdr), t2i = vsubq_f32(apci, bpdi);
    const float32x4_t t3r = vsubq_f32(amcr, bmdi), t3i = vaddq_f32(amci, bmdr);
    R4Out o;
    o.y0r = vaddq_f32(apcr, bpdr);
    o.y0i = vaddq_f32(apci, bpdi);
    o.y1r = cmul_re(w[0], w[1], t1r, t1i);
    o.y1i = cmul_im(w[0], w[1], t1r, t1i);
    o.y2r = cmul_re(w[2], w[3], t2r, t2i);
    o.y2i = cmul_im(w[2], w[3], t2r, t2i);
    o.y3r = cmul_re(w[4], w[5], t3r, t3i);
    o.y3i = cmul_im(w[4], w[5], t3r, t3i);
    return o;
}

// Lanes [v3, v2, v1, v0] of the 4 floats starting at p.
BOLT_FORCE_INLINE float32x4_t load_reversed(const float* p) noexcept {
    const float32x4_t v = vrev64q_f32(vld1q_f32(p));
    return vextq_f32(v, v, 2);
}

}  // namespace neon_detail

template <>
struct FftStageOps<IsaNeon> {
    using Scalar = FftStageOps<IsaScalar>;

    static void r4_first(uint32_t m, const float* BOLT_RESTRICT tw,
                         const float* BOLT_RESTRICT xr, const float* BOLT_RESTRICT xi,
                         float* BOLT_RESTRICT yr, float* BOLT_RESTRICT yi) noexcept {
        assert(m >= 4u && (m & 3u) == 0u);
        assert(tw != nullptr);
        for (uint32_t p = 0; p < m; p += 4u) {
            float32x4_t w[6];
            for (uint32_t k = 0; k < 6u; ++k) w[k] = vld1q_f32(tw + k * m + p);
            const neon_detail::R4Out o = neon_detail::r4_butterfly(
                vld1q_f32(xr + p), vld1q_f32(xi + p), vld1q_f32(xr + p + m),
                vld1q_f32(xi + p + m), vld1q_f32(xr + p + 2u * m), vld1q_f32(xi + p + 2u * m),
                vld1q_f32(xr + p + 3u * m), vld1q_f32(xi + p + 3u * m), w);
            float32x4x4_t r, i;
            r.val[0] = o.y0r; r.val[1] = o.y1r; r.val[2] = o.y2r; r.val[3] = o.y3r;
            i.val[0] = o.y0i; i.val[1] = o.y1i; i.val[2] = o.y2i; i.val[3] = o.y3i;
            vst4q_f32(yr + 4u * p, r);
            vst4q_f32(yi + 4u * p, i);
        }
    }

    static void r4_strided(uint32_t m, uint32_t s, const float* BOLT_RESTRICT tw,
                           const float* BOLT_RESTRICT xr, const float* BOLT_RESTRICT xi,
                           float* BOLT_RESTRICT yr, float* BOLT_RESTRICT yi) noexcept {
        assert(s >= 4u && (s & 3u) == 0u);
        assert(tw != nullptr);
        const uint32_t sm = s * m;
        for (uint32_t p = 0; p < m; ++p) {
            float32x4_t w[6];
            for (uint32_t k = 0; k < 6u; ++k) w[k] = vdupq_n_f32(tw[k * m + p]);
            const float* ar = xr + s * p;
            const float* ai = xi + s * p;
            float* orr = yr + s * 4u * p;
            float* oi = yi + s * 4u * p;
            for (uint32_t q = 0; q < s; q += 4u) {
                const neon_detail::R4Out o = neon_detail::r4_butterfly(
                    vld1q_f32(ar + q), vld1q_f32(ai + q), vld1q_f32(ar + q + sm),
                    vld1q_f32(ai + q + sm), vld1q_f32(ar + q + 2u * sm),
                    vld1q_f32(ai + q + 2u * sm), vld1q_f32(ar + q + 3u * sm),
                    vld1q_f32(ai + q + 3u * sm), w);
                vst1q_f32(orr + q, o.y0r);          vst1q_f32(oi + q, o.y0i);
                vst1q_f32(orr + q + s, o.y1r);      vst1q_f32(oi + q + s, o.y1i);
                vst1q_f32(orr + q + 2u * s, o.y2r); vst1q_f32(oi + q + 2u * s, o.y2i);
                vst1q_f32(orr + q + 3u * s, o.y3r); vst1q_f32(oi + q + 3u * s, o.y3i);
            }
        }
    }

    static void r4_pass(uint32_t n, uint32_t s, const float* BOLT_RESTRICT tw,
                        const float* BOLT_RESTRICT xr, const float* BOLT_RESTRICT xi,
                        float* BOLT_RESTRICT yr, float* BOLT_RESTRICT yi) noexcept {
        assert(n >= 4u && (n & (n - 1u)) == 0u);
        assert(s >= 1u);
        const uint32_t m = n / 4u;
        if (s == 1u && m >= 4u) {
            r4_first(m, tw, xr, xi, yr, yi);
        } else if (s >= 4u) {
            r4_strided(m, s, tw, xr, xi, yr, yi);
        } else {
            Scalar::r4_pass(n, s, tw, xr, xi, yr, yi);
        }
    }

    static void r2_last(uint32_t s, const float* BOLT_RESTRICT xr,
                        const float* BOLT_RESTRICT xi, float* BOLT_RESTRICT yr,
                        float* BOLT_RESTRICT yi) noexcept {
        assert(s >= 1u);
        assert(xr != nullptr && yr != nullptr);
        if ((s & 3u) != 0u) {
            Scalar::r2_last(s, xr, xi, yr, yi);
            return;
        }
        for (uint32_t q = 0; q < s; q += 4u) {
            const float32x4_t ar = vld1q_f32(xr + q), ai = vld1q_f32(xi + q);
            const float32x4_t br = vld1q_f32(xr + q + s), bi = vld1q_f32(xi + q + s);
            vst1q_f32(yr + q, vaddq_f32(ar, br));
            vst1q_f32(yi + q, vaddq_f32(ai, bi));
            vst1q_f32(yr + q + s, vsubq_f32(ar, br));
            vst1q_f32(yi + q + s, vsubq_f32(ai, bi));
        }
    }

    static void scale(uint32_t n, float k, float* BOLT_RESTRICT re,
                      float* BOLT_RESTRICT im) noexcept {
        assert(re != nullptr && im != nullptr);
        assert((n & 3u) == 0u);
        const float32x4_t kv = vdupq_n_f32(k);
        for (uint32_t i = 0; i < n; i += 4u) {
            vst1q_f32(re + i, vmulq_f32(vld1q_f32(re + i), kv));
            vst1q_f32(im + i, vmulq_f32(vld1q_f32(im + i), kv));
        }
    }

    static void deinterleave(uint32_t half, const float* BOLT_RESTRICT x,
                             float* BOLT_RESTRICT re, float* BOLT_RESTRICT im) noexcept {
        assert(x != nullptr && re != nullptr && im != nullptr);
        assert((half & 3u) == 0u);
        for (uint32_t i = 0; i < half; i += 4u) {
            const float32x4x2_t v = vld2q_f32(x + 2u * i);
            vst1q_f32(re + i, v.val[0]);
            vst1q_f32(im + i, v.val[1]);
        }
    }

    static void interleave_scaled(uint32_t half, float k, const float* BOLT_RESTRICT re,
                                  const float* BOLT_RESTRICT im,
                                  float* BOLT_RESTRICT x) noexcept {
        assert(x != nullptr && re != nullptr && im != nullptr);
        assert((half & 3u) == 0u);
        const float32x4_t kv = vdupq_n_f32(k);
        for (uint32_t i = 0; i < half; i += 4u) {
            float32x4x2_t v;
            v.val[0] = vmulq_f32(vld1q_f32(re + i), kv);
            v.val[1] = vmulq_f32(vld1q_f32(im + i), kv);
            vst2q_f32(x + 2u * i, v);
        }
    }

    static void rfft_post(uint32_t m, uint32_t k0, uint32_t k1,
                          const float* BOLT_RESTRICT zr, const float* BOLT_RESTRICT zi,
                          const float* BOLT_RESTRICT wr, const float* BOLT_RESTRICT wi,
                          float* BOLT_RESTRICT xr, float* BOLT_RESTRICT xi) noexcept {
        assert(k0 >= 1u && k1 <= m);
        assert(zr != nullptr && xr != nullptr);
        const float32x4_t half = vdupq_n_f32(0.5f);
        uint32_t k = k0;
        for (; k + 4u <= k1; k += 4u) {
            const float32x4_t ar = vld1q_f32(zr + k), ai = vld1q_f32(zi + k);
            const float32x4_t br = neon_detail::load_reversed(zr + (m - k - 3u));
            const float32x4_t bi = vnegq_f32(neon_detail::load_reversed(zi + (m - k - 3u)));
            const float32x4_t er = vmulq_f32(half, vaddq_f32(ar, br));
            const float32x4_t ei = vmulq_f32(half, vaddq_f32(ai, bi));
            const float32x4_t our = vmulq_f32(half, vsubq_f32(ai, bi));
            const float32x4_t oui = vmulq_f32(half, vsubq_f32(br, ar));
            const float32x4_t w_r = vld1q_f32(wr + k), w_i = vld1q_f32(wi + k);
            vst1q_f32(xr + k, vaddq_f32(er, neon_detail::cmul_re(w_r, w_i, our, oui)));
            vst1q_f32(xi + k, vaddq_f32(ei, neon_detail::cmul_im(w_r, w_i, our, oui)));
        }
        if (k < k1) Scalar::rfft_post(m, k, k1, zr, zi, wr, wi, xr, xi);
    }

    static void rfft_pre(uint32_t m, uint32_t k0, uint32_t k1,
                         const float* BOLT_RESTRICT xr, const float* BOLT_RESTRICT xi,
                         const float* BOLT_RESTRICT wr, const float* BOLT_RESTRICT wi,
                         float* BOLT_RESTRICT zr, float* BOLT_RESTRICT zi) noexcept {
        assert(k1 <= m && k0 <= k1);
        assert(xr != nullptr && zr != nullptr);
        const float32x4_t half = vdupq_n_f32(0.5f);
        uint32_t k = k0;
        for (; k + 4u <= k1; k += 4u) {
            const float32x4_t ar = vld1q_f32(xr + k), ai = vld1q_f32(xi + k);
            const float32x4_t br = neon_detail::load_reversed(xr + (m - k - 3u));
            const float32x4_t bi = vnegq_f32(neon_detail::load_reversed(xi + (m - k - 3u)));
            const float32x4_t er = vmulq_f32(half, vaddq_f32(ar, br));
            const float32x4_t ei = vmulq_f32(half, vaddq_f32(ai, bi));
            const float32x4_t dr = vmulq_f32(half, vsubq_f32(ar, br));
            const float32x4_t di = vmulq_f32(half, vsubq_f32(ai, bi));
            const float32x4_t w_r = vld1q_f32(wr + k), w_i = vld1q_f32(wi + k);
            const float32x4_t our = vfmaq_f32(vmulq_f32(dr, w_r), di, w_i);
            const float32x4_t oui = vfmsq_f32(vmulq_f32(di, w_r), dr, w_i);
            vst1q_f32(zr + k, vsubq_f32(er, oui));
            vst1q_f32(zi + k, vaddq_f32(ei, our));
        }
        if (k < k1) Scalar::rfft_pre(m, k, k1, xr, xi, wr, wi, zr, zi);
    }
};

}  // namespace dsp
}  // namespace bolt

#endif  // BOLT_DSP_HAS_NEON
