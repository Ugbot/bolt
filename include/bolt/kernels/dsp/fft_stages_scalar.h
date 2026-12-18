// bolt/kernels/dsp/fft_stages_scalar.h — portable FFT pass kernels (MAXX-5).
//
// The reference path. Every other ISA (fft_stages_neon.h) must agree with it
// within the tolerance in tests/test_bolt_dsp.cpp. All data is split complex
// (separate re[] / im[] arrays).
//
// Stockham autosort formulation (OTFFT shape): a pass over a sub-transform of
// length n with stride s reads x[q + s*(p + k*m)] and writes
// y[q + s*(radix*p + k)], m = n / radix. No bit-reversal pass is needed.

#pragma once

#include "bolt/bolt_port.h"
#include "bolt/kernels/dsp/dsp_isa.h"

#include <cassert>
#include <cstdint>

namespace bolt {
namespace dsp {

template <class Isa>
struct FftStageOps;

template <>
struct FftStageOps<IsaScalar> {
    // One radix-4 pass. tw holds 6*m floats: w1re, w1im, w2re, w2im, w3re,
    // w3im (each m long), w_k[p] = exp(-2*pi*i*k*p/n).
    static void r4_pass(uint32_t n, uint32_t s, const float* BOLT_RESTRICT tw,
                        const float* BOLT_RESTRICT xr, const float* BOLT_RESTRICT xi,
                        float* BOLT_RESTRICT yr, float* BOLT_RESTRICT yi) noexcept {
        assert(n >= 4u && (n & (n - 1u)) == 0u);
        assert(s >= 1u && tw != nullptr);
        const uint32_t m = n / 4u;
        const uint32_t sm = s * m;
        for (uint32_t p = 0; p < m; ++p) {
            const float w1r = tw[p], w1i = tw[m + p];
            const float w2r = tw[2u * m + p], w2i = tw[3u * m + p];
            const float w3r = tw[4u * m + p], w3i = tw[5u * m + p];
            const uint32_t ib = s * p;
            const uint32_t ob = s * 4u * p;
            for (uint32_t q = 0; q < s; ++q) {
                const uint32_t a = ib + q;
                const float ar = xr[a], ai = xi[a];
                const float br = xr[a + sm], bi = xi[a + sm];
                const float cr = xr[a + 2u * sm], ci = xi[a + 2u * sm];
                const float dr = xr[a + 3u * sm], di = xi[a + 3u * sm];
                const float apcr = ar + cr, apci = ai + ci;
                const float amcr = ar - cr, amci = ai - ci;
                const float bpdr = br + dr, bpdi = bi + di;
                const float bmdr = br - dr, bmdi = bi - di;
                // t1 = (a-c) - j(b-d), t3 = (a-c) + j(b-d)
                const float t1r = amcr + bmdi, t1i = amci - bmdr;
                const float t2r = apcr - bpdr, t2i = apci - bpdi;
                const float t3r = amcr - bmdi, t3i = amci + bmdr;
                const uint32_t o = ob + q;
                yr[o] = apcr + bpdr;
                yi[o] = apci + bpdi;
                yr[o + s] = w1r * t1r - w1i * t1i;
                yi[o + s] = w1r * t1i + w1i * t1r;
                yr[o + 2u * s] = w2r * t2r - w2i * t2i;
                yi[o + 2u * s] = w2r * t2i + w2i * t2r;
                yr[o + 3u * s] = w3r * t3r - w3i * t3i;
                yi[o + 3u * s] = w3r * t3i + w3i * t3r;
            }
        }
    }

    // Final radix-2 pass (sub-transform length 2, stride s = N/2): the only
    // twiddle is 1.
    static void r2_last(uint32_t s,
                        const float* BOLT_RESTRICT xr, const float* BOLT_RESTRICT xi,
                        float* BOLT_RESTRICT yr, float* BOLT_RESTRICT yi) noexcept {
        assert(s >= 1u);
        assert(xr != nullptr && yr != nullptr);
        for (uint32_t q = 0; q < s; ++q) {
            const float ar = xr[q], ai = xi[q];
            const float br = xr[q + s], bi = xi[q + s];
            yr[q] = ar + br;
            yi[q] = ai + bi;
            yr[q + s] = ar - br;
            yi[q + s] = ai - bi;
        }
    }

    static void scale(uint32_t n, float k, float* BOLT_RESTRICT re,
                      float* BOLT_RESTRICT im) noexcept {
        assert(re != nullptr && im != nullptr);
        assert(n > 0u);
        for (uint32_t i = 0; i < n; ++i) {
            re[i] *= k;
            im[i] *= k;
        }
    }

    // re[i] = x[2i], im[i] = x[2i+1] for i < half.
    static void deinterleave(uint32_t half, const float* BOLT_RESTRICT x,
                             float* BOLT_RESTRICT re, float* BOLT_RESTRICT im) noexcept {
        assert(x != nullptr && re != nullptr && im != nullptr);
        assert(half > 0u);
        for (uint32_t i = 0; i < half; ++i) {
            re[i] = x[2u * i];
            im[i] = x[2u * i + 1u];
        }
    }

    // x[2i] = k*re[i], x[2i+1] = k*im[i].
    static void interleave_scaled(uint32_t half, float k, const float* BOLT_RESTRICT re,
                                  const float* BOLT_RESTRICT im,
                                  float* BOLT_RESTRICT x) noexcept {
        assert(x != nullptr && re != nullptr && im != nullptr);
        assert(half > 0u);
        for (uint32_t i = 0; i < half; ++i) {
            x[2u * i] = k * re[i];
            x[2u * i + 1u] = k * im[i];
        }
    }

    // Real-FFT split step, bins k in [k0, k1) with 1 <= k0, k1 <= M:
    //   A = Z[k], B = conj(Z[M-k]), E = (A+B)/2, O = -j(A-B)/2,
    //   X[k] = E + W^k O,  W = exp(-2*pi*i/N), N = 2M.
    static void rfft_post(uint32_t m, uint32_t k0, uint32_t k1,
                          const float* BOLT_RESTRICT zr, const float* BOLT_RESTRICT zi,
                          const float* BOLT_RESTRICT wr, const float* BOLT_RESTRICT wi,
                          float* BOLT_RESTRICT xr, float* BOLT_RESTRICT xi) noexcept {
        assert(k0 >= 1u && k1 <= m);
        assert(zr != nullptr && xr != nullptr);
        for (uint32_t k = k0; k < k1; ++k) {
            const float ar = zr[k], ai = zi[k];
            const float br = zr[m - k], bi = -zi[m - k];
            const float er = 0.5f * (ar + br), ei = 0.5f * (ai + bi);
            const float our = 0.5f * (ai - bi), oui = -0.5f * (ar - br);
            xr[k] = er + (wr[k] * our - wi[k] * oui);
            xi[k] = ei + (wr[k] * oui + wi[k] * our);
        }
    }

    // Inverse of rfft_post for k in [k0, k1), 0 <= k0, k1 <= M:
    //   A = X[k], B = conj(X[M-k]), E = (A+B)/2, O = (A-B) conj(W^k) / 2,
    //   Z[k] = E + jO.
    static void rfft_pre(uint32_t m, uint32_t k0, uint32_t k1,
                         const float* BOLT_RESTRICT xr, const float* BOLT_RESTRICT xi,
                         const float* BOLT_RESTRICT wr, const float* BOLT_RESTRICT wi,
                         float* BOLT_RESTRICT zr, float* BOLT_RESTRICT zi) noexcept {
        assert(k1 <= m && k0 <= k1);
        assert(xr != nullptr && zr != nullptr);
        for (uint32_t k = k0; k < k1; ++k) {
            const float ar = xr[k], ai = xi[k];
            const float br = xr[m - k], bi = -xi[m - k];
            const float er = 0.5f * (ar + br), ei = 0.5f * (ai + bi);
            const float dr = 0.5f * (ar - br), di = 0.5f * (ai - bi);
            // O = D * conj(W) = (dr*wr + di*wi, di*wr - dr*wi)
            const float our = dr * wr[k] + di * wi[k];
            const float oui = di * wr[k] - dr * wi[k];
            zr[k] = er - oui;
            zi[k] = ei + our;
        }
    }
};

}  // namespace dsp
}  // namespace bolt
