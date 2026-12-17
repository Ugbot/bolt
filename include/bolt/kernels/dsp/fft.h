// bolt/kernels/dsp/fft.h — Bolt's own FFT: complex and real-input, float32,
// power-of-two sizes (MAXX-5, music-maxxing decision D4).
//
// Shape (fintech Tier 2 precedent, docs/research/gestalt-kernel-adapter.md):
// a POD plan is built ONCE from a bolt::Arena (twiddle tables + two work
// buffers); fft_forward / fft_inverse / rfft_forward / rfft_inverse never
// allocate, lock, log or make a syscall, and take no data-dependent branch.
//
// Algorithm: Stockham autosort, radix-4 passes plus one radix-2 pass when
// log2(N) is odd. No bit-reversal permutation. Twiddles are computed in
// double with Bolt's fdlibm (bolt_fdlibm_trig.h) and rounded to float, so
// the tables, and therefore results, are identical on every platform for a
// given ISA path. Kernels per ISA live in fft_stages_{scalar,neon}.h; the
// ISA is chosen at compile time (dsp_isa.h).
//
// Data layout: split complex. A complex signal is two float arrays re[N],
// im[N]. A real FFT of N samples produces N/2 + 1 bins in out_re / out_im
// (im[0] = im[N/2] = 0); rfft_inverse takes the same N/2 + 1 bins.
//
// SCALING CONVENTION
//   forward:  X[k] = sum_n x[n] * exp(-2*pi*i*k*n / N)          (unscaled)
//   inverse:  x[n] = (1/N) * sum_k X[k] * exp(+2*pi*i*k*n / N)   (scaled 1/N)
// so fft_inverse(fft_forward(x)) == x (to rounding), and Parseval reads
// sum |x|^2 == (1/N) sum |X|^2. The real FFT follows the same convention
// with N = number of real samples.
//
// Threading: a plan owns its work buffers, so one plan serves one thread at
// a time (it is per-voice / per-worker state, like every Tier 2 kernel).
// In-place calls (in == out) are allowed.

#pragma once

#include "bolt/bolt_arena.h"
#include "bolt/bolt_port.h"
#include "bolt/kernels/bolt_fdlibm_trig.h"
#include "bolt/kernels/dsp/dsp_isa.h"
#include "bolt/kernels/dsp/dsp_limits.h"
#include "bolt/kernels/dsp/fft_stages_neon.h"
#include "bolt/kernels/dsp/fft_stages_scalar.h"

#include <cassert>
#include <cstdint>

namespace bolt {
namespace dsp {

struct FftPass {
    uint32_t n;          // sub-transform length handled by this pass
    uint32_t s;          // stride (product of the radices before this pass)
    uint32_t radix;      // 4 or 2
    uint32_t tw_offset;  // float offset into FftPlan::twiddles (radix 4 only)
};

struct FftPlan {
    uint32_t n;
    uint32_t log2n;
    uint32_t num_passes;
    uint32_t reserved;
    FftPass  passes[kFftMaxStages];
    float*   twiddles;    // 6 * n/4 floats per radix-4 pass
    float*   work_re[2];  // ping-pong buffers, n floats each
    float*   work_im[2];
};

struct RealFftPlan {
    uint32_t n;      // real samples
    uint32_t m;      // n / 2 = inner complex size
    FftPlan* inner;  // complex plan of size m
    float*   wr;     // cos(2*pi*k/n),  k < m
    float*   wi;     // -sin(2*pi*k/n), k < m
    float*   zr;     // scratch, m floats
    float*   zi;
};

namespace fft_detail {

inline constexpr double kTwoPi = 6.283185307179586476925286766559;

inline bool is_pow2(uint32_t n) noexcept { return n != 0u && (n & (n - 1u)) == 0u; }

inline uint32_t log2_u32(uint32_t n) noexcept {
    uint32_t l = 0;
    while ((1u << l) < n) ++l;
    return l;
}

// w = exp(-2*pi*i*j/n), rounded to float. Deterministic (fdlibm).
inline void twiddle(uint64_t j, uint32_t n, float* re, float* im) noexcept {
    const double a = kTwoPi * static_cast<double>(j % n) / static_cast<double>(n);
    *re = static_cast<float>(::bolt::kernels::fdlibm::Cos::compute(a));
    *im = static_cast<float>(-::bolt::kernels::fdlibm::Sin::compute(a));
}

inline float* alloc_floats(::bolt::Arena* arena, uint32_t count) noexcept {
    return static_cast<float*>(arena->allocate(sizeof(float) * count, 64));
}

// Fill the pass list and return the twiddle-table size in floats.
inline uint32_t build_passes(FftPlan* plan) noexcept {
    uint32_t len = plan->n, s = 1u, np = 0u, tw = 0u;
    while (len >= 4u) {
        plan->passes[np++] = FftPass{len, s, 4u, tw};
        tw += 6u * (len / 4u);
        len /= 4u;
        s *= 4u;
    }
    if (len == 2u) plan->passes[np++] = FftPass{2u, s, 2u, 0u};
    plan->num_passes = np;
    assert(np >= 2u && np <= kFftMaxStages);
    return tw;
}

inline void fill_twiddles(FftPlan* plan) noexcept {
    for (uint32_t i = 0; i < plan->num_passes; ++i) {
        const FftPass& ps = plan->passes[i];
        if (ps.radix != 4u) continue;
        const uint32_t m = ps.n / 4u;
        float* t = plan->twiddles + ps.tw_offset;
        for (uint32_t k = 1; k <= 3u; ++k) {
            for (uint32_t p = 0; p < m; ++p) {
                twiddle(static_cast<uint64_t>(k) * p, ps.n, &t[(2u * k - 2u) * m + p],
                        &t[(2u * k - 1u) * m + p]);
            }
        }
    }
}

// Unscaled forward transform through every pass. Pass 0 reads `in`, the
// last pass writes `out`, intermediates ping-pong between the plan's work
// buffers (so in == out is safe: num_passes >= 2).
template <class Isa>
inline void fft_core(FftPlan* plan, const float* in_re, const float* in_im, float* out_re,
                     float* out_im) noexcept {
    using Ops = FftStageOps<Isa>;
    assert(plan != nullptr && plan->num_passes >= 2u);
    assert(in_re != nullptr && in_im != nullptr && out_re != nullptr && out_im != nullptr);
    const float* sr = in_re;
    const float* si = in_im;
    const uint32_t np = plan->num_passes;
    for (uint32_t i = 0; i < np; ++i) {
        const FftPass& ps = plan->passes[i];
        const bool last = (i + 1u == np);
        float* dr = last ? out_re : plan->work_re[i & 1u];
        float* di = last ? out_im : plan->work_im[i & 1u];
        if (ps.radix == 4u) {
            Ops::r4_pass(ps.n, ps.s, plan->twiddles + ps.tw_offset, sr, si, dr, di);
        } else {
            Ops::r2_last(ps.s, sr, si, dr, di);
        }
        sr = dr;
        si = di;
    }
}

}  // namespace fft_detail

// Build a complex FFT plan of size n (power of two, 2^kFftMinLog2 ..
// 2^kFftMaxLog2) from `arena`. Returns nullptr on a bad size or OOM. Call
// at build time, never on the audio thread. Footprint ~6n floats + header.
inline FftPlan* make_fft_plan(::bolt::Arena* arena, uint32_t n) noexcept {
    assert(arena != nullptr);
    if (!fft_detail::is_pow2(n)) return nullptr;
    const uint32_t l = fft_detail::log2_u32(n);
    if (l < kFftMinLog2 || l > kFftMaxLog2) return nullptr;
    FftPlan* plan = arena->allocate_array<FftPlan>(1);
    if (plan == nullptr) return nullptr;
    *plan = FftPlan{};
    plan->n = n;
    plan->log2n = l;
    const uint32_t tw = fft_detail::build_passes(plan);
    plan->twiddles = fft_detail::alloc_floats(arena, tw == 0u ? 1u : tw);
    for (uint32_t b = 0; b < 2u; ++b) {
        plan->work_re[b] = fft_detail::alloc_floats(arena, n);
        plan->work_im[b] = fft_detail::alloc_floats(arena, n);
        if (plan->work_re[b] == nullptr || plan->work_im[b] == nullptr) return nullptr;
    }
    if (plan->twiddles == nullptr) return nullptr;
    fft_detail::fill_twiddles(plan);
    assert(plan->num_passes >= 2u);
    return plan;
}

// Real-input plan for n real samples (power of two, 16 .. 65536).
inline RealFftPlan* make_real_fft_plan(::bolt::Arena* arena, uint32_t n) noexcept {
    assert(arena != nullptr);
    if (!fft_detail::is_pow2(n)) return nullptr;
    const uint32_t l = fft_detail::log2_u32(n);
    if (l < kRealFftMinLog2 || l > kRealFftMaxLog2) return nullptr;
    RealFftPlan* rp = arena->allocate_array<RealFftPlan>(1);
    if (rp == nullptr) return nullptr;
    rp->n = n;
    rp->m = n / 2u;
    rp->inner = make_fft_plan(arena, rp->m);
    rp->wr = fft_detail::alloc_floats(arena, rp->m);
    rp->wi = fft_detail::alloc_floats(arena, rp->m);
    rp->zr = fft_detail::alloc_floats(arena, rp->m);
    rp->zi = fft_detail::alloc_floats(arena, rp->m);
    if (rp->inner == nullptr || rp->wr == nullptr || rp->wi == nullptr || rp->zr == nullptr ||
        rp->zi == nullptr) {
        return nullptr;
    }
    for (uint32_t k = 0; k < rp->m; ++k) fft_detail::twiddle(k, n, &rp->wr[k], &rp->wi[k]);
    assert(rp->inner->n == rp->m);
    return rp;
}

// ---- complex ---------------------------------------------------------------

template <class Isa>
inline void fft_forward_isa(FftPlan* plan, const float* in_re, const float* in_im,
                            float* out_re, float* out_im) noexcept {
    assert(plan != nullptr);
    assert(in_re != nullptr && out_re != nullptr);
    fft_detail::fft_core<Isa>(plan, in_re, in_im, out_re, out_im);
}

// Inverse via the swap identity: IDFT(z) = swap(DFT(swap(z))) / N, where
// swap exchanges re and im. Free in split-complex layout.
template <class Isa>
inline void fft_inverse_isa(FftPlan* plan, const float* in_re, const float* in_im,
                            float* out_re, float* out_im) noexcept {
    assert(plan != nullptr);
    assert(in_re != nullptr && out_re != nullptr);
    fft_detail::fft_core<Isa>(plan, in_im, in_re, out_im, out_re);
    FftStageOps<Isa>::scale(plan->n, 1.0f / static_cast<float>(plan->n), out_re, out_im);
}

inline void fft_forward(FftPlan* plan, const float* in_re, const float* in_im, float* out_re,
                        float* out_im) noexcept {
    fft_forward_isa<DefaultIsa>(plan, in_re, in_im, out_re, out_im);
}

inline void fft_inverse(FftPlan* plan, const float* in_re, const float* in_im, float* out_re,
                        float* out_im) noexcept {
    fft_inverse_isa<DefaultIsa>(plan, in_re, in_im, out_re, out_im);
}

// ---- real input ------------------------------------------------------------

// x[n] -> out_re[n/2 + 1], out_im[n/2 + 1]. x may not alias the outputs.
template <class Isa>
inline void rfft_forward_isa(RealFftPlan* rp, const float* x, float* out_re,
                             float* out_im) noexcept {
    using Ops = FftStageOps<Isa>;
    assert(rp != nullptr && x != nullptr);
    assert(out_re != nullptr && out_im != nullptr);
    const uint32_t m = rp->m;
    Ops::deinterleave(m, x, rp->zr, rp->zi);
    fft_detail::fft_core<Isa>(rp->inner, rp->zr, rp->zi, rp->zr, rp->zi);
    out_re[0] = rp->zr[0] + rp->zi[0];
    out_im[0] = 0.0f;
    out_re[m] = rp->zr[0] - rp->zi[0];
    out_im[m] = 0.0f;
    Ops::rfft_post(m, 1u, m, rp->zr, rp->zi, rp->wr, rp->wi, out_re, out_im);
}

// in_re[n/2 + 1], in_im[n/2 + 1] -> x[n], scaled 1/n. The input spectrum
// is treated as Hermitian (im[0] and im[n/2] are ignored in effect).
template <class Isa>
inline void rfft_inverse_isa(RealFftPlan* rp, const float* in_re, const float* in_im,
                             float* x) noexcept {
    using Ops = FftStageOps<Isa>;
    assert(rp != nullptr && x != nullptr);
    assert(in_re != nullptr && in_im != nullptr);
    const uint32_t m = rp->m;
    Ops::rfft_pre(m, 0u, m, in_re, in_im, rp->wr, rp->wi, rp->zr, rp->zi);
    fft_detail::fft_core<Isa>(rp->inner, rp->zi, rp->zr, rp->zi, rp->zr);
    Ops::interleave_scaled(m, 1.0f / static_cast<float>(m), rp->zr, rp->zi, x);
}

inline void rfft_forward(RealFftPlan* rp, const float* x, float* out_re, float* out_im) noexcept {
    rfft_forward_isa<DefaultIsa>(rp, x, out_re, out_im);
}

inline void rfft_inverse(RealFftPlan* rp, const float* in_re, const float* in_im,
                         float* x) noexcept {
    rfft_inverse_isa<DefaultIsa>(rp, in_re, in_im, x);
}

}  // namespace dsp
}  // namespace bolt
