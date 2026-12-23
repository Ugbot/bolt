// bolt/kernels/dsp/cepstral_envelope.h — spectral envelope by the true-envelope method (MAXX-63).
//
// The low part of the real cepstrum (inverse FFT of the log magnitude spectrum) is a smooth version
// of that spectrum. Taken once it runs through the middle of the harmonics; an envelope should ride
// on top of them. The true envelope (Imai and Abe 1979; Roebel and Rodet, DAFx 2005) repeats:
//   A   = max(A, V)        fill the valleys between harmonics up to the current estimate
//   V   = lifter(A, order) smooth again
// until no bin of A sticks out of V by more than the tolerance (2 dB). Bins below the first harmonic
// start at its level. Written from the papers.
//
// order = cepstral bins kept = the finest detail of the envelope. sample_rate / (2 f0) is the most
// the harmonics can support: cepstral_order(). Uses the shared RealFftPlan (fft.h); one plan per
// thread. No allocation after make_cepstral_plan.

#pragma once

#include "bolt/bolt_arena.h"
#include "bolt/kernels/bolt_fdlibm_explog.h"
#include "bolt/kernels/dsp/dsp_limits.h"
#include "bolt/kernels/dsp/fft.h"

#include <cassert>
#include <cstdint>

namespace bolt {
namespace dsp {

inline constexpr float kCepstralToleranceLn = 0.23025851f;  // 2 dB in natural-log magnitude
inline constexpr float kCepstralFloor = 1e-10f;             // -200 dB: log of an empty bin

struct CepstralPlan {
    uint32_t n_fft;
    uint32_t bins;       // n_fft / 2 + 1
    RealFftPlan* fft;    // borrowed or built; its scratch is used during a call
    float* log_mag;      // bins: A
    float* smooth;       // bins: V
    float* zero;         // bins, all zero: imaginary input
    float* imag;         // bins: discarded imaginary output
    float* cepstrum;     // n_fft
};

// `fft` may be shared with the caller's STFT (same thread); nullptr builds one of size n_fft.
inline CepstralPlan* make_cepstral_plan(::bolt::Arena* arena, uint32_t n_fft,
                                        RealFftPlan* fft = nullptr) noexcept {
    assert(arena != nullptr);
    if (fft != nullptr && fft->n != n_fft) return nullptr;
    if (fft == nullptr) fft = make_real_fft_plan(arena, n_fft);
    if (fft == nullptr) return nullptr;
    CepstralPlan* p = arena->allocate_array<CepstralPlan>(1);
    if (p == nullptr) return nullptr;
    *p = CepstralPlan{};
    p->n_fft = n_fft;
    p->bins = n_fft / 2u + 1u;
    p->fft = fft;
    p->log_mag = fft_detail::alloc_floats(arena, p->bins);
    p->smooth = fft_detail::alloc_floats(arena, p->bins);
    p->zero = fft_detail::alloc_floats(arena, p->bins);
    p->imag = fft_detail::alloc_floats(arena, p->bins);
    p->cepstrum = fft_detail::alloc_floats(arena, n_fft);
    if (p->log_mag == nullptr || p->smooth == nullptr || p->zero == nullptr || p->imag == nullptr ||
        p->cepstrum == nullptr) {
        return nullptr;
    }
    for (uint32_t b = 0; b < p->bins; ++b) p->zero[b] = 0.0f;
    assert(p->bins >= 2u);
    return p;
}

// Finest order a voice at f0 supports, clamped to [1, n_fft / 2 - 1].
inline uint32_t cepstral_order(const CepstralPlan* p, double sample_rate, double f0) noexcept {
    assert(p != nullptr);
    assert(sample_rate > 0.0 && f0 > 0.0);
    const double o = sample_rate / (2.0 * f0);
    const uint32_t top = p->n_fft / 2u - 1u;
    return o < 1.0 ? 1u : (o > top ? top : static_cast<uint32_t>(o));
}

namespace cepstral_detail {

// smooth = log_mag with only the cepstral bins |q| <= order kept (half weight at the edge).
inline void lifter(CepstralPlan* p, uint32_t order) noexcept {
    assert(order >= 1u && order < p->n_fft / 2u);
    rfft_inverse(p->fft, p->log_mag, p->zero, p->cepstrum);
    for (uint32_t q = order + 1u; q < p->n_fft - order; ++q) p->cepstrum[q] = 0.0f;
    p->cepstrum[order] *= 0.5f;
    p->cepstrum[p->n_fft - order] *= 0.5f;
    rfft_forward(p->fft, p->cepstrum, p->smooth, p->imag);
}

// A voice has nothing below its first harmonic, and the spectrum mirrors at DC, so the smoother
// would span a gap of two harmonics there and overshoot the first ones (7-8 dB measured). Hold the
// level of the strongest bin under 1.5 harmonic spacings (spacing = n_fft / (2 order)) down to DC.
inline void hold_below_first_harmonic(CepstralPlan* p, uint32_t order) noexcept {
    const uint32_t spacing = p->n_fft / (2u * order);
    const uint32_t end = spacing + spacing / 2u < p->bins ? spacing + spacing / 2u : p->bins - 1u;
    uint32_t top = 0u;
    for (uint32_t b = 1; b <= end; ++b) top = p->log_mag[b] > p->log_mag[top] ? b : top;
    for (uint32_t b = 0; b < top; ++b) p->log_mag[b] = p->log_mag[top];
    assert(top < p->bins);
}

}  // namespace cepstral_detail

// Envelope of the magnitude spectrum mag[0..bins) into env[0..bins) (linear magnitude; may alias
// mag). Returns the refinements used; kCepstralMaxIterations means the tolerance was not reached
// and env is the last estimate. Cost: two real FFTs per refinement plus one log and one exp per bin.
inline uint32_t cepstral_envelope(CepstralPlan* p, const float* mag, uint32_t order,
                                  float* env) noexcept {
    assert(p != nullptr && mag != nullptr && env != nullptr);
    assert(order >= 1u && order < p->n_fft / 2u);
    namespace fd = ::bolt::kernels::fdlibm;
    for (uint32_t b = 0; b < p->bins; ++b) {
        const float m = mag[b] > kCepstralFloor ? mag[b] : kCepstralFloor;
        p->log_mag[b] = static_cast<float>(fd::Log::compute(m));
    }
    cepstral_detail::hold_below_first_harmonic(p, order);
    uint32_t it = 0u;
    while (it < kCepstralMaxIterations) {
        cepstral_detail::lifter(p, order);
        ++it;
        float over = 0.0f;
        for (uint32_t b = 0; b < p->bins; ++b) {
            const float d = p->log_mag[b] - p->smooth[b];
            over = d > over ? d : over;
            p->log_mag[b] = d > 0.0f ? p->log_mag[b] : p->smooth[b];
        }
        if (over <= kCepstralToleranceLn) break;
    }
    for (uint32_t b = 0; b < p->bins; ++b) env[b] = static_cast<float>(fd::Exp::compute(p->smooth[b]));
    return it;
}

}  // namespace dsp
}  // namespace bolt
