// bolt/kernels/dsp/crossover.h — 4th-order Linkwitz-Riley band split (MAXX-63).
//
// Each side is two cascaded Butterworth SVF sections at the same cutoff, so both sides are -6 dB
// at fc and stay in phase: low + high is a 2nd-order allpass (flat magnitude, no notch at fc). A
// band that skips a crossover (the low band of a 3-way split skips the upper one) must go through
// that crossover's allpass, `ap`, to stay in phase with the others; then the sum is flat too.
//
//   3-way split at f1 < f2:   Lr4 a, b; SvfCell ph;
//     a.split(x, f1.lp, f1.hp, lo, rest);
//     b.split(rest, f2.lp, f2.hp, mid, hi);
//     lo = ph.tick(lo, f2.ap);            // lo + mid + hi is allpass
//
// Per sample: 4 SVF ticks, no allocation, no branch. Coefficients may change between samples (the
// TPT state stays meaningful); each lr4_coefs() call costs a few tan().

#pragma once

#include "bolt/kernels/dsp/svf.h"

#include <cassert>
#include <cstdint>

namespace bolt {
namespace dsp {

inline constexpr float kButterworthQ = 0.70710678f;

struct Lr4Coefs {
    SvfCoefs lp, hp, ap;
};

// The allpass an LR4 crossover at fc sums to.
inline SvfCoefs lr4_allpass_coefs(float fc, float sr) noexcept {
    return svf_coefs(SvfMode::AllPass, fc, sr, kButterworthQ);
}

inline Lr4Coefs lr4_coefs(float fc, float sr) noexcept {
    assert(fc > 0.0f && sr > 0.0f);
    Lr4Coefs c;
    c.lp = svf_coefs(SvfMode::LowPass, fc, sr, kButterworthQ);
    c.hp = svf_coefs(SvfMode::HighPass, fc, sr, kButterworthQ);
    c.ap = lr4_allpass_coefs(fc, sr);
    assert(c.lp.a1 > 0.0f && c.lp.a1 < 1.0f);
    return c;
}

// State of one channel through one crossover.
struct Lr4 {
    SvfCell lp1, lp2, hp1, hp2;

    BOLT_FORCE_INLINE void split(float x, const SvfCoefs& lp, const SvfCoefs& hp, float& low,
                                 float& high) noexcept {
        low = lp2.tick(lp1.tick(x, lp), lp);
        high = hp2.tick(hp1.tick(x, hp), hp);
    }
    void reset() noexcept { *this = Lr4{}; }
};

// Block form at fixed coefficients. `low` or `high` may alias `in`, not each other. Same bits as
// n calls of split(), for any division into blocks.
inline void lr4_split_block(Lr4* s, const Lr4Coefs& c, const float* in, float* low, float* high,
                            uint32_t n) noexcept {
    assert(s != nullptr);
    assert((in != nullptr && low != nullptr && high != nullptr && low != high) || n == 0u);
    for (uint32_t i = 0; i < n; ++i) {
        float lo = 0.0f, hi = 0.0f;
        s->split(in[i], c.lp, c.hp, lo, hi);
        low[i] = lo;
        high[i] = hi;
    }
}

}  // namespace dsp
}  // namespace bolt
