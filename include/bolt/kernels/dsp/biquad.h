// bolt/kernels/dsp/biquad.h — RBJ-cookbook biquad filters (MAXX-5).
//
// Coefficient design follows Robert Bristow-Johnson's "Audio EQ Cookbook":
// LowPass, HighPass, BandPass (0 dB peak gain), Notch, Peak, LowShelf,
// HighShelf, AllPass. Design is done in double with Bolt's fdlibm (so the
// float coefficients are identical on every platform) and normalised so
// a0 == 1. Shelves use Q directly (alpha = sin(w0) / (2Q)); Q = 1/sqrt(2)
// gives the cookbook's S = 1 slope.
//
// Processing: transposed direct form II in float, one state pair (z1, z2)
// per channel. Tier 2 kernel shape (fintech precedent): BiquadState is POD,
// allocated once from an Arena by make_biquad_state(); biquad_process() and
// biquad_set_coefs() never allocate and may run on the audio thread.
//
// Denormals: state words are flushed to 0 when |z| < 1e-30 at the end of
// every block (see denormal.h for the full policy).
//
// Precision note: float TDF-II is fine for f0 above ~fs/2000. Very low
// cutoffs at high sample rates (f0 < 20 Hz at 96 kHz) lose precision in
// the coefficients; a double-state variant is a follow-up if needed.

#pragma once

#include "bolt/bolt_arena.h"
#include "bolt/bolt_port.h"
#include "bolt/kernels/bolt_fdlibm_explog.h"
#include "bolt/kernels/bolt_fdlibm_trig.h"
#include "bolt/kernels/dsp/denormal.h"
#include "bolt/kernels/dsp/dsp_limits.h"

#include <cassert>
#include <cmath>
#include <cstdint>

namespace bolt {
namespace dsp {

enum class BiquadType : uint8_t {
    LowPass = 0,
    HighPass,
    BandPass,
    Notch,
    Peak,
    LowShelf,
    HighShelf,
    AllPass,
};

// Normalised coefficients: H(z) = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2).
struct BiquadCoefs {
    float b0, b1, b2, a1, a2;
};

struct BiquadState {
    BiquadCoefs c;
    uint32_t    channels;
    uint32_t    reserved;
    float*      z1;  // [channels]
    float*      z2;  // [channels]
};

namespace biquad_detail {

struct Raw {
    double b0, b1, b2, a0, a1, a2;
};

inline Raw design_shelf(bool low, double a, double cw, double alpha) noexcept {
    const double sa = 2.0 * std::sqrt(a) * alpha;  // sqrt is IEEE-exact
    const double ap = a + 1.0, am = a - 1.0;
    const double s = low ? 1.0 : -1.0;  // low: -(A-1)cos in b0; high: +(A-1)cos
    Raw r;
    r.b0 = a * (ap - s * am * cw + sa);
    r.b1 = s * 2.0 * a * (am - s * ap * cw);
    r.b2 = a * (ap - s * am * cw - sa);
    r.a0 = ap + s * am * cw + sa;
    r.a1 = -s * 2.0 * (am + s * ap * cw);
    r.a2 = ap + s * am * cw - sa;
    return r;
}

inline Raw design_raw(BiquadType t, double cw, double alpha, double a) noexcept {
    const double one = 1.0;
    switch (t) {
        case BiquadType::LowPass:
            return Raw{(one - cw) / 2, one - cw, (one - cw) / 2, one + alpha, -2 * cw, one - alpha};
        case BiquadType::HighPass:
            return Raw{(one + cw) / 2, -(one + cw), (one + cw) / 2, one + alpha, -2 * cw, one - alpha};
        case BiquadType::BandPass:
            return Raw{alpha, 0.0, -alpha, one + alpha, -2 * cw, one - alpha};
        case BiquadType::Notch:
            return Raw{one, -2 * cw, one, one + alpha, -2 * cw, one - alpha};
        case BiquadType::AllPass:
            return Raw{one - alpha, -2 * cw, one + alpha, one + alpha, -2 * cw, one - alpha};
        case BiquadType::Peak:
            return Raw{one + alpha * a, -2 * cw, one - alpha * a, one + alpha / a, -2 * cw,
                       one - alpha / a};
        case BiquadType::LowShelf: return design_shelf(true, a, cw, alpha);
        case BiquadType::HighShelf: return design_shelf(false, a, cw, alpha);
    }
    return Raw{1.0, 0.0, 0.0, 1.0, 0.0, 0.0};
}

}  // namespace biquad_detail

// Design a biquad. fs > 0, 0 < f0 < fs/2, q > 0. gain_db is used by Peak and
// the shelves only. Returns false (and leaves *out untouched) on bad input.
// Stateless; allocation-free; safe to call from the audio thread for
// coefficient modulation (cost: one sin, one cos, one exp in double).
inline bool biquad_design(BiquadType type, double fs, double f0, double q, double gain_db,
                          BiquadCoefs* out) noexcept {
    assert(out != nullptr);
    if (!(fs > 0.0) || !(f0 > 0.0) || !(f0 < 0.5 * fs) || !(q > 0.0)) return false;
    namespace fd = ::bolt::kernels::fdlibm;
    const double w0 = 6.283185307179586476925286766559 * f0 / fs;
    const double cw = fd::Cos::compute(w0);
    const double alpha = fd::Sin::compute(w0) / (2.0 * q);
    // A = 10^(gain_db / 40) = exp(gain_db * ln(10) / 40)
    const double a = fd::Exp::compute(gain_db * 0.057564627324851142100449333);
    const biquad_detail::Raw r = biquad_detail::design_raw(type, cw, alpha, a);
    assert(r.a0 != 0.0);
    const double inv = 1.0 / r.a0;
    out->b0 = static_cast<float>(r.b0 * inv);
    out->b1 = static_cast<float>(r.b1 * inv);
    out->b2 = static_cast<float>(r.b2 * inv);
    out->a1 = static_cast<float>(r.a1 * inv);
    out->a2 = static_cast<float>(r.a2 * inv);
    return true;
}

// |H(e^{j 2 pi f / fs})| of the (float) coefficients, in double. For tests
// and analysis; not a hot-path function.
inline double biquad_magnitude(const BiquadCoefs& c, double f, double fs) noexcept {
    assert(fs > 0.0);
    namespace fd = ::bolt::kernels::fdlibm;
    const double w = 6.283185307179586476925286766559 * f / fs;
    const double c1 = fd::Cos::compute(w), s1 = fd::Sin::compute(w);
    const double c2 = fd::Cos::compute(2.0 * w), s2 = fd::Sin::compute(2.0 * w);
    const double nr = c.b0 + c.b1 * c1 + c.b2 * c2, ni = -(c.b1 * s1 + c.b2 * s2);
    const double dr = 1.0 + c.a1 * c1 + c.a2 * c2, di = -(c.a1 * s1 + c.a2 * s2);
    return std::sqrt((nr * nr + ni * ni) / (dr * dr + di * di));
}

// Arena-pinned state for `channels` independent channels sharing one set of
// coefficients. Build time only. Returns nullptr on bad input / OOM.
inline BiquadState* make_biquad_state(::bolt::Arena* arena, uint32_t channels,
                                      const BiquadCoefs& c) noexcept {
    assert(arena != nullptr);
    if (channels == 0u || channels > kMaxFilterChannels) return nullptr;
    BiquadState* s = arena->allocate_array<BiquadState>(1);
    if (s == nullptr) return nullptr;
    s->z1 = arena->allocate_array<float>(channels);
    s->z2 = arena->allocate_array<float>(channels);
    if (s->z1 == nullptr || s->z2 == nullptr) return nullptr;
    s->c = c;
    s->channels = channels;
    s->reserved = 0u;
    for (uint32_t ch = 0; ch < channels; ++ch) s->z1[ch] = s->z2[ch] = 0.0f;
    assert(s->channels == channels);
    return s;
}

// Swap coefficients (e.g. a modulated EQ). State is kept, so the change is
// glitch-free for small steps. Realtime-safe.
inline void biquad_set_coefs(BiquadState* s, const BiquadCoefs& c) noexcept {
    assert(s != nullptr);
    assert(s->channels > 0u);
    s->c = c;
}

inline void biquad_reset(BiquadState* s) noexcept {
    assert(s != nullptr);
    assert(s->channels <= kMaxFilterChannels);
    for (uint32_t ch = 0; ch < s->channels; ++ch) s->z1[ch] = s->z2[ch] = 0.0f;
}

// Filter n samples of channel `ch`. out may alias in. Realtime-safe.
inline void biquad_process(BiquadState* s, uint32_t ch, const float* in, float* out,
                           uint32_t n) noexcept {
    assert(s != nullptr && ch < s->channels);
    assert((in != nullptr && out != nullptr) || n == 0u);
    const float b0 = s->c.b0, b1 = s->c.b1, b2 = s->c.b2, a1 = s->c.a1, a2 = s->c.a2;
    float z1 = s->z1[ch], z2 = s->z2[ch];
    for (uint32_t i = 0; i < n; ++i) {
        const float x = in[i];
        const float y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        out[i] = y;
    }
    s->z1[ch] = flush_denormal(z1);
    s->z2[ch] = flush_denormal(z2);
}

}  // namespace dsp
}  // namespace bolt
