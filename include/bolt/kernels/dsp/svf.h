// bolt/kernels/dsp/svf.h — TPT state-variable filter (MAXX-5).
//
// Zavalishin's topology-preserving-transform SVF ("The Art of VA Filter
// Design", ch. 4), in the trapezoidal-integrator form popularised by Andrew
// Simper (Cytomic, "SvfLinearTrapOptimised2"):
//
//   g  = tan(pi * fc / fs),  k = 1 / Q
//   a1 = 1 / (1 + g (g + k)), a2 = g a1, a3 = g a2
//   v3 = v0 - ic2
//   v1 = a1 ic1 + a2 v3           (band)
//   v2 = ic2 + a2 ic1 + a3 v3     (low)
//   ic1 = 2 v1 - ic1,  ic2 = 2 v2 - ic2
//   y  = m0 v0 + m1 v1 + m2 v2    (mode = choice of m0, m1, m2)
//
// The TPT form keeps the state meaningful when g changes, so cutoff can be
// modulated every sample without the zipper/instability of a direct-form
// biquad: svf_process_mod() takes a per-sample g[] array. Output mode is a
// branchless mix (m0, m1, m2), not a switch in the loop.
//
// Tier 2 shape: SvfState is POD, allocated once from an Arena; process calls
// never allocate. Denormal guard as in denormal.h.

#pragma once

#include "bolt/bolt_arena.h"
#include "bolt/bolt_port.h"
#include "bolt/kernels/bolt_fdlibm_trig.h"
#include "bolt/kernels/dsp/denormal.h"
#include "bolt/kernels/dsp/dsp_limits.h"

#include <cassert>
#include <cstdint>

namespace bolt {
namespace dsp {

enum class SvfMode : uint8_t { LowPass = 0, BandPass, HighPass, Notch, Peak, AllPass };

struct SvfState {
    float    g;   // tan(pi fc / fs) for svf_process (fixed cutoff)
    float    k;   // 1 / Q
    float    m0, m1, m2;
    uint32_t channels;
    float*   ic1;  // [channels]
    float*   ic2;  // [channels]
};

// g for a cutoff, with fc/fs clamped to [1e-6, 0.49] (tan blows up at
// Nyquist). Deterministic (fdlibm). ~20-40 ns; fine per block, costly per
// sample — precompute or use a control-rate ramp for svf_process_mod.
inline float svf_g(double fc, double fs) noexcept {
    assert(fs > 0.0);
    double r = fc / fs;
    r = r < 1e-6 ? 1e-6 : (r > 0.49 ? 0.49 : r);
    return static_cast<float>(::bolt::kernels::fdlibm::Tan::compute(3.14159265358979323846 * r));
}

// Block conversion cutoff_hz[i] -> g[i]. Allocation-free.
inline void svf_g_block(const float* cutoff_hz, double fs, float* g, uint32_t n) noexcept {
    assert(cutoff_hz != nullptr || n == 0u);
    assert(g != nullptr || n == 0u);
    for (uint32_t i = 0; i < n; ++i) g[i] = svf_g(cutoff_hz[i], fs);
}

// Set mode, cutoff and Q (q > 0). Realtime-safe (no allocation).
inline void svf_set(SvfState* s, SvfMode mode, double fc, double fs, double q) noexcept {
    assert(s != nullptr);
    assert(q > 0.0);
    s->g = svf_g(fc, fs);
    const float k = static_cast<float>(1.0 / q);
    s->k = k;
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f;
    switch (mode) {
        case SvfMode::LowPass: m2 = 1.0f; break;
        case SvfMode::BandPass: m1 = 1.0f; break;
        case SvfMode::HighPass: m0 = 1.0f; m1 = -k; m2 = -1.0f; break;
        case SvfMode::Notch: m0 = 1.0f; m1 = -k; break;
        case SvfMode::Peak: m0 = 1.0f; m1 = -k; m2 = -2.0f; break;
        case SvfMode::AllPass: m0 = 1.0f; m1 = -2.0f * k; break;
    }
    s->m0 = m0;
    s->m1 = m1;
    s->m2 = m2;
}

inline SvfState* make_svf_state(::bolt::Arena* arena, uint32_t channels, SvfMode mode,
                                double fc, double fs, double q) noexcept {
    assert(arena != nullptr);
    if (channels == 0u || channels > kMaxFilterChannels || !(q > 0.0) || !(fs > 0.0)) {
        return nullptr;
    }
    SvfState* s = arena->allocate_array<SvfState>(1);
    if (s == nullptr) return nullptr;
    s->ic1 = arena->allocate_array<float>(channels);
    s->ic2 = arena->allocate_array<float>(channels);
    if (s->ic1 == nullptr || s->ic2 == nullptr) return nullptr;
    s->channels = channels;
    for (uint32_t ch = 0; ch < channels; ++ch) s->ic1[ch] = s->ic2[ch] = 0.0f;
    svf_set(s, mode, fc, fs, q);
    assert(s->g > 0.0f);
    return s;
}

inline void svf_reset(SvfState* s) noexcept {
    assert(s != nullptr);
    assert(s->channels <= kMaxFilterChannels);
    for (uint32_t ch = 0; ch < s->channels; ++ch) s->ic1[ch] = s->ic2[ch] = 0.0f;
}

namespace svf_detail {

BOLT_FORCE_INLINE float tick(float v0, float g, float k, float m0, float m1, float m2,
                             float& ic1, float& ic2) noexcept {
    const float a1 = 1.0f / (1.0f + g * (g + k));
    const float a2 = g * a1;
    const float a3 = g * a2;
    const float v3 = v0 - ic2;
    const float v1 = a1 * ic1 + a2 * v3;
    const float v2 = ic2 + a2 * ic1 + a3 * v3;
    ic1 = 2.0f * v1 - ic1;
    ic2 = 2.0f * v2 - ic2;
    return m0 * v0 + m1 * v1 + m2 * v2;
}

}  // namespace svf_detail

// Fixed-cutoff block. out may alias in. Realtime-safe.
inline void svf_process(SvfState* s, uint32_t ch, const float* in, float* out,
                        uint32_t n) noexcept {
    assert(s != nullptr && ch < s->channels);
    assert((in != nullptr && out != nullptr) || n == 0u);
    const float g = s->g, k = s->k, m0 = s->m0, m1 = s->m1, m2 = s->m2;
    float ic1 = s->ic1[ch], ic2 = s->ic2[ch];
    for (uint32_t i = 0; i < n; ++i) out[i] = svf_detail::tick(in[i], g, k, m0, m1, m2, ic1, ic2);
    s->ic1[ch] = flush_denormal(ic1);
    s->ic2[ch] = flush_denormal(ic2);
}

// Per-sample modulated cutoff: g[i] = tan(pi fc_i / fs) (see svf_g_block).
// Q and mode stay as set. Stable for any sequence of g[i] > 0.
inline void svf_process_mod(SvfState* s, uint32_t ch, const float* in, const float* g,
                            float* out, uint32_t n) noexcept {
    assert(s != nullptr && ch < s->channels);
    assert((in != nullptr && g != nullptr && out != nullptr) || n == 0u);
    const float k = s->k, m0 = s->m0, m1 = s->m1, m2 = s->m2;
    float ic1 = s->ic1[ch], ic2 = s->ic2[ch];
    for (uint32_t i = 0; i < n; ++i) out[i] = svf_detail::tick(in[i], g[i], k, m0, m1, m2, ic1, ic2);
    s->ic1[ch] = flush_denormal(ic1);
    s->ic2[ch] = flush_denormal(ic2);
}

}  // namespace dsp
}  // namespace bolt
