// bolt/kernels/dsp/nmf.h — partially fixed non-negative matrix factorisation (MAXX-65).
//
//   V (frames x bands)  ~  H (frames x parts) * W (parts x bands)
//
// The first `fixed` rows of W are given and stay; the `free` ones are learnt from V, and take what the given
// ones do not explain. With drum spectra as the given rows, H is how hard each drum is played in each frame
// while the free rows soak up the rest of the music.
//
// Multiplicative updates for the generalised Kullback-Leibler divergence (D. D. Lee, H. S. Seung,
// "Algorithms for non-negative matrix factorization", NIPS 2000), written from the paper. Keeping some
// templates fixed is C.-W. Wu, A. Lerch, "Drum transcription using partially fixed non-negative matrix
// factorization with template adaptation", ISMIR 2015. H and W are updated together from the same model, so
// a round is one pass over the frames. Every row of W sums to 1.
//
// make_nmf() takes its memory from an Arena; nmf_run() allocates, locks and calls nothing, and its work is
// rounds * frames * parts * bands. The start is seeded: the same V, seed and given rows give the same bits.

#pragma once

#include "bolt/bolt_arena.h"
#include "bolt/bolt_port.h"
#include "bolt/kernels/dsp/dsp_limits.h"
#include "bolt/kernels/dsp/dsp_rt.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>

BOLT_DSP_RT_BEGIN

namespace bolt {
namespace dsp {

struct Nmf {
    uint32_t bands;
    uint32_t max_frames;
    uint32_t fixed;
    uint32_t parts;    // fixed + free
    float*   w;        // parts x bands
    float*   h;        // max_frames x parts
    float*   ratio;    // bands: one frame of V / (H * W)
    float*   w_num;    // parts x bands
    float*   h_sum;    // parts
    float*   h_next;   // parts
};

namespace nmf_detail {

inline constexpr float kTiny = 1e-9f;
// The free parts start quieter than the given ones, or they learn those as well and share what is theirs.
inline constexpr float kFreeStart = 0.3f;

inline float unit(uint64_t* s) noexcept {  // splitmix64, [0, 1)
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return static_cast<float>((z ^ (z >> 31)) >> 40) / 16777216.0f;
}

inline float* zeroed(::bolt::Arena* arena, uint64_t n) noexcept {
    float* p = static_cast<float*>(arena->allocate(sizeof(float) * static_cast<size_t>(n), 64));
    if (p != nullptr) std::memset(p, 0, sizeof(float) * static_cast<size_t>(n));
    return p;
}

// Row p of W to sum 1; false (and left alone) when there is nothing in it.
inline bool scale(Nmf* m, uint32_t p) noexcept {
    assert(p < m->parts);
    float* w = m->w + size_t{p} * m->bands;
    float sum = 0.0f;
    for (uint32_t b = 0; b < m->bands; ++b) sum += w[b];
    if (!(sum > kTiny)) return false;
    for (uint32_t b = 0; b < m->bands; ++b) w[b] /= sum;
    return true;
}

// Frame t of H * W.
inline void model(const Nmf* m, uint32_t t, float* BOLT_RESTRICT out) noexcept {
    assert(t < m->max_frames);
    for (uint32_t b = 0; b < m->bands; ++b) out[b] = kTiny;
    for (uint32_t p = 0; p < m->parts; ++p) {
        const float h = m->h[size_t{t} * m->parts + p];
        const float* BOLT_RESTRICT w = m->w + size_t{p} * m->bands;
        for (uint32_t b = 0; b < m->bands; ++b) out[b] += h * w[b];
    }
}

inline void start(Nmf* m, const float* v, uint32_t frames, uint64_t seed) noexcept {
    for (uint32_t p = m->fixed; p < m->parts; ++p) {
        for (uint32_t b = 0; b < m->bands; ++b) m->w[size_t{p} * m->bands + b] = 0.5f + unit(&seed);
        scale(m, p);
    }
    for (uint32_t t = 0; t < frames; ++t) {  // each part starts with the same share of the frame
        float sum = 0.0f;
        for (uint32_t b = 0; b < m->bands; ++b) sum += v[size_t{t} * m->bands + b];
        for (uint32_t p = 0; p < m->parts; ++p) {
            m->h[size_t{t} * m->parts + p] =
                sum / static_cast<float>(m->parts) * (p < m->fixed ? 1.0f : kFreeStart);
        }
    }
}

// H's update for one frame, and what the frame adds to the free rows' update.
inline void frame(Nmf* m, const float* BOLT_RESTRICT x, uint32_t t) noexcept {
    float* h = m->h + size_t{t} * m->parts;
    float* BOLT_RESTRICT ratio = m->ratio;
    model(m, t, ratio);
    for (uint32_t b = 0; b < m->bands; ++b) ratio[b] = x[b] / ratio[b];
    for (uint32_t p = 0; p < m->parts; ++p) {
        const float* BOLT_RESTRICT w = m->w + size_t{p} * m->bands;
        float up = 0.0f;
        for (uint32_t b = 0; b < m->bands; ++b) up += w[b] * ratio[b];
        m->h_next[p] = h[p] * up;  // the rows of W sum to 1
        if (p < m->fixed) continue;
        float* BOLT_RESTRICT num = m->w_num + size_t{p} * m->bands;
        for (uint32_t b = 0; b < m->bands; ++b) num[b] += h[p] * ratio[b];
        m->h_sum[p] += h[p];
    }
    std::memcpy(h, m->h_next, sizeof(float) * m->parts);
}

inline void learn(Nmf* m) noexcept {
    for (uint32_t p = m->fixed; p < m->parts; ++p) {
        if (!(m->h_sum[p] > kTiny)) continue;  // nothing for it to explain: leave it
        float* w = m->w + size_t{p} * m->bands;
        for (uint32_t b = 0; b < m->bands; ++b) w[b] *= m->w_num[size_t{p} * m->bands + b] / m->h_sum[p];
        scale(m, p);
    }
}

}  // namespace nmf_detail

// nullptr: a size of 0, one past its kNmfMax*, or no memory. Given rows start flat.
inline Nmf* make_nmf(::bolt::Arena* arena, uint32_t bands, uint32_t max_frames, uint32_t fixed,
                     uint32_t free) noexcept {
    assert(arena != nullptr);
    if (bands == 0u || bands > kNmfMaxBands || max_frames == 0u || max_frames > kNmfMaxFrames) return nullptr;
    if (fixed > kNmfMaxParts || free > kNmfMaxParts || fixed + free == 0u || fixed + free > kNmfMaxParts) {
        return nullptr;
    }
    Nmf* m = arena->allocate_array<Nmf>(1);
    if (m == nullptr) return nullptr;
    *m = Nmf{};
    m->bands = bands;
    m->max_frames = max_frames;
    m->fixed = fixed;
    m->parts = fixed + free;
    const uint64_t rows = uint64_t{m->parts} * bands;
    m->w = nmf_detail::zeroed(arena, rows);
    m->h = nmf_detail::zeroed(arena, uint64_t{max_frames} * m->parts);
    m->ratio = nmf_detail::zeroed(arena, bands);
    m->w_num = nmf_detail::zeroed(arena, rows);
    m->h_sum = nmf_detail::zeroed(arena, m->parts);
    m->h_next = nmf_detail::zeroed(arena, m->parts);
    if (m->w == nullptr || m->h == nullptr || m->ratio == nullptr || m->w_num == nullptr ||
        m->h_sum == nullptr || m->h_next == nullptr) {
        return nullptr;
    }
    for (uint64_t i = 0; i < rows; ++i) m->w[i] = 1.0f / static_cast<float>(bands);
    return m;
}

// Given row `part` (< fixed): `bands` finite values from 0 up, not all 0. It is scaled to sum to 1. False, and
// nothing changed, for anything else.
inline bool nmf_set_fixed(Nmf* m, uint32_t part, const float* w) noexcept BOLT_DSP_NONBLOCKING {
    assert(m != nullptr && w != nullptr);
    if (part >= m->fixed) return false;
    float sum = 0.0f;
    for (uint32_t b = 0; b < m->bands; ++b) {
        if (!(w[b] >= 0.0f)) return false;
        sum += w[b];
    }
    if (!(sum > nmf_detail::kTiny) || !std::isfinite(sum)) return false;
    std::memcpy(m->w + size_t{part} * m->bands, w, sizeof(float) * m->bands);
    return nmf_detail::scale(m, part);
}

// v: frames x bands, from 0 up. The free rows start afresh from `seed`; H is what this run finds.
inline void nmf_run(Nmf* m, const float* v, uint32_t frames, uint32_t rounds, uint64_t seed) noexcept
    BOLT_DSP_NONBLOCKING {
    assert(m != nullptr && v != nullptr);
    assert(frames <= m->max_frames);
    nmf_detail::start(m, v, frames, seed);
    for (uint32_t r = 0; r < rounds; ++r) {
        std::memset(m->w_num, 0, sizeof(float) * m->parts * m->bands);
        std::memset(m->h_sum, 0, sizeof(float) * m->parts);
        for (uint32_t t = 0; t < frames; ++t) nmf_detail::frame(m, v + size_t{t} * m->bands, t);
        nmf_detail::learn(m);
    }
}

inline float nmf_strength(const Nmf* m, uint32_t frame, uint32_t part) noexcept BOLT_DSP_NONBLOCKING {
    assert(frame < m->max_frames && part < m->parts);
    return m->h[size_t{frame} * m->parts + part];
}

// Row `part` of W: `bands` values.
inline const float* nmf_part(const Nmf* m, uint32_t part) noexcept BOLT_DSP_NONBLOCKING {
    assert(m != nullptr && part < m->parts);
    return m->w + size_t{part} * m->bands;
}

// The generalised Kullback-Leibler divergence of V from H * W. Writes the plan's scratch row.
inline double nmf_divergence(Nmf* m, const float* v, uint32_t frames) noexcept {
    assert(m != nullptr && v != nullptr && frames <= m->max_frames);
    double d = 0.0;
    for (uint32_t t = 0; t < frames; ++t) {
        nmf_detail::model(m, t, m->ratio);
        for (uint32_t b = 0; b < m->bands; ++b) {
            const double x = static_cast<double>(v[size_t{t} * m->bands + b]);
            const double y = static_cast<double>(m->ratio[b]);
            d += (x > 0.0 ? x * std::log(x / y) : 0.0) - x + y;
        }
    }
    return d;
}

}  // namespace dsp
}  // namespace bolt

BOLT_DSP_RT_END
