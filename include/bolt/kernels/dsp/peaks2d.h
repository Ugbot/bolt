// bolt/kernels/dsp/peaks2d.h — spectral peak picking for audio fingerprints (MAXX-81).
//
// A peak is a bin of the log-power spectrogram that is the maximum of its (2T + 1) frame x
// (2F + 1) bin neighbourhood and stands above its band's adaptive threshold.
//
//   push row t -> log power -> running max along frequency (+-F) -> max over the 2T + 1 kept rows
//              -> report the peaks of row t - T
//
// So a peak comes out T frames late, and peaks2d_flush() returns the last T rows' peaks.
//
// Threshold (never an absolute level): per band, a running mean of the log power plus a margin. The
// margin moves up when the band gives more peaks than its target rate and down when it gives fewer,
// so quiet and loud material, bright and dull bands, end up with a similar density. A gain change
// shifts the mean with the signal.
//
// Ties: a peak must be strictly above everything earlier (older rows, and lower bins of its own row)
// and not below anything later. A steady tone whose frames are bit-identical therefore gives one
// peak at its start, not one per frame.
//
// Paths: IsaScalar and IsaNeon (dsp_isa.h). The peak test itself is comparisons only, so on equal
// log rows both give identical peaks. The FFT plan can be shared with other users on the thread.
// Realtime-safe after make_peaks2d_plan: no allocation, bounded work per frame.

#pragma once

#include "bolt/bolt_arena.h"
#include "bolt/kernels/dsp/dsp_isa.h"
#include "bolt/kernels/dsp/dsp_limits.h"
#include "bolt/kernels/dsp/dsp_window.h"
#include "bolt/kernels/dsp/fft.h"

#include <cassert>
#include <cstdint>
#include <cstring>

#if BOLT_DSP_HAS_NEON
#include <arm_neon.h>
#endif

namespace bolt {
namespace dsp {

// Log power of an empty bin, and the level of rows outside the signal.
inline constexpr float kPeaksFloorDb = -200.0f;
inline constexpr float kPeaksCeilingDb = 1000.0f;
inline constexpr float kPeaksNoRow = -1e30f;

struct Peaks2dConfig {
    uint32_t n_fft = 1024u;
    uint32_t bin_lo = 10u;          // bins searched: [bin_lo, bin_hi)
    uint32_t bin_hi = 320u;
    uint32_t time_radius = 8u;      // frames
    uint32_t freq_radius = 12u;     // bins
    uint32_t bands = 4u;            // equal parts of [bin_lo, bin_hi)
    float    target_per_frame = 0.2f;  // wanted peaks per frame, all bands together
    float    mean_coef = 0.02f;     // one-pole weight of a new row in the band mean
    float    margin_start_db = 10.0f;
    float    margin_min_db = 3.0f;
    float    margin_max_db = 50.0f;
    float    margin_step_db = 0.5f; // margin change per peak over (or under) the target
};

struct Peak2d {
    uint32_t frame;
    uint32_t bin;
    float    d_frame;   // parabolic refinement of the position, each in [-0.5, 0.5]
    float    d_bin;
    float    level_db;
};

struct Peaks2dPlan {
    Peaks2dConfig cfg;
    uint32_t width;          // bin_hi - bin_lo
    uint32_t rows;           // 2 T + 1
    uint32_t pushed;         // rows pushed since reset, flush rows included
    uint32_t dropped;        // peaks over kPeaksMaxPerFrame since reset
    RealFftPlan* fft;
    float* window;           // n_fft
    float* frame;            // n_fft
    float* re;               // n_fft / 2 + 1
    float* im;
    float* level;            // rows * width: log power ring
    float* spread;           // rows * width: the same, max-filtered along frequency
    float* tmp;              // width + 2 F, the padded row being filtered
    float* before;           // width: max over the T older rows
    float* after;            // width: max over the row itself and the T newer ones
    float* threshold;        // width
    uint32_t* found;         // width
    float mean[kPeaksMaxBands];
    float margin[kPeaksMaxBands];
};

// ---- kernels per ISA --------------------------------------------------------

template <class Isa>
struct Peaks2dOps;

namespace peaks_detail {

// 10 log10(p) for p > 0: exponent plus the atanh series on [sqrt(1/2), sqrt(2)). Products are kept
// in their own statements so that scalar and NEON round alike.
inline constexpr float kDbPerOctave = 3.01029995664f;
inline constexpr float kC1 = 2.88539008178f, kC3 = 0.96179669393f, kC5 = 0.57707801636f;
inline constexpr float kC7 = 0.41219858311f, kC9 = 0.32059889797f;  // (2 / ln 2) / k
inline constexpr float kPowerFloor = 1e-20f;                        // -200 dB

inline float power_db(float p) noexcept {
    p = p > kPowerFloor ? p : kPowerFloor;
    uint32_t u = 0;
    std::memcpy(&u, &p, sizeof(u));
    const uint32_t shifted = u - 0x3F3504F3u;  // bits of sqrt(1/2)
    const int32_t e = static_cast<int32_t>(shifted) >> 23;
    u = (shifted & 0x007FFFFFu) + 0x3F3504F3u;
    float m = 0.0f;
    std::memcpy(&m, &u, sizeof(m));
    const float s = (m - 1.0f) / (m + 1.0f);
    const float z = s * s;
    float t = kC9 * z;
    t += kC7;
    t *= z;
    t += kC5;
    t *= z;
    t += kC3;
    t *= z;
    t += kC1;
    t *= s;
    t += static_cast<float>(e);
    t *= kDbPerOctave;
    return t;
}

}  // namespace peaks_detail

template <>
struct Peaks2dOps<IsaScalar> {
    static void log_power(const float* re, const float* im, float* db, uint32_t n) noexcept {
        for (uint32_t i = 0; i < n; ++i) {
            const float a = re[i] * re[i];
            const float b = im[i] * im[i];
            const float p = a + b;
            db[i] = peaks_detail::power_db(p);
        }
    }
    // d[i] = max(a[i], b[i]); d may be a or b.
    static void max2(const float* a, const float* b, float* d, uint32_t n) noexcept {
        for (uint32_t i = 0; i < n; ++i) d[i] = a[i] > b[i] ? a[i] : b[i];
    }
    // Indices with v > before, v >= after, v > threshold.
    static uint32_t select(const float* v, const float* before, const float* after, const float* thr,
                           uint32_t n, uint32_t* out) noexcept {
        uint32_t c = 0u;
        for (uint32_t i = 0; i < n; ++i) {
            out[c] = i;
            c += static_cast<uint32_t>((v[i] > before[i]) & (v[i] >= after[i]) & (v[i] > thr[i]));
        }
        return c;
    }
};

#if BOLT_DSP_HAS_NEON
template <>
struct Peaks2dOps<IsaNeon> {
    static void log_power(const float* re, const float* im, float* db, uint32_t n) noexcept {
        using namespace peaks_detail;
        const uint32x4_t base = vdupq_n_u32(0x3F3504F3u), low = vdupq_n_u32(0x007FFFFFu);
        const float32x4_t one = vdupq_n_f32(1.0f), floor_p = vdupq_n_f32(kPowerFloor);
        uint32_t i = 0;
        for (; i + 4u <= n; i += 4u) {
            const float32x4_t r = vld1q_f32(re + i), q = vld1q_f32(im + i);
            const float32x4_t a = vmulq_f32(r, r);
            const float32x4_t b = vmulq_f32(q, q);
            const float32x4_t sum = vaddq_f32(a, b);
            const float32x4_t p = vbslq_f32(vcgtq_f32(sum, floor_p), sum, floor_p);
            const uint32x4_t sh = vsubq_u32(vreinterpretq_u32_f32(p), base);
            const float32x4_t e = vcvtq_f32_s32(vshrq_n_s32(vreinterpretq_s32_u32(sh), 23));
            const float32x4_t m = vreinterpretq_f32_u32(vaddq_u32(vandq_u32(sh, low), base));
            const float32x4_t s = vdivq_f32(vsubq_f32(m, one), vaddq_f32(m, one));
            const float32x4_t z = vmulq_f32(s, s);
            float32x4_t t = vmulq_n_f32(z, kC9);
            t = vaddq_f32(t, vdupq_n_f32(kC7));
            t = vmulq_f32(t, z);
            t = vaddq_f32(t, vdupq_n_f32(kC5));
            t = vmulq_f32(t, z);
            t = vaddq_f32(t, vdupq_n_f32(kC3));
            t = vmulq_f32(t, z);
            t = vaddq_f32(t, vdupq_n_f32(kC1));
            t = vmulq_f32(t, s);
            t = vaddq_f32(t, e);
            vst1q_f32(db + i, vmulq_n_f32(t, kDbPerOctave));
        }
        Peaks2dOps<IsaScalar>::log_power(re + i, im + i, db + i, n - i);
    }
    static void max2(const float* a, const float* b, float* d, uint32_t n) noexcept {
        uint32_t i = 0;
        for (; i + 16u <= n; i += 16u) {  // unrolled: d may sit just behind b, so load before storing
            const float32x4_t r0 = vmaxq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
            const float32x4_t r1 = vmaxq_f32(vld1q_f32(a + i + 4u), vld1q_f32(b + i + 4u));
            const float32x4_t r2 = vmaxq_f32(vld1q_f32(a + i + 8u), vld1q_f32(b + i + 8u));
            const float32x4_t r3 = vmaxq_f32(vld1q_f32(a + i + 12u), vld1q_f32(b + i + 12u));
            vst1q_f32(d + i, r0);
            vst1q_f32(d + i + 4u, r1);
            vst1q_f32(d + i + 8u, r2);
            vst1q_f32(d + i + 12u, r3);
        }
        for (; i + 4u <= n; i += 4u) vst1q_f32(d + i, vmaxq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
        Peaks2dOps<IsaScalar>::max2(a + i, b + i, d + i, n - i);
    }
    static uint32_t select(const float* v, const float* before, const float* after, const float* thr,
                           uint32_t n, uint32_t* out) noexcept {
        uint32_t c = 0u, i = 0u;
        for (; i + 4u <= n; i += 4u) {
            const float32x4_t x = vld1q_f32(v + i);
            uint32x4_t m = vandq_u32(vcgtq_f32(x, vld1q_f32(before + i)), vcgeq_f32(x, vld1q_f32(after + i)));
            m = vandq_u32(m, vcgtq_f32(x, vld1q_f32(thr + i)));
            if (vmaxvq_u32(m) == 0u) continue;  // peaks are rare: skip the common empty block
            uint32_t lane[4];
            vst1q_u32(lane, m);
            for (uint32_t j = 0; j < 4u; ++j) {
                out[c] = i + j;
                c += lane[j] & 1u;
            }
        }
        for (; i < n; ++i) {
            out[c] = i;
            c += static_cast<uint32_t>((v[i] > before[i]) & (v[i] >= after[i]) & (v[i] > thr[i]));
        }
        return c;
    }
};
#endif  // BOLT_DSP_HAS_NEON

// ---- plan ---------------------------------------------------------------------

inline void peaks2d_reset(Peaks2dPlan* p) noexcept {
    assert(p != nullptr && p->rows >= 3u);
    p->pushed = 0u;
    p->dropped = 0u;
    for (uint32_t i = 0; i < p->rows * p->width; ++i) p->level[i] = p->spread[i] = kPeaksNoRow;
    for (uint32_t b = 0; b < kPeaksMaxBands; ++b) {
        p->mean[b] = 0.0f;
        p->margin[b] = p->cfg.margin_start_db;
    }
}

inline bool peaks2d_config_ok(const Peaks2dConfig& c) noexcept {
    return c.bin_lo < c.bin_hi && c.bin_hi <= c.n_fft / 2u + 1u && c.time_radius >= 1u &&
           c.time_radius <= kPeaksMaxTimeRadius && c.freq_radius >= 1u &&
           c.freq_radius <= kPeaksMaxFreqRadius && c.bands >= 1u && c.bands <= kPeaksMaxBands &&
           c.bands <= c.bin_hi - c.bin_lo && c.target_per_frame > 0.0f && c.mean_coef > 0.0f &&
           c.mean_coef <= 1.0f && c.margin_min_db >= 0.0f && c.margin_min_db <= c.margin_start_db &&
           c.margin_start_db <= c.margin_max_db && c.margin_step_db >= 0.0f;
}

// `fft` (size n_fft) may be shared; nullptr builds one. Returns nullptr on a bad config or OOM.
inline Peaks2dPlan* make_peaks2d_plan(::bolt::Arena* arena, const Peaks2dConfig& cfg,
                                      RealFftPlan* fft = nullptr) noexcept {
    assert(arena != nullptr);
    if (!peaks2d_config_ok(cfg) || (fft != nullptr && fft->n != cfg.n_fft)) return nullptr;
    if (fft == nullptr) fft = make_real_fft_plan(arena, cfg.n_fft);
    if (fft == nullptr) return nullptr;
    Peaks2dPlan* p = arena->allocate_array<Peaks2dPlan>(1);
    if (p == nullptr) return nullptr;
    *p = Peaks2dPlan{};
    p->cfg = cfg;
    p->fft = fft;
    p->width = cfg.bin_hi - cfg.bin_lo;
    p->rows = 2u * cfg.time_radius + 1u;
    p->window = fft_detail::alloc_floats(arena, cfg.n_fft);
    p->frame = fft_detail::alloc_floats(arena, cfg.n_fft);
    p->re = fft_detail::alloc_floats(arena, cfg.n_fft / 2u + 1u);
    p->im = fft_detail::alloc_floats(arena, cfg.n_fft / 2u + 1u);
    p->level = fft_detail::alloc_floats(arena, p->rows * p->width);
    p->spread = fft_detail::alloc_floats(arena, p->rows * p->width);
    p->tmp = fft_detail::alloc_floats(arena, p->width + 2u * cfg.freq_radius);
    p->before = fft_detail::alloc_floats(arena, p->width);
    p->after = fft_detail::alloc_floats(arena, p->width);
    p->threshold = fft_detail::alloc_floats(arena, p->width);
    p->found = arena->allocate_array<uint32_t>(p->width);
    if (p->window == nullptr || p->frame == nullptr || p->re == nullptr || p->im == nullptr ||
        p->level == nullptr || p->spread == nullptr || p->tmp == nullptr || p->before == nullptr ||
        p->after == nullptr || p->threshold == nullptr || p->found == nullptr) {
        return nullptr;
    }
    make_window(WindowKind::Hann, WindowSymmetry::Periodic, p->window, cfg.n_fft);
    peaks2d_reset(p);
    assert(p->width >= 1u);
    return p;
}

namespace peaks_detail {

inline float* row(const Peaks2dPlan* p, float* ring, uint32_t t) noexcept {
    return ring + static_cast<size_t>(t % p->rows) * p->width;
}

// out[i] = max(in[i - F .. i + F]), by doubling: after k rounds tmp[i] covers 2^k bins.
template <class Isa>
inline void spread_row(Peaks2dPlan* p, const float* in, float* out) noexcept {
    const uint32_t f = p->cfg.freq_radius, w = p->width, span = 2u * f + 1u, n = w + 2u * f;
    for (uint32_t i = 0; i < f; ++i) p->tmp[i] = p->tmp[f + w + i] = kPeaksNoRow;
    std::memcpy(p->tmp + f, in, sizeof(float) * w);
    uint32_t cover = 1u;
    while (cover * 2u <= span) {  // at most 9 rounds (span <= 513)
        Peaks2dOps<Isa>::max2(p->tmp, p->tmp + cover, p->tmp, n - 2u * cover + 1u);
        cover *= 2u;
    }
    Peaks2dOps<Isa>::max2(p->tmp, p->tmp + (span - cover), out, w);
}

inline uint32_t band_begin(const Peaks2dPlan* p, uint32_t b) noexcept {
    return static_cast<uint32_t>(static_cast<uint64_t>(p->width) * b / p->cfg.bands);
}

// Move the band means towards row t and write the threshold of every bin.
inline void update_thresholds(Peaks2dPlan* p, const float* lv, bool first) noexcept {
    for (uint32_t b = 0; b < p->cfg.bands; ++b) {
        const uint32_t lo = band_begin(p, b), hi = band_begin(p, b + 1u);
        assert(hi > lo);
        double sum = 0.0;
        for (uint32_t i = lo; i < hi; ++i) sum += lv[i];
        const float m = static_cast<float>(sum / (hi - lo));
        p->mean[b] = first ? m : p->mean[b] + p->cfg.mean_coef * (m - p->mean[b]);
        const float thr = p->mean[b] + p->margin[b];
        for (uint32_t i = lo; i < hi; ++i) p->threshold[i] = thr;
    }
}

inline void adapt_margins(Peaks2dPlan* p, const uint32_t* per_band) noexcept {
    const float target = p->cfg.target_per_frame / static_cast<float>(p->cfg.bands);
    for (uint32_t b = 0; b < p->cfg.bands; ++b) {
        const float m = p->margin[b] + p->cfg.margin_step_db * (static_cast<float>(per_band[b]) - target);
        p->margin[b] = m < p->cfg.margin_min_db ? p->cfg.margin_min_db
                                                 : (m > p->cfg.margin_max_db ? p->cfg.margin_max_db : m);
    }
}

// Offset of a parabola's top through three equally spaced points, the middle one the largest.
inline float parabola(float a, float b, float c) noexcept {
    const float den = a - 2.0f * b + c;
    if (!(den < 0.0f) || a <= kPeaksNoRow || c <= kPeaksNoRow) return 0.0f;
    const float d = 0.5f * (a - c) / den;
    return d < -0.5f ? -0.5f : (d > 0.5f ? 0.5f : d);
}

// Is bin i strictly above the F lower bins of its own row?
inline bool first_in_row(const Peaks2dPlan* p, const float* lv, uint32_t i) noexcept {
    const uint32_t lo = i > p->cfg.freq_radius ? i - p->cfg.freq_radius : 0u;
    for (uint32_t j = lo; j < i; ++j) {
        if (lv[j] >= lv[i]) return false;
    }
    return true;
}

// Keep `out` to the strongest kPeaksMaxPerFrame, in bin order.
inline uint32_t add_peak(Peaks2dPlan* p, Peak2d* out, uint32_t n, const Peak2d& pk) noexcept {
    if (n < kPeaksMaxPerFrame) {
        out[n] = pk;
        return n + 1u;
    }
    ++p->dropped;
    uint32_t least = 0u;
    for (uint32_t i = 1; i < n; ++i) least = out[i].level_db < out[least].level_db ? i : least;
    if (pk.level_db <= out[least].level_db) return n;
    for (uint32_t i = least; i + 1u < n; ++i) out[i] = out[i + 1u];
    out[n - 1u] = pk;
    return n;
}

// Row t is in the rings. Report the peaks of row t - T.
template <class Isa>
inline uint32_t emit(Peaks2dPlan* p, uint32_t t, Peak2d* out) noexcept {
    const uint32_t rad = p->cfg.time_radius;
    if (t < rad) return 0u;
    const uint32_t c = t - rad, w = p->width;
    for (uint32_t i = 0; i < w; ++i) p->before[i] = kPeaksNoRow;
    for (uint32_t k = 1; k <= rad && k <= c; ++k) {
        Peaks2dOps<Isa>::max2(p->before, row(p, p->spread, c - k), p->before, w);
    }
    std::memcpy(p->after, row(p, p->spread, c), sizeof(float) * w);
    for (uint32_t k = 1; k <= rad; ++k) Peaks2dOps<Isa>::max2(p->after, row(p, p->spread, c + k), p->after, w);
    const float* lv = row(p, p->level, c);
    const uint32_t found = Peaks2dOps<Isa>::select(lv, p->before, p->after, p->threshold, w, p->found);
    const float* prev = row(p, p->level, c + p->rows - 1u);
    const float* next = row(p, p->level, c + 1u);
    uint32_t n = 0u, band = 0u, per_band[kPeaksMaxBands] = {};
    for (uint32_t k = 0; k < found; ++k) {
        const uint32_t i = p->found[k];
        if (!first_in_row(p, lv, i)) continue;
        while (i >= band_begin(p, band + 1u)) ++band;
        ++per_band[band];
        const float below = i > 0u ? lv[i - 1u] : kPeaksNoRow, above = i + 1u < w ? lv[i + 1u] : kPeaksNoRow;
        const float older = c > 0u ? prev[i] : kPeaksNoRow;
        n = add_peak(p, out, n, Peak2d{c, p->cfg.bin_lo + i, parabola(older, lv[i], next[i]),
                                       parabola(below, lv[i], above), lv[i]});
    }
    adapt_margins(p, per_band);
    return n;
}

}  // namespace peaks_detail

// Push one row of log power: db[0 .. bin_hi - bin_lo), bin bin_lo first; any float is safe. `out` holds
// kPeaksMaxPerFrame peaks; returns how many were found, all in frame (rows pushed so far) - 1 - T.
template <class Isa = DefaultIsa>
inline uint32_t peaks2d_push_db(Peaks2dPlan* p, const float* db, Peak2d* out) noexcept {
    assert(p != nullptr && db != nullptr);
    assert(out != nullptr && p->pushed < UINT32_MAX);
    const uint32_t t = p->pushed++;
    float* lv = peaks_detail::row(p, p->level, t);
    // Into [-200, 1000] dB, NaN to the floor: one -inf (a plain log of an empty bin) or NaN would stay
    // in the band mean for good and end all detection.
    for (uint32_t i = 0; i < p->width; ++i) {
        const float v = db[i] > kPeaksFloorDb ? db[i] : kPeaksFloorDb;
        lv[i] = v < kPeaksCeilingDb ? v : kPeaksCeilingDb;
    }
    peaks_detail::spread_row<Isa>(p, lv, peaks_detail::row(p, p->spread, t));
    peaks_detail::update_thresholds(p, lv, t == 0u);
    return peaks_detail::emit<Isa>(p, t, out);
}

// Push one split-complex spectrum of n_fft / 2 + 1 bins (rfft_forward, StftPlan column).
template <class Isa = DefaultIsa>
inline uint32_t peaks2d_push_spectrum(Peaks2dPlan* p, const float* re, const float* im,
                                      Peak2d* out) noexcept {
    assert(p != nullptr);
    assert(re != nullptr && im != nullptr);
    Peaks2dOps<Isa>::log_power(re + p->cfg.bin_lo, im + p->cfg.bin_lo, p->frame, p->width);
    return peaks2d_push_db<Isa>(p, p->frame, out);
}

// Push n_fft samples: Hann window, real FFT through the plan, then as above.
template <class Isa = DefaultIsa>
inline uint32_t peaks2d_push_frame(Peaks2dPlan* p, const float* x, Peak2d* out) noexcept {
    assert(p != nullptr);
    assert(x != nullptr);
    apply_window(p->window, x, p->frame, p->cfg.n_fft);
    rfft_forward_isa<Isa>(p->fft, p->frame, p->re, p->im);
    return peaks2d_push_spectrum<Isa>(p, p->re, p->im, out);
}

// After the last row: call T times to get the peaks still waiting for their newer neighbours. The
// thresholds stay where the signal left them. peaks2d_reset() before the next signal.
template <class Isa = DefaultIsa>
inline uint32_t peaks2d_flush(Peaks2dPlan* p, Peak2d* out) noexcept {
    assert(p != nullptr && out != nullptr);
    assert(p->pushed < UINT32_MAX);
    const uint32_t t = p->pushed++;
    float* lv = peaks_detail::row(p, p->level, t);
    float* sp = peaks_detail::row(p, p->spread, t);
    for (uint32_t i = 0; i < p->width; ++i) lv[i] = sp[i] = kPeaksNoRow;
    return peaks_detail::emit<Isa>(p, t, out);
}

}  // namespace dsp
}  // namespace bolt
