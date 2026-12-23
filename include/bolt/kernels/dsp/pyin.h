// bolt/kernels/dsp/pyin.h — probabilistic YIN fundamental-frequency tracker (MAXX-63).
//
// M. Mauch, S. Dixon, "pYIN: a fundamental frequency estimator using probabilistic threshold
// distributions", ICASSP 2014; difference function from de Cheveigne and Kawahara, JASA 2002.
// Written from the papers.
//
// Per frame (pyin_frame, realtime-safe):
//   d(tau)  = sum_{j < W} (x[j] - x[j + tau])^2, W = frame / 2, through one FFT cross-correlation
//   d'(tau) = d(tau) tau / sum_{1..tau} d       (cumulative mean normalised)
//   The threshold is not one number but a Beta(2, 18) prior over 100 of them. Each threshold picks
//   the first dip below it, so a dip collects the prior mass between its own depth and the deepest
//   dip before it. Thresholds under every dip give 1% of their mass to the deepest one.
// Per track (pyin_track, offline):
//   Viterbi over (10-cent pitch bin) x (voiced, unvoiced), triangular pitch transitions of at most
//   2.5 semitones per frame, 1% chance of a voicing change. The decoded bin is then replaced by the
//   nearest candidate of that frame, so the result is not quantised to the grid.
//
// Memory: about 2 bytes per bin per frame of back pointers plus the kept candidates, all from the
// caller's arena at make time for `max_frames`. Nothing allocates after that. Tables come from
// fdlibm; the same binary gives the same bits.

#pragma once

#include "bolt/bolt_arena.h"
#include "bolt/kernels/bolt_fdlibm_explog.h"
#include "bolt/kernels/dsp/dsp_limits.h"
#include "bolt/kernels/dsp/fft.h"

#include <cassert>
#include <cstdint>

namespace bolt {
namespace dsp {

struct PyinConfig {
    double   sample_rate = 48000.0;
    float    fmin = 65.0f;       // needs sample_rate / fmin + 2 < frame / 2
    float    fmax = 1000.0f;
    uint32_t frame = 2048u;      // power of two
    uint32_t hop = 256u;
    uint32_t max_frames = 1u;    // longest pyin_track, in frames
};

struct PyinCandidate {
    float f0;    // Hz
    float prob;  // 0..1; a frame's candidates sum to its voiced probability
};

struct PyinPlan {
    PyinConfig cfg;
    uint32_t tau_min, tau_max;   // lags searched, inclusive
    uint32_t bins;
    RealFftPlan* fft;
    float* buf;                  // frame
    float* pad;                  // frame, for frames that hang over an end
    float* spec[4];              // frame / 2 + 1 each
    float* cmnd;                 // tau_max + 2
    float  prior_cdf[kPyinThresholds + 1u];     // mass of thresholds <= i / 100
    float  log_move[2u * kPyinReach + 1u];      // triangular pitch transition
    float  log_stay, log_switch;
    float* score[2];             // 2 * bins: voiced then unvoiced
    float* moved;                // 2 * bins: best score arriving at each bin, before voicing
    uint8_t* moved_from;         // 2 * bins
    float* obs;                  // bins
    uint8_t* back;               // max_frames * 2 * bins: 2 * move + previous voicing
    PyinCandidate* kept;         // max_frames * kPyinKept
};

namespace pyin_detail {

namespace flog = ::bolt::kernels::fdlibm::Log;

inline float log_f(double x) noexcept { return static_cast<float>(flog::compute(x)); }

// Discrete Beta(2, 18) over thresholds i / 100, normalised.
inline void fill_prior(PyinPlan* p) noexcept {
    double w[kPyinThresholds + 1u] = {};
    double sum = 0.0;
    for (uint32_t i = 1; i <= kPyinThresholds; ++i) {
        const double s = static_cast<double>(i) / kPyinThresholds;
        double q = s;
        for (uint32_t e = 0; e < 17u; ++e) q *= 1.0 - s;
        w[i] = q;
        sum += q;
    }
    double acc = 0.0;
    p->prior_cdf[0] = 0.0f;
    for (uint32_t i = 1; i <= kPyinThresholds; ++i) {
        acc += w[i];
        p->prior_cdf[i] = static_cast<float>(acc / sum);
    }
    assert(p->prior_cdf[kPyinThresholds] > 0.999f);
}

inline void fill_transitions(PyinPlan* p) noexcept {
    const uint32_t r = kPyinReach;
    const double total = static_cast<double>(r + 1u) * (r + 1u);
    for (uint32_t i = 0; i <= 2u * r; ++i) {
        const uint32_t dist = i > r ? i - r : r - i;
        p->log_move[i] = log_f((r + 1u - dist) / total);
    }
    p->log_stay = log_f(0.99);
    p->log_switch = log_f(0.01);
}

// Mass of the thresholds not above v.
inline float prior_below(const PyinPlan* p, float v) noexcept {
    if (v < 0.0f) return 0.0f;
    if (v >= 1.0f) return p->prior_cdf[kPyinThresholds];
    return p->prior_cdf[static_cast<uint32_t>(v * static_cast<float>(kPyinThresholds))];
}

// d'(tau) for tau in [0, tau_max + 1]. False when the frame is (near) silent.
inline bool cmnd(PyinPlan* p, const float* x) noexcept {
    const uint32_t n = p->cfg.frame, w = n / 2u, bins = n / 2u + 1u;
    for (uint32_t i = 0; i < w; ++i) p->buf[i] = x[i];
    for (uint32_t i = w; i < n; ++i) p->buf[i] = 0.0f;
    rfft_forward(p->fft, p->buf, p->spec[0], p->spec[1]);
    rfft_forward(p->fft, x, p->spec[2], p->spec[3]);
    for (uint32_t k = 0; k < bins; ++k) {  // conj(A) B
        const float ar = p->spec[0][k], ai = p->spec[1][k], br = p->spec[2][k], bi = p->spec[3][k];
        p->spec[0][k] = ar * br + ai * bi;
        p->spec[1][k] = ar * bi - ai * br;
    }
    rfft_inverse(p->fft, p->spec[0], p->spec[1], p->buf);
    double e0 = 0.0;
    for (uint32_t i = 0; i < w; ++i) e0 += static_cast<double>(x[i]) * x[i];
    if (!(e0 > 1e-10 * w)) return false;  // below -100 dBFS; also refuses NaN
    double et = e0, cum = 0.0;
    p->cmnd[0] = 1.0f;
    for (uint32_t t = 1; t <= p->tau_max + 1u; ++t) {
        et += static_cast<double>(x[t + w - 1u]) * x[t + w - 1u] - static_cast<double>(x[t - 1u]) * x[t - 1u];
        double d = e0 + et - 2.0 * p->buf[t];
        d = d > 0.0 ? d : 0.0;
        cum += d;
        p->cmnd[t] = cum > 0.0 ? static_cast<float>(d * t / cum) : 1.0f;
    }
    return true;
}

// Sub-sample dip position by a parabola through three points.
inline float refine_lag(const float* c, uint32_t t) noexcept {
    const float a = c[t - 1u], b = c[t], d = c[t + 1u];
    const float den = a - 2.0f * b + d;
    const float off = den > 1e-12f ? 0.5f * (a - d) / den : 0.0f;
    assert(off >= -1.0f && off <= 1.0f);
    return static_cast<float>(t) + off;
}

inline uint32_t f0_bin(const PyinPlan* p, float f0) noexcept {
    const double cents = 1200.0 * 1.4426950408889634 * flog::compute(static_cast<double>(f0) / p->cfg.fmin);
    const double b = cents / kPyinCentsPerBin + 0.5;
    if (!(b > 0.0)) return 0u;
    const uint32_t i = static_cast<uint32_t>(b);
    return i < p->bins ? i : p->bins - 1u;
}

}  // namespace pyin_detail

// Returns nullptr on a bad config or OOM. Build time only.
inline PyinPlan* make_pyin_plan(::bolt::Arena* arena, const PyinConfig& cfg) noexcept {
    assert(arena != nullptr);
    if (cfg.frame < kPyinMinFrame || cfg.frame > kPyinMaxFrame || cfg.hop == 0u || cfg.max_frames == 0u ||
        cfg.max_frames > kPyinMaxFrames || !(cfg.sample_rate > 0.0) || !(cfg.fmin > 0.0f) ||
        !(cfg.fmax > cfg.fmin) || !(cfg.fmax < 0.25 * cfg.sample_rate)) {
        return nullptr;
    }
    const double lag_max = cfg.sample_rate / cfg.fmin + 1.0;
    const double range = 1200.0 * 1.4426950408889634 *
                         pyin_detail::flog::compute(static_cast<double>(cfg.fmax) / cfg.fmin);
    if (!(lag_max + 1.0 < cfg.frame / 2u) || range / kPyinCentsPerBin + 2.0 > kPyinMaxBins) return nullptr;
    PyinPlan* p = arena->allocate_array<PyinPlan>(1);
    if (p == nullptr) return nullptr;
    *p = PyinPlan{};
    p->cfg = cfg;
    p->tau_max = static_cast<uint32_t>(lag_max);
    p->tau_min = static_cast<uint32_t>(cfg.sample_rate / cfg.fmax);
    p->bins = static_cast<uint32_t>(range / kPyinCentsPerBin) + 2u;
    const uint32_t states = 2u * p->bins;
    p->fft = make_real_fft_plan(arena, cfg.frame);
    p->buf = fft_detail::alloc_floats(arena, cfg.frame);
    p->pad = fft_detail::alloc_floats(arena, cfg.frame);
    bool ok = p->fft != nullptr && p->buf != nullptr && p->pad != nullptr;
    for (float*& s : p->spec) ok = (s = fft_detail::alloc_floats(arena, cfg.frame / 2u + 1u)) != nullptr && ok;
    p->cmnd = fft_detail::alloc_floats(arena, p->tau_max + 2u);
    for (float*& s : p->score) ok = (s = fft_detail::alloc_floats(arena, states)) != nullptr && ok;
    p->moved = fft_detail::alloc_floats(arena, states);
    p->moved_from = arena->allocate_array<uint8_t>(states);
    p->obs = fft_detail::alloc_floats(arena, p->bins);
    p->back = arena->allocate_array<uint8_t>(static_cast<size_t>(cfg.max_frames) * states);
    p->kept = arena->allocate_array<PyinCandidate>(static_cast<size_t>(cfg.max_frames) * kPyinKept);
    if (!ok || p->cmnd == nullptr || p->moved == nullptr || p->moved_from == nullptr || p->obs == nullptr ||
        p->back == nullptr || p->kept == nullptr) {
        return nullptr;
    }
    pyin_detail::fill_prior(p);
    pyin_detail::fill_transitions(p);
    assert(p->tau_min >= 4u && p->tau_min < p->tau_max);
    return p;
}

// Pitch candidates of one frame of cfg.frame samples, shortest lag first. `out` holds
// kPyinThresholds entries. Returns the count (0 for silence or no periodicity at all).
inline uint32_t pyin_frame(PyinPlan* p, const float* x, PyinCandidate* out) noexcept {
    assert(p != nullptr && x != nullptr);
    assert(out != nullptr);
    if (!pyin_detail::cmnd(p, x)) return 0u;
    const float* c = p->cmnd;
    const float sr = static_cast<float>(p->cfg.sample_rate);
    uint32_t count = 0u, best_tau = 0u;
    float deepest = 1.0f, best = 2.0f;
    for (uint32_t t = p->tau_min; t <= p->tau_max; ++t) {
        if (!(c[t] < c[t - 1u] && c[t] <= c[t + 1u])) continue;
        if (c[t] < best) {
            best = c[t];
            best_tau = t;
        }
        if (c[t] >= deepest) continue;
        const float mass = pyin_detail::prior_below(p, deepest) - pyin_detail::prior_below(p, c[t]);
        deepest = c[t];
        if (!(mass > 0.0f)) continue;
        assert(count < kPyinThresholds);
        out[count++] = PyinCandidate{sr / pyin_detail::refine_lag(c, t), mass};
    }
    if (best_tau == 0u) return 0u;
    const float rest = 0.01f * pyin_detail::prior_below(p, deepest);
    if (count > 0u) {
        out[count - 1u].prob += rest;  // the last candidate is (as deep as) the deepest dip
    } else if (rest > 0.0f) {
        out[count++] = PyinCandidate{sr / pyin_detail::refine_lag(c, best_tau), rest};
    }
    return count;
}

// Frames of a track over `length` samples. Frame t describes sample t * hop: the difference
// function looks at W + tau samples (W = frame / 2), so the frame starts 3/8 frame before it, which
// centres a lag of frame / 4 and is at most frame / 8 off for any other. Zero-padded at the ends.
inline uint32_t pyin_num_frames(const PyinPlan* p, uint32_t length) noexcept {
    assert(p != nullptr && p->cfg.hop > 0u);
    return 1u + length / p->cfg.hop;
}

namespace pyin_detail {

// Keep the kPyinKept most probable candidates of a frame (f0 = 0 marks an empty slot).
inline void keep_best(PyinCandidate* kept, const PyinCandidate* c, uint32_t n) noexcept {
    for (uint32_t i = 0; i < kPyinKept; ++i) kept[i] = PyinCandidate{0.0f, 0.0f};
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t at = 0u;
        for (uint32_t j = 1; j < kPyinKept; ++j) at = kept[j].prob < kept[at].prob ? j : at;
        if (c[i].prob > kept[at].prob) kept[at] = c[i];
    }
}

// cfg.frame samples of x from `at`, zero outside [0, length).
inline const float* padded_frame(PyinPlan* p, const float* x, uint32_t length, int64_t at) noexcept {
    for (uint32_t i = 0; i < p->cfg.frame; ++i) {
        const int64_t j = at + i;
        p->pad[i] = j >= 0 && j < static_cast<int64_t>(length) ? x[j] : 0.0f;
    }
    return p->pad;
}

// Log observation of every voiced bin in p->obs; returns the unvoiced one.
inline float observe(PyinPlan* p, const PyinCandidate* c, uint32_t n, float* voiced_prob) noexcept {
    constexpr float kFloor = 1e-12f;
    for (uint32_t b = 0; b < p->bins; ++b) p->obs[b] = 0.0f;
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        p->obs[f0_bin(p, c[i].f0)] += c[i].prob;
        sum += c[i].prob;
    }
    sum = sum < 1.0f ? sum : 1.0f;
    const float log_floor = log_f(kFloor);
    for (uint32_t b = 0; b < p->bins; ++b) p->obs[b] = p->obs[b] > 0.0f ? log_f(p->obs[b] + kFloor) : log_floor;
    *voiced_prob = sum;
    return log_f((1.0 - sum) / p->bins + kFloor);
}

// Best pitch move into every bin, for the voiced and the unvoiced half of `prev`.
inline void move_scores(PyinPlan* p, const float* prev) noexcept {
    const int32_t bins = static_cast<int32_t>(p->bins), r = static_cast<int32_t>(kPyinReach);
    for (int32_t v = 0; v < 2; ++v) {
        const float* s = prev + v * bins;
        for (int32_t b = 0; b < bins; ++b) {
            const int32_t lo = b - r > 0 ? b - r : 0, hi = b + r < bins - 1 ? b + r : bins - 1;
            float best = s[lo] + p->log_move[lo - b + r];
            int32_t from = lo;
            for (int32_t q = lo + 1; q <= hi; ++q) {
                const float c = s[q] + p->log_move[q - b + r];
                from = c > best ? q : from;
                best = c > best ? c : best;
            }
            p->moved[v * bins + b] = best;
            p->moved_from[v * bins + b] = static_cast<uint8_t>(from - b + r);
        }
    }
}

inline void viterbi_step(PyinPlan* p, uint32_t t, float unvoiced) noexcept {
    assert(t > 0u && t < p->cfg.max_frames);
    const uint32_t bins = p->bins;
    const float* prev = p->score[(t - 1u) & 1u];
    float* cur = p->score[t & 1u];
    uint8_t* back = p->back + static_cast<size_t>(t) * 2u * bins;
    move_scores(p, prev);
    float top = -1e30f;
    for (uint32_t v = 0; v < 2u; ++v) {
        for (uint32_t b = 0; b < bins; ++b) {
            const float same = p->moved[v * bins + b] + p->log_stay;
            const float other = p->moved[(1u - v) * bins + b] + p->log_switch;
            const uint32_t pv = other > same ? 1u - v : v;
            const float s = (other > same ? other : same) + (v == 0u ? p->obs[b] : unvoiced);
            cur[v * bins + b] = s;
            back[v * bins + b] = static_cast<uint8_t>(2u * p->moved_from[pv * bins + b] + pv);
            top = s > top ? s : top;
        }
    }
    for (uint32_t i = 0; i < 2u * bins; ++i) cur[i] -= top;  // keeps the scores bounded
}

// The kept candidate nearest to bin b (within one bin), else the bin centre.
inline float refine_f0(const PyinPlan* p, uint32_t t, uint32_t b) noexcept {
    const PyinCandidate* kept = p->kept + static_cast<size_t>(t) * kPyinKept;
    float f0 = 0.0f, prob = 0.0f;
    for (uint32_t i = 0; i < kPyinKept; ++i) {
        if (!(kept[i].f0 > 0.0f) || !(kept[i].prob > prob)) continue;
        const uint32_t cb = f0_bin(p, kept[i].f0);
        if (cb + 1u < b || cb > b + 1u) continue;
        f0 = kept[i].f0;
        prob = kept[i].prob;
    }
    if (f0 > 0.0f) return f0;
    const double oct = static_cast<double>(b) * kPyinCentsPerBin / 1200.0;
    return static_cast<float>(p->cfg.fmin * ::bolt::kernels::fdlibm::Exp::compute(oct * 0.6931471805599453));
}

inline void trace_back(const PyinPlan* p, uint32_t frames, float* f0) noexcept {
    const uint32_t bins = p->bins;
    const float* last = p->score[(frames - 1u) & 1u];
    uint32_t s = 0u;
    for (uint32_t i = 1; i < 2u * bins; ++i) s = last[i] > last[s] ? i : s;
    for (uint32_t t = frames; t-- > 0u;) {
        const uint32_t v = s / bins, b = s % bins;
        f0[t] = v == 0u ? refine_f0(p, t, b) : 0.0f;
        if (t == 0u) break;
        const uint8_t from = p->back[static_cast<size_t>(t) * 2u * bins + s];
        s = (from & 1u) * bins + b + (from >> 1) - kPyinReach;
        assert(s < 2u * bins);
    }
}

}  // namespace pyin_detail

// Track x[0..length): f0[t] in Hz, 0 where unvoiced; voiced_prob[t] (optional) is the frame's own
// probability before smoothing. Both hold pyin_num_frames(). Returns the frame count, 0 when the
// signal needs more than max_frames. Does not allocate; cost grows with length, so run it off the
// audio thread.
inline uint32_t pyin_track(PyinPlan* p, const float* x, uint32_t length, float* f0,
                           float* voiced_prob) noexcept {
    assert(p != nullptr && f0 != nullptr);
    assert(x != nullptr || length == 0u);
    const uint32_t frames = pyin_num_frames(p, length), n = p->cfg.frame;
    if (frames > p->cfg.max_frames) return 0u;
    const float init = pyin_detail::log_f(0.5 / p->bins);
    PyinCandidate cand[kPyinThresholds];
    for (uint32_t t = 0; t < frames; ++t) {
        const int64_t at = static_cast<int64_t>(t) * p->cfg.hop - static_cast<int64_t>(3u * (n / 8u));
        const bool inside = at >= 0 && at + static_cast<int64_t>(n) <= static_cast<int64_t>(length);
        const float* src = inside ? x + at : pyin_detail::padded_frame(p, x, length, at);
        const uint32_t count = pyin_frame(p, src, cand);
        pyin_detail::keep_best(p->kept + static_cast<size_t>(t) * kPyinKept, cand, count);
        float vp = 0.0f;
        const float unvoiced = pyin_detail::observe(p, cand, count, &vp);
        if (voiced_prob != nullptr) voiced_prob[t] = vp;
        if (t == 0u) {
            for (uint32_t b = 0; b < p->bins; ++b) {
                p->score[0][b] = init + p->obs[b];
                p->score[0][p->bins + b] = init + unvoiced;
            }
        } else {
            pyin_detail::viterbi_step(p, t, unvoiced);
        }
    }
    pyin_detail::trace_back(p, frames, f0);
    return frames;
}

}  // namespace dsp
}  // namespace bolt
