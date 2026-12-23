// bolt/kernels/dsp/stretch.h — Bolt's own time-stretch / pitch-shift engine
// (MAXX-39): key-lock for DJ decks and beat_stretch for samples.
//
// One engine, two independent controls:
//   time_ratio  = output duration / input duration   0.5 .. 2.0
//   pitch_ratio = output frequency / input frequency 0.5 .. 2.0 (+-12 st)
// Key-lock is pitch_ratio 1 with any time_ratio; pitch-shift is time_ratio 1.
//
// Design (docs/research/2026-12-18-time-stretch.md has the full note):
//   * Phase vocoder, fixed synthesis hop Hs = N/4, variable integer analysis
//     hop. Runs at the PV ratio s = time_ratio * pitch_ratio; a windowed-sinc
//     resampler then reads the PV output at speed pitch_ratio (skipped when
//     pitch_ratio == 1).
//   * Identity phase locking (Laroche & Dolson 1999): spectral peaks carry
//     the phase; every bin in a peak's region gets the peak's rotation. The
//     peak frequency is the parabolic-interpolated bin, refined by the
//     measured phase advance.
//   * Stereo coherence: the engine keeps ONE rotation per bin and applies it
//     to both channels (Y_c = X_c * e^{iR}), so inter-channel phase and level
//     differences of the input survive exactly. Mono-identical input gives
//     bit-identical channels.
//   * Transients: a time-domain HF onset detector feeds a "lock": the frames
//     that contain an onset run at local ratio 1 with the phase rotation
//     reset to 0, so the onset is copied, not smeared. The lock's offset is
//     chosen so the onset lands exactly where the ideal time map puts it;
//     the time spent at ratio 1 is repaid in the following frames. Onsets
//     closer together than that repayment allows play through the plain
//     vocoder: no frame runs more than max_ahead() ahead of the time map.
//
// Time map: output sample n holds input time n / time_ratio (at constant
// ratios since the last reset). There is no output offset; the cost is input
// lookahead (stretch_latency()). Ratio changes apply from the next frame
// (time) and the next output sample (pitch); the map stays continuous.
// Ratios set before the first frame after a reset (in either order) define
// the map from input 0.
//
// Realtime: make_stretch_state() allocates everything from an Arena;
// stretch_process() never allocates, locks, logs or makes a syscall. Results
// depend only on the input samples and the ratio sequence, never on how the
// input or output is split into calls (offline render == live render).
//
// Threading: one state per deck/voice, one thread at a time.

#pragma once

#include "bolt/bolt_arena.h"
#include "bolt/bolt_port.h"
#include "bolt/kernels/bolt_fdlibm_trig.h"
#include "bolt/kernels/dsp/dsp_approx.h"
#include "bolt/kernels/dsp/dsp_isa.h"
#include "bolt/kernels/dsp/dsp_limits.h"
#include "bolt/kernels/dsp/dsp_window.h"
#include "bolt/kernels/dsp/fft.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace bolt {
namespace dsp {

struct StretchConfig {
    uint32_t channels;     // 1 or 2
    uint32_t sample_rate;  // Hz; picks the frame size when frame_log2 == 0
    uint32_t frame_log2;   // 0 = auto (~43 ms), else 9..13
    uint32_t reserved;
};

struct StretchIo {
    uint32_t in_used;      // input frames consumed (<= in_frames)
    uint32_t out_written;  // output frames written (<= out_frames)
};

struct StretchState {
    // ---- shape, fixed at make time
    uint32_t channels, n, hs, bins;
    uint32_t in_cap, in_mask, ola_mask, pv_mask;
    uint32_t lookahead;   // input frames past a frame's ideal position it waits for
    uint32_t refractory;  // min gap between onsets
    float time_ratio, pitch_ratio;
    RealFftPlan* fft;
    float* win_a;  // analysis Hann
    float* win_s;  // synthesis Hann / 1.5 (OLA gain at overlap 4)
    float* in_ring[kStretchMaxChannels];
    float* ola[kStretchMaxChannels];
    float* pv[kStretchMaxChannels];
    float* xr[kStretchMaxChannels];  // current spectrum
    float* xi[kStretchMaxChannels];
    float* pr[kStretchMaxChannels];  // previous spectrum
    float* pi[kStretchMaxChannels];
    float* yr;  // rotated spectrum scratch
    float* yi;
    float* msum;  // sqrt(sum_c |X_c|^2)
    float* rot;   // phase rotation per bin (persists frame to frame)
    float* cr;    // cos(rot)
    float* sr;    // sin(rot)
    float* frame;
    uint32_t* peaks;
    float* peak_rot;
    float* rs_table;  // windowed sinc, kStretchResampleZeros * Res + 2 entries
    float taps[kStretchMaxTaps];
    // ---- stream
    int64_t in_end;  // input frames received since reset
    int64_t scan_t;  // next onset-detector block start
    int64_t last_onset;
    float last_x[kStretchMaxChannels];
    float ehist[kStretchOnsetHistory];
    uint32_t ehist_pos;
    uint32_t on_head, on_count;
    int64_t onsets[kStretchMaxOnsets];
    double P;        // ideal analysis position of the last frame (or the first one)
    int64_t p_prev;  // actual analysis position of the last frame
    int64_t in_keep; // oldest input frame kept in the ring (never moves back)
    int64_t q;       // next synthesis position; PV output < q is final
    int64_t t_last;  // last onset covered by a lock
    uint32_t have_prev, locked, lock_frames, reserved;
    int64_t u_int;  // resampler read position in PV samples
    double u_frac;
    uint64_t frames_run;  // counters (tests, metrics)
    uint64_t locks_run;
};

namespace stretch_detail {

inline constexpr double kTwoPi = 6.283185307179586476925286766559;
inline constexpr float kOnsetRatio = 8.0f;   // HF block energy vs recent mean (~9 dB)
inline constexpr float kOnsetFloor = 1e-4f;  // absolute HF energy floor per block
inline constexpr float kPeakFloor = 1e-5f;   // peak must exceed max magnitude * this
inline constexpr double kLockMinRatio = 0.25;  // lowest PV ratio (0.5 x 0.5); sets the lookahead
inline constexpr float kResampleCut = 0.95f;  // sinc cutoff, fraction of Nyquist

struct FramePlan {
    double P;
    int64_t p;
    int64_t ha;
    int64_t t_last;
    uint32_t locked;
    uint32_t lock_frames;
    uint32_t pops;
    uint32_t reserved;
};

inline uint32_t next_pow2(uint32_t v) noexcept {
    uint32_t p = 1u;
    while (p < v) p <<= 1u;
    return p;
}

inline uint32_t auto_frame_log2(uint32_t sample_rate) noexcept {
    // Closest power of two to 42.7 ms (2048 at 48 kHz).
    const double target = 0.0427 * static_cast<double>(sample_rate == 0u ? 48000u : sample_rate);
    uint32_t l = kStretchMinFrameLog2;
    while (l < kStretchMaxFrameLog2 && static_cast<double>(1u << l) * 1.41421356 < target) ++l;
    return l;
}

inline double princarg(double x) noexcept {
    return x - kTwoPi * std::floor(x / kTwoPi + 0.5);
}

inline double pv_ratio(const StretchState* st) noexcept {
    return static_cast<double>(st->time_ratio) * static_cast<double>(st->pitch_ratio);
}

inline int64_t onset_at(const StretchState* st, uint32_t i) noexcept {
    assert(i < st->on_count);
    return st->onsets[(st->on_head + i) % kStretchMaxOnsets];
}

inline int64_t max64(int64_t a, int64_t b) noexcept { return a > b ? a : b; }
inline int64_t min64(int64_t a, int64_t b) noexcept { return a < b ? a : b; }

inline float* alloc_f(::bolt::Arena* a, uint32_t count) noexcept {
    return static_cast<float*>(a->allocate(sizeof(float) * count, 64));
}

// Windowed sinc table: sinc(x) * Blackman(x / Z), x = i / Res, i <= Z*Res;
// two trailing zeros so a lookup at the edge interpolates to 0.
inline void fill_resample_table(float* t) noexcept {
    const uint32_t len = kStretchResampleZeros * kStretchResampleRes;
    for (uint32_t i = 0; i <= len; ++i) {
        const double x = static_cast<double>(i) / kStretchResampleRes;
        const double px = 3.14159265358979323846 * x;
        const double sinc = i == 0u ? 1.0 : ::bolt::kernels::fdlibm::Sin::compute(px) / px;
        const double w = kTwoPi * (0.5 + 0.5 * x / kStretchResampleZeros);
        const double bl = 0.42 - 0.5 * ::bolt::kernels::fdlibm::Cos::compute(w) +
                          0.08 * ::bolt::kernels::fdlibm::Cos::compute(2.0 * w);
        t[i] = static_cast<float>(sinc * bl);
    }
    t[len] = 0.0f;
    t[len + 1u] = 0.0f;
}

inline bool alloc_buffers(::bolt::Arena* a, StretchState* st) noexcept {
    const uint32_t n = st->n, b = st->bins;
    bool ok = true;
    for (uint32_t c = 0; c < st->channels; ++c) {
        st->in_ring[c] = alloc_f(a, st->in_cap);
        st->ola[c] = alloc_f(a, st->ola_mask + 1u);
        st->pv[c] = alloc_f(a, st->pv_mask + 1u);
        st->xr[c] = alloc_f(a, b);
        st->xi[c] = alloc_f(a, b);
        st->pr[c] = alloc_f(a, b);
        st->pi[c] = alloc_f(a, b);
        ok = ok && st->in_ring[c] && st->ola[c] && st->pv[c] && st->xr[c] && st->xi[c] &&
             st->pr[c] && st->pi[c];
    }
    st->win_a = alloc_f(a, n);
    st->win_s = alloc_f(a, n);
    st->yr = alloc_f(a, b);
    st->yi = alloc_f(a, b);
    st->msum = alloc_f(a, b);
    st->rot = alloc_f(a, b);
    st->cr = alloc_f(a, b);
    st->sr = alloc_f(a, b);
    st->frame = alloc_f(a, n);
    st->peaks = static_cast<uint32_t*>(a->allocate(sizeof(uint32_t) * b, 64));
    st->peak_rot = alloc_f(a, b);
    st->rs_table = alloc_f(a, kStretchResampleZeros * kStretchResampleRes + 2u);
    return ok && st->win_a && st->win_s && st->yr && st->yi && st->msum && st->rot && st->cr &&
           st->sr && st->frame && st->peaks && st->peak_rot && st->rs_table;
}

// First frame sits at q0 = -(N - Hs) so output 0 already has full overlap;
// its ideal analysis position maps frame centres: q + N/2 = s (P + N/2).
// Depends on the ratios, so it is redone whenever they change before the
// first frame runs (reset-then-set and set-then-reset give the same map).
inline void place_first_frame(StretchState* st) noexcept {
    assert(st->have_prev == 0u);
    const double s = pv_ratio(st);
    const double half = static_cast<double>(st->n) * 0.5;
    st->q = -static_cast<int64_t>(st->n - st->hs);
    st->P = (static_cast<double>(st->q) + half) / s - half;
    st->p_prev = static_cast<int64_t>(std::floor(st->P + 0.5));
    st->in_keep = st->p_prev - 2 * static_cast<int64_t>(st->n);  // p_prev - history()
    assert(st->in_keep >= -static_cast<int64_t>(4u * st->n));
}

}  // namespace stretch_detail

// Reset the stream (seek). Keeps the ratios; the next input frame is input
// time 0 and maps to output frame 0. Clears only per-stream state (the input
// ring's tail region that stands for negative time, the OLA and PV rings).
inline void stretch_reset(StretchState* st) noexcept {
    using namespace stretch_detail;
    assert(st != nullptr && st->n != 0u);
    const uint32_t pad = 4u * st->n;  // negative input times read as zeros
    for (uint32_t c = 0; c < st->channels; ++c) {
        std::memset(st->in_ring[c] + (st->in_cap - pad), 0, sizeof(float) * pad);
        std::memset(st->ola[c], 0, sizeof(float) * (st->ola_mask + 1u));
        std::memset(st->pv[c], 0, sizeof(float) * (st->pv_mask + 1u));
        st->last_x[c] = 0.0f;
    }
    std::memset(st->rot, 0, sizeof(float) * st->bins);
    for (uint32_t i = 0; i < kStretchOnsetHistory; ++i) st->ehist[i] = 0.0f;
    st->in_end = 0;
    st->scan_t = 0;
    st->last_onset = INT64_MIN / 2;
    st->ehist_pos = 0u;
    st->on_head = st->on_count = 0u;
    st->t_last = INT64_MIN / 2;
    st->have_prev = st->locked = st->lock_frames = 0u;
    place_first_frame(st);
    st->u_int = 0;
    st->u_frac = 0.0;
    st->frames_run = st->locks_run = 0u;
    assert(st->p_prev >= -static_cast<int64_t>(pad));
}

// NaN refuses both ratios without changing the stream. Otherwise set both
// ratios (clamped to the limits). Returns false if either was out
// of range. Safe on the audio thread between process() calls, before or
// after stretch_reset(): until the first frame runs the ratios also place
// the stream's start on the time map.
inline bool stretch_set_ratios(StretchState* st, float time_ratio, float pitch_ratio) noexcept {
    using namespace stretch_detail;
    assert(st != nullptr);
    if (std::isnan(time_ratio) || std::isnan(pitch_ratio)) return false;
    const bool ok = time_ratio >= kStretchMinTimeRatio && time_ratio <= kStretchMaxTimeRatio &&
                    pitch_ratio >= kStretchMinPitchRatio && pitch_ratio <= kStretchMaxPitchRatio;
    const float t = time_ratio < kStretchMinTimeRatio   ? kStretchMinTimeRatio
                    : time_ratio > kStretchMaxTimeRatio ? kStretchMaxTimeRatio
                                                        : time_ratio;
    const float p = pitch_ratio < kStretchMinPitchRatio   ? kStretchMinPitchRatio
                    : pitch_ratio > kStretchMaxPitchRatio ? kStretchMaxPitchRatio
                                                          : pitch_ratio;
    st->time_ratio = t;
    st->pitch_ratio = p;
    assert(st->time_ratio > 0.0f && st->pitch_ratio > 0.0f);
    if (st->have_prev == 0u && st->n != 0u) {
        // Re-place the first frame unless input already buffered would then
        // fall outside the ring (only a deck that pre-fills almost the whole
        // ring before asking for any output); that start keeps its old map.
        const int64_t old_p = st->p_prev, old_keep = st->in_keep;
        const double old_P = st->P;
        place_first_frame(st);
        if (st->in_end - st->in_keep > static_cast<int64_t>(st->in_cap)) {
            st->p_prev = old_p;
            st->in_keep = old_keep;
            st->P = old_P;
        }
    }
    return ok;
}

// Build a stretcher from `arena` (build time, never on the audio thread).
// Ratios start at 1. Returns nullptr on a bad config or OOM.
inline StretchState* make_stretch_state(::bolt::Arena* arena, const StretchConfig& cfg) noexcept {
    using namespace stretch_detail;
    assert(arena != nullptr);
    if (cfg.channels == 0u || cfg.channels > kStretchMaxChannels) return nullptr;
    const uint32_t l = cfg.frame_log2 == 0u ? auto_frame_log2(cfg.sample_rate) : cfg.frame_log2;
    if (l < kStretchMinFrameLog2 || l > kStretchMaxFrameLog2) return nullptr;
    StretchState* st = arena->allocate_array<StretchState>(1);
    if (st == nullptr) return nullptr;
    std::memset(static_cast<void*>(st), 0, sizeof(StretchState));
    st->channels = cfg.channels;
    st->n = 1u << l;
    st->hs = st->n / 4u;
    st->bins = st->n / 2u + 1u;
    st->in_cap = next_pow2(2u * kStretchMaxBlock + 16u * st->n + 1024u);
    st->in_mask = st->in_cap - 1u;
    st->ola_mask = 2u * st->n - 1u;
    st->pv_mask = 2u * st->n - 1u;
    // A lock decision looks at onsets up to P + N/2 + N/(2 s_min) = P + 2.5 N.
    st->lookahead = (5u * st->n) / 2u + 2u * kStretchOnsetBlock;
    st->refractory = st->n / 4u;
    // The onset queue must cover the whole input ring, or a big input call
    // could drop onsets that small calls would keep (determinism).
    if (static_cast<uint64_t>(kStretchMaxOnsets) * st->refractory < st->in_cap) return nullptr;
    st->fft = make_real_fft_plan(arena, st->n);
    if (st->fft == nullptr || !alloc_buffers(arena, st)) return nullptr;
    make_window(WindowKind::Hann, WindowSymmetry::Periodic, st->win_a, st->n);
    for (uint32_t i = 0; i < st->n; ++i) st->win_s[i] = st->win_a[i] / 1.5f;
    fill_resample_table(st->rs_table);
    stretch_set_ratios(st, 1.0f, 1.0f);
    stretch_reset(st);
    assert(st->hs * 4u == st->n);
    return st;
}

namespace stretch_detail {

// Half-width (PV samples) of the pitch resampler's kernel at the current
// pitch ratio; 0 on the straight-copy path (pitch_ratio == 1).
inline uint32_t resample_half_width(const StretchState* st) noexcept {
    const float fc = st->pitch_ratio > 1.0f ? kResampleCut / st->pitch_ratio : kResampleCut;
    const uint32_t w = static_cast<uint32_t>(std::ceil(kStretchResampleZeros / fc));
    assert(2u * w <= kStretchMaxTaps);
    return w;
}

}  // namespace stretch_detail

// Input frames the engine needs beyond the input time that maps to the next
// output sample (n / time_ratio): the deck must have read this far ahead.
// The output itself has no offset (see the time map above).
//
// Output n reads PV sample u = n * pitch_ratio (+ the resampler's half-width
// w), which is final once the frame at synthesis position q = u + w has run
// (worst alignment of the Hs grid). That frame's ideal analysis position is
// P = (q + N/2) / s - N/2 and it waits for input up to P + lookahead; every
// frame, lock frames included, reads inside that (plan_frame keeps
// p + N <= P + lookahead). So the lookahead past n / time_ratio is
// lookahead - N/2 + (N/2 + w) / s, plus one for rounding.
inline uint32_t stretch_latency(const StretchState* st) noexcept {
    using namespace stretch_detail;
    assert(st != nullptr && st->n != 0u);
    const double s = pv_ratio(st);
    const double half = static_cast<double>(st->n) * 0.5;
    const bool direct = st->pitch_ratio == 1.0f && st->u_frac == 0.0;
    const double w = direct ? 0.0 : static_cast<double>(resample_half_width(st));
    const double la = static_cast<double>(st->lookahead) - half + (half + w) / s + 1.0;
    assert(la > 0.0);
    return static_cast<uint32_t>(std::ceil(la));
}

namespace stretch_detail {

// Input history kept behind the last analysis frame: a lock may start up to
// this far back (stretching at PV ratios > 1.5 re-reads input before an onset).
inline int64_t history(const StretchState* st) noexcept { return 2 * static_cast<int64_t>(st->n); }

// Input frames still free in the ring. The oldest frame kept, in_keep, is
// the furthest back any frame has had history: p - history() of the most
// advanced frame so far. It never moves back, so a lock that jumps back
// (p_prev drops) never reads input that a full ring has overwritten.
inline uint32_t input_free(const StretchState* st) noexcept {
    const int64_t used = st->in_end - st->in_keep;
    assert(used >= 0 && used <= static_cast<int64_t>(st->in_cap));
    return static_cast<uint32_t>(static_cast<int64_t>(st->in_cap) - used);
}

inline void push_input(StretchState* st, const float* const* in, uint32_t n) noexcept {
    assert(in != nullptr || n == 0u);
    assert(n <= input_free(st));
    const uint32_t start = static_cast<uint32_t>(static_cast<uint64_t>(st->in_end) & st->in_mask);
    const uint32_t first = n < st->in_cap - start ? n : st->in_cap - start;
    for (uint32_t c = 0; c < st->channels; ++c) {
        std::memcpy(st->in_ring[c] + start, in[c], sizeof(float) * first);
        std::memcpy(st->in_ring[c], in[c] + first, sizeof(float) * (n - first));
    }
    st->in_end += n;
}

inline void push_onset(StretchState* st, int64_t t) noexcept {
    assert(st->on_count <= kStretchMaxOnsets);
    if (st->on_count == kStretchMaxOnsets) return;  // unreachable by the make-time check
    st->onsets[(st->on_head + st->on_count) % kStretchMaxOnsets] = t;
    ++st->on_count;
    st->last_onset = t;
}

// One 64-sample block: HF energy = sum of squared first differences over
// channels; the onset time is the sample with the largest difference.
inline void scan_block(StretchState* st, int64_t t0) noexcept {
    float e = 0.0f, best = -1.0f;
    uint32_t at = 0u;
    for (uint32_t i = 0; i < kStretchOnsetBlock; ++i) {
        const uint32_t idx = static_cast<uint32_t>(static_cast<uint64_t>(t0 + i) & st->in_mask);
        float d2 = 0.0f;
        for (uint32_t c = 0; c < st->channels; ++c) {
            const float x = st->in_ring[c][idx];
            const float d = x - st->last_x[c];
            st->last_x[c] = x;
            d2 += d * d;
        }
        e += d2;
        at = d2 > best ? i : at;
        best = d2 > best ? d2 : best;
    }
    float mean = 0.0f;
    for (uint32_t h = 0; h < kStretchOnsetHistory; ++h) mean += st->ehist[h];
    mean *= 1.0f / static_cast<float>(kStretchOnsetHistory);
    const int64_t t = t0 + at;
    const bool onset = e > kOnsetRatio * mean && e > kOnsetFloor &&
                       t - st->last_onset >= static_cast<int64_t>(st->refractory);
    if (onset) push_onset(st, t);
    st->ehist[st->ehist_pos] = e;
    st->ehist_pos = (st->ehist_pos + 1u) % kStretchOnsetHistory;
}

inline void scan_onsets(StretchState* st) noexcept {
    assert(st->scan_t % kStretchOnsetBlock == 0);
    const int64_t blocks = (st->in_end - st->scan_t) / kStretchOnsetBlock;
    assert(blocks <= static_cast<int64_t>(st->in_cap / kStretchOnsetBlock));
    for (int64_t b = 0; b < blocks; ++b) {
        scan_block(st, st->scan_t);
        st->scan_t += kStretchOnsetBlock;
    }
}

// How far a frame may sit ahead of its ideal position P. A lock frame runs
// at local ratio 1, so at PV ratios > 1 each one moves the analysis ahead of
// P by Hs (1 - 1/s), repaid by the slower normal hops after it. With onsets
// closer than a lock's length, locks would chain and never repay: the stream
// would drift off the time map without bound and need input past what
// stretch_input_needed() asks for (a stall). So a lock that would put a
// frame more than this far ahead is cut (or not started); its onsets play
// through the plain vocoder instead. N/2 never cuts the lock of an isolated
// onset (it ends at most (N/2)(1 - 1/s) ahead); at s < 1 a lock's first
// frame is placed ahead on purpose, by less than (N/2)(1/s - 1), so that is
// allowed too. The cap keeps p + N <= P + lookahead, the input every
// decision already waits for.
inline double max_ahead(const StretchState* st, double s) noexcept {
    const double half = static_cast<double>(st->n) * 0.5;
    const double want = half + (s < 1.0 ? half * (1.0 / s - 1.0) : 0.0);
    const double cap = static_cast<double>(st->lookahead) - static_cast<double>(st->n);
    return want < cap ? want : cap;
}

// Analysis hop when no lock is active: track the ideal position P, catching
// up by at most +-50% of the nominal hop per frame.
inline int64_t normal_hop(const StretchState* st, double P, double hs_a) noexcept {
    const double lo_d = std::floor(0.5 * hs_a);
    const double hi_d = std::ceil(1.5 * hs_a);
    const int64_t lo = max64(1, static_cast<int64_t>(lo_d));
    const int64_t hi = min64(static_cast<int64_t>(hi_d), 2 * static_cast<int64_t>(st->n));
    const int64_t want = static_cast<int64_t>(std::floor(P - static_cast<double>(st->p_prev) + 0.5));
    assert(lo <= hi);
    return want < lo ? lo : (want > hi ? hi : want);
}

// Absorb every pending onset (from index i) that the frame at `p` contains.
inline uint32_t absorb(const StretchState* st, FramePlan* fp, uint32_t i, int64_t p) noexcept {
    while (i < st->on_count && onset_at(st, i) < p + st->n &&
           fp->lock_frames <= kStretchMaxLockFrames) {
        fp->t_last = max64(fp->t_last, onset_at(st, i));
        ++i;
    }
    return i;
}

inline void plan_locked(const StretchState* st, FramePlan* fp, double s, int64_t p_n) noexcept {
    assert(st->locked != 0u);
    const int64_t p_l = st->p_prev + st->hs;
    fp->lock_frames = st->lock_frames + 1u;
    const uint32_t i = absorb(st, fp, 0u, p_l);
    // Unlock once a normal frame no longer contains a locked onset, or the
    // lock has run too far ahead of the time map.
    const bool too_far = static_cast<double>(p_l) - fp->P > max_ahead(st, s);
    if (p_n > fp->t_last || fp->lock_frames > kStretchMaxLockFrames || too_far) {
        fp->t_last = st->t_last;
        fp->lock_frames = 0u;
        return;
    }
    fp->locked = 1u;
    fp->p = p_l;
    fp->pops = i;
}

// Start a lock on the next onset just before any frame would contain it. A
// locked frame at p maps input t to output t + (q - p); choosing
// q - p = ideal_out(t_c) - t_c puts the onset exactly on the ideal time map.
// That frame is ahead of the nominal one when s < 1 and behind it (a bounded
// jump back into the history) when s > 1.
inline void plan_unlocked(const StretchState* st, FramePlan* fp, double s, int64_t p_n) noexcept {
    const int64_t n = st->n;
    uint32_t i = 0u;
    while (i < st->on_count && onset_at(st, i) < st->p_prev + n) ++i;  // already passed
    fp->p = p_n;
    fp->pops = i;
    if (s < kLockMinRatio || i >= st->on_count) return;
    const int64_t tc = onset_at(st, i);
    const double half = static_cast<double>(n) * 0.5;
    const double pl_d = static_cast<double>(tc) - half -
                        (static_cast<double>(tc) - fp->P - half) * s;
    int64_t pl = static_cast<int64_t>(std::floor(pl_d + 0.5));
    pl = max64(pl, max64(st->in_keep + 1, st->t_last + 1));
    if (pl > tc) {  // cannot place this onset any more: let it pass
        fp->pops = i + 1u;
        return;
    }
    if (pl + n <= tc && p_n + n <= tc) return;  // no frame reaches it yet
    if (static_cast<double>(pl) - fp->P > max_ahead(st, s)) {
        // Still repaying an earlier lock (dense onsets): this onset cannot be
        // locked without drifting off the map, so it plays through unlocked.
        fp->pops = i + 1u;
        return;
    }
    fp->locked = 1u;
    fp->p = pl;
    fp->lock_frames = 1u;
    fp->t_last = tc;
    fp->pops = absorb(st, fp, i + 1u, pl);
}

// Decide the next frame's analysis position without touching the state.
// False when the input needed for a decision that is independent of call
// sizes has not arrived yet.
inline bool plan_frame(const StretchState* st, FramePlan* fp) noexcept {
    assert(st != nullptr && fp != nullptr);
    const double s = pv_ratio(st);
    const double hs_a = static_cast<double>(st->hs) / s;
    const double P = st->have_prev ? st->P + hs_a : st->P;
    if (static_cast<double>(st->in_end) < std::ceil(P) + st->lookahead) return false;
    *fp = FramePlan{};
    fp->P = P;
    fp->t_last = st->t_last;
    if (!st->have_prev) {
        fp->p = static_cast<int64_t>(std::floor(P + 0.5));
    } else {
        const int64_t p_n = st->p_prev + normal_hop(st, P, hs_a);
        if (st->locked != 0u) plan_locked(st, fp, s, p_n);
        if (fp->locked == 0u) plan_unlocked(st, fp, s, p_n);
    }
    fp->ha = fp->p - st->p_prev;
    assert(!st->have_prev || fp->locked != 0u || fp->ha >= 1);
    // No frame reads past the input this decision waited for (max_ahead), so
    // stretch_input_needed() and stretch_latency() cover every frame. A
    // ratio change can leave the previous frame further ahead than the new
    // cap; normal hops only shrink that, and it stays under lookahead - N.
    assert(fp->p + static_cast<int64_t>(st->n) <=
           static_cast<int64_t>(std::ceil(P)) + static_cast<int64_t>(st->lookahead) + 1);
    return fp->p + static_cast<int64_t>(st->n) <= st->in_end;
}

inline void commit_plan(StretchState* st, const FramePlan& fp) noexcept {
    assert(fp.pops <= st->on_count);
    st->P = fp.P;
    st->p_prev = fp.p;
    st->in_keep = max64(st->in_keep, fp.p - history(st));
    st->have_prev = 1u;
    st->locks_run += (fp.locked != 0u && st->locked == 0u) ? 1u : 0u;
    st->locked = fp.locked;
    st->lock_frames = fp.locked != 0u ? fp.lock_frames : 0u;
    st->t_last = fp.locked != 0u ? fp.t_last : st->t_last;
    st->on_head = (st->on_head + fp.pops) % kStretchMaxOnsets;
    st->on_count -= fp.pops;
    ++st->frames_run;
}

// Window the input at p and take each channel's spectrum into xr / xi.
template <class Isa>
inline void analyze(StretchState* st, int64_t p) noexcept {
    assert(p + static_cast<int64_t>(st->n) <= st->in_end);
    assert(st->in_end - p <= static_cast<int64_t>(st->in_cap));
    assert(p >= st->in_keep);
    const uint32_t n = st->n;
    const uint32_t start = static_cast<uint32_t>(static_cast<uint64_t>(p) & st->in_mask);
    const uint32_t first = n < st->in_cap - start ? n : st->in_cap - start;
    float* BOLT_RESTRICT f = st->frame;
    const float* BOLT_RESTRICT w = st->win_a;
    for (uint32_t c = 0; c < st->channels; ++c) {
        const float* BOLT_RESTRICT a = st->in_ring[c] + start;
        const float* BOLT_RESTRICT b = st->in_ring[c];
        for (uint32_t i = 0; i < first; ++i) f[i] = a[i] * w[i];
        for (uint32_t i = first; i < n; ++i) f[i] = b[i - first] * w[i];
        rfft_forward_isa<Isa>(st->fft, f, st->xr[c], st->xi[c]);
    }
}

// msum[k] = sqrt(sum_c |X_c[k]|^2); returns the maximum.
inline float magnitudes(StretchState* st) noexcept {
    assert(st->channels >= 1u);
    float* BOLT_RESTRICT m = st->msum;
    const uint32_t b = st->bins;
    for (uint32_t k = 0; k < b; ++k) m[k] = 0.0f;
    for (uint32_t c = 0; c < st->channels; ++c) {
        const float* BOLT_RESTRICT re = st->xr[c];
        const float* BOLT_RESTRICT im = st->xi[c];
        for (uint32_t k = 0; k < b; ++k) m[k] += re[k] * re[k] + im[k] * im[k];
    }
    float mx = 0.0f;
    for (uint32_t k = 0; k < b; ++k) {
        m[k] = std::sqrt(m[k]);
        mx = m[k] > mx ? m[k] : mx;
    }
    assert(mx >= 0.0f);
    return mx;
}

// Local maxima over +-2 bins above the floor. Branch-free append.
inline uint32_t pick_peaks(StretchState* st, float mx) noexcept {
    const float* BOLT_RESTRICT m = st->msum;
    uint32_t* BOLT_RESTRICT pk = st->peaks;
    const float floor_v = mx * kPeakFloor + 1e-20f;
    uint32_t np = 0u;
    for (uint32_t k = 2; k + 2u < st->bins; ++k) {
        const float v = m[k];
        const bool is_pk = v > m[k - 1u] && v >= m[k + 1u] && v > m[k - 2u] && v >= m[k + 2u] &&
                           v > floor_v;
        pk[np] = k;
        np += is_pk ? 1u : 0u;
    }
    assert(np <= st->bins);
    return np;
}

// New rotation at one peak: R += w * (Hs - Ha), with w the peak's
// instantaneous frequency (rad/sample) from the dominant channel.
inline float peak_rotation(const StretchState* st, uint32_t k, int64_t ha) noexcept {
    assert(k >= 1u && k + 1u < st->bins);
    assert(ha >= 1);
    const float a = st->msum[k - 1u], b = st->msum[k], c = st->msum[k + 1u];
    const float den = a - 2.0f * b + c;
    const float delta = den < 0.0f ? 0.5f * (a - c) / den : 0.0f;
    uint32_t ch = 0u;
    if (st->channels == 2u) {
        const float p0 = st->xr[0][k] * st->xr[0][k] + st->xi[0][k] * st->xi[0][k];
        const float p1 = st->xr[1][k] * st->xr[1][k] + st->xi[1][k] * st->xi[1][k];
        ch = p1 > p0 ? 1u : 0u;
    }
    const float xr = st->xr[ch][k], xi = st->xi[ch][k];
    const float qr = st->pr[ch][k], qi = st->pi[ch][k];
    const float dphi = atan2_approx(xi * qr - xr * qi, xr * qr + xi * qi);
    const double h = static_cast<double>(ha);
    const double w_est = kTwoPi * (static_cast<double>(k) + delta) / static_cast<double>(st->n);
    const double w = w_est + princarg(static_cast<double>(dphi) - w_est * h) / h;
    const double r = static_cast<double>(st->rot[k]) + w * (static_cast<double>(st->hs) - h);
    return static_cast<float>(princarg(r));
}

// Identity phase locking: each bin takes its nearest peak's rotation.
inline void fill_regions(StretchState* st, uint32_t np) noexcept {
    assert(np >= 1u && np <= st->bins);
    for (uint32_t i = 0; i < np; ++i) {
        const uint32_t lo = i == 0u ? 0u : (st->peaks[i - 1u] + st->peaks[i]) / 2u + 1u;
        const uint32_t hi = i + 1u == np ? st->bins - 1u : (st->peaks[i] + st->peaks[i + 1u]) / 2u;
        const float r = st->peak_rot[i];
        float s, c;
        sincos_approx(r, &s, &c);
        for (uint32_t k = lo; k <= hi; ++k) {
            st->rot[k] = r;
            st->cr[k] = c;
            st->sr[k] = s;
        }
    }
}

inline void reset_rotation(StretchState* st) noexcept {
    assert(st->bins > 0u);
    for (uint32_t k = 0; k < st->bins; ++k) {
        st->rot[k] = 0.0f;
        st->cr[k] = 1.0f;
        st->sr[k] = 0.0f;
    }
}

inline void update_rotation(StretchState* st, int64_t ha) noexcept {
    assert(st->have_prev != 0u && ha >= 1);
    const float mx = magnitudes(st);
    const uint32_t np = pick_peaks(st, mx);
    if (np == 0u) {
        reset_rotation(st);
        return;
    }
    for (uint32_t i = 0; i < np; ++i) st->peak_rot[i] = peak_rotation(st, st->peaks[i], ha);
    fill_regions(st, np);
}

// Rotate (unless the phase is reset), inverse FFT, window, overlap-add at q.
template <class Isa>
inline void synthesize(StretchState* st, bool reset_phase) noexcept {
    assert(st->q > INT64_MIN / 4);
    const uint32_t n = st->n, b = st->bins;
    const uint32_t start = static_cast<uint32_t>(static_cast<uint64_t>(st->q) & st->ola_mask);
    const uint32_t first = n < st->ola_mask + 1u - start ? n : st->ola_mask + 1u - start;
    const float* BOLT_RESTRICT ws = st->win_s;
    const float* BOLT_RESTRICT f = st->frame;
    for (uint32_t c = 0; c < st->channels; ++c) {
        const float* sr_in = st->xr[c];
        const float* si_in = st->xi[c];
        if (!reset_phase) {
            const float* BOLT_RESTRICT xr = st->xr[c];
            const float* BOLT_RESTRICT xi = st->xi[c];
            const float* BOLT_RESTRICT cr = st->cr;
            const float* BOLT_RESTRICT sn = st->sr;
            float* BOLT_RESTRICT yr = st->yr;
            float* BOLT_RESTRICT yi = st->yi;
            for (uint32_t k = 0; k < b; ++k) {
                yr[k] = xr[k] * cr[k] - xi[k] * sn[k];
                yi[k] = xr[k] * sn[k] + xi[k] * cr[k];
            }
            sr_in = yr;
            si_in = yi;
        }
        rfft_inverse_isa<Isa>(st->fft, sr_in, si_in, st->frame);
        float* BOLT_RESTRICT oa = st->ola[c] + start;
        float* BOLT_RESTRICT ob = st->ola[c];
        for (uint32_t i = 0; i < first; ++i) oa[i] += f[i] * ws[i];
        for (uint32_t i = first; i < n; ++i) ob[i - first] += f[i] * ws[i];
    }
}

// Samples [q, q + Hs) are final: move them to the PV ring, clear the OLA.
inline void emit_hop(StretchState* st) noexcept {
    assert(st->hs <= st->pv_mask + 1u);
    assert(st->hs <= st->ola_mask + 1u);
    for (uint32_t c = 0; c < st->channels; ++c) {
        float* BOLT_RESTRICT o = st->ola[c];
        float* BOLT_RESTRICT v = st->pv[c];
        for (uint32_t i = 0; i < st->hs; ++i) {
            const uint64_t t = static_cast<uint64_t>(st->q + i);
            v[t & st->pv_mask] = o[t & st->ola_mask];
            o[t & st->ola_mask] = 0.0f;
        }
    }
    st->q += st->hs;
}

inline void swap_spectra(StretchState* st) noexcept {
    assert(st->channels <= kStretchMaxChannels);
    for (uint32_t c = 0; c < st->channels; ++c) {
        float* t = st->xr[c];
        st->xr[c] = st->pr[c];
        st->pr[c] = t;
        t = st->xi[c];
        st->xi[c] = st->pi[c];
        st->pi[c] = t;
    }
}

// One synthesis frame. False (state untouched) when input is short.
template <class Isa>
inline bool run_frame(StretchState* st) noexcept {
    assert(st != nullptr && st->fft != nullptr);
    FramePlan fp;
    if (!plan_frame(st, &fp)) return false;
    analyze<Isa>(st, fp.p);
    const bool reset_phase = fp.locked != 0u || st->have_prev == 0u;
    if (reset_phase) {
        reset_rotation(st);
    } else {
        update_rotation(st, fp.ha);
    }
    synthesize<Isa>(st, reset_phase);
    swap_spectra(st);
    commit_plan(st, fp);
    emit_hop(st);
    assert(st->p_prev == fp.p);
    return true;
}

// Fill st->taps for the read position (u_int + u_frac); returns the tap
// count. Taps cover PV samples u_int - W + 1 .. u_int + W, normalised to
// unit DC gain.
inline uint32_t make_taps(StretchState* st, uint32_t w, float fc) noexcept {
    assert(2u * w <= kStretchMaxTaps);
    assert(fc > 0.0f && fc <= 1.0f);
    const float scale = fc * static_cast<float>(kStretchResampleRes);
    const uint32_t last = kStretchResampleZeros * kStretchResampleRes;
    const float frac = static_cast<float>(st->u_frac);
    float sum = 0.0f;
    for (uint32_t j = 0; j < 2u * w; ++j) {
        float d = static_cast<float>(static_cast<int32_t>(j) - static_cast<int32_t>(w) + 1) - frac;
        d = d < 0.0f ? -d : d;
        const float x = d * scale;
        uint32_t i = static_cast<uint32_t>(x);
        i = i < last ? i : last;
        const float t = x - static_cast<float>(i);
        const float v = st->rs_table[i] + t * (st->rs_table[i + 1u] - st->rs_table[i]);
        st->taps[j] = v;
        sum += v;
    }
    const float inv = 1.0f / sum;
    for (uint32_t j = 0; j < 2u * w; ++j) st->taps[j] *= inv;
    return 2u * w;
}

inline void advance_read(StretchState* st, double step) noexcept {
    st->u_frac += step;
    const double whole = std::floor(st->u_frac);
    st->u_int += static_cast<int64_t>(whole);
    st->u_frac -= whole;
}

// Resample PV output at speed pitch_ratio into out[.][at ..]; stops when the
// PV ring runs dry. Returns frames written.
inline uint32_t resample_out(StretchState* st, float* const* out, uint32_t at,
                             uint32_t want) noexcept {
    const double step = static_cast<double>(st->pitch_ratio);
    const float fc = st->pitch_ratio > 1.0f ? kResampleCut / st->pitch_ratio : kResampleCut;
    const uint32_t w = resample_half_width(st);
    uint32_t done = 0u;
    while (done < want && st->u_int + static_cast<int64_t>(w) < st->q) {
        const uint32_t nt = make_taps(st, w, fc);
        const int64_t j0 = st->u_int - static_cast<int64_t>(w) + 1;
        for (uint32_t c = 0; c < st->channels; ++c) {
            const float* BOLT_RESTRICT v = st->pv[c];
            float acc = 0.0f;
            for (uint32_t j = 0; j < nt; ++j) {
                acc += v[static_cast<uint64_t>(j0 + j) & st->pv_mask] * st->taps[j];
            }
            out[c][at + done] = acc;
        }
        advance_read(st, step);
        ++done;
    }
    return done;
}

// pitch_ratio == 1 on an integer read position: a straight copy.
inline uint32_t copy_out(StretchState* st, float* const* out, uint32_t at, uint32_t want) noexcept {
    assert(st->u_frac == 0.0);
    const int64_t avail = st->q - st->u_int;
    const uint32_t take = avail <= 0 ? 0u : (avail < want ? static_cast<uint32_t>(avail) : want);
    for (uint32_t c = 0; c < st->channels; ++c) {
        for (uint32_t i = 0; i < take; ++i) {
            out[c][at + i] = st->pv[c][static_cast<uint64_t>(st->u_int + i) & st->pv_mask];
        }
    }
    st->u_int += take;
    assert(avail <= 0 || st->u_int <= st->q);
    return take;
}

}  // namespace stretch_detail

// Input frames to feed so that the next stretch_process() asking for
// out_frames (<= kStretchMaxBlock) writes all of them. A safe upper bound:
// extra input stays buffered for later calls. Never more than the free ring.
inline uint32_t stretch_input_needed(const StretchState* st, uint32_t out_frames) noexcept {
    using namespace stretch_detail;
    assert(st != nullptr);
    assert(out_frames <= kStretchMaxBlock);
    const double s = pv_ratio(st);
    const double hs_a = static_cast<double>(st->hs) / s;
    const double u_end = static_cast<double>(st->u_int) + st->u_frac +
                         static_cast<double>(out_frames) * st->pitch_ratio + kStretchMaxTaps / 2 + 2;
    const double frames = std::ceil((u_end - static_cast<double>(st->q)) / st->hs);
    const double f = frames > 0.0 ? frames : 0.0;
    const double base = st->have_prev ? st->P : st->P - hs_a;
    const double p_last = base + f * hs_a;
    const double need = std::ceil(p_last) + st->lookahead + 2.0 * st->n;
    const double more = need - static_cast<double>(st->in_end);
    const uint32_t free_frames = input_free(st);
    if (more <= 0.0) return 0u;
    return more >= free_frames ? free_frames : static_cast<uint32_t>(more);
}

// Consume up to in_frames of input (planar, in[c][i]) and write up to
// out_frames of output (planar). Never allocates. Returns what was used and
// written; out_written < out_frames only when the input ran short.
template <class Isa>
inline StretchIo stretch_process_isa(StretchState* st, const float* const* in, uint32_t in_frames,
                                     float* const* out, uint32_t out_frames) noexcept {
    using namespace stretch_detail;
    assert(st != nullptr && st->fft != nullptr);
    assert(out != nullptr || out_frames == 0u);
    const uint32_t free_frames = input_free(st);
    const uint32_t take = in_frames < free_frames ? in_frames : free_frames;
    push_input(st, in, take);
    scan_onsets(st);
    uint32_t done = 0u;
    // Bounded: every pass writes output or runs a frame; frames are bounded
    // by the input ring.
    for (uint32_t guard = 0; guard < out_frames + st->in_cap && done < out_frames; ++guard) {
        const bool direct = st->pitch_ratio == 1.0f && st->u_frac == 0.0;
        done += direct ? copy_out(st, out, done, out_frames - done)
                       : resample_out(st, out, done, out_frames - done);
        if (done < out_frames && !run_frame<Isa>(st)) break;
    }
    assert(done <= out_frames);
    return StretchIo{take, done};
}

inline StretchIo stretch_process(StretchState* st, const float* const* in, uint32_t in_frames,
                                 float* const* out, uint32_t out_frames) noexcept {
    return stretch_process_isa<DefaultIsa>(st, in, in_frames, out, out_frames);
}

}  // namespace dsp
}  // namespace bolt
