// bolt/kernels/dsp/psola.h — TD-PSOLA pitch and time modification for one voice (MAXX-63).
//
// E. Moulines, F. Charpentier, "Pitch-synchronous waveform processing techniques for text-to-speech
// synthesis using diphones", Speech Communication 9 (1990). Written from the paper.
//
// Two steps, both offline-shaped (whole buffer in, whole buffer out), deterministic, no allocation:
//   psola_mark()   one pitch mark per period from an f0 track (pyin.h): the first mark of a voiced
//                  run sits on a waveform peak, each next one a period later at the lag where the
//                  waveform correlates best with itself. Unvoiced stretches get a mark every 5 ms.
//   psola_synth()  copies two-period grains, one per output pitch period, from the mark nearest to
//                  the wanted input time. Spacing sets the pitch; the grain keeps its own spectrum,
//                  so the formants stay put. That is the point: a resampler moves them.
//
// Marks are fractional: rounding them to samples would put up to 1% jitter on a high voice. Grain
// windows are Hann halves that reach exactly to the neighbouring marks, so they sum to one when the
// spacing is unchanged; ratios of 1 therefore return the input to about 1e-6.
//
// Limits of the method: one voice at a time (a chord has no single period), best within about 7
// semitones. A repeated unvoiced grain is played backwards every other time, which breaks up the
// buzz that plain repetition gives noise.

#pragma once

#include "bolt/bolt_port.h"
#include "bolt/kernels/dsp/dsp_limits.h"
#include "bolt/kernels/dsp/dsp_math.h"

#include <cassert>
#include <cmath>
#include <cstdint>

namespace bolt {
namespace dsp {

struct PsolaMark {
    double  pos;     // samples from the start of the input; may lie just outside it
    uint8_t voiced;
};

struct PsolaF0 {
    const float* f0;     // Hz per frame, 0 = unvoiced (pyin_track)
    uint32_t     frames;
    uint32_t     hop;    // samples per frame; frame t describes sample t * hop
    double       sample_rate;
};

struct PsolaParams {
    float time_ratio = 1.0f;          // output length / input length
    float pitch_ratio = 1.0f;         // output f0 / input f0
    float formant_ratio = 1.0f;       // > 1 moves the formants up
    const float* ratio_track = nullptr;  // optional: pitch ratio per f0 frame, times pitch_ratio
};

namespace psola_detail {

inline float f0_at(const PsolaF0& t, double pos) noexcept {
    assert(t.frames > 0u && t.hop > 0u);
    const double f = pos / t.hop + 0.5;
    if (!(f > 0.0)) return t.f0[0];
    if (f >= t.frames) return t.f0[t.frames - 1u];
    return t.f0[static_cast<uint32_t>(f)];
}

// Voiced period in samples at pos; 0 when unvoiced.
inline double period_at(const PsolaF0& t, double pos) noexcept {
    const float f = f0_at(t, pos);
    if (!(f > 0.0f)) return 0.0;
    const double p = t.sample_rate / f;
    return p < kPsolaMinPeriod ? kPsolaMinPeriod : (p > kPsolaMaxPeriod ? kPsolaMaxPeriod : p);
}

inline float sample_or_zero(const float* x, uint32_t n, int64_t i) noexcept {
    return i >= 0 && i < static_cast<int64_t>(n) ? x[i] : 0.0f;
}

// x at a fractional position, 4-point Hermite; exact on integers, zero outside.
inline float read_at(const float* x, uint32_t n, double pos) noexcept {
    const double fl = std::floor(pos);
    const int64_t i = static_cast<int64_t>(fl);
    const float f = static_cast<float>(pos - fl);
    const float x0 = sample_or_zero(x, n, i);
    if (f == 0.0f) return x0;
    const float xm1 = sample_or_zero(x, n, i - 1), x1 = sample_or_zero(x, n, i + 1);
    const float x2 = sample_or_zero(x, n, i + 2);
    const float c1 = 0.5f * (x1 - xm1);
    const float c2 = xm1 - 2.5f * x0 + 2.0f * x1 - 0.5f * x2;
    const float c3 = 0.5f * (x2 - xm1) + 1.5f * (x0 - x1);
    return ((c3 * f + c2) * f + c1) * f + x0;
}

// Normalised correlation of one period around a with one around b.
inline double similarity(const float* x, uint32_t n, int64_t a, int64_t b, int64_t half) noexcept {
    double ab = 0.0, bb = 0.0;
    for (int64_t j = -half; j <= half; ++j) {
        const double u = sample_or_zero(x, n, a + j), v = sample_or_zero(x, n, b + j);
        ab += u * v;
        bb += v * v;
    }
    return bb > 0.0 ? ab / std::sqrt(bb) : 0.0;
}

// The mark after `pos`: about one period on, at the best-matching lag within +-15%.
inline double next_voiced(const float* x, uint32_t n, double pos, double period) noexcept {
    assert(period >= kPsolaMinPeriod && period <= kPsolaMaxPeriod);
    const int64_t a = static_cast<int64_t>(std::floor(pos + 0.5));
    const int64_t half = static_cast<int64_t>(0.5 * period);
    const int64_t mid = static_cast<int64_t>(std::floor(period + 0.5));
    const int64_t reach = static_cast<int64_t>(0.15 * period) + 1;
    double best = -1.0;
    int64_t at = mid;
    for (int64_t l = mid - reach; l <= mid + reach; ++l) {
        const double s = similarity(x, n, a, a + l, half);
        at = s > best ? l : at;
        best = s > best ? s : best;
    }
    if (!(best > 0.0)) return pos + period;
    const double lo = similarity(x, n, a, a + at - 1, half), hi = similarity(x, n, a, a + at + 1, half);
    const double den = lo - 2.0 * best + hi;
    double off = den < 0.0 ? 0.5 * (lo - hi) / den : 0.0;
    off = off < -0.5 ? -0.5 : (off > 0.5 ? 0.5 : off);
    return pos + static_cast<double>(at) + off;
}

// Largest |x| within one period from pos: where a voiced run's first mark goes.
inline double anchor(const float* x, uint32_t n, double pos, double period) noexcept {
    int64_t at = static_cast<int64_t>(std::ceil(pos));
    const int64_t end = at + static_cast<int64_t>(period);
    float best = -1.0f;
    for (int64_t i = at; i < end; ++i) {
        const float v = std::fabs(sample_or_zero(x, n, i));
        at = v > best ? i : at;
        best = v > best ? v : best;
    }
    return static_cast<double>(at);
}

}  // namespace psola_detail

// Upper bound on the marks psola_mark() writes for n samples of voice below fmax Hz.
inline uint32_t psola_max_marks(uint32_t n, double sample_rate, float fmax) noexcept {
    assert(sample_rate > 0.0 && fmax > 0.0f);
    const double p = sample_rate / fmax, u = sample_rate / 200.0;
    double least = p < u ? p : u;
    least = 0.5 * (least > kPsolaMinPeriod ? least : kPsolaMinPeriod);  // an anchor may sit half a period on
    return static_cast<uint32_t>(n / least) + 8u;
}

// Pitch marks covering [0, n]: the first is at or before 0, the last at or after n. Returns the
// count, or 0 when `cap` is too small or the arguments are bad. At least two marks otherwise.
inline uint32_t psola_mark(const float* x, uint32_t n, const PsolaF0& track, PsolaMark* out,
                           uint32_t cap) noexcept {
    assert(x != nullptr && out != nullptr);
    assert(track.f0 != nullptr);
    if (n == 0u || n > kPsolaMaxSamples || track.frames == 0u || track.hop == 0u ||
        !(track.sample_rate >= 200.0 * kPsolaMinPeriod)) {
        return 0u;
    }
    const double step = track.sample_rate / 200.0;
    uint32_t count = 0u;
    double pos = 0.0;
    bool voiced = false;
    if (cap < 2u) return 0u;
    out[count++] = PsolaMark{0.0, static_cast<uint8_t>(psola_detail::period_at(track, 0.0) > 0.0)};
    while (pos < n) {
        const double period = psola_detail::period_at(track, pos);
        double next = pos + step;
        if (period > 0.0) {
            next = voiced ? psola_detail::next_voiced(x, n, pos, period)
                          : psola_detail::anchor(x, n, pos + 0.5 * period, period);
        }
        voiced = period > 0.0;
        if (count >= cap) return 0u;
        assert(next > pos);
        pos = next;
        out[count++] = PsolaMark{pos, static_cast<uint8_t>(psola_detail::period_at(track, pos) > 0.0)};
    }
    return count;
}

inline uint32_t psola_output_length(uint32_t n, float time_ratio) noexcept {
    assert(n <= kPsolaMaxSamples);
    assert(time_ratio > 0.0f && time_ratio <= kPsolaMaxRatio);
    return static_cast<uint32_t>(static_cast<double>(n) * time_ratio + 0.5);
}

namespace psola_detail {

struct Grain {
    double mark;         // input centre
    double left, right;  // window halves, samples
    double at;           // output centre
    float  rate;         // read rate (formant ratio); negative = backwards
};

inline float hann_half(double d, double half) noexcept {
    const float c = cos2pi(static_cast<float>(0.5 * d / half));
    return 0.5f + 0.5f * c;
}

inline void add_grain(const float* x, uint32_t n, const Grain& g, float* out, float* sum,
                      uint32_t n_out) noexcept {
    assert(g.left > 0.0 && g.right > 0.0);
    int64_t i = static_cast<int64_t>(std::ceil(g.at - g.left));
    int64_t end = static_cast<int64_t>(std::floor(g.at + g.right)) + 1;
    i = i > 0 ? i : 0;
    end = end < static_cast<int64_t>(n_out) ? end : static_cast<int64_t>(n_out);
    for (; i < end; ++i) {
        const double d = static_cast<double>(i) - g.at;
        const float w = d < 0.0 ? hann_half(-d, g.left) : hann_half(d, g.right);
        out[i] += w * read_at(x, n, g.mark + d * g.rate);
        sum[i] += w;
    }
}

inline bool ratio_ok(float r) noexcept { return r >= kPsolaMinRatio && r <= kPsolaMaxRatio; }

inline double pitch_ratio_at(const PsolaParams& p, const PsolaF0& track, double pos) noexcept {
    if (p.ratio_track == nullptr) return p.pitch_ratio;
    const PsolaF0 r{p.ratio_track, track.frames, track.hop, track.sample_rate};
    const float v = p.pitch_ratio * f0_at(r, pos);
    if (std::isnan(v)) return p.pitch_ratio;  // a NaN step would never reach the end of the output
    return v < kPsolaMinRatio ? kPsolaMinRatio : (v > kPsolaMaxRatio ? kPsolaMaxRatio : v);
}

// Finite and strictly increasing: what psola_mark() writes, and what keeps the synthesis moving.
inline bool marks_ok(const PsolaMark* m, uint32_t n) noexcept {
    assert(m != nullptr && n >= 2u);
    bool ok = std::isfinite(m[0].pos) && std::isfinite(m[n - 1u].pos);
    for (uint32_t i = 1; i < n; ++i) ok = ok && m[i].pos > m[i - 1u].pos;
    return ok;
}

}  // namespace psola_detail

// Resynthesise n_out = psola_output_length(n, time_ratio) samples. `sum` is n_out floats of
// scratch. False on bad ratios, fewer than two marks or marks that do not increase; `out` is then
// untouched. A NaN in ratio_track counts as 1.
inline bool psola_synth(const float* x, uint32_t n, const PsolaMark* marks, uint32_t n_marks,
                        const PsolaF0& track, const PsolaParams& p, float* out, uint32_t n_out,
                        float* sum) noexcept {
    assert(x != nullptr && marks != nullptr);
    assert(out != nullptr && sum != nullptr && out != x);
    if (n > kPsolaMaxSamples || n_marks < 2u || track.frames == 0u || track.hop == 0u || !psola_detail::ratio_ok(p.time_ratio) ||
        !psola_detail::ratio_ok(p.pitch_ratio) || !psola_detail::ratio_ok(p.formant_ratio) ||
        n_out != psola_output_length(n, p.time_ratio) || !psola_detail::marks_ok(marks, n_marks)) {
        return false;
    }
    for (uint32_t i = 0; i < n_out; ++i) out[i] = sum[i] = 0.0f;
    double at = marks[0].pos * p.time_ratio;
    uint32_t k = 0u, last_k = UINT32_MAX;
    bool backwards = false;
    while (true) {
        const double t = at / p.time_ratio;  // wanted input time
        while (k + 1u < n_marks && marks[k + 1u].pos - t <= t - marks[k].pos) ++k;
        const double right = k + 1u < n_marks ? marks[k + 1u].pos - marks[k].pos : marks[k].pos - marks[k - 1u].pos;
        const double left = k > 0u ? marks[k].pos - marks[k - 1u].pos : right;
        const bool voiced = marks[k].voiced != 0u;
        backwards = !voiced && k == last_k && !backwards;
        const float rate = voiced ? p.formant_ratio : (backwards ? -1.0f : 1.0f);
        psola_detail::add_grain(x, n, {marks[k].pos, left, right, at, rate}, out, sum, n_out);
        last_k = k;
        if (at >= n_out) break;
        const double step = voiced ? right / psola_detail::pitch_ratio_at(p, track, marks[k].pos) : right;
        assert(step > 0.0);
        at += step;
    }
    // Overlap gain: denser grains add up to more than one. Sparser ones (pitch down) are left alone,
    // since dividing by the gaps between them would only amplify the window skirts.
    for (uint32_t i = 0; i < n_out; ++i) out[i] = sum[i] > 1.0f ? out[i] / sum[i] : out[i];
    return true;
}

}  // namespace dsp
}  // namespace bolt
