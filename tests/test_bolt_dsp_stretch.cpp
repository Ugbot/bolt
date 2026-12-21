// test_bolt_dsp_stretch.cpp — MAXX-39: bolt/kernels/dsp/stretch.h (time-stretch,
// key-lock, pitch-shift).
//
// Pitch held within 0.5% across time ratios (sine, harmonic tone); pitch-shift
// lands on the semitone; clicks land on the ideal time map (output n = input
// n / time_ratio) and stay sharp; stereo phase is preserved; unity ratios are
// transparent; process() never allocates; output is bit-identical across runs,
// block sizes and resets; NEON agrees with scalar; ratio sweeps stay smooth.

#include "bolt/kernels/dsp/dsp_approx.h"
#include "bolt/kernels/dsp/fft.h"
#include "bolt/kernels/dsp/stretch.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

// ---- allocation counter -----------------------------------------------------
static std::atomic<uint64_t> g_new_calls{0};
void* operator new(std::size_t n) {
    g_new_calls.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(n == 0 ? 1 : n);
    if (p == nullptr) std::abort();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

namespace {

using namespace bolt::dsp;
constexpr double kPi = 3.14159265358979323846;
constexpr double kFs = 48000.0;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1ull) {}
    float next() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        const uint64_t r = s * 0x2545F4914F6CDD1Dull;
        return static_cast<float>(static_cast<double>(r >> 40) / 8388608.0 - 1.0);
    }
};

struct Stereo {
    std::vector<float> l, r;
};

Stereo make_sine(double f, uint32_t n, double amp = 0.5, double phase_r = 0.0, double amp_r = -1) {
    Stereo s;
    s.l.resize(n);
    s.r.resize(n);
    if (amp_r < 0) amp_r = amp;
    for (uint32_t i = 0; i < n; ++i) {
        const double w = 2.0 * kPi * f * i / kFs;
        s.l[i] = static_cast<float>(amp * std::sin(w));
        s.r[i] = static_cast<float>(amp_r * std::sin(w + phase_r));
    }
    return s;
}

Stereo make_harmonic(double f0, uint32_t n, uint32_t harmonics) {
    Stereo s;
    s.l.assign(n, 0.0f);
    for (uint32_t i = 0; i < n; ++i) {
        double v = 0.0;
        for (uint32_t h = 1; h <= harmonics; ++h) v += std::sin(2.0 * kPi * f0 * h * i / kFs) / h;
        s.l[i] = static_cast<float>(0.3 * v);
    }
    s.r = s.l;
    return s;
}

// Unit clicks every `period` samples from `first`, over a quiet sine bed.
Stereo make_clicks(uint32_t n, uint32_t first, uint32_t period, double bed = 0.05) {
    Stereo s = make_sine(220.0, n, bed);
    for (uint32_t t = first; t < n; t += period) {
        s.l[t] += 0.9f;
        s.r[t] += 0.9f;
    }
    return s;
}

// A synthetic "music" signal: harmonic tone, noise, drum-like bursts, stereo.
Stereo make_mix(uint32_t n, uint64_t seed) {
    Stereo s = make_harmonic(110.0, n, 8);
    Rng rng(seed);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t ph = i % 12000u;
        const float burst = ph < 2400u ? std::exp(-static_cast<float>(ph) / 300.0f) : 0.0f;
        const float nz = rng.next();
        s.l[i] += 0.4f * burst * nz + 0.02f * nz;
        s.r[i] = 0.8f * s.r[i] + 0.4f * burst * rng.next() + 0.1f * std::sin(0.031f * static_cast<float>(i));
    }
    return s;
}

// Drive a stretcher the way a deck does: ask for `out_len` frames in blocks
// (cycling through `blocks`), feeding exactly stretch_input_needed() input
// (zeros past the end). Every request must be filled.
template <class Isa = DefaultIsa>
Stereo render_with(StretchState* st, const Stereo& in, uint32_t out_len,
                   const std::vector<uint32_t>& blocks) {
    Stereo out;
    out.l.assign(out_len, 0.0f);
    out.r.assign(out_len, 0.0f);
    std::vector<float> a(kStretchMaxBlock * 8), b(kStretchMaxBlock * 8);
    const uint64_t in_len = in.l.size();
    uint64_t fed = 0;
    uint32_t got = 0, bi = 0;
    while (got < out_len) {
        uint32_t want = blocks[bi++ % blocks.size()];
        want = want < out_len - got ? want : out_len - got;
        const uint32_t need = stretch_input_needed(st, want);
        EXPECT_LE(need, a.size());
        for (uint32_t i = 0; i < need; ++i) {
            const uint64_t t = fed + i;
            a[i] = t < in_len ? in.l[t] : 0.0f;
            b[i] = t < in_len ? in.r[t] : 0.0f;
        }
        const float* ip[2] = {a.data(), b.data()};
        float* op[2] = {out.l.data() + got, out.r.data() + got};
        const StretchIo io = stretch_process_isa<Isa>(st, ip, need, op, want);
        EXPECT_EQ(io.in_used, need);
        EXPECT_EQ(io.out_written, want);
        if (io.out_written != want) break;
        fed += io.in_used;
        got += io.out_written;
    }
    return out;
}

struct Engine {
    bolt::Arena arena;
    StretchState* st = nullptr;
    Engine(float tr, float pr, uint32_t channels = 2) {
        st = make_stretch_state(&arena, StretchConfig{channels, 48000u, 0u, 0u});
        stretch_set_ratios(st, tr, pr);
        stretch_reset(st);
    }
};

template <class Isa = DefaultIsa>
Stereo render(const Stereo& in, float tr, float pr, uint32_t out_len,
              const std::vector<uint32_t>& blocks = {512}) {
    Engine e(tr, pr);
    EXPECT_NE(e.st, nullptr);
    return render_with<Isa>(e.st, in, out_len, blocks);
}

// Frequency of the strongest partial in [lo, hi] Hz over x[from, from + 32768):
// Hann window, log-magnitude parabolic interpolation.
double peak_freq(const std::vector<float>& x, size_t from, double lo, double hi) {
    constexpr uint32_t n = 32768;
    bolt::Arena arena;
    RealFftPlan* p = make_real_fft_plan(&arena, n);
    std::vector<float> w(n), re(n / 2 + 1), im(n / 2 + 1);
    for (uint32_t i = 0; i < n; ++i) {
        w[i] = x[from + i] * static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * i / n));
    }
    rfft_forward(p, w.data(), re.data(), im.data());
    const uint32_t k0 = static_cast<uint32_t>(lo * n / kFs), k1 = static_cast<uint32_t>(hi * n / kFs);
    uint32_t best = k0;
    double bv = -1.0;
    for (uint32_t k = k0; k <= k1; ++k) {
        const double m = double(re[k]) * re[k] + double(im[k]) * im[k];
        if (m > bv) { bv = m; best = k; }
    }
    auto lm = [&](uint32_t k) { return 0.5 * std::log(double(re[k]) * re[k] + double(im[k]) * im[k] + 1e-30); };
    const double a = lm(best - 1), b = lm(best), c = lm(best + 1);
    const double d = 0.5 * (a - c) / (a - 2 * b + c);
    return (best + d) * kFs / n;
}

// Least-squares sinusoid fit at frequency f over x[from, from + len):
// returns 10 log10(signal / residual) and the fitted phase.
double sine_snr_db(const std::vector<float>& x, size_t from, size_t len, double f, double* phase = nullptr) {
    double cc = 0, ss = 0, cs = 0, xc = 0, xs = 0;
    for (size_t i = 0; i < len; ++i) {
        const double w = 2.0 * kPi * f * static_cast<double>(from + i) / kFs;
        const double c = std::cos(w), s = std::sin(w);
        cc += c * c; ss += s * s; cs += c * s;
        xc += x[from + i] * c; xs += x[from + i] * s;
    }
    const double det = cc * ss - cs * cs;
    const double a = (xc * ss - xs * cs) / det, b = (xs * cc - xc * cs) / det;
    double sig = 0, res = 0;
    for (size_t i = 0; i < len; ++i) {
        const double w = 2.0 * kPi * f * static_cast<double>(from + i) / kFs;
        const double y = a * std::cos(w) + b * std::sin(w);
        sig += y * y;
        res += (x[from + i] - y) * (x[from + i] - y);
    }
    if (phase) *phase = std::atan2(a, b);
    return 10.0 * std::log10(sig / (res + 1e-30));
}

// Click metrics around an expected output position: where the peak is, and
// the onset spread = span of samples above 10% of the peak within +-20 ms.
struct ClickHit {
    double at;
    double spread_ms;
};
ClickHit find_click(const std::vector<float>& y, const std::vector<float>& bed_free, double expect) {
    (void)bed_free;
    const int64_t w = static_cast<int64_t>(0.020 * kFs);
    int64_t lo = static_cast<int64_t>(expect) - w, hi = static_cast<int64_t>(expect) + w;
    lo = lo < 1 ? 1 : lo;
    hi = hi > static_cast<int64_t>(y.size()) - 1 ? static_cast<int64_t>(y.size()) - 1 : hi;
    // Peak |y| locates the click (the bed is 25 dB down); the spread uses
    // the first difference so the bed does not count.
    int64_t best = lo;
    float bv = 0.0f, dv = 0.0f;
    for (int64_t i = lo; i < hi; ++i) {
        const float a = std::fabs(y[static_cast<size_t>(i)]);
        if (a > bv) { bv = a; best = i; }
        dv = std::fmax(dv, std::fabs(y[static_cast<size_t>(i)] - y[static_cast<size_t>(i - 1)]));
    }
    int64_t first = best, last = best;
    for (int64_t i = lo; i < hi; ++i) {
        const float d = std::fabs(y[static_cast<size_t>(i)] - y[static_cast<size_t>(i - 1)]);
        if (d > 0.1f * dv) { first = i < first ? i : first; last = i > last ? i : last; }
    }
    return ClickHit{static_cast<double>(best), (last - first) * 1000.0 / kFs};
}

// ---- tests ------------------------------------------------------------------

TEST(DspStretch, FastMathAccuracy) {
    double worst_a = 0, worst_s = 0;
    for (int i = -2000; i <= 2000; ++i) {
        for (int j = -3; j <= 3; ++j) {
            const float y = static_cast<float>(i) * 0.00137f, x = static_cast<float>(j) * 0.71f + 0.003f;
            worst_a = std::fmax(worst_a, std::fabs(atan2_approx(y, x) - std::atan2(double(y), double(x))));
        }
        const float a = static_cast<float>(i * kPi / 2000.0) * 0.99999f;
        float s, c;
        sincos_approx(a, &s, &c);
        worst_s = std::fmax(worst_s, std::fabs(s - std::sin(double(a))));
        worst_s = std::fmax(worst_s, std::fabs(c - std::cos(double(a))));
    }
    EXPECT_LT(worst_a, 2e-5);
    EXPECT_LT(worst_s, 1e-6);
    float s, c;
    sincos_approx(0.0f, &s, &c);
    EXPECT_EQ(s, 0.0f);
    EXPECT_EQ(c, 1.0f);
    EXPECT_EQ(atan2_approx(0.0f, 0.0f), 0.0f);
}

TEST(DspStretch, ConfigAndFrameSize) {
    bolt::Arena arena;
    EXPECT_EQ(make_stretch_state(&arena, StretchConfig{0u, 48000u, 0u, 0u}), nullptr);
    EXPECT_EQ(make_stretch_state(&arena, StretchConfig{3u, 48000u, 0u, 0u}), nullptr);
    EXPECT_EQ(make_stretch_state(&arena, StretchConfig{2u, 48000u, 8u, 0u}), nullptr);
    EXPECT_EQ(make_stretch_state(&arena, StretchConfig{2u, 48000u, 14u, 0u}), nullptr);
    EXPECT_EQ(make_stretch_state(&arena, StretchConfig{2u, 48000u, 0u, 0u})->n, 2048u);
    EXPECT_EQ(make_stretch_state(&arena, StretchConfig{2u, 44100u, 0u, 0u})->n, 2048u);
    EXPECT_EQ(make_stretch_state(&arena, StretchConfig{2u, 96000u, 0u, 0u})->n, 4096u);
    for (uint32_t l = kStretchMinFrameLog2; l <= kStretchMaxFrameLog2; ++l) {
        StretchState* st = make_stretch_state(&arena, StretchConfig{1u, 48000u, l, 0u});
        ASSERT_NE(st, nullptr);
        EXPECT_EQ(st->n, 1u << l);
    }
    StretchState* st = make_stretch_state(&arena, StretchConfig{2u, 48000u, 0u, 0u});
    EXPECT_TRUE(stretch_set_ratios(st, 0.5f, 2.0f));
    EXPECT_FALSE(stretch_set_ratios(st, 2.5f, 1.0f));
    EXPECT_EQ(st->time_ratio, 2.0f);
    EXPECT_FALSE(stretch_set_ratios(st, 1.0f, 0.25f));
    EXPECT_EQ(st->pitch_ratio, 0.5f);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(stretch_set_ratios(st, nan, 1.5f));
    EXPECT_FALSE(stretch_set_ratios(st, 1.5f, nan));
    EXPECT_EQ(st->time_ratio, 1.0f);
    EXPECT_EQ(st->pitch_ratio, 0.5f);

    ASSERT_TRUE(stretch_set_ratios(st, 1.0f, 1.0f));
    const uint32_t direct = stretch_latency(st);
    // Returning to unity pitch midstream can leave a fractional read head.
    st->u_frac = 0.5;
    EXPECT_GT(stretch_latency(st), direct);
}

// Key-lock: pitch held within 0.5% at every time ratio (sine, two registers).
TEST(DspStretch, PitchUnchangedSine) {
    const float ratios[] = {0.5f, 0.8f, 0.9f, 1.0f, 1.1f, 1.25f, 1.5f, 2.0f};
    for (double f : {440.0, 3001.0}) {
        const Stereo in = make_sine(f, 96000);
        for (float r : ratios) {
            const uint32_t out_len = static_cast<uint32_t>(std::lround(96000 * r));
            const Stereo y = render(in, r, 1.0f, out_len);
            const size_t from = out_len / 2 - 16384;
            const double got = peak_freq(y.l, from, f * 0.8, f * 1.2);
            EXPECT_LT(std::fabs(got / f - 1.0), 0.005) << "f " << f << " ratio " << r << " got " << got;
            EXPECT_GT(sine_snr_db(y.l, from, 32768, got), 30.0) << "f " << f << " ratio " << r;
        }
    }
}

TEST(DspStretch, PitchUnchangedHarmonic) {
    const Stereo in = make_harmonic(110.0, 96000, 10);
    for (float r : {0.5f, 0.8f, 0.9f, 1.1f, 1.25f, 2.0f}) {
        const uint32_t out_len = static_cast<uint32_t>(std::lround(96000 * r));
        const Stereo y = render(in, r, 1.0f, out_len);
        const size_t from = out_len / 2 - 16384;
        for (uint32_t h : {1u, 3u, 7u}) {
            const double f = 110.0 * h;
            const double got = peak_freq(y.l, from, f - 30.0, f + 30.0);
            EXPECT_LT(std::fabs(got / f - 1.0), 0.005) << "h " << h << " ratio " << r << " got " << got;
        }
    }
}

// Pitch-shift lands on the semitone, alone and combined with a stretch.
TEST(DspStretch, PitchShiftSemitones) {
    const Stereo in = make_sine(440.0, 96000);
    for (float r : {1.0f, 0.8f, 1.25f}) {
        for (int st : {-12, -7, -1, 1, 7, 12}) {
            const float p = static_cast<float>(std::pow(2.0, st / 12.0));
            const uint32_t out_len = static_cast<uint32_t>(std::lround(96000 * r));
            const Stereo y = render(in, r, p, out_len);
            const double f = 440.0 * p;
            const double got = peak_freq(y.l, out_len / 2 - 16384, f * 0.9, f * 1.1);
            EXPECT_LT(std::fabs(got / f - 1.0), 0.005) << "semitones " << st << " ratio " << r;
            EXPECT_GT(sine_snr_db(y.l, out_len / 2 - 16384, 32768, got), 25.0)
                << "semitones " << st << " ratio " << r;
        }
    }
}

// Output n holds input n / time_ratio: every click lands on r * t (within a
// sample), the output length is exactly what was asked, and each click's
// onset spread stays within 2 ms (one sample for unpitched lock frames).
TEST(DspStretch, ClickTrainOnTimeMapAndSharp) {
    const Stereo in = make_clicks(240000, 6000, 12000);
    for (float r : {0.5f, 0.8f, 0.9f, 1.0f, 1.1f, 1.25f, 2.0f}) {
        for (float p : {1.0f, 1.5f}) {
            const uint32_t out_len = static_cast<uint32_t>(std::lround(240000 * r));
            const Stereo y = render(in, r, p, out_len);
            ASSERT_EQ(y.l.size(), out_len);
            for (uint32_t t = 18000; t + 12000 < 240000; t += 12000) {
                const double expect = t * static_cast<double>(r);
                const ClickHit h = find_click(y.l, in.l, expect);
                EXPECT_LE(std::fabs(h.at - expect), p == 1.0f ? 1.0 : 2.0) << "r " << r << " p " << p << " t " << t;
                EXPECT_LE(h.spread_ms, p == 1.0f ? 0.1 : 2.0) << "r " << r << " p " << p << " t " << t;
            }
        }
    }
}

// Drum-like bursts: energy before the onset (pre-echo) stays 30 dB below the hit.
TEST(DspStretch, BurstPreEchoBounded) {
    Stereo in;
    in.l.assign(192000, 0.0f);
    Rng rng(7);
    for (uint32_t t = 12000; t < 180000; t += 24000) {
        for (uint32_t i = 0; i < 4800; ++i) in.l[t + i] = 0.8f * std::exp(-static_cast<float>(i) / 600.0f) * rng.next();
    }
    in.r = in.l;
    for (float r : {0.8f, 0.9f, 1.1f, 1.25f}) {
        const uint32_t out_len = static_cast<uint32_t>(std::lround(192000 * r));
        const Stereo y = render(in, r, 1.0f, out_len);
        for (uint32_t t = 36000; t < 180000; t += 24000) {
            const size_t on = static_cast<size_t>(std::lround(static_cast<double>(t) * r));
            const size_t w = 960;  // 20 ms
            double pre = 0, post = 0;
            for (size_t i = on - w; i < on - 48; ++i) pre += y.l[i] * y.l[i];  // stop 1 ms short
            for (size_t i = on; i < on + w; ++i) post += y.l[i] * y.l[i];
            EXPECT_LT(10.0 * std::log10(pre / post + 1e-30), -30.0) << "r " << r << " t " << t;
        }
    }
}

// One rotation per bin for both channels: inter-channel phase and level kept.
TEST(DspStretch, StereoPhaseCoherence) {
    const double phase_r = 0.7;
    Stereo in = make_sine(440.0, 96000, 0.5, phase_r, 0.35);
    const Stereo h = make_harmonic(165.0, 96000, 4);
    for (uint32_t i = 0; i < 96000; ++i) { in.l[i] += h.l[i]; in.r[i] += 0.5f * h.l[i]; }
    for (float r : {0.8f, 0.9f, 1.1f, 1.25f}) {
        const uint32_t out_len = static_cast<uint32_t>(std::lround(96000 * r));
        const Stereo y = render(in, r, 1.0f, out_len);
        const size_t from = out_len / 2 - 8192;
        double pl, prr;
        sine_snr_db(y.l, from, 16384, 440.0, &pl);
        sine_snr_db(y.r, from, 16384, 440.0, &prr);
        double d = prr - pl - phase_r;
        d = std::remainder(d, 2.0 * kPi);
        EXPECT_LT(std::fabs(d), 0.02) << "ratio " << r;
    }
    // Identical channels in => identical channels out, bit for bit.
    Stereo mono = make_mix(96000, 3);
    mono.r = mono.l;
    const Stereo y = render(mono, 1.17f, 1.0f, 112320);
    EXPECT_EQ(0, std::memcmp(y.l.data(), y.r.data(), y.l.size() * sizeof(float)));
}

// Unity ratios are transparent (perfect-reconstruction OLA, zero rotation).
TEST(DspStretch, UnityIsTransparent) {
    const Stereo in = make_mix(96000, 11);
    const Stereo y = render(in, 1.0f, 1.0f, 96000);
    double num = 0, den = 0;
    for (size_t i = 0; i < 96000; ++i) {
        num += (y.l[i] - in.l[i]) * (y.l[i] - in.l[i]) + (y.r[i] - in.r[i]) * (y.r[i] - in.r[i]);
        den += in.l[i] * in.l[i] + in.r[i] * in.r[i];
    }
    EXPECT_LT(std::sqrt(num / den), 1e-5);
}

TEST(DspStretch, ProcessDoesNotAllocate) {
    Engine e(0.87f, 1.0f);
    const Stereo in = make_mix(200000, 5);
    std::vector<float> ol(512), orr(512), a(kStretchMaxBlock * 4), b(kStretchMaxBlock * 4);
    float* op[2] = {ol.data(), orr.data()};
    const float* ip[2] = {a.data(), b.data()};
    uint64_t fed = 0;
    const uint64_t before = g_new_calls.load();
    for (int blk = 0; blk < 300; ++blk) {
        if (blk == 150) stretch_set_ratios(e.st, 1.19f, 1.122f);
        if (blk == 220) stretch_reset(e.st);
        const uint32_t need = stretch_input_needed(e.st, 512);
        for (uint32_t i = 0; i < need; ++i) {
            a[i] = in.l[(fed + i) % in.l.size()];
            b[i] = in.r[(fed + i) % in.r.size()];
        }
        const StretchIo io = stretch_process(e.st, ip, need, op, 512);
        fed += io.in_used;
        ASSERT_EQ(io.out_written, 512u);
    }
    EXPECT_EQ(g_new_calls.load(), before);
}

// Bit-identical across runs and across block sizes (offline == live), and
// a reset replays exactly (seek).
TEST(DspStretch, DeterministicAcrossRunsBlocksAndReset) {
    const Stereo in = make_mix(144000, 9);
    for (float r : {0.83f, 1.21f}) {
        for (float p : {1.0f, 0.94f}) {
            const uint32_t out_len = static_cast<uint32_t>(std::lround(144000 * r));
            const Stereo a = render(in, r, p, out_len, {512});
            const Stereo b = render(in, r, p, out_len, {512});
            const Stereo c = render(in, r, p, out_len, {128, 333, 1024, 77, 4096, 1});
            EXPECT_EQ(0, std::memcmp(a.l.data(), b.l.data(), out_len * sizeof(float)));
            EXPECT_EQ(0, std::memcmp(a.l.data(), c.l.data(), out_len * sizeof(float))) << r << " " << p;
            EXPECT_EQ(0, std::memcmp(a.r.data(), c.r.data(), out_len * sizeof(float))) << r << " " << p;
            Engine e(r, p);
            render_with(e.st, make_sine(300.0, 50000), 30000, {256});
            stretch_reset(e.st);
            const Stereo d = render_with(e.st, in, out_len, {512});
            EXPECT_EQ(0, std::memcmp(a.l.data(), d.l.data(), out_len * sizeof(float)));
        }
    }
}

#if BOLT_DSP_HAS_NEON
TEST(DspStretch, NeonMatchesScalar) {
    const Stereo in = make_mix(144000, 13);
    for (float r : {0.8f, 1.25f}) {
        for (float p : {1.0f, 1.26f}) {
            const uint32_t out_len = static_cast<uint32_t>(std::lround(144000 * r));
            const Stereo a = render<IsaNeon>(in, r, p, out_len);
            const Stereo b = render<IsaScalar>(in, r, p, out_len);
            double num = 0, den = 0;
            for (size_t i = 0; i < out_len; ++i) {
                num += (a.l[i] - b.l[i]) * (a.l[i] - b.l[i]);
                den += b.l[i] * b.l[i];
            }
            EXPECT_LT(std::sqrt(num / den), 1e-3) << r << " " << p;
        }
    }
}
#endif

// A deck riding the pitch fader: ratios change every block; the output of
// a sine stays smooth (no clicks) and on pitch.
TEST(DspStretch, RatioSweepIsSmooth) {
    Engine e(1.0f, 1.0f);
    const Stereo in = make_sine(440.0, 400000, 0.5);
    std::vector<float> ol(512), orr(512), a(kStretchMaxBlock * 4), b(kStretchMaxBlock * 4);
    float* op[2] = {ol.data(), orr.data()};
    const float* ip[2] = {a.data(), b.data()};
    uint64_t fed = 0;
    float prev = 0.0f, worst = 0.0f;
    for (int blk = 0; blk < 400; ++blk) {
        const float r = 1.0f + 0.25f * static_cast<float>(std::sin(blk * 0.05));
        const bool keylock = blk < 200;
        const float p = keylock ? 1.0f : 1.0f + 0.1f * static_cast<float>(std::sin(blk * 0.07));
        stretch_set_ratios(e.st, r, p);
        const uint32_t need = stretch_input_needed(e.st, 512);
        for (uint32_t i = 0; i < need; ++i) { a[i] = in.l[fed + i]; b[i] = in.r[fed + i]; }
        const StretchIo io = stretch_process(e.st, ip, need, op, 512);
        ASSERT_EQ(io.out_written, 512u);
        fed += io.in_used;
        for (uint32_t i = 0; i < 512; ++i) {
            if (blk > 4) worst = std::fmax(worst, std::fabs(ol[i] - prev));
            prev = ol[i];
        }
    }
    // A 0.5-amplitude sine at up to 484 Hz moves at most 0.032 per sample.
    EXPECT_LT(worst, 0.045f);
}

// The engine reports how far ahead it reads; feeding less stalls it, and
// stretch_input_needed() always satisfies a request.
TEST(DspStretch, LatencyAndStall) {
    Engine e(1.0f, 1.0f);
    const uint32_t la = stretch_latency(e.st);
    EXPECT_GT(la, e.st->n);
    EXPECT_LT(la, 4u * e.st->n);
    std::vector<float> a(kStretchMaxBlock * 4, 0.1f), ol(512), orr(512);
    const float* ip[2] = {a.data(), a.data()};
    float* op[2] = {ol.data(), orr.data()};
    StretchIo io = stretch_process(e.st, ip, 512, op, 512);
    EXPECT_EQ(io.in_used, 512u);
    EXPECT_EQ(io.out_written, 0u);  // 512 input frames < lookahead
    const uint32_t need = stretch_input_needed(e.st, 512);
    io = stretch_process(e.st, ip, need, op, 512);
    EXPECT_EQ(io.out_written, 512u);
}

// ---- review regressions (MAXX-39 fix) --------------------------------------

// Mono pulse train: a 0.3 sine bed plus a 40-sample 0.8 pulse every `period`.
float pulse_sample(uint64_t t, uint32_t period) {
    const float bed = 0.3f * static_cast<float>(std::sin(2.0 * kPi * 220.0 * static_cast<double>(t) / kFs));
    return bed + (t % period < 40u ? 0.8f : 0.0f);
}

struct DenseRun {
    uint32_t stalled_blocks;
    double max_ahead;  // max over blocks of p_prev - P (frames ahead of the map)
};

// 512-frame blocks; each block feeds stretch_input_needed() + `extra` input.
DenseRun run_dense(uint32_t frame_log2, uint32_t period, float t, float p, uint32_t blocks,
                   uint32_t extra) {
    bolt::Arena arena;
    StretchState* st = make_stretch_state(&arena, StretchConfig{1u, 48000u, frame_log2, 0u});
    EXPECT_NE(st, nullptr);
    stretch_set_ratios(st, t, p);
    stretch_reset(st);
    std::vector<float> in(kStretchMaxBlock * 8), out(512);
    const float* ip[1] = {in.data()};
    float* op[1] = {out.data()};
    uint64_t fed = 0;
    DenseRun r{0u, -1e30};
    for (uint32_t b = 0; b < blocks; ++b) {
        uint32_t need = stretch_input_needed(st, 512) + extra;
        need = need < in.size() ? need : static_cast<uint32_t>(in.size());
        for (uint32_t i = 0; i < need; ++i) in[i] = pulse_sample(fed + i, period);
        const StretchIo io = stretch_process(st, ip, need, op, 512);
        fed += io.in_used;
        r.stalled_blocks += io.out_written == 512u ? 0u : 1u;
        r.max_ahead = std::fmax(r.max_ahead, static_cast<double>(st->p_prev) - st->P);
    }
    return r;
}

// Onsets closer than a lock can repay (every 1100..2500 samples at N = 2048,
// every 7919 at N = 8192) at PV ratios >= 1. Locks used to chain, each at
// ratio 1, so the analysis ran ahead of the time map without bound: a deck
// feeding stretch_input_needed() stalled for good, and one feeding more lost
// the slow-down. Now every block is filled and no frame runs more than N/2
// ahead of the map (plus a hop of slack).
TEST(DspStretch, DenseOnsetsNeverStallOrDrift) {
    struct Case {
        uint32_t log2, period;
        float t, p;
    };
    std::vector<Case> cases;
    for (uint32_t period : {1100u, 2000u, 2500u, 3000u}) {
        for (float t : {1.0f, 1.1f, 1.25f, 1.5f, 2.0f}) {
            for (float p : {1.0f, 1.26f, 0.8f}) cases.push_back({11u, period, t, p});
        }
    }
    for (float t : {1.5f, 2.0f}) cases.push_back({13u, 7919u, t, 1.0f});
    for (const Case& c : cases) {
        const double n = static_cast<double>(1u << c.log2);
        for (uint32_t extra : {0u, 2048u}) {
            const DenseRun r = run_dense(c.log2, c.period, c.t, c.p, c.log2 == 13u ? 500u : 300u, extra);
            EXPECT_EQ(r.stalled_blocks, 0u) << "N " << n << " period " << c.period << " t " << c.t
                                            << " p " << c.p << " extra " << extra;
            EXPECT_LE(r.max_ahead, 0.5 * n + 0.25 * n) << "N " << n << " period " << c.period << " t " << c.t
                                                       << " p " << c.p << " extra " << extra;
        }
    }
}

// stretch_latency() is enough: feeding one input frame at a time, every
// output frame n appears once at most stretch_latency() input frames past
// n / time_ratio, and the figure is not padded by more than a few frames.
TEST(DspStretch, LatencyCoversEveryOutputFrame) {
    const std::pair<float, float> pairs[] = {{1.0f, 1.0f}, {0.5f, 1.0f},  {0.5f, 0.5f}, {1.0f, 0.5f},
                                             {2.0f, 1.0f}, {1.25f, 1.5f}, {2.0f, 2.0f}, {0.8f, 1.26f}};
    for (const auto& [t, p] : pairs) {
        bolt::Arena arena;
        StretchState* st = make_stretch_state(&arena, StretchConfig{1u, 48000u, 0u, 0u});
        ASSERT_NE(st, nullptr);
        stretch_set_ratios(st, t, p);
        stretch_reset(st);
        const uint32_t reported = stretch_latency(st);
        std::vector<float> out(kStretchMaxBlock);
        float* op[1] = {out.data()};
        const uint32_t want = 20000u;
        uint32_t got = 0;
        double worst = -1e30;
        for (uint64_t fed = 0; got < want && fed < 200000u; ++fed) {
            const float x = pulse_sample(fed, 5000u);
            const float* ip[1] = {&x};
            const uint32_t ask = want - got < kStretchMaxBlock ? want - got : kStretchMaxBlock;
            const StretchIo io = stretch_process(st, ip, 1u, op, ask);
            ASSERT_EQ(io.in_used, 1u);
            const double in_end = static_cast<double>(fed + 1u);
            for (uint32_t k = got; k < got + io.out_written; ++k) {
                worst = std::fmax(worst, in_end - static_cast<double>(k) / t);
            }
            got += io.out_written;
        }
        ASSERT_EQ(got, want) << "t " << t << " p " << p;
        EXPECT_LE(worst, static_cast<double>(reported)) << "t " << t << " p " << p;
        EXPECT_GE(worst, static_cast<double>(reported) - 8.0 / (t * p) - 2.0) << "t " << t << " p " << p;
    }
}

// The time map does not depend on whether the ratios are set before or after
// the reset, or set on a fresh state without one: all three are bit-identical
// and every click lands on r * t.
TEST(DspStretch, RatioOrderDoesNotMoveTimeMap) {
    const Stereo in = make_clicks(240000, 6000, 12000);
    for (float r : {0.5f, 0.8f, 1.25f, 2.0f}) {
        const uint32_t out_len = static_cast<uint32_t>(std::lround(240000 * r));
        const Stereo base = render(in, r, 1.0f, out_len);
        bolt::Arena a1, a2;
        StretchState* reset_then_set = make_stretch_state(&a1, StretchConfig{2u, 48000u, 0u, 0u});
        stretch_reset(reset_then_set);
        stretch_set_ratios(reset_then_set, r, 1.0f);
        StretchState* fresh_then_set = make_stretch_state(&a2, StretchConfig{2u, 48000u, 0u, 0u});
        stretch_set_ratios(fresh_then_set, r, 1.0f);
        for (StretchState* st : {reset_then_set, fresh_then_set}) {
            const Stereo y = render_with(st, in, out_len, {512});
            for (uint32_t t = 18000; t + 12000 < 240000; t += 12000) {
                const double expect = t * static_cast<double>(r);
                EXPECT_LE(std::fabs(find_click(y.l, in.l, expect).at - expect), 1.0) << "r " << r << " t " << t;
            }
            EXPECT_EQ(0, std::memcmp(base.l.data(), y.l.data(), out_len * sizeof(float))) << "r " << r;
        }
    }
}

}  // namespace
