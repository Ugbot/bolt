// test_bolt_dsp_voice.cpp — vocal kernels (MAXX-63): pYIN, TD-PSOLA, cepstral envelope.
//
// The voice is synthetic: a band-limited harmonic source through three fixed formant resonances, so
// f0 and the spectral envelope are known. pYIN is checked against the f0 that was synthesised and its
// difference function against a direct double sum; PSOLA against pYIN and the envelope kernel.

#include "bolt/kernels/dsp/cepstral_envelope.h"
#include "bolt/kernels/dsp/dsp_window.h"
#include "bolt/kernels/dsp/psola.h"
#include "bolt/kernels/dsp/pyin.h"

#include "dsp_test_util.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <vector>

namespace {

using namespace bolt::dsp;
using namespace dsp_test;
constexpr double kSr = 48000.0;

// |H| of three resonances: an "a"-like vowel, linear magnitude.
double formant_gain(double hz) {
    const double f[3] = {700.0, 1200.0, 2600.0}, bw[3] = {110.0, 130.0, 180.0}, a[3] = {1.0, 0.7, 0.3};
    double g = 0.004;
    for (int i = 0; i < 3; ++i) {
        const double d = (hz - f[i]) / bw[i];
        g += a[i] / std::sqrt(1.0 + d * d);
    }
    return g;
}

// Harmonics of f0(t) up to 8 kHz, each at the formant gain of its own frequency.
template <class F0>
std::vector<float> vowel(uint32_t n, F0&& f0_of) {
    std::vector<float> x(n);
    double ph = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double f0 = f0_of(i / kSr);
        ph += f0 / kSr;
        double v = 0.0;
        for (int h = 1; h * f0 < 8000.0; ++h) v += formant_gain(h * f0) * std::sin(2.0 * kPi * h * ph);
        x[i] = static_cast<float>(0.12 * v);
    }
    return x;
}

double cents(double a, double b) { return 1200.0 * std::log2(a / b); }

struct Track {
    std::vector<float> f0, prob;
    uint32_t hop;
};

Track track(const std::vector<float>& x, PyinConfig cfg = {}) {
    bolt::Arena arena;
    cfg.max_frames = 1u + static_cast<uint32_t>(x.size()) / cfg.hop;
    PyinPlan* p = make_pyin_plan(&arena, cfg);
    EXPECT_NE(p, nullptr);
    Track t{std::vector<float>(cfg.max_frames), std::vector<float>(cfg.max_frames), cfg.hop};
    EXPECT_EQ(pyin_track(p, x.data(), static_cast<uint32_t>(x.size()), t.f0.data(), t.prob.data()), cfg.max_frames);
    return t;
}

// ---- pYIN -----------------------------------------------------------------------

TEST(DspPyin, DifferenceFunctionMatchesDirectSum) {
    bolt::Arena arena;
    PyinConfig cfg;
    cfg.frame = 1024;
    cfg.fmin = 110.0f;
    PyinPlan* p = make_pyin_plan(&arena, cfg);
    ASSERT_NE(p, nullptr);
    Rng rng(1);
    std::vector<float> x = vowel(1024, [](double) { return 210.0; });
    for (float& v : x) v += 0.05f * rng.next();
    ASSERT_TRUE(pyin_detail::cmnd(p, x.data()));
    double cum = 0.0;
    for (uint32_t t = 1; t <= p->tau_max + 1u; ++t) {
        double d = 0.0;
        for (uint32_t j = 0; j < 512; ++j) d += (double{x[j]} - x[j + t]) * (double{x[j]} - x[j + t]);
        cum += d;
        ASSERT_NEAR(p->cmnd[t], d * t / cum, 2e-4) << t;
    }
}

TEST(DspPyin, CandidateMassIsAProbability) {
    bolt::Arena arena;
    PyinPlan* p = make_pyin_plan(&arena, PyinConfig{});
    ASSERT_NE(p, nullptr);
    Rng rng(2);
    std::vector<PyinCandidate> c(kPyinThresholds);
    std::vector<float> x(2048);
    for (int trial = 0; trial < 60; ++trial) {
        const float tone = rng.range(0.0f, 1.0f), hz = rng.range(70.0f, 950.0f);
        for (uint32_t i = 0; i < 2048; ++i) {
            x[i] = tone * static_cast<float>(std::sin(2.0 * kPi * hz * i / kSr)) + (1.0f - tone) * rng.next();
        }
        const uint32_t n = pyin_frame(p, x.data(), c.data());
        ASSERT_LE(n, kPyinThresholds);
        float sum = 0.0f;
        for (uint32_t i = 0; i < n; ++i) {
            ASSERT_GT(c[i].prob, 0.0f);
            ASSERT_GT(c[i].f0, 60.0f);
            ASSERT_LT(c[i].f0, 1030.0f);
            sum += c[i].prob;
        }
        ASSERT_LE(sum, 1.0f + 1e-5f);
    }
    std::fill(x.begin(), x.end(), 0.0f);
    EXPECT_EQ(pyin_frame(p, x.data(), c.data()), 0u);
}

TEST(DspPyin, SteadyVowelsWithinFiveCents) {
    for (const double f0 : {82.41, 110.0, 196.0, 330.0, 523.25, 880.0}) {
        const Track t = track(vowel(24000, [&](double) { return f0; }));
        double worst = 0.0;
        for (size_t i = 6; i + 6 < t.f0.size(); ++i) {
            ASSERT_GT(t.f0[i], 0.0f) << f0 << " frame " << i;
            worst = std::max(worst, std::fabs(cents(t.f0[i], f0)));
        }
        EXPECT_LT(worst, 5.0) << f0;
        std::printf("[pyin] f0 %.2f Hz: worst %.2f cents\n", f0, worst);
    }
}

TEST(DspPyin, FollowsVibratoAndGlide) {
    const auto f = [](double s) { return 220.0 * std::pow(2.0, 0.6 * s + (0.5 / 12.0) * std::sin(2.0 * kPi * 5.5 * s)); };
    const Track t = track(vowel(48000, f));
    double worst = 0.0;
    for (size_t i = 6; i + 6 < t.f0.size(); ++i) {
        ASSERT_GT(t.f0[i], 0.0f) << i;
        worst = std::max(worst, std::fabs(cents(t.f0[i], f(static_cast<double>(i) * t.hop / kSr))));
    }
    EXPECT_LT(worst, 25.0);
    std::printf("[pyin] vibrato + glide: worst %.2f cents\n", worst);
}

TEST(DspPyin, SeparatesVoiceFromNoiseAndSilence) {
    // 0.3 s voice, 0.3 s noise, 0.3 s silence, 0.3 s voice.
    const uint32_t seg = 14400;
    std::vector<float> x = vowel(4 * seg, [](double) { return 180.0; });
    Rng rng(3);
    for (uint32_t i = seg; i < 2 * seg; ++i) x[i] = 0.2f * rng.next();
    for (uint32_t i = 2 * seg; i < 3 * seg; ++i) x[i] = 0.0f;
    const Track t = track(x);
    uint32_t wrong = 0, counted = 0;
    for (uint32_t i = 0; i < t.f0.size(); ++i) {
        const uint32_t at = i * t.hop, s = std::min(at / seg, 3u), into = at - s * seg;
        if (into < 2048 || into > seg - 2048) continue;  // the frame straddles a boundary
        ++counted;
        wrong += (t.f0[i] > 0.0f) != (s == 0 || s == 3);
    }
    EXPECT_GT(counted, 100u);
    EXPECT_EQ(wrong, 0u);
}

TEST(DspPyin, DeterministicAndRefusesWhatDoesNotFit) {
    const std::vector<float> x = vowel(20000, [](double s) { return 150.0 + 40.0 * s; });
    const Track a = track(x), b = track(x);
    EXPECT_EQ(std::memcmp(a.f0.data(), b.f0.data(), a.f0.size() * sizeof(float)), 0);
    bolt::Arena arena;
    PyinConfig cfg;
    cfg.max_frames = 10;
    PyinPlan* p = make_pyin_plan(&arena, cfg);
    ASSERT_NE(p, nullptr);
    std::vector<float> f0(100, -1.0f);
    EXPECT_EQ(pyin_track(p, x.data(), 20000, f0.data(), nullptr), 0u);
    EXPECT_EQ(f0[0], -1.0f);
    cfg.fmin = 40.0f;  // 1200 samples of lag do not fit half a 2048 frame
    EXPECT_EQ(make_pyin_plan(&arena, cfg), nullptr);
    cfg = PyinConfig{};
    cfg.frame = 3000;
    EXPECT_EQ(make_pyin_plan(&arena, cfg), nullptr);
}

// ---- cepstral envelope -------------------------------------------------------------

std::vector<float> magnitude(const std::vector<float>& x, uint32_t at, uint32_t n) {
    bolt::Arena arena;
    RealFftPlan* fft = make_real_fft_plan(&arena, n);
    std::vector<float> w(n), re(n / 2 + 1), im(n / 2 + 1), mag(n / 2 + 1);
    make_window(WindowKind::Hann, WindowSymmetry::Periodic, w.data(), n);
    apply_window(w.data(), x.data() + at, w.data(), n);
    rfft_forward(fft, w.data(), re.data(), im.data());
    for (uint32_t b = 0; b <= n / 2; ++b) mag[b] = std::hypot(re[b], im[b]);
    return mag;
}

std::vector<float> envelope(const std::vector<float>& mag, uint32_t n, double f0, uint32_t* iterations = nullptr) {
    bolt::Arena arena;
    CepstralPlan* p = make_cepstral_plan(&arena, n);
    std::vector<float> env(mag.size());
    const uint32_t it = cepstral_envelope(p, mag.data(), cepstral_order(p, kSr, f0), env.data());
    if (iterations != nullptr) *iterations = it;
    return env;
}

TEST(DspCepstral, EnvelopeRidesOnTheHarmonics) {
    const uint32_t n = 4096;
    for (const double f0 : {110.0, 165.0, 220.0}) {
        const std::vector<float> mag = magnitude(vowel(n, [&](double) { return f0; }), 0, n);
        uint32_t it = 0;
        const std::vector<float> env = envelope(mag, n, f0, &it);
        EXPECT_LT(it, kCepstralMaxIterations);
        // At every harmonic up to 4 kHz: the envelope is the synthesis gain, up to one level.
        std::vector<double> diff;
        for (int h = 1; h * f0 < 4000.0; ++h) {
            const uint32_t b = static_cast<uint32_t>(h * f0 / kSr * n + 0.5);
            const float peak = *std::max_element(mag.begin() + b - 2, mag.begin() + b + 3);
            const float e = *std::max_element(env.begin() + b - 2, env.begin() + b + 3);
            EXPECT_GT(to_db(e / peak), -2.1) << f0 << " h" << h;
            diff.push_back(to_db(e) - to_db(formant_gain(h * f0)));
        }
        std::vector<double> sorted = diff;
        std::nth_element(sorted.begin(), sorted.begin() + static_cast<long>(sorted.size() / 2), sorted.end());
        const double level = sorted[sorted.size() / 2];
        double worst = 0.0;
        for (double d : diff) worst = std::max(worst, std::fabs(d - level));
        EXPECT_LT(worst, 4.0) << f0;
        std::printf("[cepstral] f0 %.0f: %u refinements, worst %.2f dB from the formant curve\n", f0, it, worst);
    }
}

TEST(DspCepstral, FlatSpectrumIsUnchangedAndEmptyIsFinite) {
    bolt::Arena arena;
    CepstralPlan* p = make_cepstral_plan(&arena, 512);
    ASSERT_NE(p, nullptr);
    std::vector<float> mag(257, 0.5f), env(257);
    EXPECT_EQ(cepstral_envelope(p, mag.data(), 20u, env.data()), 1u);
    for (float v : env) EXPECT_NEAR(v, 0.5f, 1e-5f);
    std::fill(mag.begin(), mag.end(), 0.0f);
    cepstral_envelope(p, mag.data(), 20u, mag.data());  // in place
    for (float v : mag) EXPECT_NEAR(v, kCepstralFloor, 1e-12f);
    RealFftPlan* other = make_real_fft_plan(&arena, 1024);
    EXPECT_EQ(make_cepstral_plan(&arena, 512, other), nullptr);
}

// ---- TD-PSOLA --------------------------------------------------------------------

struct Shifted {
    std::vector<float> y;
    std::vector<PsolaMark> marks;
};

Shifted psola(const std::vector<float>& x, const Track& t, const PsolaParams& p) {
    const uint32_t n = static_cast<uint32_t>(x.size());
    const PsolaF0 f{t.f0.data(), static_cast<uint32_t>(t.f0.size()), t.hop, kSr};
    Shifted s;
    s.marks.resize(psola_max_marks(n, kSr, 1000.0f));
    const uint32_t m = psola_mark(x.data(), n, f, s.marks.data(), static_cast<uint32_t>(s.marks.size()));
    EXPECT_GE(m, 2u);
    s.marks.resize(m);
    s.y.resize(psola_output_length(n, p.time_ratio));
    std::vector<float> sum(s.y.size());
    EXPECT_TRUE(psola_synth(x.data(), n, s.marks.data(), m, f, p, s.y.data(), static_cast<uint32_t>(s.y.size()), sum.data()));
    return s;
}

TEST(DspPsola, MarksCoverTheInputOnePerPeriod) {
    const std::vector<float> x = vowel(24000, [](double) { return 200.0; });  // period 240
    const Shifted s = psola(x, track(x), PsolaParams{});
    EXPECT_LE(s.marks.front().pos, 0.0);
    EXPECT_GE(s.marks.back().pos, 24000.0);
    double worst = 0.0;
    for (size_t i = 3; i + 3 < s.marks.size(); ++i) {
        ASSERT_TRUE(s.marks[i].voiced);
        worst = std::max(worst, std::fabs(s.marks[i].pos - s.marks[i - 1].pos - 240.0));
    }
    EXPECT_LT(worst, 0.5);
}

TEST(DspPsola, UnityReturnsTheInput) {
    std::vector<float> x = vowel(30000, [](double s) { return 140.0 + 90.0 * s; });
    Rng rng(4);
    for (uint32_t i = 12000; i < 18000; ++i) x[i] = 0.1f * rng.next();
    const Shifted s = psola(x, track(x), PsolaParams{});
    ASSERT_EQ(s.y.size(), x.size());
    double worst = 0.0;
    for (size_t i = 0; i < x.size(); ++i) worst = std::max(worst, std::fabs(double{s.y[i]} - x[i]));
    EXPECT_LT(worst, 1e-5);
}

// Mean |dB| distance between two envelopes, level removed, over 200 Hz .. 4 kHz.
double envelope_distance(const std::vector<float>& a, const std::vector<float>& b, uint32_t n) {
    const uint32_t lo = static_cast<uint32_t>(200.0 / kSr * n), hi = static_cast<uint32_t>(4000.0 / kSr * n);
    double mean = 0.0, dist = 0.0;
    for (uint32_t i = lo; i < hi; ++i) mean += to_db(a[i]) - to_db(b[i]);
    mean /= hi - lo;
    for (uint32_t i = lo; i < hi; ++i) dist += std::fabs(to_db(a[i]) - to_db(b[i]) - mean);
    return dist / (hi - lo);
}

TEST(DspPsola, ShiftsPitchAndKeepsFormants) {
    const double f0 = 165.0;
    const uint32_t n = 4096;
    const std::vector<float> x = vowel(48000, [&](double) { return f0; });
    const Track t = track(x);
    const std::vector<float> before = envelope(magnitude(x, 20000, n), n, f0);
    for (const int semis : {-7, -4, 3, 7}) {
        PsolaParams p;
        p.pitch_ratio = static_cast<float>(std::pow(2.0, semis / 12.0));
        const double want = f0 * p.pitch_ratio;
        const Shifted s = psola(x, t, p);
        const Track out = track(s.y);
        double worst = 0.0;
        for (size_t i = 10; i + 10 < out.f0.size(); ++i) {
            ASSERT_GT(out.f0[i], 0.0f) << semis << " " << i;
            worst = std::max(worst, std::fabs(cents(out.f0[i], want)));
        }
        EXPECT_LT(worst, 8.0) << semis;  // 0.5% is 8.6 cents
        const double hf = std::max(want, f0);  // the coarser of the two harmonic grids
        const double kept = envelope_distance(envelope(magnitude(s.y, 20000, n), n, hf),
                                              envelope(magnitude(x, 20000, n), n, hf), n);
        // Control: a resampler reaches the same pitch and drags the formants along.
        std::vector<float> r(24000);
        for (size_t i = 0; i < r.size(); ++i) {
            r[i] = psola_detail::read_at(x.data(), 48000, static_cast<double>(i) * p.pitch_ratio);
        }
        const double moved = envelope_distance(envelope(magnitude(r, 10000, n), n, hf),
                                               envelope(magnitude(x, 20000, n), n, hf), n);
        std::printf("[psola] %+d st: worst %.2f cents, envelope distance %.2f dB (resampler %.2f dB)\n",
                    semis, worst, kept, moved);
        EXPECT_LT(kept, 1.5) << semis;
        EXPECT_LT(kept, 0.4 * moved) << semis;
    }
}

TEST(DspPsola, StretchKeepsPitchAndLength) {
    const std::vector<float> x = vowel(36000, [](double) { return 240.0; });
    const Track t = track(x);
    for (const float tr : {0.6f, 1.5f, 2.0f}) {
        PsolaParams p;
        p.time_ratio = tr;
        const Shifted s = psola(x, t, p);
        EXPECT_EQ(s.y.size(), static_cast<size_t>(36000.0 * tr + 0.5));
        const Track out = track(s.y);
        for (size_t i = 10; i + 10 < out.f0.size(); ++i) {
            ASSERT_GT(out.f0[i], 0.0f) << tr;
            ASSERT_LT(std::fabs(cents(out.f0[i], 240.0)), 8.0) << tr << " " << i;
        }
    }
}

TEST(DspPsola, RatioTrackRetunesNoteByNote) {
    const std::vector<float> x = vowel(48000, [](double) { return 200.0; });
    const Track t = track(x);
    std::vector<float> ratio(t.f0.size());
    for (size_t i = 0; i < ratio.size(); ++i) ratio[i] = i < ratio.size() / 2 ? 1.25f : 0.8f;
    PsolaParams p;
    p.ratio_track = ratio.data();
    const Track out = track(psola(x, t, p).y);
    for (size_t i = 10; i + 10 < out.f0.size(); ++i) {
        if (i + 8 > ratio.size() / 2 && i < ratio.size() / 2 + 8) continue;
        ASSERT_LT(std::fabs(cents(out.f0[i], i < ratio.size() / 2 ? 250.0 : 160.0)), 8.0) << i;
    }
}

TEST(DspPsola, LevelStaysPutAndBadArgumentsAreRefused) {
    const std::vector<float> x = vowel(24000, [](double) { return 200.0; });
    const Track t = track(x);
    const auto rms = [](const std::vector<float>& v) {
        double s = 0.0;
        for (size_t i = 4000; i + 4000 < v.size(); ++i) s += double{v[i]} * v[i];
        return std::sqrt(s / static_cast<double>(v.size() - 8000));
    };
    for (const float r : {0.75f, 1.33f}) {
        PsolaParams p;
        p.pitch_ratio = r;
        EXPECT_NEAR(to_db(rms(psola(x, t, p).y) / rms(x)), 0.0, 3.0) << r;
    }
    const PsolaF0 f{t.f0.data(), static_cast<uint32_t>(t.f0.size()), t.hop, kSr};
    PsolaMark m[4];
    EXPECT_EQ(psola_mark(x.data(), 24000, f, m, 4), 0u);  // too few slots
    PsolaMark two[2] = {{0.0, 0}, {24000.0, 0}};
    std::vector<float> y(24000, 9.0f), sum(24000);
    PsolaParams p;
    p.pitch_ratio = 5.0f;
    EXPECT_FALSE(psola_synth(x.data(), 24000, two, 2, f, p, y.data(), 24000, sum.data()));
    p.pitch_ratio = 1.0f;
    EXPECT_FALSE(psola_synth(x.data(), 24000, two, 2, f, p, y.data(), 23999, sum.data()));
    PsolaMark stuck[3] = {{0.0, 0}, {900.0, 0}, {900.0, 0}};
    EXPECT_FALSE(psola_synth(x.data(), 24000, stuck, 3, f, p, y.data(), 24000, sum.data()));
    stuck[2].pos = std::nan("");
    EXPECT_FALSE(psola_synth(x.data(), 24000, stuck, 3, f, p, y.data(), 24000, sum.data()));
    EXPECT_EQ(y[0], 9.0f);
}

TEST(DspPsola, NanInTheRatioTrackCountsAsOne) {  // it used to loop for ever
    const std::vector<float> x = vowel(24000, [](double) { return 200.0; });
    const Track t = track(x);
    std::vector<float> ratio(t.f0.size(), 1.0f);
    PsolaParams p;
    p.ratio_track = ratio.data();
    const std::vector<float> want = psola(x, t, p).y;
    for (size_t i = 30; i < 50; ++i) ratio[i] = std::nanf("");
    const std::vector<float> got = psola(x, t, p).y;
    EXPECT_EQ(std::memcmp(got.data(), want.data(), want.size() * sizeof(float)), 0);
}

TEST(DspVoiceRealtime, NothingAllocatesAfterMake) {
    const std::vector<float> x = vowel(16000, [](double) { return 200.0; });
    bolt::Arena arena;
    PyinConfig cfg;
    cfg.max_frames = 80;
    PyinPlan* p = make_pyin_plan(&arena, cfg);
    CepstralPlan* c = make_cepstral_plan(&arena, 2048);
    ASSERT_NE(p, nullptr);
    ASSERT_NE(c, nullptr);
    std::vector<float> f0(80), sum(16000), y(16000), mag(1025, 1.0f);
    std::vector<PsolaMark> marks(psola_max_marks(16000, kSr, 1000.0f));
    const uint64_t before = g_new_calls.load();
    bool ok = false;
    const auto run = [&]() noexcept DSP_TEST_NONBLOCKING {
        const uint32_t frames = pyin_track(p, x.data(), 16000, f0.data(), nullptr);
        const PsolaF0 f{f0.data(), frames, cfg.hop, kSr};
        const uint32_t m = psola_mark(x.data(), 16000, f, marks.data(), static_cast<uint32_t>(marks.size()));
        ok = psola_synth(x.data(), 16000, marks.data(), m, f, PsolaParams{}, y.data(), 16000, sum.data());
        cepstral_envelope(c, mag.data(), 100u, mag.data());
    };
    run();
    EXPECT_TRUE(ok);
    EXPECT_EQ(g_new_calls.load(), before);
}

}  // namespace
