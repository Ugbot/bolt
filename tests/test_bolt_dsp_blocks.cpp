// test_bolt_dsp_blocks.cpp — per-sample DSP blocks: SVF bell / shelves and the inline cell, LR4
// crossover, delay line, LFO, envelope follower, Hilbert transformer, oversamplers, pitch shifter and
// the 8-line FDN (MAXX-63, MAXX-35). Responses are checked against the analog prototypes or against
// measured sine gain; nothing allocates.

#include "bolt/kernels/dsp/crossover.h"
#include "bolt/kernels/dsp/delay_line.h"
#include "bolt/kernels/dsp/dsp_math.h"
#include "bolt/kernels/dsp/envelope.h"
#include "bolt/kernels/dsp/fdn8.h"
#include "bolt/kernels/dsp/hilbert.h"
#include "bolt/kernels/dsp/lfo.h"
#include "bolt/kernels/dsp/oversample.h"
#include "bolt/kernels/dsp/pitch_shifter.h"
#include "bolt/kernels/dsp/svf.h"

#include "dsp_test_util.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <complex>
#include <cstring>
#include <vector>

namespace {

using namespace bolt::dsp;
using namespace dsp_test;
constexpr double kSr = 48000.0;

template <class F>
double sine_gain_db(double hz, F&& f) {
    const uint32_t n = 24000;
    std::vector<float> y(n);
    for (uint32_t i = 0; i < n; ++i) y[i] = f(static_cast<float>(std::sin(2.0 * kPi * hz * i / kSr)));
    return to_db(amplitude_at(y, n / 2, hz, kSr));
}

// ---- dsp_math ------------------------------------------------------------------

TEST(DspMath, ApproximationsWithinStatedError) {
    double worst = 0.0;
    for (int i = -40000; i <= 40000; ++i) {
        const float ph = static_cast<float>(i) / 20000.0f;
        worst = std::max(worst, std::fabs(sin2pi(ph) - std::sin(2.0 * kPi * static_cast<double>(ph))));
    }
    EXPECT_LT(worst, 4e-6);
    EXPECT_EQ(sin2pi(0.0f), 0.0f);
    EXPECT_EQ(cos2pi(0.0f), sin2pi(0.25f));
    float prev = -1.0f;
    for (int i = -400; i <= 400; ++i) {
        const float x = static_cast<float>(i) / 100.0f, y = fast_tanh(x);
        EXPECT_GE(y, prev - 1.2e-7f);
        EXPECT_EQ(fast_tanh(-x), -y);
        EXPECT_LE(std::fabs(y), 1.0f + 1.2e-7f);
        prev = y;
    }
    for (float db : {-60.0f, -6.0f, 0.0f, 12.0f}) EXPECT_NEAR(lin_to_db(db_to_lin(db)), db, 1e-4f);
    EXPECT_NEAR(lin_to_db(0.0f), -240.0f, 1e-3f);
    EXPECT_EQ(undenormal(9e-21f), 0.0f);
    EXPECT_EQ(undenormal(-2e-20f), -2e-20f);
}

TEST(DspMath, DcBlockRemovesOffsetAndKeepsAudio) {
    DcBlock dc;
    const float r = dc_block_coef(10.0f, static_cast<float>(kSr));
    float y = 0.0f;
    for (int i = 0; i < 48000; ++i) y = dc.process(0.5f, r);
    EXPECT_LT(std::fabs(y), 1e-6f);
    dc = DcBlock{};
    EXPECT_NEAR(sine_gain_db(1000.0, [&](float x) { return dc.process(x, r); }), 0.0, 0.01);
}

// ---- SVF -----------------------------------------------------------------------

struct ModeCase {
    SvfMode mode;
    double db_low, db_mid, db_high;  // at fc / 100, fc, near Nyquist
};

TEST(DspSvfModes, GainAtDcCutoffAndTop) {
    const double g = 9.0;
    for (const double gain : {g, -g}) {
        const ModeCase cases[] = {
            {SvfMode::Bell, 0.0, gain, 0.0},
            {SvfMode::LowShelf, gain, gain / 2.0, 0.0},
            {SvfMode::HighShelf, 0.0, gain / 2.0, gain},
        };
        for (const ModeCase& c : cases) {
            const SvfCoefs k = svf_coefs(c.mode, 1000.0f, 48000.0f, kButterworthQ, static_cast<float>(gain));
            bolt::Arena arena;
            SvfState* st = make_svf_state(&arena, 1u, c.mode, 1000.0, kSr, kButterworthQ, gain);
            ASSERT_NE(st, nullptr);
            const double hz[3] = {20.0, 1000.0, 20000.0}, want[3] = {c.db_low, c.db_mid, c.db_high};
            for (int i = 0; i < 3; ++i) {
                SvfCell cell;
                EXPECT_NEAR(sine_gain_db(hz[i], [&](float x) { return cell.tick(x, k); }), want[i], 0.05)
                    << static_cast<int>(c.mode) << " " << gain << " " << hz[i];
                svf_reset(st);
                const auto block = [&](float x) {
                    float y = 0.0f;
                    svf_process(st, 0u, &x, &y, 1u);
                    return y;
                };
                EXPECT_NEAR(sine_gain_db(hz[i], block), want[i], 0.05);
            }
        }
    }
}

TEST(DspSvfModes, ZeroGainIsTransparent) {
    Rng rng(3);
    for (SvfMode m : {SvfMode::Bell, SvfMode::LowShelf, SvfMode::HighShelf}) {
        const SvfCoefs k = svf_coefs(m, 700.0f, 48000.0f, 1.3f, 0.0f);
        SvfCell cell;
        for (int i = 0; i < 4000; ++i) {
            const float x = rng.next();
            ASSERT_EQ(cell.tick(x, k), x);
        }
    }
}

// The inline cell and the block state run one recurrence: same coefficients, same output (their
// coefficient paths differ in the last bits, so compare to a tolerance).
TEST(DspSvfModes, CellAgreesWithBlockState) {
    Rng rng(4);
    for (int m = 0; m <= static_cast<int>(SvfMode::HighShelf); ++m) {
        const SvfMode mode = static_cast<SvfMode>(m);
        bolt::Arena arena;
        SvfState* st = make_svf_state(&arena, 1u, mode, 2500.0, kSr, 0.9, 5.0);
        ASSERT_NE(st, nullptr);
        const SvfCoefs k = svf_coefs(mode, 2500.0f, 48000.0f, 0.9f, 5.0f);
        SvfCell cell;
        std::vector<float> x(4096), y(4096);
        for (float& v : x) v = rng.next();
        svf_process(st, 0u, x.data(), y.data(), 4096u);
        for (size_t i = 0; i < x.size(); ++i) ASSERT_NEAR(cell.tick(x[i], k), y[i], 2e-5f) << m << " " << i;
    }
}

TEST(DspSvfModes, CellTailEndsInExactZeroAndSurvivesModulation) {
    Rng rng(5);
    SvfCell cell;
    for (int i = 0; i < 48000; ++i) {
        const SvfMode mode = static_cast<SvfMode>(rng.bits() % 9u);
        const SvfCoefs k = svf_coefs(mode, rng.range(20.0f, 20000.0f), 48000.0f, rng.range(0.3f, 12.0f),
                                     rng.range(-24.0f, 24.0f));
        ASSERT_LT(std::fabs(cell.tick(rng.next(), k)), 1e4f);
    }
    const SvfCoefs k = svf_coefs(SvfMode::LowPass, 1000.0f, 48000.0f, 0.7f);
    float y = 1.0f;
    for (int i = 0; i < 20000; ++i) y = cell.tick(0.0f, k);
    EXPECT_EQ(y, 0.0f);
    EXPECT_EQ(cell.ic1, 0.0f);
    EXPECT_EQ(cell.ic2, 0.0f);
}

// ---- LR4 ----------------------------------------------------------------------

TEST(DspCrossover, SidesAreMinusSixAtCutoffWith24DbPerOctave) {
    for (const float fc : {120.0f, 1000.0f, 5000.0f}) {
        const Lr4Coefs k = lr4_coefs(fc, 48000.0f);
        const auto side = [&](double hz, bool high) {
            Lr4 s;
            return sine_gain_db(hz, [&](float x) {
                float lo = 0.0f, hi = 0.0f;
                s.split(x, k.lp, k.hp, lo, hi);
                return high ? hi : lo;
            });
        };
        EXPECT_NEAR(side(fc, false), -6.02, 0.05) << fc;
        EXPECT_NEAR(side(fc, true), -6.02, 0.05) << fc;
        // |H| = 1 / (1 + W^4) at warped frequency ratio W.
        for (const double hz : {fc / 4.0, fc * 0.5, fc * 2.0}) {
            const double w = std::tan(kPi * hz / kSr) / std::tan(kPi * fc / kSr);
            EXPECT_NEAR(side(hz, false), -to_db(1.0 + std::pow(w, 4.0)), 0.1) << fc << " " << hz;
            EXPECT_NEAR(side(hz, true), -to_db(1.0 + std::pow(w, -4.0)), 0.1) << fc << " " << hz;
        }
    }
}

TEST(DspCrossover, TwoAndThreeBandSumsAreFlat) {
    const Lr4Coefs a = lr4_coefs(250.0f, 48000.0f), b = lr4_coefs(3000.0f, 48000.0f);
    for (const double hz : {40.0, 180.0, 250.0, 400.0, 1500.0, 3000.0, 4200.0, 15000.0}) {
        Lr4 s;
        const auto two = [&](float x) {
            float lo = 0.0f, hi = 0.0f;
            s.split(x, a.lp, a.hp, lo, hi);
            return lo + hi;
        };
        EXPECT_NEAR(sine_gain_db(hz, two), 0.0, 0.01) << hz;
        Lr4 s1, s2;
        SvfCell ph;
        const auto three = [&](float x) {
            float lo = 0.0f, rest = 0.0f, mid = 0.0f, hi = 0.0f;
            s1.split(x, a.lp, a.hp, lo, rest);
            s2.split(rest, b.lp, b.hp, mid, hi);
            return ph.tick(lo, b.ap) + mid + hi;
        };
        EXPECT_NEAR(sine_gain_db(hz, three), 0.0, 0.01) << hz;
    }
}

TEST(DspCrossover, SumIsTheMatchingAllpass) {
    const Lr4Coefs k = lr4_coefs(800.0f, 48000.0f);
    Rng rng(6);
    Lr4 s;
    SvfCell ap;
    for (int i = 0; i < 20000; ++i) {
        const float x = rng.next();
        float lo = 0.0f, hi = 0.0f;
        s.split(x, k.lp, k.hp, lo, hi);
        ASSERT_NEAR(lo + hi, ap.tick(x, k.ap), 1e-5f) << i;
    }
}

TEST(DspCrossover, BlockSplitIsBitIdenticalForAnyDivisionAndAliasing) {
    const Lr4Coefs k = lr4_coefs(900.0f, 44100.0f);
    Rng rng(7);
    std::vector<float> x(3000), lo(3000), hi(3000);
    for (float& v : x) v = rng.next();
    Lr4 whole;
    lr4_split_block(&whole, k, x.data(), lo.data(), hi.data(), 3000u);
    Lr4 parts, single;
    std::vector<float> io = x, hi2(3000);
    for (uint32_t at = 0; at < 3000u;) {
        const uint32_t n = std::min(3000u - at, 1u + static_cast<uint32_t>(rng.bits() % 97u));
        lr4_split_block(&parts, k, io.data() + at, io.data() + at, hi2.data() + at, n);  // low in place
        at += n;
    }
    for (uint32_t i = 0; i < 3000u; ++i) {
        float a = 0.0f, b = 0.0f;
        single.split(x[i], k.lp, k.hp, a, b);
        ASSERT_EQ(a, lo[i]);
        ASSERT_EQ(b, hi[i]);
    }
    EXPECT_EQ(std::memcmp(io.data(), lo.data(), 3000 * sizeof(float)), 0);
    EXPECT_EQ(std::memcmp(hi2.data(), hi.data(), 3000 * sizeof(float)), 0);
}

// ---- delay line -------------------------------------------------------------------

TEST(DspDelayLine, TapsCountWritesAndClearIsSilence) {
    EXPECT_EQ(pow2_at_least(1), 1u);
    EXPECT_EQ(pow2_at_least(1000), 1024u);
    EXPECT_EQ(pow2_at_least(1024), 1024u);
    std::vector<float> mem(64, 99.0f);  // dirty memory must never be heard
    DelayLine d;
    d.attach(mem.data(), 64);
    EXPECT_EQ(d.capacity(), 63u);
    EXPECT_EQ(d.tap(1), 0.0f);
    for (int i = 1; i <= 200; ++i) {
        d.write(static_cast<float>(i));
        for (uint32_t k = 1; k <= 63; ++k) {
            ASSERT_EQ(d.tap(k), static_cast<int>(k) <= i ? static_cast<float>(i + 1 - static_cast<int>(k)) : 0.0f);
        }
    }
    EXPECT_EQ(d.tap(0), 0.0f);
    d.clear();
    EXPECT_EQ(d.tap(5), 0.0f);
    d.write(7.0f);
    EXPECT_EQ(d.tap(1), 7.0f);
    EXPECT_EQ(d.tap(2), 0.0f);
}

TEST(DspDelayLine, FractionalReads) {
    std::vector<float> mem(256);
    DelayLine d;
    d.attach(mem.data(), 256);
    for (int i = 0; i < 256; ++i) d.write(0.5f * static_cast<float>(i));  // a ramp: both are exact
    for (const float at : {2.0f, 10.25f, 100.5f, 200.75f}) {
        EXPECT_NEAR(d.read(at), 0.5f * (256.0f - at), 1e-4f);
        EXPECT_NEAR(d.read_hermite(at), 0.5f * (256.0f - at), 1e-4f);
    }
    EXPECT_EQ(d.read(-3.0f), d.tap(1));    // clamped to the line
    EXPECT_EQ(d.read(1e9f), d.tap(254));
    double lin = 0.0, her = 0.0;
    d.clear();
    for (int i = 0; i < 256; ++i) d.write(static_cast<float>(std::sin(2.0 * kPi * 2000.0 * i / kSr)));
    for (float at = 10.3f; at < 200.0f; at += 1.7f) {
        const double want = std::sin(2.0 * kPi * 2000.0 * (256.0 - static_cast<double>(at)) / kSr);
        lin = std::max(lin, std::fabs(d.read(at) - want));
        her = std::max(her, std::fabs(d.read_hermite(at) - want));
    }
    EXPECT_LT(her, 1e-3);
    EXPECT_LT(her, 0.2 * lin);
}

TEST(DspDelayLine, SchroederAllpassIsFlat) {
    std::vector<float> mem(256);
    for (const double hz : {100.0, 1234.0, 7000.0}) {
        DelayLine d;
        d.attach(mem.data(), 256);
        EXPECT_NEAR(sine_gain_db(hz, [&](float x) { return schroeder_allpass(d, x, 113.0f, 0.7f); }), 0.0, 0.01);
    }
}

// ---- LFO, envelope -----------------------------------------------------------------

TEST(DspLfo, ShapesPhaseAndBeatSync) {
    for (int s = 0; s < static_cast<int>(LfoShape::Count); ++s) {
        for (int i = -300; i < 300; ++i) {
            const float ph = static_cast<float>(i) / 64.0f, v = lfo_unipolar(static_cast<LfoShape>(s), ph);
            ASSERT_GE(v, -4e-6f);  // the sine shape carries sin2pi's error (3.5e-6)
            ASSERT_LE(v, 1.0f + 4e-6f);
            ASSERT_EQ(v, lfo_unipolar(static_cast<LfoShape>(s), ph + 8.0f));  // periodic
        }
    }
    EXPECT_NEAR(lfo_unipolar(LfoShape::Sine, 0.0f), 0.0f, 4e-6f);
    EXPECT_NEAR(lfo_unipolar(LfoShape::Sine, 0.5f), 1.0f, 4e-6f);
    EXPECT_EQ(lfo_unipolar(LfoShape::Triangle, 0.25f), 0.5f);
    EXPECT_EQ(lfo_unipolar(LfoShape::Square, 0.3f, 0.25f), 0.0f);
    EXPECT_EQ(lfo_unipolar(LfoShape::SawDown, 0.25f), 0.75f);
    EXPECT_EQ(lfo_shape_from(-4.0f), LfoShape::Sine);
    EXPECT_EQ(lfo_shape_from(3.2f), LfoShape::SawUp);
    EXPECT_EQ(lfo_shape_from(77.0f), LfoShape::SawDown);
    EXPECT_EQ(lfo_shape_from(1e30f), LfoShape::SawDown);
    EXPECT_EQ(lfo_shape_from(std::nanf("")), LfoShape::Sine);
    for (int s = 0; s < static_cast<int>(LfoShape::Count); ++s) {
        EXPECT_EQ(lfo_shape_from(static_cast<float>(s)), static_cast<LfoShape>(s));
        EXPECT_EQ(lfo_shape_from(static_cast<float>(s) - 0.5f), static_cast<LfoShape>(s));
    }
    // A quarter-beat square at 120 bpm flips on the exact frame, an hour in.
    const double beats_per_frame = 120.0 / 60.0 / kSr;
    const int64_t hour = 3600ll * 48000ll;
    for (int64_t k = 0; k < 40; ++k) {
        EXPECT_LT(beat_phase(static_cast<double>(hour + 6000 * k) * beats_per_frame, 0.25f, 0.0f), 1e-6f) << k;
        EXPECT_GT(beat_phase(static_cast<double>(hour + 6000 * k - 1) * beats_per_frame, 0.25f, 0.0f), 0.99f) << k;
    }
    Phasor p;
    for (int i = 0; i < 1000; ++i) {
        const float v = p.tick(-0.013f);
        ASSERT_TRUE(v >= 0.0f && v <= 1.0f);
    }
}

TEST(DspEnvelope, TimeConstants) {
    const float att = env_coef(0.010f, 48000.0f), rel = env_coef(0.100f, 48000.0f);
    EnvFollower e;
    for (int i = 0; i < 480; ++i) e.tick(1.0f, att, rel);
    EXPECT_NEAR(e.env, 1.0 - std::exp(-1.0), 1e-3);
    e.env = 1.0f;
    for (int i = 0; i < 4800; ++i) e.tick(0.0f, att, rel);
    EXPECT_NEAR(e.env, std::exp(-1.0), 1e-3);
    for (int i = 0; i < 480000; ++i) e.tick(0.0f, att, rel);
    EXPECT_EQ(e.env, 0.0f);  // the tail ends
    EXPECT_EQ(env_coef(0.0f, 48000.0f), 1.0f);
}

// ---- Hilbert ------------------------------------------------------------------------

TEST(DspHilbert, QuadratureWithinTwoDegreesFrom20HzTo20kHz) {
    double worst = 0.0;
    for (const double hz : {20.0, 35.0, 100.0, 440.0, 3000.0, 9000.0, 15000.0, 20000.0}) {
        Hilbert h;
        std::complex<double> re = 0.0, im = 0.0;
        const int settle = 48000, n = 48000;  // whole cycles for whole-Hz tones
        for (int i = 0; i < settle + n; ++i) {
            const double a = 2.0 * kPi * hz * i / kSr;
            float p = 0.0f, q = 0.0f;
            h.tick(static_cast<float>(std::sin(a)), p, q);
            if (i < settle) continue;
            const std::complex<double> e = std::polar(1.0, -a);
            re += static_cast<double>(p) * e;
            im += static_cast<double>(q) * e;
        }
        EXPECT_NEAR(std::abs(re) * 2.0 / n, 1.0, 1e-3) << hz;
        EXPECT_NEAR(std::abs(im) * 2.0 / n, 1.0, 1e-3) << hz;
        worst = std::max(worst, std::fabs(std::arg(im / re) * 180.0 / kPi + 90.0));
    }
    EXPECT_LT(worst, 2.0);
    std::printf("[hilbert] worst quadrature error %.2f degrees\n", worst);
}

TEST(DspHilbert, SingleSidebandShiftRejectsTheImage) {
    Hilbert h;
    std::vector<float> y(96000);
    for (size_t i = 0; i < y.size(); ++i) {
        const double t = static_cast<double>(i) / kSr;
        float re = 0.0f, im = 0.0f;
        h.tick(static_cast<float>(std::sin(2.0 * kPi * 1000.0 * t)), re, im);
        y[i] = static_cast<float>(re * std::cos(2.0 * kPi * 150.0 * t) + im * std::sin(2.0 * kPi * 150.0 * t));
    }
    const double a = amplitude_at(y, 48000, 1150.0, kSr), b = amplitude_at(y, 48000, 850.0, kSr);
    EXPECT_NEAR(std::max(a, b), 1.0, 0.01);
    EXPECT_LT(to_db(std::min(a, b)), -35.0);
}

// ---- oversampling --------------------------------------------------------------------

TEST(DspOversample, IdentityPathHasTheStatedLatencyAndPassband) {
    Oversampler2x os;
    std::vector<float> y;
    for (int i = 0; i < 200; ++i) {
        float a = 0.0f, b = 0.0f;
        os.up(i == 0 ? 1.0f : 0.0f, a, b);
        y.push_back(os.down(a, b));
    }
    const auto peak = std::max_element(y.begin(), y.end());
    EXPECT_EQ(static_cast<uint32_t>(peak - y.begin()), kHalfbandLatency);
    for (uint32_t k = 1; k <= kHalfbandLatency; ++k) {
        EXPECT_NEAR(y[kHalfbandLatency - k], y[kHalfbandLatency + k], 1e-6f);  // linear phase
    }
    for (const double hz : {50.0, 1000.0, 10000.0, 18000.0}) {
        os.reset();
        const auto two = [&](float x) {
            float a = 0.0f, b = 0.0f;
            os.up(x, a, b);
            return os.down(a, b);
        };
        EXPECT_NEAR(sine_gain_db(hz, two), 0.0, 0.05) << hz;
        Oversampler4x four;
        EXPECT_NEAR(sine_gain_db(hz, [&](float x) { return four.process(x, [](float v) { return v; }); }), 0.0, 0.05) << hz;
    }
}

TEST(DspOversample, KeepsAliasesDown) {
    // tanh of a 9 kHz tone, measured at 3 kHz. At 48 kHz the 5th harmonic (45 kHz) folds there. At 2x
    // the 5th is filtered out but the 11th (99 kHz) folds there, which no 2x filter can stop; 4x stops it.
    const auto alias_db = [](auto&& shaper) {
        std::vector<float> y(48000);
        for (size_t i = 0; i < y.size(); ++i) y[i] = shaper(static_cast<float>(std::sin(2.0 * kPi * 9000.0 * static_cast<double>(i) / kSr)));
        return to_db(amplitude_at(y, 24000, 3000.0, kSr) / amplitude_at(y, 24000, 9000.0, kSr));
    };
    const auto drive = [](float v) { return fast_tanh(4.0f * v); };
    const double plain = alias_db(drive);
    Oversampler2x a;
    const double two = alias_db([&](float x) {
        float p = 0.0f, q = 0.0f;
        a.up(x, p, q);
        return a.down(drive(p), drive(q));
    });
    Oversampler4x b;
    const double four = alias_db([&](float x) { return b.process(x, drive); });
    // Level of harmonic k with no folding in the way: the same curve on a 100 Hz tone.
    std::vector<float> slow(48000);
    for (size_t i = 0; i < slow.size(); ++i) slow[i] = drive(static_cast<float>(std::sin(2.0 * kPi * 100.0 * static_cast<double>(i) / kSr)));
    const auto harmonic_db = [&](double k) {
        return to_db(amplitude_at(slow, 0, 100.0 * k, kSr) / amplitude_at(slow, 0, 100.0, kSr));
    };
    std::printf("[oversample] alias at 3 kHz: plain %.1f dB (5th %.1f), 2x %.1f dB (11th %.1f), 4x %.1f dB\n", plain,
                harmonic_db(5.0), two, harmonic_db(11.0), four);
    EXPECT_GT(plain, -30.0);
    EXPECT_NEAR(two, harmonic_db(11.0), 1.5);
    EXPECT_LT(four, -70.0);
}

// ---- pitch shifter ---------------------------------------------------------------------

TEST(DspPitchShifter, MovesAToneToTheExactPitch) {
    std::vector<float> mem(4096);
    for (const float ratio : {0.5f, 0.75f, 1.5f, 2.0f}) {
        PitchShifter ps;
        ps.attach(mem.data(), 4096);
        std::vector<float> y(96000);
        for (size_t i = 0; i < y.size(); ++i) {
            y[i] = ps.tick(static_cast<float>(std::sin(2.0 * kPi * 600.0 * static_cast<double>(i) / kSr)), ratio, 2400.0f);
        }
        // Energy sits at 600 * ratio plus flutter sidebands at multiples of |1 - ratio| * 20 Hz.
        double near = 0.0, all = 0.0;
        for (double hz = 200.0; hz <= 1500.0; hz += 1.0) {
            const double p = std::pow(amplitude_at(y, 48000, hz, kSr), 2.0);
            all += p;
            near += std::fabs(hz - 600.0 * ratio) <= 45.0 ? p : 0.0;
        }
        EXPECT_GT(near / all, 0.95) << ratio;
    }
}

TEST(DspPitchShifter, UnityRatioIsAFixedDelay) {
    std::vector<float> mem(1024);
    PitchShifter ps;
    ps.attach(mem.data(), 1024);
    Rng rng(8);
    std::vector<float> x(3000);
    for (float& v : x) v = rng.next();
    for (size_t i = 0; i < x.size(); ++i) {
        const float y = ps.tick(x[i], 1.0f, 500.0f);  // heads at 3 and 3 + 250 frames; the second has full weight
        if (i > 300) ASSERT_NEAR(y, x[i + 1 - 253], 1e-5f) << i;
    }
}

// ---- FDN --------------------------------------------------------------------------------

TEST(DspFdn8, HadamardIsOrthonormalAndItsOwnInverse) {
    Rng rng(9);
    float x[8], y[8];
    double before = 0.0, after = 0.0;
    for (int i = 0; i < 8; ++i) x[i] = y[i] = rng.next();
    hadamard8(y);
    for (int i = 0; i < 8; ++i) {
        before += double{x[i]} * x[i];
        after += double{y[i]} * y[i];
    }
    EXPECT_NEAR(before, after, 1e-6);
    hadamard8(y);
    for (int i = 0; i < 8; ++i) EXPECT_NEAR(x[i], y[i], 1e-6f);
}

// Seconds for the energy decay curve (Schroeder integral) to fall from -5 to -35 dB, times two.
double measured_rt60(const std::vector<float>& h) {
    std::vector<double> e(h.size() + 1, 0.0);
    for (size_t i = h.size(); i-- > 0;) e[i] = e[i + 1] + double{h[i]} * h[i];
    size_t a = 0, b = 0;
    while (e[a] > e[0] * std::pow(10.0, -0.5)) ++a;
    while (e[b] > e[0] * std::pow(10.0, -3.5)) ++b;
    return 2.0 * static_cast<double>(b - a) / kSr;
}

TEST(DspFdn8, DecaysAtTheRequestedRateAndStaysInItsMemory) {
    const size_t need = Fdn8::floats(48000.0f);
    std::vector<float> mem(need + 16, 5.0f);
    Fdn8 f;
    f.init(48000.0f, mem.data());
    for (const float rt : {0.8f, 2.5f}) {
        for (const float size : {0.4f, 1.0f}) {
            f.reset();
            std::vector<float> l(static_cast<size_t>(rt * 1.6f * 48000.0f)), r(l.size());
            for (size_t i = 0; i < l.size(); ++i) f.tick(i == 0 ? 1.0f : 0.0f, rt, size, 0.0f, l[i], r[i], nullptr, 0.0f, 1.0f, 0.0f);
            EXPECT_NEAR(measured_rt60(l), rt, 0.1 * rt) << rt << " " << size;
            EXPECT_NEAR(measured_rt60(r), rt, 0.1 * rt) << rt << " " << size;
        }
    }
    for (size_t i = need; i < mem.size(); ++i) EXPECT_EQ(mem[i], 5.0f);
}

TEST(DspFdn8, SecondInitAtAnotherRateStartsFresh) {
    std::vector<float> a(Fdn8::floats(96000.0f)), b(a.size());
    Fdn8 used, fresh;
    float l = 0.0f, r = 0.0f;
    used.init(48000.0f, a.data());
    for (int i = 0; i < 9000; ++i) used.tick(1.0f, 2.0f, 1.0f, 0.2f, l, r, nullptr, 0.0f, 1.0f, 0.0f);
    used.init(96000.0f, a.data());
    fresh.init(96000.0f, b.data());
    for (int i = 0; i < 30000; ++i) {
        float l2 = 0.0f, r2 = 0.0f;
        const float x = i == 0 ? 1.0f : 0.0f;
        used.tick(x, 2.0f, 1.0f, 0.2f, l, r, nullptr, 0.0f, 1.0f, 0.0f);
        fresh.tick(x, 2.0f, 1.0f, 0.2f, l2, r2, nullptr, 0.0f, 1.0f, 0.0f);
        ASSERT_EQ(l, l2) << i;
        ASSERT_EQ(r, r2) << i;
    }
}

TEST(DspFdn8, DampingShortensHighsAndShimmerStaysBounded) {
    std::vector<float> mem(Fdn8::floats(48000.0f)), sm(2 * 8192);
    const auto tail_db = [&](double hz, float damp) {  // level 0.7 s after a tone stops
        Fdn8 f;
        f.init(48000.0f, mem.data());
        std::vector<float> y(48000);
        for (int i = 0; i < 48000; ++i) {
            float r = 0.0f;
            const float x = i < 14400 ? static_cast<float>(std::sin(2.0 * kPi * hz * i / kSr)) : 0.0f;
            f.tick(x, 3.0f, 1.0f, damp, y[static_cast<size_t>(i)], r, nullptr, 0.0f, 1.0f, 0.0f);
        }
        double e = 0.0;
        for (size_t i = 33600; i < 48000; ++i) e += double{y[i]} * y[i];
        return 10.0 * std::log10(e + 1e-30);
    };
    EXPECT_GT(tail_db(300.0, 0.6f) - tail_db(8000.0, 0.6f), 20.0);
    EXPECT_LT(std::fabs(tail_db(300.0, 0.0f) - tail_db(300.0, 0.6f)), 10.0);
    Fdn8 f;
    f.init(48000.0f, mem.data());
    PitchShifter ps[2];
    ps[0].attach(sm.data(), 8192);
    ps[1].attach(sm.data() + 8192, 8192);
    Rng rng(10);
    float top = 0.0f, l = 0.0f, r = 0.0f;
    for (int i = 0; i < 480000; ++i) {
        f.tick(i < 48000 ? 0.3f * rng.next() : 0.0f, 4.0f, 0.9f, 0.3f, l, r, ps, 0.8f, 2.0f, 4000.0f);
        top = std::max(top, std::max(std::fabs(l), std::fabs(r)));
        ASSERT_TRUE(std::isfinite(l) && std::isfinite(r));
    }
    EXPECT_LT(top, 20.0f);
    EXPECT_LT(std::max(std::fabs(l), std::fabs(r)), 0.05f);
}

TEST(DspBlocksRealtime, FiltersDoNotAllocate) {
    std::vector<float> x(512, 0.25f), lo(512), hi(512);
    Lr4 s;
    SvfCell cell;
    const uint64_t before = g_new_calls.load();
    const auto run = [&]() noexcept DSP_TEST_NONBLOCKING {
        const Lr4Coefs k = lr4_coefs(1000.0f, 48000.0f);
        lr4_split_block(&s, k, x.data(), lo.data(), hi.data(), 512u);
        const SvfCoefs c = svf_coefs(SvfMode::Bell, 2000.0f, 48000.0f, 1.0f, 6.0f);
        for (float& v : x) v = cell.tick(v, c);
    };
    run();
    EXPECT_EQ(g_new_calls.load(), before);
}

TEST(DspBlocksRealtime, DelayBasedBlocksDoNotAllocate) {
    std::vector<float> mem(Fdn8::floats(48000.0f)), sm(4096), line(1024);
    Fdn8 f;
    f.init(48000.0f, mem.data());
    PitchShifter ps;
    ps.attach(sm.data(), 4096);
    DelayLine d;
    d.attach(line.data(), 1024);
    Hilbert h;
    Oversampler4x os;
    EnvFollower e;
    float out = 0.0f;
    const uint64_t before = g_new_calls.load();
    const auto run = [&]() noexcept DSP_TEST_NONBLOCKING {
        for (int i = 0; i < 2000; ++i) {
            const float x = lfo_unipolar(LfoShape::Triangle, beat_phase(i * 1e-3, 0.5f, 0.0f));
            float l = 0.0f, r = 0.0f, re = 0.0f, im = 0.0f;
            f.tick(x, 2.0f, 1.0f, 0.3f, l, r, nullptr, 0.0f, 1.0f, 0.0f);
            h.tick(ps.tick(l, 1.5f, 1000.0f), re, im);
            out += schroeder_allpass(d, os.process(re, [](float v) { return fast_tanh(v); }), 300.5f, 0.5f);
            out += e.tick(std::fabs(im), 0.1f, env_coef(0.1f, 48000.0f));
        }
        f.reset();
        ps.reset();
    };
    run();
    EXPECT_TRUE(std::isfinite(out));
    EXPECT_EQ(g_new_calls.load(), before);
}

}  // namespace
