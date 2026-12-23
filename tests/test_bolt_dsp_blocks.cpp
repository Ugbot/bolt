// test_bolt_dsp_blocks.cpp — per-sample DSP blocks: SVF bell / shelves and the inline cell, LR4
// crossover (MAXX-63, MAXX-35). Responses are checked against the analog prototypes or against
// measured sine gain; nothing allocates.

#include "bolt/kernels/dsp/crossover.h"
#include "bolt/kernels/dsp/dsp_math.h"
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

}  // namespace
