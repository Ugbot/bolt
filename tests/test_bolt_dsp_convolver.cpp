// test_bolt_dsp_convolver.cpp — partitioned convolution and partially fixed NMF (MAXX-65).
//
// The convolver against direct convolution in double, over block lengths, response lengths and both ISA
// paths; its zero latency; that the output does not depend on how the input is cut; how evenly its work is
// spread; a change of response against two convolvers mixed by hand. The NMF against a plain version of the
// published updates in double, written here from whole matrices.

#include "bolt/kernels/dsp/convolver.h"
#include "bolt/kernels/dsp/nmf.h"

#include "dsp_test_util.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <tuple>
#include <vector>

namespace {

using namespace bolt::dsp;
using namespace dsp_test;
using Sig = std::vector<float>;

Sig noise(uint32_t n, uint64_t seed, double decay = 0.0) {
    Rng rng(seed);
    Sig x(n);
    for (uint32_t i = 0; i < n; ++i) x[i] = rng.next() * static_cast<float>(std::exp(-decay * i / n));
    return x;
}

std::vector<double> direct(const Sig& x, const Sig& h) {
    std::vector<double> y(x.size());
    for (size_t n = 0; n < x.size(); ++n) {
        for (size_t j = 0; j < h.size() && j <= n; ++j) y[n] += static_cast<double>(h[j]) * x[n - j];
    }
    return y;
}

// RMS of y - want over the RMS of want, dB.
double error_db(const Sig& y, const std::vector<double>& want) {
    double e = 0.0, w = 0.0;
    for (size_t i = 0; i < y.size(); ++i) {
        e += (y[i] - want[i]) * (y[i] - want[i]);
        w += want[i] * want[i];
    }
    return to_db(std::sqrt(e / w));
}

struct Rig {
    bolt::Arena arena;
    RealFftPlan* plan;
    Convolver* c;
    uint32_t block, parts;
    Rig(uint32_t b, uint32_t p) : block(b), parts(p) {
        plan = make_real_fft_plan(&arena, 2u * b);
        c = make_convolver(&arena, plan, p);
    }
    ConvIr* ir(const Sig& h) {
        ConvIr* r = make_conv_ir(&arena, block, parts);
        Sig scratch(2u * block);
        EXPECT_TRUE(conv_ir_load(r, plan, scratch.data(), h.data(), static_cast<uint32_t>(h.size())));
        return r;
    }
};

// x through c in calls of random length up to `most`.
template <class Isa = DefaultIsa>
Sig run(Convolver* c, const Sig& x, uint64_t seed, uint32_t most) {
    Rng rng(seed);
    Sig y(x.size());
    for (size_t at = 0; at < x.size();) {
        const size_t n = std::min<size_t>(rng.bits() % (most + 1u), x.size() - at);
        conv_process_isa<Isa>(c, x.data() + at, y.data() + at, static_cast<uint32_t>(n));
        at += n;
    }
    return y;
}

bool same_bits(const Sig& a, const Sig& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), sizeof(float) * a.size()) == 0;
}

// ---- convolution ---------------------------------------------------------------------------------------------

class DspConvolver : public ::testing::TestWithParam<std::tuple<uint32_t, uint32_t>> {};

TEST_P(DspConvolver, MatchesDirectConvolution) {
    const auto [block, taps] = GetParam();
    Rig r(block, std::max(1u, conv_parts(block, taps)));
    ASSERT_NE(r.c, nullptr);
    const Sig h = noise(taps, 11u + taps, 4.0), x = noise(6000, 7);
    const std::vector<double> want = direct(x, h);
    const ConvIr* ir = r.ir(h);
    conv_reset(r.c, ir);
    EXPECT_LT(error_db(run(r.c, x, 3, 2u * block), want), -120.0);
    conv_reset(r.c, ir);
    EXPECT_LT(error_db(run<IsaScalar>(r.c, x, 3, 2u * block), want), -120.0);
}

INSTANTIATE_TEST_SUITE_P(Sizes, DspConvolver,
                         ::testing::Combine(::testing::Values(8u, 16u, 64u, 256u, 1024u),
                                            ::testing::Values(1u, 7u, 8u, 9u, 64u, 65u, 128u, 129u, 2048u, 4801u)));

TEST(DspConvolverTime, AnImpulseComesOutAtOnceAsTheResponse) {
    Rig r(64, 31);
    const Sig h = noise(2048, 5);
    conv_reset(r.c, r.ir(h));
    Sig x(4096), want(4096);
    x[37] = 1.0f;
    std::copy(h.begin(), h.end(), want.begin() + 37);
    const Sig y = run(r.c, x, 1, 64);
    for (size_t i = 0; i < y.size(); ++i) ASSERT_NEAR(y[i], want[i], 2e-6f) << i;
    EXPECT_EQ(y[37], h[0]) << "the head is summed directly";
}

TEST(DspConvolverTime, TheOutputDoesNotDependOnHowTheInputIsCut) {
    Rig r(64, 40);
    const Sig x = noise(20000, 21);
    const ConvIr* a = r.ir(noise(2500, 1, 3.0));
    const ConvIr* b = r.ir(noise(900, 2, 3.0));
    // A change of response at the same sample each time, in the middle of a block.
    const auto play = [&](uint64_t seed, uint32_t most) {
        conv_reset(r.c, a);
        const Sig x0(x.begin(), x.begin() + 7001), x1(x.begin() + 7001, x.end());
        Sig y = run(r.c, x0, seed, most);
        conv_set_ir(r.c, b, 4);
        const Sig y1 = run(r.c, x1, seed + 1u, most);
        y.insert(y.end(), y1.begin(), y1.end());
        return y;
    };
    const Sig whole = play(1, 20000);
    for (const uint32_t most : {1u, 5u, 16u, 64u, 100u, 1000u}) EXPECT_TRUE(same_bits(play(most, most), whole)) << most;

    // In place.
    conv_reset(r.c, a);
    const Sig apart = run(r.c, x, 4, 300);
    conv_reset(r.c, a);
    Sig in = x;
    conv_process(r.c, in.data(), in.data(), static_cast<uint32_t>(in.size()));
    EXPECT_TRUE(same_bits(in, apart));
}

TEST(DspConvolverTime, WorkIsSpreadEvenlyOverABlock) {
    constexpr uint32_t kBlock = 64, kParts = 201;
    Rig r(kBlock, kParts);
    conv_reset(r.c, r.ir(noise(kBlock * (kParts + 1u), 9)));
    float x[16] = {}, y[16];
    for (uint32_t i = 0; i < 2u * kParts * kBlock / 16u; ++i) {
        const uint32_t before = r.c->voice[0].done, pos = r.c->pos;
        conv_process(r.c, x, y, 16u);
        if (r.c->pos == 0u) {
            // The block is complete: the last quarter of the 200 products plus the one that had to wait.
            EXPECT_EQ(before, 150u);
            EXPECT_EQ(r.c->voice[0].done, 0u);
        } else {
            EXPECT_EQ(r.c->voice[0].done - before, 50u) << pos;
        }
    }
}

TEST(DspConvolverTime, AResetForgetsAndABadSampleLeaves) {
    Rig r(32, 20);
    const Sig x = noise(3000, 31), h = noise(600, 32);
    const ConvIr* ir = r.ir(h);
    conv_reset(r.c, ir);
    const Sig clean = run(r.c, x, 1, 50);
    Sig bad = noise(1000, 33);
    bad[500] = std::numeric_limits<float>::quiet_NaN();
    bad[501] = std::numeric_limits<float>::infinity();
    run(r.c, bad, 2, 50);
    conv_reset(r.c, ir);
    EXPECT_TRUE(same_bits(run(r.c, x, 3, 50), clean));

    // Without a reset it is gone once the response has passed, to the end of that block.
    conv_reset(r.c, ir);
    run(r.c, bad, 2, 50);
    const Sig after = run(r.c, x, 4, 50);
    for (size_t i = 600; i < after.size(); ++i) ASSERT_TRUE(std::isfinite(after[i])) << i;
    const std::vector<double> want = direct(x, h);
    for (size_t i = 700; i < after.size(); ++i) ASSERT_NEAR(after[i], want[i], 1e-4) << i;
}

// ---- a change of response ------------------------------------------------------------------------------------

TEST(DspConvolverChange, FadesBetweenTheTwoAsIfBothHadAlwaysRun) {
    constexpr uint32_t kBlock = 64, kFade = 8;
    Rig r(kBlock, 30), ra(kBlock, 30), rb(kBlock, 30);
    const Sig x = noise(12000, 41), ha = noise(1900, 42, 4.0), hb = noise(700, 43, 4.0);
    conv_reset(ra.c, ra.ir(ha));
    conv_reset(rb.c, rb.ir(hb));
    const Sig ya = run(ra.c, x, 1, 100), yb = run(rb.c, x, 1, 100);

    const ConvIr* a = r.ir(ha);
    const ConvIr* b = r.ir(hb);
    conv_reset(r.c, a);
    Sig y(x.size());
    const uint32_t set = 5u * kBlock + 10u;  // takes effect at block 6, which prepares it; sounds from block 7
    conv_process(r.c, x.data(), y.data(), set);
    conv_set_ir(r.c, b, kFade);
    EXPECT_TRUE(conv_uses(r.c, a) && conv_uses(r.c, b));
    const uint32_t from = 7u * kBlock, to = from + kFade * kBlock;
    conv_process(r.c, x.data() + set, y.data() + set, to - 1u - set);
    EXPECT_TRUE(conv_uses(r.c, a));
    conv_process(r.c, x.data() + to - 1u, y.data() + to - 1u, static_cast<uint32_t>(x.size()) - to + 1u);
    EXPECT_FALSE(conv_uses(r.c, a)) << "free to load again";
    EXPECT_TRUE(conv_uses(r.c, b));
    for (uint32_t i = 0; i < x.size(); ++i) {
        const double g = i < from ? 0.0 : std::min(1.0, (i - from + 1.0) / (to - from));
        ASSERT_NEAR(y[i], ya[i] + (yb[i] - ya[i]) * g, 5e-6) << i;
    }
}

TEST(DspConvolverChange, TheLastOneAskedForWinsAndNoneIsSilence) {
    Rig r(16, 10);
    const Sig x = noise(4000, 51);
    const ConvIr* a = r.ir(noise(150, 52));
    const ConvIr* b = r.ir(noise(150, 53));
    const Sig hd = noise(120, 54);
    const ConvIr* d = r.ir(hd);
    conv_reset(r.c, a);
    run(r.c, x, 1, 16);
    conv_set_ir(r.c, b, 2);
    run(r.c, Sig(20), 1, 16);
    conv_set_ir(r.c, a, 2);
    conv_set_ir(r.c, d, 2);  // before the fade to b is over: a is never reached
    EXPECT_TRUE(conv_uses(r.c, d));
    Sig zeros(2000);
    run(r.c, zeros, 1, 16);
    EXPECT_FALSE(conv_uses(r.c, a) || conv_uses(r.c, b));
    EXPECT_LT(error_db(run(r.c, x, 2, 40), direct(x, hd)), -115.0);

    conv_set_ir(r.c, nullptr, 1);
    run(r.c, zeros, 1, 16);
    for (const float y : run(r.c, x, 2, 40)) ASSERT_EQ(y, 0.0f);
    EXPECT_FALSE(conv_uses(r.c, d));
}

// ---- limits and realtime --------------------------------------------------------------------------------------

TEST(DspConvolverLimits, RefusesWhatDoesNotFit) {
    bolt::Arena arena;
    RealFftPlan* plan = make_real_fft_plan(&arena, 128);
    EXPECT_EQ(make_convolver(&arena, plan, 0), nullptr);
    EXPECT_EQ(make_convolver(&arena, plan, kConvMaxTaps / 64u), nullptr);
    EXPECT_EQ(make_conv_ir(&arena, 48, 4), nullptr);
    EXPECT_EQ(make_conv_ir(&arena, kConvMinBlock / 2u, 4), nullptr);
    EXPECT_EQ(make_conv_ir(&arena, 2u * kConvMaxBlock, 4), nullptr);
    ConvIr* ir = make_conv_ir(&arena, 64, 3);
    ASSERT_NE(ir, nullptr);
    Sig scratch(128), h = noise(257, 3);
    EXPECT_FALSE(conv_ir_load(ir, plan, scratch.data(), h.data(), 0));
    EXPECT_FALSE(conv_ir_load(ir, plan, scratch.data(), h.data(), 257)) << "room for 64 * 4";
    EXPECT_EQ(ir->taps, 0u);
    EXPECT_TRUE(conv_ir_load(ir, plan, scratch.data(), h.data(), 256));
    h[200] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(conv_ir_load(ir, plan, scratch.data(), h.data(), 256));
    EXPECT_EQ(ir->taps, 256u);
    EXPECT_EQ(conv_parts(64, 64), 0u);
    EXPECT_EQ(conv_parts(64, 65), 1u);
    EXPECT_EQ(conv_parts(64, 128), 1u);
    EXPECT_EQ(conv_parts(64, 129), 2u);
}

TEST(DspConvolverLimits, NothingAllocatesWhileItRuns) {
    Rig r(64, 60);
    const ConvIr* a = r.ir(noise(3000, 61));
    const ConvIr* b = r.ir(noise(3000, 62));
    Sig x = noise(8192, 63);
    const uint64_t before = g_new_calls.load();
    [&]() noexcept DSP_TEST_NONBLOCKING {
        conv_reset(r.c, a);
        conv_process(r.c, x.data(), x.data(), 1000);
        conv_set_ir(r.c, b, 4);
        conv_process(r.c, x.data() + 1000, x.data() + 1000, 7192);
    }();
    EXPECT_EQ(g_new_calls.load(), before);
}

// ---- NMF ---------------------------------------------------------------------------------------------------------

using Mat = std::vector<std::vector<double>>;

Mat product(const Mat& h, const Mat& w) {
    Mat m(h.size(), std::vector<double>(w[0].size(), 1e-9));
    for (size_t t = 0; t < h.size(); ++t) {
        for (size_t p = 0; p < w.size(); ++p) {
            for (size_t b = 0; b < w[0].size(); ++b) m[t][b] += h[t][p] * w[p][b];
        }
    }
    return m;
}

void unit_rows(Mat* w) {
    for (auto& row : *w) {
        double s = 0.0;
        for (const double x : row) s += x;
        for (double& x : row) x /= s;
    }
}

// Lee and Seung's KL updates on whole matrices, both from the same model; the first `fixed` rows of W stay.
void reference_round(const Mat& v, Mat* h, Mat* w, size_t fixed) {
    const Mat m = product(*h, *w);
    const size_t frames = v.size(), parts = w->size(), bands = v[0].size();
    Mat hn = *h, wn = *w;
    for (size_t t = 0; t < frames; ++t) {
        for (size_t p = 0; p < parts; ++p) {
            double up = 0.0, down = 0.0;
            for (size_t b = 0; b < bands; ++b) {
                up += (*w)[p][b] * v[t][b] / m[t][b];
                down += (*w)[p][b];
            }
            hn[t][p] = (*h)[t][p] * up / down;
        }
    }
    for (size_t p = fixed; p < parts; ++p) {
        for (size_t b = 0; b < bands; ++b) {
            double up = 0.0, down = 0.0;
            for (size_t t = 0; t < frames; ++t) {
                up += (*h)[t][p] * v[t][b] / m[t][b];
                down += (*h)[t][p];
            }
            wn[p][b] = (*w)[p][b] * up / down;
        }
    }
    unit_rows(&wn);
    *h = hn;
    *w = wn;
}

TEST(DspNmf, MatchesAReferenceFactorisation) {
    constexpr uint32_t kBands = 40, kFrames = 60, kFixed = 3, kFree = 2, kParts = kFixed + kFree;
    Rng rng(71);
    Sig v(kBands * kFrames);
    for (float& x : v) x = rng.range(0.0f, 1.0f) * rng.range(0.0f, 1.0f);
    bolt::Arena arena;
    Nmf* m = make_nmf(&arena, kBands, kFrames, kFixed, kFree);
    ASSERT_NE(m, nullptr);
    for (uint32_t p = 0; p < kFixed; ++p) {
        Sig w(kBands);
        for (float& x : w) x = rng.range(0.0f, 1.0f);
        ASSERT_TRUE(nmf_set_fixed(m, p, w.data()));
    }
    nmf_run(m, v.data(), kFrames, 0, 5);  // the start both go from
    Mat dv(kFrames, std::vector<double>(kBands)), h(kFrames, std::vector<double>(kParts)), w(kParts, std::vector<double>(kBands));
    for (uint32_t t = 0; t < kFrames; ++t) {
        for (uint32_t b = 0; b < kBands; ++b) dv[t][b] = v[t * kBands + b];
        for (uint32_t p = 0; p < kParts; ++p) h[t][p] = nmf_strength(m, t, p);
    }
    for (uint32_t p = 0; p < kParts; ++p) {
        for (uint32_t b = 0; b < kBands; ++b) w[p][b] = nmf_part(m, p)[b];
    }
    double last = nmf_divergence(m, v.data(), kFrames);
    for (const uint32_t rounds : {1u, 5u, 40u}) {
        Mat rh = h, rw = w;
        for (uint32_t r = 0; r < rounds; ++r) reference_round(dv, &rh, &rw, kFixed);
        nmf_run(m, v.data(), kFrames, rounds, 5);
        for (uint32_t t = 0; t < kFrames; ++t) {
            for (uint32_t p = 0; p < kParts; ++p) ASSERT_NEAR(nmf_strength(m, t, p), rh[t][p], 1e-3) << rounds;
        }
        for (uint32_t p = 0; p < kParts; ++p) {
            for (uint32_t b = 0; b < kBands; ++b) ASSERT_NEAR(nmf_part(m, p)[b], rw[p][b], 1e-4) << rounds;
        }
        const double d = nmf_divergence(m, v.data(), kFrames);
        EXPECT_LT(d, last) << rounds;
        last = d;
    }
}

TEST(DspNmf, FindsKnownPartsBesideAnUnknownOne) {
    constexpr uint32_t kBands = 24, kFrames = 40;
    Sig a(kBands), b(kBands), other(kBands), v(kBands * kFrames);
    for (uint32_t k = 0; k < kBands; ++k) {
        a[k] = k < 6u ? 1.0f / 6.0f : 0.0f;
        b[k] = k >= 4u && k < 12u ? 1.0f / 8.0f : 0.0f;
        other[k] = k >= 14u ? 1.0f / 10.0f : 0.0f;
    }
    Rng rng(81);
    Sig ha(kFrames), hb(kFrames);
    for (uint32_t t = 0; t < kFrames; ++t) {
        ha[t] = t % 4u == 0u ? 10.0f : 0.0f;
        hb[t] = t % 6u == 3u ? 6.0f : 0.0f;
        const float ho = static_cast<float>(rng.bits() % 5u);
        for (uint32_t k = 0; k < kBands; ++k) v[t * kBands + k] = ha[t] * a[k] + hb[t] * b[k] + ho * other[k];
    }
    bolt::Arena arena;
    Nmf* m = make_nmf(&arena, kBands, kFrames, 2, 1);
    ASSERT_TRUE(nmf_set_fixed(m, 0, a.data()) && nmf_set_fixed(m, 1, b.data()));
    const uint64_t before = g_new_calls.load();
    [&]() noexcept DSP_TEST_NONBLOCKING { nmf_run(m, v.data(), kFrames, 200, 1); }();
    EXPECT_EQ(g_new_calls.load(), before);
    for (uint32_t t = 0; t < kFrames; ++t) {
        EXPECT_NEAR(nmf_strength(m, t, 0), ha[t], 0.2) << t;
        EXPECT_NEAR(nmf_strength(m, t, 1), hb[t], 0.2) << t;
    }
    for (uint32_t k = 0; k < kBands; ++k) {
        EXPECT_NEAR(nmf_part(m, 0)[k], a[k], 1e-6f) << "a given part stays";
        EXPECT_NEAR(nmf_part(m, 2)[k], other[k], 0.01f) << "the free part learns what is left";
    }
    // The same bits again, whatever ran in between.
    nmf_run(m, v.data(), kFrames, 20, 9);
    const Sig first(m->h, m->h + kFrames * 3u);
    nmf_run(m, v.data(), kFrames, 20, 10);
    nmf_run(m, v.data(), kFrames, 20, 9);
    EXPECT_TRUE(same_bits(first, Sig(m->h, m->h + kFrames * 3u)));
}

TEST(DspNmf, RefusesWhatItCannotDoAndLivesThroughSilence) {
    bolt::Arena arena;
    EXPECT_EQ(make_nmf(&arena, 0, 4, 1, 1), nullptr);
    EXPECT_EQ(make_nmf(&arena, 4, 0, 1, 1), nullptr);
    EXPECT_EQ(make_nmf(&arena, 4, 4, 0, 0), nullptr);
    EXPECT_EQ(make_nmf(&arena, 4, 4, kNmfMaxParts, 1), nullptr);
    EXPECT_EQ(make_nmf(&arena, kNmfMaxBands + 1u, 4, 1, 1), nullptr);
    Nmf* m = make_nmf(&arena, 4, 4, 1, 1);
    ASSERT_NE(m, nullptr);
    const float none[4] = {}, one[4] = {1, 0, 0, 0}, below[4] = {1, -1, 0, 0};
    const float nan[4] = {1, std::numeric_limits<float>::quiet_NaN(), 0, 0};
    const float inf[4] = {1, std::numeric_limits<float>::infinity(), 0, 0};
    for (const float* w : {none, below, nan, inf}) EXPECT_FALSE(nmf_set_fixed(m, 0, w));
    EXPECT_EQ(nmf_part(m, 0)[0], 0.25f) << "a refused row changes nothing";
    EXPECT_FALSE(nmf_set_fixed(m, 1, one)) << "that part is free";
    ASSERT_TRUE(nmf_set_fixed(m, 0, one));
    const Sig silence(16);
    nmf_run(m, silence.data(), 4, 50, 1);
    for (uint32_t t = 0; t < 4u; ++t) {
        for (uint32_t p = 0; p < 2u; ++p) {
            EXPECT_TRUE(std::isfinite(nmf_strength(m, t, p)) && nmf_strength(m, t, p) < 1e-3f);
        }
    }
}

}  // namespace
