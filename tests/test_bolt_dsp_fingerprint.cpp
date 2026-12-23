// test_bolt_dsp_fingerprint.cpp — peaks2d, pair_hash, quad_hash (MAXX-81).
//
// Peaks against a brute-force neighbourhood search written here, scalar against NEON, density under
// gain and material changes. Hashes against brute force, and the property each exists for: pairs
// find the same recording under noise, quads survive time and frequency scaling and give the
// scale back.

#include "bolt/kernels/dsp/pair_hash.h"
#include "bolt/kernels/dsp/peaks2d.h"
#include "bolt/kernels/dsp/quad_hash.h"

#include "dsp_test_util.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <tuple>
#include <vector>

namespace {

using namespace bolt::dsp;
using namespace dsp_test;

using Peaks = std::vector<Peak2d>;

template <class Isa = DefaultIsa>
Peaks pick_db(Peaks2dPlan* p, const std::vector<float>& rows) {
    Peaks all;
    Peak2d out[kPeaksMaxPerFrame];
    const uint32_t n = static_cast<uint32_t>(rows.size()) / p->width;
    for (uint32_t t = 0; t < n; ++t) {
        const uint32_t c = peaks2d_push_db<Isa>(p, rows.data() + size_t{t} * p->width, out);
        all.insert(all.end(), out, out + c);
    }
    for (uint32_t k = 0; k < p->cfg.time_radius; ++k) {
        const uint32_t c = peaks2d_flush<Isa>(p, out);
        all.insert(all.end(), out, out + c);
    }
    return all;
}

Peaks2dConfig small_config() {
    Peaks2dConfig c;
    c.n_fft = 256;
    c.bin_lo = 3;
    c.bin_hi = 120;
    c.time_radius = 4;
    c.freq_radius = 6;
    c.bands = 3;
    c.target_per_frame = 0.5f;
    return c;
}

TEST(DspPeaks2d, MatchesBruteForceNeighbourhoodSearch) {
    Rng rng(1);
    for (int trial = 0; trial < 6; ++trial) {
        Peaks2dConfig c = small_config();
        c.time_radius = 1u + static_cast<uint32_t>(trial) * 2u;
        c.freq_radius = 1u + static_cast<uint32_t>(rng.bits() % 40u);
        c.margin_step_db = 0.0f;  // fixed margin, so the threshold can be restated here
        c.margin_start_db = c.margin_min_db = 3.0f;
        c.mean_coef = 0.05f;
        bolt::Arena arena;
        Peaks2dPlan* p = make_peaks2d_plan(&arena, c);
        ASSERT_NE(p, nullptr);
        const int w = static_cast<int>(p->width), n = 400;
        std::vector<float> rows(static_cast<size_t>(w * n));
        for (float& v : rows) v = std::floor(40.0f * rng.next());  // whole dB: many ties
        const Peaks got = pick_db(p, rows);
        const auto at = [&](int t, int i) { return rows[static_cast<size_t>(t * w + i)]; };
        const int T = static_cast<int>(c.time_radius), F = static_cast<int>(c.freq_radius);
        std::vector<std::vector<float>> thr;  // [row][band] after that row was pushed
        std::vector<float> mean(c.bands);
        for (int t = 0; t < n; ++t) {
            for (uint32_t b = 0; b < c.bands; ++b) {
                const uint32_t lo = p->width * b / c.bands, hi = p->width * (b + 1) / c.bands;
                double s = 0.0;
                for (uint32_t i = lo; i < hi; ++i) s += at(t, static_cast<int>(i));
                const float m = static_cast<float>(s / (hi - lo));
                mean[b] = t == 0 ? m : mean[b] + c.mean_coef * (m - mean[b]);
            }
            thr.push_back(mean);
        }
        std::vector<std::tuple<uint32_t, uint32_t>> want, have;
        for (int t = 0; t < n; ++t) {
            for (int i = 0; i < w; ++i) {
                uint32_t band = 0;
                while (static_cast<uint32_t>(i) >= p->width * (band + 1) / c.bands) ++band;
                bool peak = at(t, i) > thr[static_cast<size_t>(std::min(n - 1, t + T))][band] + 3.0f;
                for (int dt = -T; dt <= T && peak; ++dt) {
                    for (int df = -F; df <= F; ++df) {
                        if (t + dt < 0 || t + dt >= n || i + df < 0 || i + df >= w || (dt == 0 && df == 0)) continue;
                        const bool earlier = dt < 0 || (dt == 0 && df < 0);
                        peak = peak && (earlier ? at(t, i) > at(t + dt, i + df) : at(t, i) >= at(t + dt, i + df));
                    }
                }
                if (peak) want.emplace_back(t, c.bin_lo + static_cast<uint32_t>(i));
            }
        }
        for (const Peak2d& k : got) have.emplace_back(k.frame, k.bin);
        EXPECT_GT(want.size(), 3u);
        EXPECT_EQ(have, want) << "T " << T << " F " << F;
    }
}

// Chirpy test signal at 16 kHz: tone bursts at known times and bins over a noise floor.
struct Burst {
    uint32_t frame, bin;
};

std::vector<float> bursts(uint32_t n, uint64_t seed, float noise, std::vector<Burst>* truth) {
    Rng rng(seed);
    std::vector<float> x(n);
    for (float& v : x) v = noise * rng.next();
    for (uint32_t at = 2048; at + 4096 < n; at += 1300u + static_cast<uint32_t>(rng.bits() % 900u)) {
        const uint32_t bin = 20u + static_cast<uint32_t>(rng.bits() % 280u);
        const float a = rng.range(0.15f, 0.5f);
        for (uint32_t i = 0; i < 1536; ++i) {
            const double env = 0.5 - 0.5 * std::cos(2.0 * kPi * i / 1536.0);
            x[at + i] += a * static_cast<float>(env * std::sin(2.0 * kPi * bin * i / 1024.0));
        }
        // Frame t covers [128 t, 128 t + 1024): the burst's middle is the frame's middle.
        if (truth != nullptr) truth->push_back(Burst{(at + 768u - 512u) / 128u, bin});
    }
    return x;
}

template <class Isa = DefaultIsa>
Peaks pick_audio(Peaks2dPlan* p, const std::vector<float>& x) {
    Peaks all;
    Peak2d out[kPeaksMaxPerFrame];
    for (size_t at = 0; at + p->cfg.n_fft <= x.size(); at += 128) {
        const uint32_t c = peaks2d_push_frame<Isa>(p, x.data() + at, out);
        all.insert(all.end(), out, out + c);
    }
    for (uint32_t k = 0; k < p->cfg.time_radius; ++k) all.insert(all.end(), out, out + peaks2d_flush<Isa>(p, out));
    return all;
}

TEST(DspPeaks2d, FindsToneBurstsWhereTheyAre) {
    std::vector<Burst> truth;
    const std::vector<float> x = bursts(16000 * 20, 2, 0.01f, &truth);
    bolt::Arena arena;
    Peaks2dPlan* p = make_peaks2d_plan(&arena, Peaks2dConfig{});
    const Peaks got = pick_audio(p, x);
    uint32_t hit = 0;
    for (const Burst& b : truth) {
        hit += std::any_of(got.begin(), got.end(), [&](const Peak2d& k) {
            return std::fabs(k.frame + k.d_frame - b.frame) <= 2.0f && std::fabs(k.bin + k.d_bin - b.bin) <= 0.6f;
        });
    }
    std::printf("[peaks2d] %u of %zu bursts found, %.1f peaks/s\n", hit, truth.size(), static_cast<double>(got.size()) / 20.0);
    EXPECT_GE(hit, truth.size() * 95 / 100);
}

TEST(DspPeaks2d, DensityFollowsTheTargetWhateverTheMaterial) {
    Rng rng(3);
    const uint32_t n = 16000 * 40;
    std::vector<float> white(n), dark(n);
    float lp = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        white[i] = 0.3f * rng.next();
        lp += 0.05f * (white[i] - lp);
        dark[i] = lp;
    }
    for (const std::vector<float>* x : {&white, &dark}) {
        bolt::Arena arena;
        Peaks2dConfig c;
        Peaks2dPlan* p = make_peaks2d_plan(&arena, c);
        const Peaks got = pick_audio(p, *x);
        const auto late = std::count_if(got.begin(), got.end(), [](const Peak2d& k) { return k.frame >= 2500; });
        const double rate = static_cast<double>(late) / (n / 128.0 - 2500.0);
        std::printf("[peaks2d] settled density %.3f per frame (target %.3f)\n", rate, c.target_per_frame);
        EXPECT_NEAR(rate, c.target_per_frame, 0.25 * c.target_per_frame);
    }
}

TEST(DspPeaks2d, GainDoesNotMovePeaks) {
    const std::vector<float> x = bursts(16000 * 10, 4, 0.01f, nullptr);
    std::vector<float> quiet = x;
    for (float& v : quiet) v *= 0.0625f;  // exact in float: -24 dB
    bolt::Arena arena;
    const Peaks a = pick_audio(make_peaks2d_plan(&arena, Peaks2dConfig{}), x);
    const Peaks b = pick_audio(make_peaks2d_plan(&arena, Peaks2dConfig{}), quiet);
    uint32_t same = 0;
    for (const Peak2d& k : a) {
        same += std::any_of(b.begin(), b.end(), [&](const Peak2d& q) { return q.frame == k.frame && q.bin == k.bin; });
    }
    ASSERT_GT(a.size(), 50u);
    EXPECT_GE(same * 100u, a.size() * 98u) << same << " of " << a.size();
}

TEST(DspPeaks2d, SilenceSteadyToneAndSharedPlan) {
    bolt::Arena arena;
    RealFftPlan* fft = make_real_fft_plan(&arena, 1024);
    Peaks2dPlan* p = make_peaks2d_plan(&arena, Peaks2dConfig{}, fft);
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(p->fft, fft);
    EXPECT_TRUE(pick_audio(p, std::vector<float>(16000, 0.0f)).empty());
    // 1 kHz has period 16: every frame holds the same samples, so one peak, not 100.
    peaks2d_reset(p);
    std::vector<float> tone(16000);
    for (uint32_t i = 0; i < 16000; ++i) tone[i] = static_cast<float>(std::sin(2.0 * kPi * (i % 16u) / 16.0));
    const Peaks got = pick_audio(p, tone);
    const auto at_1k = std::count_if(got.begin(), got.end(), [](const Peak2d& k) { return k.bin == 64; });
    EXPECT_EQ(at_1k, 1);
    Peaks2dConfig bad;
    bad.bin_hi = 600;
    EXPECT_EQ(make_peaks2d_plan(&arena, bad), nullptr);
    bad = Peaks2dConfig{};
    bad.time_radius = kPeaksMaxTimeRadius + 1u;
    EXPECT_EQ(make_peaks2d_plan(&arena, bad), nullptr);
    EXPECT_EQ(make_peaks2d_plan(&arena, small_config(), fft), nullptr);  // wrong FFT size
}

TEST(DspPeaks2d, CrowdedFrameKeepsTheStrongest) {
    Peaks2dConfig c;
    c.n_fft = 2048;
    c.bin_lo = 0;
    c.bin_hi = 1000;
    c.freq_radius = 2;
    c.time_radius = 1;
    bolt::Arena arena;
    Peaks2dPlan* p = make_peaks2d_plan(&arena, c);
    std::vector<float> rows(3 * 1000, -100.0f);
    for (uint32_t i = 0; i < 200; ++i) rows[1000 + 5 * i] = static_cast<float>(i % 100u);  // 200 peaks in row 1
    const Peaks got = pick_db(p, rows);
    ASSERT_EQ(got.size(), kPeaksMaxPerFrame);
    EXPECT_EQ(p->dropped, 200u - kPeaksMaxPerFrame);
    float least = 1e9f;
    for (size_t i = 0; i < got.size(); ++i) {
        least = std::min(least, got[i].level_db);
        if (i > 0) EXPECT_LT(got[i - 1].bin, got[i].bin);
    }
    EXPECT_GE(least, 68.0f);
}

TEST(DspPeaks2d, NonFiniteRowsDoNotEndDetection) {
    Rng rng(15);
    const uint32_t w = small_config().bin_hi - small_config().bin_lo;
    std::vector<float> rows(size_t{3000} * w);
    for (float& v : rows) v = -30.0f + 25.0f * rng.next();
    const float inf = std::numeric_limits<float>::infinity();
    rows[size_t{1000} * w + 5] = -inf;
    rows[size_t{1100} * w + 60] = std::numeric_limits<float>::quiet_NaN();
    rows[size_t{1200} * w + 100] = inf;
    bolt::Arena arena;
    const Peaks got = pick_db(make_peaks2d_plan(&arena, small_config()), rows);
    const auto late = std::count_if(got.begin(), got.end(), [](const Peak2d& k) { return k.frame >= 2000; });
    EXPECT_NEAR(static_cast<double>(late) / 1000.0, 0.5, 0.125);  // the target rate, in the last third
}

TEST(DspPeaks2d, LogPowerMatchesLibm) {
    Rng rng(5);
    std::vector<float> re(4099), im(4099), db(4099);
    for (size_t i = 0; i < re.size(); ++i) {
        const float a = std::pow(10.0f, rng.range(-9.0f, 5.0f));
        re[i] = a * rng.next();
        im[i] = a * rng.next();
    }
    Peaks2dOps<DefaultIsa>::log_power(re.data(), im.data(), db.data(), 4099);
    for (size_t i = 0; i < re.size(); ++i) {
        const double pw = std::max(1e-20, double{re[i]} * re[i] + double{im[i]} * im[i]);
        ASSERT_NEAR(db[i], 10.0 * std::log10(pw), 5e-5) << i;
    }
}

#if BOLT_DSP_HAS_NEON
TEST(DspPeaks2d, NeonEqualsScalar) {
    Rng rng(6);
    std::vector<float> rows(200 * 117);
    for (float& v : rows) v = -40.0f + 25.0f * rng.next();
    bolt::Arena arena;
    const Peaks a = pick_db<IsaScalar>(make_peaks2d_plan(&arena, small_config()), rows);
    const Peaks b = pick_db<IsaNeon>(make_peaks2d_plan(&arena, small_config()), rows);
    ASSERT_GT(a.size(), 50u);
    ASSERT_EQ(a.size(), b.size());
    EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(Peak2d)), 0);
    std::vector<float> re(1027), im(1027), s(1027), v(1027);
    for (size_t i = 0; i < re.size(); ++i) {
        re[i] = rng.next();
        im[i] = i % 50 == 0 ? 0.0f : rng.next() * 1e-3f;
    }
    Peaks2dOps<IsaScalar>::log_power(re.data(), im.data(), s.data(), 1027);
    Peaks2dOps<IsaNeon>::log_power(re.data(), im.data(), v.data(), 1027);
    for (size_t i = 0; i < re.size(); ++i) ASSERT_NEAR(s[i], v[i], 3e-5f) << i;  // FMA contraction may differ
}
#endif

// ---- pairs --------------------------------------------------------------------------

struct Constellation {
    std::vector<uint32_t> t, f;
};

Constellation constellation(uint32_t n, uint64_t seed) {
    Rng rng(seed);
    Constellation c;
    uint32_t t = 0;
    for (uint32_t i = 0; i < n; ++i) {
        t += static_cast<uint32_t>(rng.bits() % 9u);
        c.t.push_back(t);
        c.f.push_back(10u + static_cast<uint32_t>(rng.bits() % 310u));
    }
    return c;
}

template <class Isa = DefaultIsa>
std::vector<PairHash> pairs(const Constellation& c, const PairHashConfig& cfg) {
    std::vector<PairHash> out(c.t.size() * cfg.fan_out);
    const uint32_t n = static_cast<uint32_t>(c.t.size());
    out.resize(pair_hash_emit<Isa>(c.t.data(), c.f.data(), n, 0, n, cfg, out.data(), static_cast<uint32_t>(out.size())));
    return out;
}

TEST(DspPairHash, PackRoundTripsAndMatchesBruteForce) {
    EXPECT_EQ(pair_hash_f1(pair_hash_pack(1023, 5, 4095)), 1023u);
    EXPECT_EQ(pair_hash_f2(pair_hash_pack(1023, 5, 4095)), 5u);
    EXPECT_EQ(pair_hash_dt(pair_hash_pack(1023, 5, 4095)), 4095u);
    const Constellation c = constellation(700, 7);
    PairHashConfig cfg;
    cfg.dt_min = 3;
    cfg.dt_max = 60;
    cfg.df_max = 70;
    const std::vector<PairHash> got = pairs(c, cfg), scalar = pairs<IsaScalar>(c, cfg);
    std::vector<PairHash> want;
    for (size_t i = 0; i < c.t.size(); ++i) {
        uint32_t left = cfg.fan_out;
        for (size_t j = i + 1; j < c.t.size() && left > 0; ++j) {
            const uint32_t dt = c.t[j] - c.t[i];
            const int df = std::abs(static_cast<int>(c.f[j]) - static_cast<int>(c.f[i]));
            if (dt < 3 || dt > 60 || df > 70) continue;
            want.push_back(PairHash{pair_hash_pack(c.f[i], c.f[j], dt), c.t[i]});
            --left;
        }
    }
    ASSERT_EQ(got.size(), want.size());
    ASSERT_EQ(scalar.size(), want.size());
    EXPECT_EQ(std::memcmp(got.data(), want.data(), want.size() * sizeof(PairHash)), 0);
    EXPECT_EQ(std::memcmp(scalar.data(), want.data(), want.size() * sizeof(PairHash)), 0);
}

TEST(DspPairHash, StreamingInPiecesGivesTheSamePairs) {
    const Constellation c = constellation(500, 8);
    const PairHashConfig cfg;
    const std::vector<PairHash> whole = pairs(c, cfg);
    const uint32_t n = static_cast<uint32_t>(c.t.size());
    std::vector<PairHash> parts, buf(whole.size());
    uint32_t done = 0;
    for (uint32_t have = 1; have <= n; ++have) {  // peaks arrive one at a time
        uint32_t end = done;
        while (end < have && (have == n || c.t[have - 1] > c.t[end] + cfg.dt_max)) ++end;
        const uint32_t k = pair_hash_emit(c.t.data(), c.f.data(), have, done, end, cfg, buf.data(),
                                          static_cast<uint32_t>(buf.size()));
        parts.insert(parts.end(), buf.begin(), buf.begin() + k);
        done = end;
    }
    ASSERT_EQ(parts.size(), whole.size());
    EXPECT_EQ(std::memcmp(parts.data(), whole.data(), whole.size() * sizeof(PairHash)), 0);
    PairHash few[3];
    EXPECT_EQ(pair_hash_emit(c.t.data(), c.f.data(), n, 0, n, cfg, few, 3), 3u);  // stops at cap
    PairHashConfig bad;
    bad.dt_max = 4096;
    EXPECT_EQ(pair_hash_emit(c.t.data(), c.f.data(), n, 0, n, bad, few, 3), 0u);
}

TEST(DspPairHash, BinsThatDoNotFitDoNotUseUpTheFanOut) {
    // Five unhashable targets come first, then two good ones.
    const uint32_t t[8] = {0, 1, 1, 1, 1, 1, 2, 3}, f[8] = {1000, 1024, 1030, 1040, 1050, 1060, 990, 1010};
    PairHash a[5], b[5];
    ASSERT_EQ(pair_hash_emit<IsaScalar>(t, f, 8, 0, 1, PairHashConfig{}, a, 5), 2u);
    EXPECT_EQ(a[0].hash, pair_hash_pack(1000, 990, 2));
    EXPECT_EQ(a[1].hash, pair_hash_pack(1000, 1010, 3));
    ASSERT_EQ(pair_hash_emit(t, f, 8, 0, 1, PairHashConfig{}, b, 5), 2u);
    EXPECT_EQ(std::memcmp(a, b, 2 * sizeof(PairHash)), 0);
}

// Peaks -> pairs of a noisy, offset excerpt: matching hashes agree on one time offset.
TEST(DspPairHash, NoisyExcerptVotesForItsOffset) {
    const std::vector<float> x = bursts(16000 * 30, 9, 0.004f, nullptr);
    const uint32_t offset = 700;  // frames
    Rng rng(10);
    std::vector<float> q(x.begin() + offset * 128, x.begin() + offset * 128 + 16000 * 8);
    for (float& v : q) v = 0.5f * v + 0.02f * rng.next();
    const auto hash = [](const std::vector<float>& s) {
        bolt::Arena arena;
        Constellation c;
        for (const Peak2d& k : pick_audio(make_peaks2d_plan(&arena, Peaks2dConfig{}), s)) {
            c.t.push_back(k.frame);
            c.f.push_back(k.bin);
        }
        return pairs(c, PairHashConfig{});
    };
    const std::vector<PairHash> ref = hash(x), query = hash(q);
    std::vector<uint32_t> votes(4000);
    uint32_t matches = 0;
    for (const PairHash& a : query) {
        for (const PairHash& b : ref) {
            if (a.hash != b.hash) continue;
            ++matches;
            if (b.frame >= a.frame) ++votes[b.frame - a.frame];
        }
    }
    const auto best = std::max_element(votes.begin(), votes.end());
    std::printf("[pair_hash] %u matches, %u at the best offset %ld\n", matches, *best, static_cast<long>(best - votes.begin()));
    EXPECT_EQ(best - votes.begin(), offset);
    EXPECT_GE(*best, 10u);
    EXPECT_GE(*best * 10u, matches * 8u);
}

// ---- quads ---------------------------------------------------------------------------

struct Points {
    std::vector<float> t, f;
};

template <class Isa = DefaultIsa>
std::vector<QuadHash> quads(const Points& p, const QuadHashConfig& cfg) {
    std::vector<QuadHash> out(p.t.size() * cfg.per_root);
    const uint32_t n = static_cast<uint32_t>(p.t.size());
    out.resize(quad_hash_emit<Isa>(p.t.data(), p.f.data(), n, 0, n, cfg, out.data(), static_cast<uint32_t>(out.size())));
    return out;
}

Points points(uint32_t n, uint64_t seed) {
    const Constellation c = constellation(n, seed);
    Rng rng(seed + 100);
    Points p;
    for (uint32_t i = 0; i < n; ++i) {
        p.t.push_back(static_cast<float>(c.t[i]) + 0.45f * rng.next());
        p.f.push_back(static_cast<float>(c.f[i]) + 0.45f * rng.next());
    }
    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return p.t[a] < p.t[b]; });
    Points s;
    for (uint32_t i : order) {
        s.t.push_back(p.t[i]);
        s.f.push_back(p.f[i]);
    }
    return s;
}

TEST(DspQuadHash, QuadsObeyTheirDefinitionAndIsaPathsAgree) {
    const Points p = points(600, 11);
    QuadHashConfig cfg;
    const std::vector<QuadHash> q = quads(p, cfg), s = quads<IsaScalar>(p, cfg);
    ASSERT_GT(q.size(), 1000u);
    ASSERT_EQ(q.size(), s.size());
    EXPECT_EQ(std::memcmp(q.data(), s.data(), q.size() * sizeof(QuadHash)), 0);
    const auto is_peak = [&](float t, float f) {
        for (size_t i = 0; i < p.t.size(); ++i) {
            if (std::fabs(p.t[i] - t) < 2e-3f && std::fabs(p.f[i] - f) < 2e-3f) return true;
        }
        return false;
    };
    for (size_t i = 0; i < q.size(); i += 7) {
        const QuadHash& h = q[i];
        ASSERT_TRUE(h.c_t > 0.0f && h.c_t <= h.d_t && h.d_t <= 1.0f);
        ASSERT_TRUE(h.c_f > 0.0f && h.c_f <= 1.0f && h.d_f > 0.0f && h.d_f <= 1.0f);
        ASSERT_TRUE(h.b_dt >= cfg.dt_min && h.b_dt <= cfg.dt_max && h.b_df >= cfg.df_min && h.b_df <= cfg.df_max);
        ASSERT_TRUE(is_peak(h.a_t, h.a_f));
        ASSERT_TRUE(is_peak(h.a_t + h.b_dt, h.a_f + h.b_df));
        ASSERT_TRUE(is_peak(h.a_t + h.c_t * h.b_dt, h.a_f + h.c_f * h.b_df));
        ASSERT_TRUE(is_peak(h.a_t + h.d_t * h.b_dt, h.a_f + h.d_f * h.b_df));
    }
}

TEST(DspQuadHash, HashSurvivesScalingAndGivesTheScaleBack) {
    const Points p = points(400, 12);
    QuadHashConfig wide;  // the reference side takes every quad it can
    wide.per_box = 400;
    wide.per_root = kQuadMaxPerRoot;
    const std::vector<QuadHash> ref = quads(p, wide);
    for (const auto& [st, sf] : {std::pair<float, float>{1.08f, 1.0f}, {0.92f, 1.06f}, {1.3f, 0.94f}}) {
        Points q = p;
        for (float& v : q.t) v *= st;
        for (float& v : q.f) v *= sf;
        QuadHashConfig cfg;
        const std::vector<QuadHash> got = quads(q, cfg);
        ASSERT_GT(got.size(), 500u);
        uint32_t found = 0, tried = 0;
        for (size_t i = 0; i < got.size(); i += 11) {
            const QuadHash& g = got[i];
            ++tried;
            for (const QuadHash& r : ref) {
                if (std::fabs(r.c_t - g.c_t) > 1e-4f || std::fabs(r.c_f - g.c_f) > 1e-4f ||
                    std::fabs(r.d_t - g.d_t) > 1e-4f || std::fabs(r.d_f - g.d_f) > 1e-4f) {
                    continue;
                }
                if (std::fabs(g.b_dt / r.b_dt - st) < 1e-3f && std::fabs(g.b_df / r.b_df - sf) < 1e-3f &&
                    std::fabs(g.a_t - st * r.a_t) < 1e-2f) {
                    ++found;
                    break;
                }
            }
        }
        std::printf("[quad_hash] time x%.2f freq x%.2f: %u of %u quads found in the reference\n", st, sf, found, tried);
        EXPECT_GE(found * 100u, tried * 75u);
    }
}

TEST(DspQuadHash, CapsAndBadConfig) {
    const Points p = points(300, 13);
    const uint32_t n = 300;
    QuadHashConfig cfg;
    cfg.per_root = 4;
    cfg.per_box = 2;
    const std::vector<QuadHash> q = quads(p, cfg);
    ASSERT_GT(q.size(), 100u);
    uint32_t run = 1;
    for (size_t i = 1; i < q.size(); ++i) {
        run = q[i].a_t == q[i - 1].a_t && q[i].a_f == q[i - 1].a_f ? run + 1 : 1;
        ASSERT_LE(run, 4u);
    }
    QuadHash few[5];
    EXPECT_EQ(quad_hash_emit(p.t.data(), p.f.data(), n, 0, n, cfg, few, 5), 5u);
    cfg.dt_min = 0.0f;
    EXPECT_EQ(quad_hash_emit(p.t.data(), p.f.data(), n, 0, n, cfg, few, 5), 0u);
}

TEST(DspFingerprintRealtime, NothingAllocatesAfterMake) {
    const std::vector<float> x = bursts(16000 * 4, 14, 0.01f, nullptr);
    bolt::Arena arena;
    Peaks2dPlan* p = make_peaks2d_plan(&arena, Peaks2dConfig{});
    std::vector<uint32_t> t(4096), f(4096);
    std::vector<float> tf(4096), ff(4096);
    std::vector<PairHash> ph(4096 * 5);
    std::vector<QuadHash> qh(4096 * 32);
    uint32_t n = 0, np = 0;
    const uint64_t before = g_new_calls.load();
    const auto run = [&]() noexcept DSP_TEST_NONBLOCKING {
        Peak2d out[kPeaksMaxPerFrame];
        for (size_t at = 0; at + 1024 <= x.size(); at += 128) {
            const uint32_t c = peaks2d_push_frame(p, x.data() + at, out);
            for (uint32_t i = 0; i < c && n < 4096; ++i, ++n) {
                t[n] = out[i].frame;
                f[n] = out[i].bin;
                tf[n] = static_cast<float>(out[i].frame);
                ff[n] = static_cast<float>(out[i].bin) + out[i].d_bin;
            }
        }
        np = pair_hash_emit(t.data(), f.data(), n, 0, n, PairHashConfig{}, ph.data(), 4096 * 5);
        quad_hash_emit(tf.data(), ff.data(), n, 0, n, QuadHashConfig{}, qh.data(), 4096 * 32);
    };
    run();
    EXPECT_GT(np, 0u);
    EXPECT_EQ(g_new_calls.load(), before);
}

}  // namespace
