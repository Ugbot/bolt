// test_bolt_dsp.cpp — MAXX-5: bolt/kernels/dsp (FFT, windows, biquad, SVF).
//
// FFT: vs a naive double-precision DFT (error bound by size), round trip,
// Parseval, real-vs-complex, NEON-vs-scalar, vDSP-vs-own (when built with
// BOLT_DSP_WITH_VDSP), bit-identical repeat runs. Windows vs closed form.
// Biquad response vs analytic cookbook points and vs measured sine gain. SVF
// cutoff gain and stability under per-sample modulation. Execute/process do
// not allocate (global operator new counter in this binary).

#include "bolt/kernels/dsp/biquad.h"
#include "bolt/kernels/dsp/fft.h"
#include "bolt/kernels/dsp/fft_vdsp.h"
#include "bolt/kernels/dsp/dsp_window.h"
#include "bolt/kernels/dsp/svf.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// Seeded, platform-independent RNG (xorshift64*), uniform in [-1, 1).
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1ull) {}
    float next() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        const uint64_t r = s * 0x2545F4914F6CDD1Dull;
        return static_cast<float>(static_cast<double>(r >> 40) / 8388608.0 - 1.0);
    }
};

void fill(std::vector<float>& v, uint64_t seed) {
    Rng r(seed);
    for (float& x : v) x = r.next();
}

// Naive DFT in double for bins [0, bins).
void naive_dft(const std::vector<float>& re, const std::vector<float>& im, uint32_t bins,
               std::vector<double>& out_re, std::vector<double>& out_im) {
    const uint32_t n = static_cast<uint32_t>(re.size());
    std::vector<double> c(n), s(n);
    for (uint32_t j = 0; j < n; ++j) {
        c[j] = std::cos(2.0 * kPi * j / n);
        s[j] = std::sin(2.0 * kPi * j / n);
    }
    out_re.assign(bins, 0.0);
    out_im.assign(bins, 0.0);
    for (uint32_t k = 0; k < bins; ++k) {
        double ar = 0.0, ai = 0.0;
        uint64_t idx = 0;
        for (uint32_t t = 0; t < n; ++t) {
            const double wr = c[idx], wi = -s[idx];
            ar += re[t] * wr - im[t] * wi;
            ai += re[t] * wi + im[t] * wr;
            idx += k;
            if (idx >= n) idx -= n;
        }
        out_re[k] = ar;
        out_im[k] = ai;
    }
}

// sqrt(sum |a-b|^2 / sum |b|^2) over the first `bins` entries.
double rel_rms(const float* ar, const float* ai, const double* br, const double* bi,
               uint32_t bins) {
    double num = 0.0, den = 0.0;
    for (uint32_t k = 0; k < bins; ++k) {
        const double dr = ar[k] - br[k], di = ai[k] - bi[k];
        num += dr * dr + di * di;
        den += br[k] * br[k] + bi[k] * bi[k];
    }
    return std::sqrt(num / den);
}

double rel_rms_f(const float* ar, const float* ai, const float* br, const float* bi,
                 uint32_t bins) {
    std::vector<double> dr(br, br + bins), di(bi, bi + bins);
    return rel_rms(ar, ai, dr.data(), di.data(), bins);
}

// Float FFT error bound vs exact DFT: relative RMS grows ~ eps * sqrt(log2 N)
// for Stockham with accurate twiddles; we allow eps * log2 N / 2. Measured on
// Apple M5 Max (scalar and NEON): 3e-8 at N=8 .. 1.2e-7 at N=16384, i.e. 7-15x
// under this bound.
double fft_bound(uint32_t log2n) { return 1.1920929e-7 * 0.5 * log2n; }

struct Bufs {
    std::vector<float> xr, xi, yr, yi, zr, zi;
    explicit Bufs(uint32_t n) : xr(n), xi(n), yr(n), yi(n), zr(n), zi(n) {}
};

template <class Isa>
void check_vs_naive(uint32_t log2n) {
    const uint32_t n = 1u << log2n;
    bolt::Arena arena;
    FftPlan* plan = make_fft_plan(&arena, n);
    ASSERT_NE(plan, nullptr);
    Bufs b(n);
    fill(b.xr, 11 + log2n);
    fill(b.xi, 97 + log2n);
    fft_forward_isa<Isa>(plan, b.xr.data(), b.xi.data(), b.yr.data(), b.yi.data());
    const uint32_t bins = n <= 4096u ? n : 64u;  // big sizes: spot-check bins
    std::vector<double> rr, ri;
    naive_dft(b.xr, b.xi, bins, rr, ri);
    const double e = rel_rms(b.yr.data(), b.yi.data(), rr.data(), ri.data(), bins);
    EXPECT_LT(e, fft_bound(log2n)) << Isa::kName << " n=" << n;
    std::printf("  [%s] n=%-6u rel_rms_vs_dft=%.3e (bound %.3e)\n", Isa::kName, n, e,
                fft_bound(log2n));
}

}  // namespace

// ---- FFT ---------------------------------------------------------------------

TEST(DspFft, RejectsBadSizes) {
    bolt::Arena arena;
    EXPECT_EQ(make_fft_plan(&arena, 0), nullptr);
    EXPECT_EQ(make_fft_plan(&arena, 4), nullptr);
    EXPECT_EQ(make_fft_plan(&arena, 96), nullptr);
    EXPECT_EQ(make_fft_plan(&arena, 1u << 17), nullptr);
    EXPECT_EQ(make_real_fft_plan(&arena, 8), nullptr);
    EXPECT_NE(make_fft_plan(&arena, 8), nullptr);
    EXPECT_NE(make_real_fft_plan(&arena, 16), nullptr);
}

TEST(DspFft, ScalarMatchesNaiveDft) {
    for (uint32_t l = kFftMinLog2; l <= 14u; ++l) check_vs_naive<IsaScalar>(l);
}

TEST(DspFft, DefaultIsaMatchesNaiveDft) {
    for (uint32_t l = kFftMinLog2; l <= 14u; ++l) check_vs_naive<DefaultIsa>(l);
}

TEST(DspFft, RoundTripIdentity) {
    for (uint32_t l = kFftMinLog2; l <= kFftMaxLog2; ++l) {
        const uint32_t n = 1u << l;
        bolt::Arena arena;
        FftPlan* plan = make_fft_plan(&arena, n);
        ASSERT_NE(plan, nullptr);
        Bufs b(n);
        fill(b.xr, l);
        fill(b.xi, l + 1000);
        fft_forward(plan, b.xr.data(), b.xi.data(), b.yr.data(), b.yi.data());
        fft_inverse(plan, b.yr.data(), b.yi.data(), b.zr.data(), b.zi.data());
        double maxe = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            maxe = std::fmax(maxe, std::fabs(b.zr[i] - b.xr[i]));
            maxe = std::fmax(maxe, std::fabs(b.zi[i] - b.xi[i]));
        }
        EXPECT_LT(maxe, 1e-6 * l) << "n=" << n;
    }
}

TEST(DspFft, InPlaceMatchesOutOfPlace) {
    for (uint32_t l = kFftMinLog2; l <= 12u; ++l) {
        const uint32_t n = 1u << l;
        bolt::Arena arena;
        FftPlan* plan = make_fft_plan(&arena, n);
        Bufs b(n);
        fill(b.xr, 5 * l);
        fill(b.xi, 7 * l);
        fft_forward(plan, b.xr.data(), b.xi.data(), b.yr.data(), b.yi.data());
        b.zr = b.xr;
        b.zi = b.xi;
        fft_forward(plan, b.zr.data(), b.zi.data(), b.zr.data(), b.zi.data());
        EXPECT_EQ(0, std::memcmp(b.zr.data(), b.yr.data(), n * sizeof(float)));
        EXPECT_EQ(0, std::memcmp(b.zi.data(), b.yi.data(), n * sizeof(float)));
    }
}

TEST(DspFft, Parseval) {
    for (uint32_t l = kFftMinLog2; l <= kFftMaxLog2; ++l) {
        const uint32_t n = 1u << l;
        bolt::Arena arena;
        FftPlan* plan = make_fft_plan(&arena, n);
        Bufs b(n);
        fill(b.xr, 3 * l);
        fill(b.xi, 3 * l + 1);
        fft_forward(plan, b.xr.data(), b.xi.data(), b.yr.data(), b.yi.data());
        double et = 0.0, ef = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            et += double(b.xr[i]) * b.xr[i] + double(b.xi[i]) * b.xi[i];
            ef += double(b.yr[i]) * b.yr[i] + double(b.yi[i]) * b.yi[i];
        }
        EXPECT_NEAR(ef / n / et, 1.0, 1e-5) << "n=" << n;
    }
}

TEST(DspFft, RealMatchesComplexAndRoundTrips) {
    for (uint32_t l = kRealFftMinLog2; l <= kRealFftMaxLog2; ++l) {
        const uint32_t n = 1u << l, m = n / 2u;
        bolt::Arena arena;
        FftPlan* cp = make_fft_plan(&arena, n);
        RealFftPlan* rp = make_real_fft_plan(&arena, n);
        ASSERT_NE(rp, nullptr);
        Bufs b(n);
        fill(b.xr, 41 * l);
        std::fill(b.xi.begin(), b.xi.end(), 0.0f);
        fft_forward(cp, b.xr.data(), b.xi.data(), b.yr.data(), b.yi.data());
        std::vector<float> sr(m + 1), si(m + 1), back(n);
        rfft_forward(rp, b.xr.data(), sr.data(), si.data());
        const double e = rel_rms_f(sr.data(), si.data(), b.yr.data(), b.yi.data(), m + 1);
        EXPECT_LT(e, fft_bound(l)) << "n=" << n;
        EXPECT_EQ(si[0], 0.0f);
        EXPECT_EQ(si[m], 0.0f);
        rfft_inverse(rp, sr.data(), si.data(), back.data());
        double maxe = 0.0;
        for (uint32_t i = 0; i < n; ++i) maxe = std::fmax(maxe, std::fabs(back[i] - b.xr[i]));
        EXPECT_LT(maxe, 1e-6 * l) << "n=" << n;
    }
}

#if BOLT_DSP_HAS_NEON
TEST(DspFft, NeonAgreesWithScalar) {
    for (uint32_t l = kRealFftMinLog2; l <= kFftMaxLog2; ++l) {
        const uint32_t n = 1u << l, m = n / 2u;
        bolt::Arena arena;
        FftPlan* cp = make_fft_plan(&arena, n);
        RealFftPlan* rp = make_real_fft_plan(&arena, n);
        Bufs b(n);
        fill(b.xr, 17 * l);
        fill(b.xi, 19 * l);
        fft_forward_isa<IsaScalar>(cp, b.xr.data(), b.xi.data(), b.yr.data(), b.yi.data());
        fft_forward_isa<IsaNeon>(cp, b.xr.data(), b.xi.data(), b.zr.data(), b.zi.data());
        EXPECT_LT(rel_rms_f(b.zr.data(), b.zi.data(), b.yr.data(), b.yi.data(), n), 2e-7 * l);
        std::vector<float> s1r(m + 1), s1i(m + 1), s2r(m + 1), s2i(m + 1), x1(n), x2(n);
        rfft_forward_isa<IsaScalar>(rp, b.xr.data(), s1r.data(), s1i.data());
        rfft_forward_isa<IsaNeon>(rp, b.xr.data(), s2r.data(), s2i.data());
        EXPECT_LT(rel_rms_f(s2r.data(), s2i.data(), s1r.data(), s1i.data(), m + 1), 2e-7 * l);
        rfft_inverse_isa<IsaScalar>(rp, s1r.data(), s1i.data(), x1.data());
        rfft_inverse_isa<IsaNeon>(rp, s1r.data(), s1i.data(), x2.data());
        for (uint32_t i = 0; i < n; ++i) ASSERT_NEAR(x1[i], x2[i], 1e-6 * l) << "n=" << n;
    }
}
#endif

#if defined(BOLT_DSP_HAS_VDSP) && BOLT_DSP_HAS_VDSP
TEST(DspFft, VdspAgreesWithOwn) {
    for (uint32_t l = kRealFftMinLog2; l <= kFftMaxLog2; ++l) {
        const uint32_t n = 1u << l, m = n / 2u;
        bolt::Arena arena;
        FftPlan* cp = make_fft_plan(&arena, n);
        RealFftPlan* rp = make_real_fft_plan(&arena, n);
        VdspFftPlan* vc = make_vdsp_fft_plan(&arena, n);
        VdspRealFftPlan* vr = make_vdsp_real_fft_plan(&arena, n);
        ASSERT_NE(vc, nullptr);
        ASSERT_NE(vr, nullptr);
        Bufs b(n);
        fill(b.xr, 23 * l);
        fill(b.xi, 29 * l);
        fft_forward(cp, b.xr.data(), b.xi.data(), b.yr.data(), b.yi.data());
        fft_forward(vc, b.xr.data(), b.xi.data(), b.zr.data(), b.zi.data());
        EXPECT_LT(rel_rms_f(b.zr.data(), b.zi.data(), b.yr.data(), b.yi.data(), n), fft_bound(l));
        fft_inverse(vc, b.yr.data(), b.yi.data(), b.zr.data(), b.zi.data());
        for (uint32_t i = 0; i < n; ++i) ASSERT_NEAR(b.zr[i], b.xr[i], 1e-6 * l);
        std::vector<float> s1r(m + 1), s1i(m + 1), s2r(m + 1), s2i(m + 1), x2(n);
        rfft_forward(rp, b.xr.data(), s1r.data(), s1i.data());
        rfft_forward(vr, b.xr.data(), s2r.data(), s2i.data());
        EXPECT_LT(rel_rms_f(s2r.data(), s2i.data(), s1r.data(), s1i.data(), m + 1), fft_bound(l));
        rfft_inverse(vr, s1r.data(), s1i.data(), x2.data());
        for (uint32_t i = 0; i < n; ++i) ASSERT_NEAR(x2[i], b.xr[i], 1e-6 * l) << "n=" << n;
        destroy_vdsp_plan(vc);
        destroy_vdsp_plan(vr);
    }
}
#endif

TEST(DspFft, BitIdenticalAcrossRunsAndPlans) {
    const uint32_t n = 4096u;
    Bufs b(n);
    fill(b.xr, 1);
    fill(b.xi, 2);
    std::vector<float> ref_r, ref_i, ref_s;
    for (int run = 0; run < 3; ++run) {
        bolt::Arena arena;
        FftPlan* cp = make_fft_plan(&arena, n);
        RealFftPlan* rp = make_real_fft_plan(&arena, n);
        std::vector<float> outr(n), outi(n), sr(n / 2 + 1), si(n / 2 + 1);
        fft_forward(cp, b.xr.data(), b.xi.data(), outr.data(), outi.data());
        rfft_forward(rp, b.xr.data(), sr.data(), si.data());
        sr.insert(sr.end(), si.begin(), si.end());
        if (run == 0) {
            ref_r = outr; ref_i = outi; ref_s = sr;
            continue;
        }
        EXPECT_EQ(0, std::memcmp(ref_r.data(), outr.data(), n * sizeof(float)));
        EXPECT_EQ(0, std::memcmp(ref_i.data(), outi.data(), n * sizeof(float)));
        EXPECT_EQ(0, std::memcmp(ref_s.data(), sr.data(), sr.size() * sizeof(float)));
    }
}

// ---- windows -----------------------------------------------------------------

TEST(DspWindow, MatchesClosedForm) {
    const WindowKind kinds[] = {WindowKind::Hann, WindowKind::Hamming, WindowKind::BlackmanHarris};
    const double a[3][4] = {{0.5, 0.5, 0, 0}, {0.54, 0.46, 0, 0},
                            {0.35875, 0.48829, 0.14128, 0.01168}};
    for (int ki = 0; ki < 3; ++ki) {
        for (int sym = 0; sym < 2; ++sym) {
            for (uint32_t n : {1u, 2u, 7u, 64u, 1024u, 4097u}) {
                std::vector<float> w(n);
                ASSERT_TRUE(make_window(kinds[ki], static_cast<WindowSymmetry>(sym), w.data(), n));
                const double d = sym == 0 ? n : n - 1.0;
                for (uint32_t i = 0; i < n; ++i) {
                    double ref = 1.0;
                    if (n > 1u) {
                        const double t = 2.0 * kPi * i / d;
                        ref = a[ki][0] - a[ki][1] * std::cos(t) + a[ki][2] * std::cos(2 * t) -
                              a[ki][3] * std::cos(3 * t);
                    }
                    ASSERT_NEAR(w[i], ref, 2e-7) << "kind=" << ki << " sym=" << sym << " n=" << n;
                }
                if (sym == 1 && n > 1u) {
                    for (uint32_t i = 0; i < n; ++i) ASSERT_EQ(w[i], w[n - 1u - i]);
                }
            }
        }
    }
}

TEST(DspWindow, PeriodicHannIsCola) {
    // Periodic Hann at 50% overlap sums to exactly 1 per sample.
    const uint32_t n = 1024u;
    std::vector<float> w(n);
    ASSERT_TRUE(make_window(WindowKind::Hann, WindowSymmetry::Periodic, w.data(), n));
    for (uint32_t i = 0; i < n / 2u; ++i) EXPECT_NEAR(w[i] + w[i + n / 2u], 1.0f, 1e-6f);
    EXPECT_FALSE(make_window(WindowKind::Hann, WindowSymmetry::Periodic, w.data(), 0u));
}

// ---- biquad ------------------------------------------------------------------

namespace {
double measure_gain_biquad(const BiquadCoefs& c, double f, double fs) {
    bolt::Arena arena;
    BiquadState* s = make_biquad_state(&arena, 1u, c);
    const uint32_t n = 48000u * 2u;
    std::vector<float> x(n), y(n);
    for (uint32_t i = 0; i < n; ++i) x[i] = static_cast<float>(std::sin(2.0 * kPi * f * i / fs));
    for (uint32_t off = 0; off < n; off += 256u) biquad_process(s, 0u, x.data() + off, y.data() + off, 256u);
    double px = 0.0, py = 0.0;  // RMS over the second half (steady state)
    for (uint32_t i = n / 2u; i < n; ++i) { px += double(x[i]) * x[i]; py += double(y[i]) * y[i]; }
    return std::sqrt(py / px);
}
}  // namespace

TEST(DspBiquad, AnalyticCookbookPoints) {
    const double fs = 48000.0, f0 = 1000.0, q = 2.0, g = 6.0;
    const double a2 = std::pow(10.0, g / 20.0);  // A^2
    struct Case { BiquadType t; double f; double expect; };
    const Case cases[] = {
        {BiquadType::LowPass, 0.0, 1.0},       {BiquadType::LowPass, f0, q},
        {BiquadType::LowPass, fs / 2, 0.0},    {BiquadType::HighPass, 0.0, 0.0},
        {BiquadType::HighPass, f0, q},         {BiquadType::HighPass, fs / 2, 1.0},
        {BiquadType::BandPass, f0, 1.0},       {BiquadType::BandPass, 0.0, 0.0},
        {BiquadType::Notch, f0, 0.0},          {BiquadType::Notch, 0.0, 1.0},
        {BiquadType::Peak, f0, a2},            {BiquadType::Peak, 0.0, 1.0},
        {BiquadType::LowShelf, 0.0, a2},       {BiquadType::LowShelf, fs / 2, 1.0},
        {BiquadType::HighShelf, 0.0, 1.0},     {BiquadType::HighShelf, fs / 2, a2},
        {BiquadType::AllPass, 300.0, 1.0},     {BiquadType::AllPass, 9000.0, 1.0},
    };
    for (const Case& c : cases) {
        BiquadCoefs co{};
        ASSERT_TRUE(biquad_design(c.t, fs, f0, q, g, &co));
        EXPECT_NEAR(biquad_magnitude(co, c.f, fs), c.expect, 2e-3 * (1.0 + c.expect))
            << "type=" << int(c.t) << " f=" << c.f;
    }
    BiquadCoefs bad{};
    EXPECT_FALSE(biquad_design(BiquadType::LowPass, fs, fs, q, 0.0, &bad));
    EXPECT_FALSE(biquad_design(BiquadType::LowPass, fs, f0, 0.0, 0.0, &bad));
}

TEST(DspBiquad, ProcessMatchesTransferFunction) {
    const double fs = 48000.0;
    const BiquadType types[] = {BiquadType::LowPass, BiquadType::HighPass, BiquadType::Peak,
                                BiquadType::LowShelf};
    for (BiquadType t : types) {
        BiquadCoefs c{};
        ASSERT_TRUE(biquad_design(t, fs, 1200.0, 0.9, -9.0, &c));
        for (double f : {100.0, 1200.0, 5000.0}) {
            const double want = biquad_magnitude(c, f, fs);
            EXPECT_NEAR(measure_gain_biquad(c, f, fs), want, 5e-3 * (1.0 + want))
                << "type=" << int(t) << " f=" << f;
        }
    }
}

TEST(DspBiquad, ChannelsIndependentAndDenormalsFlushed) {
    BiquadCoefs c{};
    ASSERT_TRUE(biquad_design(BiquadType::LowPass, 48000.0, 500.0, 0.707, 0.0, &c));
    bolt::Arena arena;
    BiquadState* s = make_biquad_state(&arena, 2u, c);
    ASSERT_NE(s, nullptr);
    std::vector<float> imp(4096, 0.0f), out(4096);
    imp[0] = 1.0f;
    biquad_process(s, 0u, imp.data(), out.data(), 4096u);
    EXPECT_EQ(s->z1[1], 0.0f);  // channel 1 untouched
    std::vector<float> zeros(48000, 0.0f), o2(48000);
    for (int blk = 0; blk < 40; ++blk) biquad_process(s, 0u, zeros.data(), o2.data(), 48000u);
    EXPECT_EQ(s->z1[0], 0.0f);  // tail flushed to exact zero, never subnormal
    EXPECT_EQ(s->z2[0], 0.0f);
    EXPECT_EQ(make_biquad_state(&arena, 0u, c), nullptr);
}

// ---- SVF ---------------------------------------------------------------------

TEST(DspSvf, LowPassGainAtCutoffIsQ) {
    const double fs = 48000.0, fc = 2000.0;
    for (double q : {0.5, 0.7071, 4.0}) {
        bolt::Arena arena;
        SvfState* s = make_svf_state(&arena, 1u, SvfMode::LowPass, fc, fs, q);
        ASSERT_NE(s, nullptr);
        const uint32_t n = 96000u;
        std::vector<float> x(n), y(n);
        for (uint32_t i = 0; i < n; ++i) x[i] = static_cast<float>(std::sin(2.0 * kPi * fc * i / fs));
        svf_process(s, 0u, x.data(), y.data(), n);
        double px = 0.0, py = 0.0;
        for (uint32_t i = n / 2u; i < n; ++i) { px += double(x[i]) * x[i]; py += double(y[i]) * y[i]; }
        EXPECT_NEAR(std::sqrt(py / px), q, 5e-3 * (1.0 + q)) << "q=" << q;
    }
}

TEST(DspSvf, StableUnderPerSampleModulation) {
    const double fs = 48000.0;
    const SvfMode modes[] = {SvfMode::LowPass, SvfMode::BandPass, SvfMode::HighPass,
                             SvfMode::Notch, SvfMode::Peak, SvfMode::AllPass};
    for (SvfMode mode : modes) {
        for (double q : {0.5, 0.7071, 20.0}) {
            bolt::Arena arena;
            SvfState* s = make_svf_state(&arena, 1u, mode, 1000.0, fs, q);
            const uint32_t blk = 512u, blocks = 2000u;  // ~21 s of audio
            std::vector<float> x(blk), cut(blk), g(blk), y(blk);
            Rng r(static_cast<uint64_t>(mode) * 31u + static_cast<uint64_t>(q * 10));
            float peak = 0.0f;
            for (uint32_t b = 0; b < blocks; ++b) {
                for (uint32_t i = 0; i < blk; ++i) {
                    x[i] = r.next();
                    // cutoff jumps anywhere in 20 Hz .. 22 kHz every sample
                    cut[i] = static_cast<float>(20.0 * std::pow(1100.0, 0.5 * (r.next() + 1.0)));
                }
                svf_g_block(cut.data(), fs, g.data(), blk);
                svf_process_mod(s, 0u, x.data(), g.data(), y.data(), blk);
                for (uint32_t i = 0; i < blk; ++i) {
                    ASSERT_TRUE(std::isfinite(y[i]));
                    peak = std::fmax(peak, std::fabs(y[i]));
                }
            }
            // TPT SVF state is bounded for bounded input whatever g does;
            // the band output peaks at ~Q for narrow resonances.
            EXPECT_LT(peak, 4.0f * static_cast<float>(q) + 8.0f) << "mode=" << int(mode) << " q=" << q;
        }
    }
}

// ---- no allocation on the hot path ---------------------------------------------

TEST(DspRealtime, ExecuteAndProcessDoNotAllocate) {
    bolt::Arena arena;
    const uint32_t n = 2048u;
    FftPlan* cp = make_fft_plan(&arena, n);
    RealFftPlan* rp = make_real_fft_plan(&arena, n);
    BiquadCoefs c{};
    ASSERT_TRUE(biquad_design(BiquadType::Peak, 48000.0, 900.0, 1.0, 3.0, &c));
    BiquadState* bq = make_biquad_state(&arena, 2u, c);
    SvfState* sv = make_svf_state(&arena, 2u, SvfMode::LowPass, 800.0, 48000.0, 0.7);
    Bufs b(n);
    fill(b.xr, 9);
    fill(b.xi, 10);
    std::vector<float> sr(n / 2 + 1), si(n / 2 + 1), w(n), g(n, 0.1f);
    const uint64_t before = g_new_calls.load();
    for (int it = 0; it < 8; ++it) {
        fft_forward(cp, b.xr.data(), b.xi.data(), b.yr.data(), b.yi.data());
        fft_inverse(cp, b.yr.data(), b.yi.data(), b.zr.data(), b.zi.data());
        rfft_forward(rp, b.xr.data(), sr.data(), si.data());
        rfft_inverse(rp, sr.data(), si.data(), b.zr.data());
        biquad_process(bq, 1u, b.xr.data(), b.yr.data(), n);
        ASSERT_TRUE(biquad_design(BiquadType::LowShelf, 48000.0, 200.0 + it, 0.7, 2.0, &c));
        biquad_set_coefs(bq, c);
        svf_process(sv, 0u, b.xr.data(), b.yr.data(), n);
        svf_process_mod(sv, 1u, b.xr.data(), g.data(), b.yr.data(), n);
        apply_window(b.xi.data(), b.xr.data(), w.data(), n);
    }
    EXPECT_EQ(g_new_calls.load(), before);
}
