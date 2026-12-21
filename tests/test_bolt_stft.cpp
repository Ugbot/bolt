// test_bolt_stft.cpp — kernels/dsp/stft.h (MAXX-103) against double-precision
// torch.stft / torch.istft / HTDemucs._spec / _ispec references written out
// here, plus round trips.

#include "bolt/kernels/dsp/stft.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using namespace bolt::dsp;

constexpr double kPi = 3.14159265358979323846;

std::vector<float> signal(uint32_t n, uint64_t seed) {
    std::vector<float> x(n);
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1u;
    for (uint32_t i = 0; i < n; ++i) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const double noise = static_cast<double>((s >> 40) & 0xFFFFu) / 32768.0 - 1.0;
        x[i] = static_cast<float>(0.5 * std::sin(0.031 * i) + 0.3 * noise);
    }
    return x;
}

double hann(uint32_t i, uint32_t n) { return 0.5 - 0.5 * std::cos(2.0 * kPi * i / n); }

// torch.stft(center=True, reflect) of x in double: frame t, bin b.
void ref_stft(const std::vector<float>& x, uint32_t n_fft, uint32_t hop, bool norm, uint32_t t,
              uint32_t b, double* re, double* im) {
    const int64_t half = n_fft / 2, len = static_cast<int64_t>(x.size());
    double sr = 0.0, si = 0.0;
    for (uint32_t i = 0; i < n_fft; ++i) {
        int64_t j = static_cast<int64_t>(t) * hop + i - half;
        if (j < 0) j = -j;
        if (j >= len) j = 2 * (len - 1) - j;
        const double v = x[static_cast<size_t>(j)] * hann(i, n_fft);
        const double a = -2.0 * kPi * static_cast<double>(b) * i / n_fft;
        sr += v * std::cos(a);
        si += v * std::sin(a);
    }
    const double sc = norm ? 1.0 / std::sqrt(static_cast<double>(n_fft)) : 1.0;
    *re = sr * sc;
    *im = si * sc;
}

struct Spec {
    std::vector<float> re, im;
    uint64_t ld;
};

Spec run_stft(StftPlan* p, const std::vector<float>& x) {
    const uint32_t frames = stft_num_frames(static_cast<uint32_t>(x.size()), p->hop);
    Spec s{std::vector<float>(uint64_t{p->bins} * frames), std::vector<float>(uint64_t{p->bins} * frames), frames};
    EXPECT_TRUE(stft_forward(p, x.data(), static_cast<uint32_t>(x.size()), 0, frames,
                             StftOut{s.re.data(), s.im.data(), s.ld, p->bins}));
    return s;
}

TEST(BoltStft, ForwardMatchesDoubleReference) {
    bolt::Arena arena;
    for (bool norm : {false, true}) {
        StftPlan* p = make_stft_plan(&arena, 64, 16, norm);
        ASSERT_NE(p, nullptr);
        const std::vector<float> x = signal(1000, 3);
        const Spec s = run_stft(p, x);
        EXPECT_EQ(s.ld, 1u + 1000u / 16u);
        double worst = 0.0;
        for (uint32_t t = 0; t < s.ld; ++t) {
            for (uint32_t b = 0; b < p->bins; ++b) {
                double rr = 0, ri = 0;
                ref_stft(x, 64, 16, norm, t, b, &rr, &ri);
                worst = std::fmax(worst, std::fabs(rr - s.re[b * s.ld + t]));
                worst = std::fmax(worst, std::fabs(ri - s.im[b * s.ld + t]));
            }
        }
        EXPECT_LT(worst, norm ? 2e-6 : 2e-5) << norm;
    }
}

TEST(BoltStft, Demucs4096FramesMatchDoubleReference) {
    bolt::Arena arena;
    StftPlan* p = make_stft_plan(&arena, 4096, 1024, true);
    ASSERT_NE(p, nullptr);
    const std::vector<float> x = signal(9000, 4);
    std::vector<float> re(2049 * 3), im(2049 * 3);
    const uint32_t last = stft_num_frames(9000, 1024) - 1u;
    for (uint32_t t : {0u, 4u, last}) {
        ASSERT_TRUE(stft_forward(p, x.data(), 9000, t, 1, StftOut{re.data(), im.data(), 1, 2049}));
        for (uint32_t b = 0; b < 2049; b += 7) {
            double rr = 0, ri = 0;
            ref_stft(x, 4096, 1024, true, t, b, &rr, &ri);
            EXPECT_NEAR(re[b], rr, 2e-5) << t << " " << b;
            EXPECT_NEAR(im[b], ri, 2e-5) << t << " " << b;
        }
    }
}

TEST(BoltStft, InverseMatchesDoubleReferenceOnArbitrarySpectra) {
    bolt::Arena arena;
    const uint32_t n = 32, hop = 8, frames = 9, bins = n / 2 + 1;
    StftPlan* p = make_stft_plan(&arena, n, hop, true);
    ASSERT_NE(p, nullptr);
    const std::vector<float> re = signal(bins * frames, 7), im = signal(bins * frames, 8);
    const uint32_t span = n + hop * (frames - 1), out_len = span;  // runs past the end: zeros
    std::vector<double> ola(span, 0.0), env(span, 0.0);
    for (uint32_t t = 0; t < frames; ++t) {
        for (uint32_t i = 0; i < n; ++i) {
            double v = re[0 * frames + t] + re[(bins - 1) * frames + t] * ((i & 1u) ? -1.0 : 1.0);
            for (uint32_t b = 1; b + 1 < bins; ++b) {
                const double a = 2.0 * kPi * b * i / n;
                v += 2.0 * (re[b * frames + t] * std::cos(a) - im[b * frames + t] * std::sin(a));
            }
            v = v / n * std::sqrt(static_cast<double>(n));
            ola[t * hop + i] += v * hann(i, n);
            env[t * hop + i] += hann(i, n) * hann(i, n);
        }
    }
    std::vector<float> out(out_len), work(stft_inverse_work_floats(n, hop, frames));
    ASSERT_TRUE(stft_inverse(p, StftIn{re.data(), im.data(), frames, bins}, frames, 0, frames, 0,
                             out_len, out.data(), work.data()));
    for (uint32_t i = 0; i < out_len; ++i) {
        const uint32_t at = n / 2 + i;
        const double want = (at < span && env[at] > 1e-11) ? ola[at] / env[at] : 0.0;
        EXPECT_NEAR(out[i], want, 1e-5 * (1.0 + std::fabs(want))) << i;
    }
}

TEST(BoltStft, RoundTripIsIdentity) {
    bolt::Arena arena;
    for (bool norm : {false, true}) {
        StftPlan* p = make_stft_plan(&arena, 256, 64, norm);
        const std::vector<float> x = signal(5000, 9);
        const Spec s = run_stft(p, x);
        const uint32_t frames = static_cast<uint32_t>(s.ld);
        std::vector<float> y(5000), work(stft_inverse_work_floats(256, 64, frames));
        ASSERT_TRUE(stft_inverse(p, StftIn{s.re.data(), s.im.data(), s.ld, p->bins}, frames, 0, frames,
                                 0, 5000, y.data(), work.data()));
        for (uint32_t i = 0; i < 5000; ++i) ASSERT_NEAR(y[i], x[i], 2e-6) << i;
    }
}

// HTDemucs._spec in double: pad1d reflect (with demucs' short-signal rule),
// centred normalized STFT, drop Nyquist, keep frames [2, 2 + le).
std::vector<float> ref_demucs_pad(const std::vector<float>& x, uint32_t hop) {
    const uint32_t len = static_cast<uint32_t>(x.size());
    const uint32_t le = (len + hop - 1) / hop, pad = hop / 2 * 3;
    uint32_t left = pad, right = pad + le * hop - len;
    std::vector<float> z = x;
    const uint32_t mx = left > right ? left : right;
    if (len <= mx) {
        const uint32_t extra = mx - len + 1, er = right < extra ? right : extra, el = extra - er;
        z.insert(z.begin(), el, 0.0f);
        z.insert(z.end(), er, 0.0f);
        left -= el;
        right -= er;
    }
    std::vector<float> out;
    const int64_t n = static_cast<int64_t>(z.size());
    for (int64_t i = -static_cast<int64_t>(left); i < n + right; ++i) {
        int64_t j = i < 0 ? -i : i;
        if (j >= n) j = 2 * (n - 1) - j;
        out.push_back(z[static_cast<size_t>(j)]);
    }
    return out;
}

void check_demucs_spec(uint32_t length) {
    bolt::Arena arena;
    StftPlan* p = make_stft_plan(&arena, 4096, 1024, true);
    const std::vector<float> x = signal(length, length);
    const uint32_t le = demucs_spec_frames(length, 1024);
    std::vector<float> re(2048 * le), im(2048 * le), work(demucs_spec_work_floats(length, 1024));
    ASSERT_TRUE(demucs_spec(p, x.data(), length, StftOut{re.data(), im.data(), le, 2048}, work.data()));
    const std::vector<float> xp = ref_demucs_pad(x, 1024);
    ASSERT_EQ(stft_num_frames(static_cast<uint32_t>(xp.size()), 1024), le + 4);
    for (uint32_t t = 0; t < le; t += (le > 3 ? le / 3 : 1)) {
        for (uint32_t b = 0; b < 2048; b += 61) {
            double rr = 0, ri = 0;
            ref_stft(xp, 4096, 1024, true, t + 2, b, &rr, &ri);
            EXPECT_NEAR(re[b * le + t], rr, 2e-5) << length << " " << t << " " << b;
            EXPECT_NEAR(im[b * le + t], ri, 2e-5) << length << " " << t << " " << b;
        }
    }
    std::vector<float> y(length), iwork(demucs_ispec_work_floats(4096, 1024, le));
    ASSERT_TRUE(demucs_ispec(p, StftIn{re.data(), im.data(), le, 2048}, le, length, y.data(), iwork.data()));
    // _ispec is not an exact inverse of _spec: the first and last two frames
    // are zeroed while the window envelope still counts them, so the edges
    // are attenuated (Demucs' chunk overlap hides this). Away from the edges
    // only the dropped Nyquist bin is lost.
    double err = 0.0, pow = 0.0;
    for (uint32_t i = 4096; i + 4096 < length; ++i) {
        err += (double{y[i]} - x[i]) * (double{y[i]} - x[i]);
        pow += double{x[i]} * x[i];
    }
    if (pow > 0.0) EXPECT_LT(err / pow, 1e-3) << length;
}

TEST(BoltStft, DemucsSpecMatchesReferenceAndInverts) {
    check_demucs_spec(20000);
    check_demucs_spec(1024 * 7);  // exact multiple of the hop
    check_demucs_spec(1000);      // shorter than the pad: demucs zero-extends first
}

TEST(BoltStft, DemucsIspecMatchesTorchIstftFraming) {
    // Same spectrum through demucs_ispec and through stft_inverse with the
    // padding spelled out: identical bits.
    bolt::Arena arena;
    StftPlan* p = make_stft_plan(&arena, 4096, 1024, true);
    const uint32_t length = 12345, le = demucs_spec_frames(length, 1024);
    const std::vector<float> re = signal(2048 * le, 21), im = signal(2048 * le, 22);
    std::vector<float> a(length), work(demucs_ispec_work_floats(4096, 1024, le));
    ASSERT_TRUE(demucs_ispec(p, StftIn{re.data(), im.data(), le, 2048}, le, length, a.data(), work.data()));
    std::vector<float> zr(2049 * (le + 4), 0.0f), zi(2049 * (le + 4), 0.0f);
    for (uint32_t b = 0; b < 2048; ++b) {
        for (uint32_t t = 0; t < le; ++t) {
            zr[b * (le + 4) + t + 2] = re[b * le + t];
            zi[b * (le + 4) + t + 2] = im[b * le + t];
        }
    }
    std::vector<float> full(1024 * le + 3072);
    ASSERT_TRUE(stft_inverse(p, StftIn{zr.data(), zi.data(), le + 4, 2049}, le + 4, 0, le + 4, 0,
                             static_cast<uint32_t>(full.size()), full.data(), work.data()));
    for (uint32_t i = 0; i < length; ++i) ASSERT_EQ(a[i], full[1536 + i]) << i;
}

TEST(BoltStft, RefusesBadShapes) {
    bolt::Arena arena;
    EXPECT_EQ(make_stft_plan(&arena, 100, 25, true), nullptr);  // not a power of two
    EXPECT_EQ(make_stft_plan(&arena, 64, 0, true), nullptr);
    StftPlan* p = make_stft_plan(&arena, 64, 16, true);
    std::vector<float> x(32), re(64), im(64);
    EXPECT_FALSE(stft_forward(p, x.data(), 32, 0, 1, StftOut{re.data(), im.data(), 1, 33}));  // len <= n_fft/2
    EXPECT_FALSE(stft_forward(p, x.data(), 32, 0, 1, StftOut{re.data(), im.data(), 1, 40}));
}

}  // namespace
