// bench_dsp_stretch.cpp — MAXX-39: bolt/kernels/dsp/stretch.h quality table
// and throughput.
//
// Quality (one row per time ratio x pitch ratio, 48 kHz stereo):
//   pitch_err%  440 Hz sine: |measured / expected - 1| in percent
//   snr_dB      least-squares sine fit over 0.68 s of output
//   click_err   worst |click position - ideal time map| in samples
//   smear_ms    worst click onset spread (first-difference span > 10% of peak)
//   preecho_dB  worst energy in the 20 ms before a noise burst vs 20 ms after
// Speed: ns per output frame (stereo, 512-frame blocks, mixed signal), and
// the share of one 512-frame block's realtime budget at 48 kHz.
//
// Usage: bench_dsp_stretch [reps]   (default 5 timed repeats per speed row)

#include "bolt/bolt_arena.h"
#include "bolt/kernels/dsp/fft.h"
#include "bolt/kernels/dsp/stretch.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using namespace bolt::dsp;

constexpr double kPi = 3.14159265358979323846;
constexpr double kFs = 48000.0;
int g_reps = 5;
volatile float g_sink = 0.0f;

struct Stereo {
    std::vector<float> l, r;
};

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
float noise() {
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    const uint64_t r = g_rng * 0x2545F4914F6CDD1Dull;
    return static_cast<float>(static_cast<double>(r >> 40) / 8388608.0 - 1.0);
}

Stereo make_sine(double f, uint32_t n) {
    Stereo s;
    s.l.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        s.l[i] = static_cast<float>(0.5 * std::sin(2.0 * kPi * f * i / kFs));
    }
    s.r = s.l;
    return s;
}

Stereo make_clicks(uint32_t n) {
    Stereo s = make_sine(220.0, n);
    for (float& v : s.l) v *= 0.1f;
    for (uint32_t t = 6000; t < n; t += 12000) s.l[t] += 0.9f;
    s.r = s.l;
    return s;
}

Stereo make_bursts(uint32_t n) {
    Stereo s;
    s.l.assign(n, 0.0f);
    for (uint32_t t = 12000; t + 4800 < n; t += 24000) {
        for (uint32_t i = 0; i < 4800; ++i) {
            s.l[t + i] = 0.8f * std::exp(-static_cast<float>(i) / 600.0f) * noise();
        }
    }
    s.r = s.l;
    return s;
}

Stereo make_mix(uint32_t n) {
    Stereo s;
    s.l.resize(n);
    s.r.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        double v = 0.0;
        for (uint32_t h = 1; h <= 8; ++h) v += std::sin(2.0 * kPi * 110.0 * h * i / kFs) / h;
        const uint32_t ph = i % 12000u;
        const float burst = ph < 2400u ? std::exp(-static_cast<float>(ph) / 300.0f) : 0.0f;
        s.l[i] = static_cast<float>(0.3 * v) + 0.4f * burst * noise();
        s.r[i] = 0.8f * static_cast<float>(0.3 * v) + 0.4f * burst * noise();
    }
    return s;
}

// Render out_len frames in 512-frame blocks the way a deck does.
Stereo render(StretchState* st, const Stereo& in, uint32_t out_len) {
    Stereo out;
    out.l.assign(out_len, 0.0f);
    out.r.assign(out_len, 0.0f);
    std::vector<float> a(kStretchMaxBlock * 8), b(kStretchMaxBlock * 8);
    uint64_t fed = 0;
    uint32_t got = 0;
    while (got < out_len) {
        const uint32_t want = out_len - got < 512u ? out_len - got : 512u;
        const uint32_t need = stretch_input_needed(st, want);
        for (uint32_t i = 0; i < need; ++i) {
            a[i] = fed + i < in.l.size() ? in.l[fed + i] : 0.0f;
            b[i] = fed + i < in.r.size() ? in.r[fed + i] : 0.0f;
        }
        const float* ip[2] = {a.data(), b.data()};
        float* op[2] = {out.l.data() + got, out.r.data() + got};
        const StretchIo io = stretch_process(st, ip, need, op, want);
        if (io.out_written != want) {
            std::fprintf(stderr, "short output: %u of %u\n", io.out_written, want);
            std::exit(1);
        }
        fed += io.in_used;
        got += io.out_written;
    }
    return out;
}

Stereo render_new(const Stereo& in, float tr, float pr, uint32_t out_len) {
    bolt::Arena arena;
    StretchState* st = make_stretch_state(&arena, StretchConfig{2u, 48000u, 0u, 0u});
    stretch_set_ratios(st, tr, pr);
    stretch_reset(st);
    return render(st, in, out_len);
}

double peak_freq(const std::vector<float>& x, size_t from, double lo, double hi) {
    constexpr uint32_t n = 32768;
    bolt::Arena arena;
    RealFftPlan* p = make_real_fft_plan(&arena, n);
    std::vector<float> w(n), re(n / 2 + 1), im(n / 2 + 1);
    for (uint32_t i = 0; i < n; ++i) {
        w[i] = x[from + i] * static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * i / n));
    }
    rfft_forward(p, w.data(), re.data(), im.data());
    const uint32_t k0 = static_cast<uint32_t>(lo * n / kFs);
    const uint32_t k1 = static_cast<uint32_t>(hi * n / kFs);
    uint32_t best = k0;
    double bv = -1.0;
    for (uint32_t k = k0; k <= k1; ++k) {
        const double m = double(re[k]) * re[k] + double(im[k]) * im[k];
        if (m > bv) {
            bv = m;
            best = k;
        }
    }
    auto lm = [&](uint32_t k) {
        return 0.5 * std::log(double(re[k]) * re[k] + double(im[k]) * im[k] + 1e-30);
    };
    const double a = lm(best - 1), b = lm(best), c = lm(best + 1);
    return (best + 0.5 * (a - c) / (a - 2 * b + c)) * kFs / n;
}

double sine_snr_db(const std::vector<float>& x, size_t from, size_t len, double f) {
    double cc = 0, ss = 0, cs = 0, xc = 0, xs = 0;
    for (size_t i = 0; i < len; ++i) {
        const double w = 2.0 * kPi * f * static_cast<double>(from + i) / kFs;
        const double c = std::cos(w), s = std::sin(w);
        cc += c * c;
        ss += s * s;
        cs += c * s;
        xc += x[from + i] * c;
        xs += x[from + i] * s;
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
    return 10.0 * std::log10(sig / (res + 1e-30));
}

struct Row {
    double pitch_err, snr, click_err, smear_ms, preecho;
};

Row measure(float tr, float pr) {
    Row row{};
    {
        const Stereo in = make_sine(440.0, 96000);
        const uint32_t len = static_cast<uint32_t>(std::lround(96000.0 * tr));
        const Stereo y = render_new(in, tr, pr, len);
        const double f = 440.0 * pr;
        const size_t from = len / 2 - 16384;
        const double got = peak_freq(y.l, from, f * 0.9, f * 1.1);
        row.pitch_err = 100.0 * std::fabs(got / f - 1.0);
        row.snr = sine_snr_db(y.l, from, 32768, f);
    }
    {
        const Stereo in = make_clicks(240000);
        const uint32_t len = static_cast<uint32_t>(std::lround(240000.0 * tr));
        const Stereo y = render_new(in, tr, pr, len);
        const int64_t w = 960;
        for (uint32_t t = 18000; t + 12000 < 240000; t += 12000) {
            const double expect = t * static_cast<double>(tr);
            const int64_t lo = static_cast<int64_t>(expect) - w;
            const int64_t hi = static_cast<int64_t>(expect) + w;
            int64_t best = lo;
            float bv = 0.0f, dv = 0.0f;
            for (int64_t i = lo; i < hi; ++i) {
                const float a = std::fabs(y.l[static_cast<size_t>(i)]);
                if (a > bv) {
                    bv = a;
                    best = i;
                }
                dv = std::fmax(dv, std::fabs(y.l[static_cast<size_t>(i)] - y.l[static_cast<size_t>(i - 1)]));
            }
            int64_t first = best, last = best;
            for (int64_t i = lo; i < hi; ++i) {
                if (std::fabs(y.l[static_cast<size_t>(i)] - y.l[static_cast<size_t>(i - 1)]) > 0.1f * dv) {
                    first = i < first ? i : first;
                    last = i > last ? i : last;
                }
            }
            row.click_err = std::fmax(row.click_err, std::fabs(static_cast<double>(best) - expect));
            row.smear_ms = std::fmax(row.smear_ms, static_cast<double>(last - first) * 1000.0 / kFs);
        }
    }
    {
        const Stereo in = make_bursts(192000);
        const uint32_t len = static_cast<uint32_t>(std::lround(192000.0 * tr));
        const Stereo y = render_new(in, tr, pr, len);
        row.preecho = -200.0;
        for (uint32_t t = 36000; t + 24000 < 192000; t += 24000) {
            const size_t on = static_cast<size_t>(std::lround(t * static_cast<double>(tr)));
            double pre = 0, post = 0;
            for (size_t i = on - 960; i < on - 48; ++i) pre += double(y.l[i]) * y.l[i];
            for (size_t i = on; i < on + 960; ++i) post += double(y.l[i]) * y.l[i];
            row.preecho = std::fmax(row.preecho, 10.0 * std::log10(pre / post + 1e-30));
        }
    }
    return row;
}

double ns_per_frame(float tr, float pr) {
    const Stereo in = make_mix(48000 * 6);
    const uint32_t len = static_cast<uint32_t>(48000 * 2);
    double best = 1e30;
    for (int r = 0; r < g_reps; ++r) {
        bolt::Arena arena;
        StretchState* st = make_stretch_state(&arena, StretchConfig{2u, 48000u, 0u, 0u});
        stretch_set_ratios(st, tr, pr);
        stretch_reset(st);
        const auto t0 = Clock::now();
        const Stereo y = render(st, in, len);
        const auto t1 = Clock::now();
        g_sink = g_sink + y.l[len / 2];
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / len;
        best = ns < best ? ns : best;
    }
    return best;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) g_reps = std::atoi(argv[1]);
    if (g_reps < 1) g_reps = 1;
    const float times[] = {0.5f, 0.67f, 0.8f, 0.9f, 1.0f, 1.1f, 1.25f, 1.5f, 2.0f};
    const float pitches[] = {1.0f, 0.7937f, 1.2599f, 0.5f, 2.0f};  // 0, -4, +4, -12, +12 st

    std::printf("MAXX-39 stretch quality, 48 kHz stereo, N=2048 (auto)\n");
    std::printf("%6s %8s %11s %8s %10s %9s %11s\n", "time", "pitch", "pitch_err%", "snr_dB",
                "click_err", "smear_ms", "preecho_dB");
    for (float p : pitches) {
        for (float t : times) {
            if (p != 1.0f && t != 1.0f && t != 0.8f && t != 1.25f) continue;
            const Row r = measure(t, p);
            std::printf("%6.2f %8.4f %11.4f %8.1f %10.1f %9.2f %11.1f\n", t, p, r.pitch_err, r.snr,
                        r.click_err, r.smear_ms, r.preecho);
        }
    }

    std::printf("\nMAXX-39 stretch speed, stereo, 512-frame blocks, best of %d\n", g_reps);
    std::printf("%6s %8s %14s %12s %13s\n", "time", "pitch", "ns/out_frame", "x_realtime",
                "%_of_budget");
    for (float p : {1.0f, 1.2599f}) {
        for (float t : {0.5f, 0.8f, 1.0f, 1.25f, 2.0f}) {
            const double ns = ns_per_frame(t, p);
            const double budget_ns = 1e9 / kFs;
            std::printf("%6.2f %8.4f %14.1f %12.1f %13.2f\n", t, p, ns, budget_ns / ns,
                        100.0 * ns / budget_ns);
        }
    }
    return 0;
}
