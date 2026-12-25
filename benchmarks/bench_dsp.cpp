// bench_dsp.cpp — MAXX-5: bolt/kernels/dsp microbenchmarks.
//
// ns per transform for Bolt's own FFT (scalar path, NEON path when built for
// AArch64) and Apple vDSP (when built with -DBOLT_DSP_WITH_VDSP=ON), complex
// and real-input, sizes 256..8192. Plus biquad and SVF throughput in
// samples/s (one channel, 512-sample blocks), the LR4 crossover, and the
// vocal kernels (pYIN, TD-PSOLA, cepstral envelope; MAXX-63) and fingerprint
// kernels (peaks, pair and quad hashes, scalar and default ISA; MAXX-81), the partitioned convolver and
// NMF (MAXX-65). Best-of-N timing, 1 thread.
//
// Usage: bench_dsp [reps]   (default 7 timed repeats per row)

#include "bolt/bolt_port.h"
#include "bolt/kernels/dsp/biquad.h"
#include "bolt/kernels/dsp/cepstral_envelope.h"
#include "bolt/kernels/dsp/convolver.h"
#include "bolt/kernels/dsp/crossover.h"
#include "bolt/kernels/dsp/fft.h"
#include "bolt/kernels/dsp/fft_vdsp.h"
#include "bolt/kernels/dsp/fdn8.h"
#include "bolt/kernels/dsp/hilbert.h"
#include "bolt/kernels/dsp/nmf.h"
#include "bolt/kernels/dsp/oversample.h"
#include "bolt/kernels/dsp/pair_hash.h"
#include "bolt/kernels/dsp/pitch_shifter.h"
#include "bolt/kernels/dsp/peaks2d.h"
#include "bolt/kernels/dsp/psola.h"
#include "bolt/kernels/dsp/pyin.h"
#include "bolt/kernels/dsp/quad_hash.h"
#include "bolt/kernels/dsp/svf.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using namespace bolt::dsp;

template <typename T>
BOLT_FORCE_INLINE void do_not_optimize(T const& v) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    (void)v;
    _ReadWriteBarrier();
#else
    asm volatile("" : : "r,m"(v) : "memory");
#endif
}

int g_reps = 7;

// Best-of-reps ns per call; each rep runs `iters` calls.
template <typename Fn>
double time_ns(uint32_t iters, Fn&& fn) {
    for (uint32_t i = 0; i < iters; ++i) fn();  // warm
    double best = 1e30;
    for (int r = 0; r < g_reps; ++r) {
        const auto t0 = Clock::now();
        for (uint32_t i = 0; i < iters; ++i) fn();
        const auto t1 = Clock::now();
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / iters;
        best = ns < best ? ns : best;
    }
    return best;
}

uint32_t iters_for(uint32_t n) { return n >= 8192u ? 2000u : (4u << 20) / n; }

void fill(std::vector<float>& v, uint32_t seed) {
    uint32_t s = seed * 2654435761u + 1u;
    for (float& x : v) {
        s = s * 1664525u + 1013904223u;
        x = static_cast<float>(s >> 8) / 8388608.0f - 1.0f;
    }
}

void bench_complex(uint32_t n) {
    bolt::Arena arena;
    FftPlan* p = make_fft_plan(&arena, n);
    std::vector<float> xr(n), xi(n), yr(n), yi(n);
    fill(xr, 1);
    fill(xi, 2);
    const uint32_t it = iters_for(n);
    const double sc = time_ns(it, [&] {
        fft_forward_isa<IsaScalar>(p, xr.data(), xi.data(), yr.data(), yi.data());
        do_not_optimize(yr[0]);
    });
    double ne = -1.0, vd = -1.0;
#if BOLT_DSP_HAS_NEON
    ne = time_ns(it, [&] {
        fft_forward_isa<IsaNeon>(p, xr.data(), xi.data(), yr.data(), yi.data());
        do_not_optimize(yr[0]);
    });
#endif
#if defined(BOLT_DSP_HAS_VDSP) && BOLT_DSP_HAS_VDSP
    VdspFftPlan* v = make_vdsp_fft_plan(&arena, n);
    vd = time_ns(it, [&] {
        fft_forward(v, xr.data(), xi.data(), yr.data(), yi.data());
        do_not_optimize(yr[0]);
    });
    destroy_vdsp_plan(v);
#endif
    std::printf("complex  %6u  scalar %9.1f  neon %9.1f  vdsp %9.1f  ns/fwd\n", n, sc, ne, vd);
}

void bench_real(uint32_t n) {
    bolt::Arena arena;
    RealFftPlan* p = make_real_fft_plan(&arena, n);
    std::vector<float> x(n), sr(n / 2 + 1), si(n / 2 + 1);
    fill(x, 3);
    const uint32_t it = iters_for(n);
    const double sc = time_ns(it, [&] {
        rfft_forward_isa<IsaScalar>(p, x.data(), sr.data(), si.data());
        do_not_optimize(sr[0]);
    });
    double ne = -1.0, vd = -1.0;
#if BOLT_DSP_HAS_NEON
    ne = time_ns(it, [&] {
        rfft_forward_isa<IsaNeon>(p, x.data(), sr.data(), si.data());
        do_not_optimize(sr[0]);
    });
#endif
#if defined(BOLT_DSP_HAS_VDSP) && BOLT_DSP_HAS_VDSP
    VdspRealFftPlan* v = make_vdsp_real_fft_plan(&arena, n);
    vd = time_ns(it, [&] {
        rfft_forward(v, x.data(), sr.data(), si.data());
        do_not_optimize(sr[0]);
    });
    destroy_vdsp_plan(v);
#endif
    std::printf("real     %6u  scalar %9.1f  neon %9.1f  vdsp %9.1f  ns/fwd\n", n, sc, ne, vd);
}

void bench_filters() {
    const uint32_t blk = 512u;
    std::vector<float> x(blk), y(blk), g(blk);
    fill(x, 4);
    bolt::Arena arena;
    BiquadCoefs c{};
    biquad_design(BiquadType::Peak, 48000.0, 1000.0, 1.0, 6.0, &c);
    BiquadState* bq = make_biquad_state(&arena, 1u, c);
    SvfState* sv = make_svf_state(&arena, 1u, SvfMode::LowPass, 1000.0, 48000.0, 0.7);
    for (uint32_t i = 0; i < blk; ++i) g[i] = svf_g(200.0 + 10.0 * i, 48000.0);
    const double b = time_ns(20000u, [&] {
        biquad_process(bq, 0u, x.data(), y.data(), blk);
        do_not_optimize(y[0]);
    });
    const double s = time_ns(20000u, [&] {
        svf_process(sv, 0u, x.data(), y.data(), blk);
        do_not_optimize(y[0]);
    });
    const double sm = time_ns(20000u, [&] {
        svf_process_mod(sv, 0u, x.data(), g.data(), y.data(), blk);
        do_not_optimize(y[0]);
    });
    std::printf("biquad      %7.2f ns/sample  %8.1f Msamples/s\n", b / blk, 1e3 * blk / b);
    std::printf("svf         %7.2f ns/sample  %8.1f Msamples/s\n", s / blk, 1e3 * blk / s);
    std::printf("svf_mod     %7.2f ns/sample  %8.1f Msamples/s\n", sm / blk, 1e3 * blk / sm);
}

void bench_crossover() {
    const uint32_t blk = 512u;
    std::vector<float> x(blk), lo(blk), hi(blk);
    fill(x, 5);
    const Lr4Coefs c = lr4_coefs(300.0f, 48000.0f);
    Lr4 s;
    const double t = time_ns(20000u, [&] {
        lr4_split_block(&s, c, x.data(), lo.data(), hi.data(), blk);
        do_not_optimize(lo[0]);
    });
    std::printf("lr4 split   %7.2f ns/sample  %8.1f Msamples/s\n", t / blk, 1e3 * blk / t);
}

// One second of a 200 Hz pulse-like voice at 48 kHz.
// Per-sample blocks (MAXX-35), ns per input sample, one instance.
void bench_blocks() {
    std::vector<float> x(512u), mem(Fdn8::floats(48000.0f)), line(8192u);
    fill(x, 9);
    float acc = 0.0f;
    const auto per_sample = [&](auto&& tick) {
        return time_ns(2000u, [&] {
            for (const float v : x) acc += tick(v);
            do_not_optimize(acc);
        }) / 512.0;
    };
    Hilbert h;
    const double hi = per_sample([&](float v) {
        float re = 0.0f, im = 0.0f;
        h.tick(v, re, im);
        return re + im;
    });
    Oversampler2x o2;
    const double t2 = per_sample([&](float v) {
        float a = 0.0f, b = 0.0f;
        o2.up(v, a, b);
        return o2.down(fast_tanh(a), fast_tanh(b));
    });
    Oversampler4x o4;
    const double t4 = per_sample([&](float v) { return o4.process(v, [](float u) { return fast_tanh(u); }); });
    PitchShifter ps;
    ps.attach(line.data(), 8192u);
    const double pi = per_sample([&](float v) { return ps.tick(v, 1.5f, 2400.0f); });
    Fdn8 f;
    f.init(48000.0f, mem.data());
    const double fd = per_sample([&](float v) {
        float l = 0.0f, r = 0.0f;
        f.tick(v, 2.0f, 1.0f, 0.3f, l, r, nullptr, 0.0f, 1.0f, 0.0f);
        return l + r;
    });
    std::printf("blocks ns/sample: hilbert %.1f  oversample 2x+tanh %.1f  4x+tanh %.1f  pitch_shifter %.1f  fdn8 %.1f\n",
                hi, t2, t4, pi, fd);
}

void bench_voice() {
    const uint32_t n = 48000u;
    std::vector<float> x(n), y(n), sum(n), noise(n);
    fill(noise, 6);
    float v = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        v = 0.97f * v + (i % 240u == 0u ? 1.0f : 0.0f) + 0.002f * noise[i];
        x[i] = 0.5f * v;
    }
    bolt::Arena arena;
    PyinConfig cfg;
    cfg.max_frames = 1u + n / cfg.hop;
    PyinPlan* p = make_pyin_plan(&arena, cfg);
    std::vector<float> f0(cfg.max_frames);
    std::vector<PyinCandidate> cand(kPyinThresholds);
    const double frame = time_ns(200u, [&] {
        const uint32_t c = pyin_frame(p, x.data(), cand.data());
        do_not_optimize(c);
    });
    const double tr = time_ns(1u, [&] {
        pyin_track(p, x.data(), n, f0.data(), nullptr);
        do_not_optimize(f0[0]);
    });
    std::printf("pyin        %7.2f us/frame (candidates), %7.2f us/frame (track)  %6.0fx realtime\n",
                frame / 1e3, tr / 1e3 / cfg.max_frames, 1e9 / tr);
    const PsolaF0 f{f0.data(), cfg.max_frames, cfg.hop, 48000.0};
    std::vector<PsolaMark> marks(psola_max_marks(n, 48000.0, 1000.0f));
    uint32_t m = 0u;
    const double mk = time_ns(1u, [&] {
        m = psola_mark(x.data(), n, f, marks.data(), static_cast<uint32_t>(marks.size()));
        do_not_optimize(m);
    });
    PsolaParams pp;
    pp.pitch_ratio = 1.25f;
    const double sy = time_ns(1u, [&] {
        psola_synth(x.data(), n, marks.data(), m, f, pp, y.data(), n, sum.data());
        do_not_optimize(y[0]);
    });
    std::printf("psola       %7.2f ns/sample marks, %7.2f ns/sample synth  %6.0fx realtime together\n",
                mk / n, sy / n, 1e9 / (mk + sy));
    CepstralPlan* c = make_cepstral_plan(&arena, 2048u);
    std::vector<float> re(1025), im(1025), mag(1025), env(1025);
    rfft_forward(c->fft, x.data() + 4800, re.data(), im.data());
    for (uint32_t b = 0; b < 1025u; ++b) mag[b] = std::sqrt(re[b] * re[b] + im[b] * im[b]);
    uint32_t it = 0u;
    const double ce = time_ns(50u, [&] {
        it = cepstral_envelope(c, mag.data(), cepstral_order(c, 48000.0, 200.0), env.data());
        do_not_optimize(env[0]);
    });
    std::printf("cepstral    %7.2f us/envelope, n_fft 2048, %u refinements\n", ce / 1e3, it);
}

// Blocks of 64 in calls of 64: each call does the same work once the response is full.
template <class Isa>
void bench_convolver() {
    for (const uint32_t taps : {1024u, 4096u, 48000u}) {
        bolt::Arena arena;
        const uint32_t parts = conv_parts(64u, taps);
        RealFftPlan* plan = make_real_fft_plan(&arena, 128u);
        Convolver* c = make_convolver(&arena, plan, parts);
        ConvIr* ir = make_conv_ir(&arena, 64u, parts);
        std::vector<float> h(taps), scratch(128u), x(64u), y(64u);
        fill(h, 9);
        fill(x, 10);
        conv_ir_load(ir, plan, scratch.data(), h.data(), taps);
        conv_reset(c, ir);
        const double ns = time_ns(4u * parts + 1000u, [&] {
            conv_process_isa<Isa>(c, x.data(), y.data(), 64u);
            do_not_optimize(y[0]);
        });
        std::printf("convolver   %-6s  %6u taps  %7.2f ns/sample\n", Isa::kName, taps, ns / 64.0);
    }
}

void bench_nmf() {
    constexpr uint32_t kBands = 64u, kFrames = 512u, kRounds = 25u;
    bolt::Arena arena;
    Nmf* m = make_nmf(&arena, kBands, kFrames, 3u, 4u);
    std::vector<float> v(kBands * kFrames);
    fill(v, 11);
    for (float& x : v) x = x < 0.0f ? -x : x;
    const double ns = time_ns(3u, [&] {
        nmf_run(m, v.data(), kFrames, kRounds, 1u);
        do_not_optimize(m->h[0]);
    });
    std::printf("nmf         %u bands, 7 parts: %.1f ns per frame, part and round\n", kBands,
                ns / (kFrames * 7.0 * kRounds));
}

// 16 kHz, 1024-point frames, hop 128: the front end music-maxxing specifies.
template <class Isa>
void bench_fingerprint() {
    std::vector<float> x(16000u * 4u);
    fill(x, 7);
    bolt::Arena arena;
    Peaks2dPlan* p = make_peaks2d_plan(&arena, Peaks2dConfig{});
    const uint32_t frames = static_cast<uint32_t>((x.size() - 1024u) / 128u) + 1u;
    std::vector<uint32_t> t, f;
    std::vector<float> tf, ff;
    Peak2d out[kPeaksMaxPerFrame];
    for (uint32_t i = 0; i < 20u * frames; ++i) {  // 80 s of peaks for the hash rows
        const uint32_t c = peaks2d_push_frame<Isa>(p, x.data() + (i % frames) * 128u, out);
        for (uint32_t k = 0; k < c; ++k) {
            t.push_back(out[k].frame);
            f.push_back(out[k].bin);
            tf.push_back(static_cast<float>(out[k].frame));
            ff.push_back(static_cast<float>(out[k].bin) + out[k].d_bin);
        }
    }
    uint32_t at = 0u;
    const double pf = time_ns(4000u, [&] {
        const uint32_t c = peaks2d_push_frame<Isa>(p, x.data() + at * 128u, out);
        at = at + 1u < frames ? at + 1u : 0u;
        do_not_optimize(c);
    });
    at = 0u;
    const double ps = time_ns(4000u, [&] {
        const uint32_t c = peaks2d_push_spectrum<Isa>(p, p->re, p->im, out);
        do_not_optimize(c);
    });
    const uint32_t n = static_cast<uint32_t>(t.size());
    const PairHashConfig pc;
    const QuadHashConfig qc;
    std::vector<PairHash> ph(n * pc.fan_out);
    std::vector<QuadHash> qh(n * qc.per_root);
    uint32_t np = 0u, nq = 0u;
    const double pt = time_ns(50u, [&] {
        np = pair_hash_emit<Isa>(t.data(), f.data(), n, 0u, n, pc, ph.data(), n * pc.fan_out);
        do_not_optimize(np);
    });
    const double qt = time_ns(50u, [&] {
        nq = quad_hash_emit<Isa>(tf.data(), ff.data(), n, 0u, n, qc, qh.data(), n * qc.per_root);
        do_not_optimize(nq);
    });
    std::printf("fingerprint %-6s  peaks2d %6.2f us/frame (%5.2f without the FFT)  pair %6.1f ns/peak"
                "  quad %7.1f ns/peak  (%u peaks, %u pairs, %u quads)\n",
                Isa::kName, pf / 1e3, ps / 1e3, pt / n, qt / n, n, np, nq);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) g_reps = std::atoi(argv[1]) > 0 ? std::atoi(argv[1]) : g_reps;
    std::printf("bench_dsp: neon=%d vdsp=%d (-1.0 = path not built)\n", BOLT_DSP_HAS_NEON,
#if defined(BOLT_DSP_HAS_VDSP) && BOLT_DSP_HAS_VDSP
                1
#else
                0
#endif
    );
    for (uint32_t n = 256u; n <= 8192u; n *= 2u) bench_complex(n);
    for (uint32_t n = 256u; n <= 8192u; n *= 2u) bench_real(n);
    bench_filters();
    bench_crossover();
    bench_blocks();
    bench_voice();
    bench_nmf();
    bench_convolver<IsaScalar>();
    bench_fingerprint<IsaScalar>();
#if BOLT_DSP_HAS_NEON
    bench_convolver<IsaNeon>();
    bench_fingerprint<IsaNeon>();
#endif
    return 0;
}
