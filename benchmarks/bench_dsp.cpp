// bench_dsp.cpp — MAXX-5: bolt/kernels/dsp microbenchmarks.
//
// ns per transform for Bolt's own FFT (scalar path, NEON path when built for
// AArch64) and Apple vDSP (when built with -DBOLT_DSP_WITH_VDSP=ON), complex
// and real-input, sizes 256..8192. Plus biquad and SVF throughput in
// samples/s (one channel, 512-sample blocks). Best-of-N timing, 1 thread.
//
// Usage: bench_dsp [reps]   (default 7 timed repeats per row)

#include "bolt/bolt_port.h"
#include "bolt/kernels/dsp/biquad.h"
#include "bolt/kernels/dsp/fft.h"
#include "bolt/kernels/dsp/fft_vdsp.h"
#include "bolt/kernels/dsp/svf.h"

#include <chrono>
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
    return 0;
}
