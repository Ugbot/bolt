// bench_nn_gemm.cpp — bolt::nn GEMM throughput (MAXX-104).
//
// GFLOP/s for square shapes and the shapes htdemucs / a RoFormer run (Linear
// layers over 2688 tokens, FFN, attention scores, an encoder conv as GEMM),
// at 1, 2, 4, ... workers up to the machine, with both operands packed per
// call and with the weight operand prepacked. One line per (shape, workers):
//
//   gemm <name> m=.. n=.. k=.. workers=W prepacked=P  <ms> ms  <GFLOP/s> GFLOP/s
//
// The 1-worker line is the serial kernel (no thread, no hop). Usage:
//   bench_nn_gemm [max_workers] [reps]
//   bench_nn_gemm --gate     1 worker, prepacked, as `ns/op` lines for ci/perf_check.py; one op is
//                            1024 multiply-adds

#include "bolt/nn/gemm.h"
#include "bolt/nn/gemm_ref.h"
#include "bolt/nn/nn_parallel_scheduler.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

using namespace bolt::nn;

struct Shape {
    const char* name;
    uint32_t m, n, k;
    bool tb;  // B (the weight) stored transposed, as a Linear layer's W
};

const Shape kShapes[] = {
    {"square-512", 512, 512, 512, false},
    {"square-1024", 1024, 1024, 1024, false},
    {"square-2048", 2048, 2048, 2048, false},
    {"linear-2688x512x512", 2688, 512, 512, true},
    {"ffn-2688x2048x512", 2688, 2048, 512, true},
    {"ffn-2688x512x2048", 2688, 512, 2048, true},
    {"attn-scores-64x2688x64", 64, 2688, 64, true},
    {"enc-conv-384x1344x1536", 384, 1344, 1536, false},
};

void fill(std::vector<float>& v, uint64_t seed) {
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1u;
    for (auto& x : v) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        x = static_cast<float>((s >> 40) & 0xFFFFu) / 32768.0f - 1.0f;
    }
}

double time_ms(const GemmArgs& g, std::vector<float>& ws, const NnParallel* par, int reps) {
    gemm(g, ws.data(), ws.size(), par);  // warm-up
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        gemm(g, ws.data(), ws.size(), par);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (ms < best) best = ms;
    }
    return best;
}

void bench_shape(const Shape& s, uint32_t workers, int reps) {
    std::vector<float> a(uint64_t{s.m} * s.k), b(uint64_t{s.k} * s.n), c(uint64_t{s.m} * s.n);
    fill(a, 1);
    fill(b, 2);
    GemmArgs g = gemm_args(s.m, s.n, s.k, mat_f32(a.data(), s.k),
                           mat_f32(b.data(), s.tb ? s.k : s.n, s.tb), c.data(), s.n);
    bolt::Scheduler sched;
    const bool threaded = workers > 1u;
    if (threaded && !sched.init(workers)) return;
    const NnParallel par = threaded ? nn_parallel_from_scheduler(&sched) : NnParallel{nullptr, nullptr, 1u};
    const double flop = 2.0 * s.m * s.n * s.k;
    std::vector<float> ws(gemm_workspace_floats(g) + 1u);
    const double ms = time_ms(g, ws, &par, reps);
    std::printf("gemm %-24s m=%u n=%u k=%u workers=%u prepacked=0  %9.3f ms  %8.1f GFLOP/s\n",
                s.name, s.m, s.n, s.k, workers, ms, flop / (ms * 1e6));
    std::vector<float> pb(gemm_packed_b_floats(s.k, s.n));
    gemm_pack_b(g.b, s.k, s.n, pb.data(), &par);
    g.packed_b = pb.data();
    std::vector<float> ws2(gemm_workspace_floats(g) + 1u);
    const double ms2 = time_ms(g, ws2, &par, reps);
    std::printf("gemm %-24s m=%u n=%u k=%u workers=%u prepacked=1  %9.3f ms  %8.1f GFLOP/s\n",
                s.name, s.m, s.n, s.k, workers, ms2, flop / (ms2 * 1e6));
    if (threaded) sched.shutdown();
}

void bench_naive() {
    const uint32_t n = 256;
    std::vector<float> a(n * n), b(n * n), c(n * n);
    fill(a, 3);
    fill(b, 4);
    const GemmArgs g = gemm_args(n, n, n, mat_f32(a.data(), n), mat_f32(b.data(), n), c.data(), n);
    const auto t0 = std::chrono::steady_clock::now();
    gemm_ref(g);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("gemm_ref naive-256 m=%u n=%u k=%u workers=1  %9.3f ms  %8.1f GFLOP/s\n", n, n, n,
                ms, 2.0 * n * n * n / (ms * 1e6));
}

// The perf-gate lines: serial, weight prepacked, best of `reps`.
void bench_gate(const Shape& s, int reps) {
    std::vector<float> a(uint64_t{s.m} * s.k), b(uint64_t{s.k} * s.n), c(uint64_t{s.m} * s.n);
    fill(a, 1);
    fill(b, 2);
    GemmArgs g = gemm_args(s.m, s.n, s.k, mat_f32(a.data(), s.k),
                           mat_f32(b.data(), s.tb ? s.k : s.n, s.tb), c.data(), s.n);
    std::vector<float> pb(gemm_packed_b_floats(s.k, s.n));
    gemm_pack_b(g.b, s.k, s.n, pb.data(), nullptr);
    g.packed_b = pb.data();
    std::vector<float> ws(gemm_workspace_floats(g) + 1u);
    const double kmacs = 1.0 * s.m * s.n * s.k / 1024.0;
    std::printf("gemm-1w %s  %.3f ns/op\n", s.name, time_ms(g, ws, nullptr, reps) * 1e6 / kmacs);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--gate") == 0) {
        for (const Shape& s : kShapes) {
            if (uint64_t{s.m} * s.n * s.k <= uint64_t{1} << 30) bench_gate(s, 5);
        }
        return 0;
    }
    uint32_t max_workers = std::thread::hardware_concurrency();
    if (argc > 1) max_workers = static_cast<uint32_t>(std::atoi(argv[1]));
    const int reps = argc > 2 ? std::atoi(argv[2]) : 5;
    if (max_workers == 0u) max_workers = 1u;
    std::printf("bolt::nn gemm  isa=%s  tile=%ux%u  kc=%u mc=%u nc=%u  max_workers=%u\n",
                gemm_default_kernel().name, gemm_default_kernel().mr, gemm_default_kernel().nr, kGemmKc, kGemmMc, kGemmNc, max_workers);
    bench_naive();
    for (const Shape& s : kShapes) {
        for (uint32_t w = 1u; w <= max_workers; w *= 2u) bench_shape(s, w, reps);
        if ((max_workers & (max_workers - 1u)) != 0u) bench_shape(s, max_workers, reps);
    }
    return 0;
}
