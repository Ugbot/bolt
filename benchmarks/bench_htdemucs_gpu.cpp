// bench_htdemucs_gpu.cpp <weights.boltw> [metal|vulkan|cpu] [seconds] [runs] [workers] [lanes]
//
// Wall time of separating a whole track with HTDemucs (MAXX-108; target: 4 s
// for a 4-minute track on Metal). Research-only weights, so the file is an
// argument and nothing runs without it. The track is synthetic: the network
// does the same work for any input. Prints the load average before each run:
// a number taken on a busy machine is not a clean one.

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "bolt/bolt_scheduler.h"
#include "bolt/models/separation/separate.h"

namespace {

using namespace bolt::models;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kMaxRuns = 100, kMaxSeconds = 3600;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

double load_average() {
#if defined(_WIN32)
    return -1.0;
#else
    double v[1] = {-1.0};
    return getloadavg(v, 1) == 1 ? v[0] : -1.0;
#endif
}

std::vector<float> track(uint64_t frames, uint32_t rate) {
    std::vector<float> v(2 * frames);
    uint32_t rng = 1;
    for (uint64_t i = 0; i < frames; ++i) {
        const double t = static_cast<double>(i) / rate, beat = std::fmod(t, 0.5);
        rng = rng * 1664525u + 1013904223u;
        const double noise = static_cast<double>(rng) / 2147483648.0 - 1.0;
        const double s = 0.4 * std::exp(-beat * 18) * std::sin(300 * beat) + 0.2 * std::sin(2 * 3.141592653589793 * 55 * t) + 0.05 * noise;
        v[i] = static_cast<float>(s + 0.1 * std::sin(2764.6 * t));
        v[frames + i] = static_cast<float>(s);
    }
    return v;
}

int bench(Htdemucs* m, bolt::compute::DeviceCtx* ctx, uint32_t seconds, uint32_t runs) {
    const HtdemucsConfig& c = htdemucs_config(m);
    if (c.audio_channels != 2) return 1;
    const uint64_t frames = uint64_t{seconds} * c.samplerate;
    const std::vector<float> mix = track(frames, c.samplerate);
    std::vector<float> out(frames * c.sources * 2u);
    const float* in[2] = {mix.data(), mix.data() + frames};
    float* planes[kHtdemucsMaxSources * 2u];
    for (uint32_t p = 0; p < c.sources * 2u; ++p) planes[p] = out.data() + p * frames;
    std::printf("%s: %u s of audio, %u lanes, arena %.0f MiB\n", ctx->caps.name, seconds, htdemucs_lanes(m), static_cast<double>(htdemucs_arena_bytes(m)) / 1048576.0);
    double best = 1e30;
    for (uint32_t r = 0; r < runs; ++r) {
        const double load = load_average();
        ModelError err;
        const Clock::time_point t0 = Clock::now();
        if (separate(m, in, frames, planes, {}, &err) != ModelStatus::Ok) {
            std::printf("separate: %s\n", err.text);
            return 1;
        }
        const double s = since(t0);
        best = s < best ? s : best;
        std::printf("run %u: %.3f s (%.1fx real time), load average %.1f\n", r + 1u, s, seconds / s, load);
    }
    std::printf("best: %.3f s\n", best);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: bench_htdemucs_gpu <weights.boltw> [metal|vulkan|cpu] [seconds=240] [runs=3] [workers=8] [lanes=0: the model's own]\n");
        return 2;
    }
    const char* name = argc > 2 ? argv[2] : "metal";
    const bolt::Device device = std::strcmp(name, "cpu") == 0 ? bolt::Device::CPU
                                : std::strcmp(name, "vulkan") == 0 ? bolt::Device::Vulkan : bolt::Device::Metal;
    const int seconds = argc > 3 ? std::atoi(argv[3]) : 240, runs = argc > 4 ? std::atoi(argv[4]) : 3, workers = argc > 5 ? std::atoi(argv[5]) : 8,
              lanes = argc > 6 ? std::atoi(argv[6]) : 0;
    if (seconds < 1 || seconds > int{kMaxSeconds} || runs < 1 || runs > int{kMaxRuns} || workers < 1 || lanes < 0) return 2;
    bolt::Scheduler sched;
    if (!sched.init(static_cast<uint32_t>(workers))) return 1;
    bolt::compute::DeviceOpenOptions o;
    o.scheduler = &sched;
    bolt::compute::DeviceCtx ctx;
    int rc = 1;
    if (device_open(device, &o, &ctx) == bolt::compute::DevStatus::Ok) {
        HtdemucsLoadOptions lo;
        lo.allow_research_weights = true;
        lo.lanes = static_cast<uint32_t>(lanes);
        Htdemucs* m = nullptr;
        ModelError err;
        const Clock::time_point t0 = Clock::now();
        if (htdemucs_load(argv[1], &ctx, lo, &m, &err) == ModelStatus::Ok) {
            std::printf("load: %.3f s\n", since(t0));
            rc = bench(m, &ctx, static_cast<uint32_t>(seconds), static_cast<uint32_t>(runs));
        } else {
            std::printf("htdemucs_load: %s\n", err.text);
        }
        htdemucs_destroy(m);
        device_close(&ctx);
    } else {
        std::printf("device_open: %s\n", ctx.error);
    }
    sched.shutdown();
    return rc;
}
