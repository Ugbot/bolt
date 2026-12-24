// bench_htdemucs.cpp — HTDemucs source separation end to end (MAXX-107).
//
//   bench_htdemucs <htdemucs.boltw> [seconds=240] [workers=all cores] [reps=1] [lanes=0]
//
// With lanes, separate_lanes runs that many chunks at once, each on one worker.
//
// Separates a synthetic stereo track and prints, per repetition, wall and CPU
// time, the load average and a hash of the stems; then where the time went, by op kind. The
// research-only weights stay outside the repository, so CI does not run it.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <thread>
#include <vector>

#include "bolt/bolt_scheduler.h"
#include "bolt/models/separation/separate.h"

using namespace bolt::models;
using namespace bolt::compute;

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

const char* const kOpNames[kOpKindCount] = {"none", "fill", "axpy", "add", "mul", "gemm", "conv", "conv_tr", "group_norm", "layer_norm", "gelu", "sigmoid", "tanh", "glu", "scale", "scale_rows", "scale_cols", "add_rows", "softmax", "attention", "copy", "permute", "add_cols"};

OpFn g_op[kOpKindCount];
double g_seconds[kOpKindCount], g_cpu[kOpKindCount];
uint64_t g_calls[kOpKindCount], g_elems[kOpKindCount];

DevStatus timed(DeviceCtx* ctx, void* enc, const OpRecord* op) noexcept {
    const uint32_t k = static_cast<uint32_t>(op->kind);
    const std::clock_t c = std::clock();
    const double t = now_s();
    const DevStatus st = g_op[k](ctx, enc, op);
    g_seconds[k] += now_s() - t;
    g_cpu[k] += static_cast<double>(std::clock() - c) / CLOCKS_PER_SEC;
    g_calls[k]++;
    g_elems[k] += op->n;
    return st;
}

// Drums, a bass line and a chord: every stem has something to find.
std::vector<float> track(uint32_t frames) {
    std::vector<float> v(2ull * frames);
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    for (uint32_t i = 0; i < frames; ++i) {
        rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
        const double t = i / 44100.0, beat = std::fmod(t, 0.5), noise = static_cast<double>(rng >> 11) / 4503599627370496.0 - 1.0;
        const double drums = std::exp(-beat * 18) * std::sin(314.0 * beat) + 0.3 * std::exp(-std::fmod(t, 0.25) * 60) * noise;
        const double bass = std::sin(2 * 3.14159265 * 55.0 * t), pad = std::sin(2 * 3.14159265 * 440.0 * t) + std::sin(2 * 3.14159265 * 659.3 * t);
        v[i] = static_cast<float>(0.4 * drums + 0.2 * bass + 0.05 * pad);
        v[frames + i] = static_cast<float>(0.4 * drums + 0.2 * bass + 0.04 * pad);
    }
    return v;
}

// FNV-1a over the bits: equal hashes, equal stems.
uint64_t hash_of(const std::vector<float>& v) {
    uint64_t h = 14695981039346656037ull;
    for (float f : v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        h = (h ^ bits) * 1099511628211ull;
    }
    return h;
}

double load_average() {
#if defined(_WIN32)
    return -1.0;
#else
    double l[1] = {-1.0};
    (void)getloadavg(l, 1);
    return l[0];
#endif
}

}  // namespace

struct Lane {
    DeviceCtx ctx;
    Htdemucs* model = nullptr;
};

// One model on `sched`, or `lanes` models each on one thread.
bool load_models(const char* path, bolt::Scheduler* sched, std::vector<Lane>* lanes, ModelError* err) {
    HtdemucsLoadOptions lo;
    lo.allow_research_weights = true;
    for (Lane& l : *lanes) {
        DeviceOpenOptions o;
        o.scheduler = sched;
        if (device_open(bolt::Device::CPU, &o, &l.ctx) != DevStatus::Ok) return false;
        for (uint32_t k = 0; sched != nullptr && k < kOpKindCount; ++k) {
            g_op[k] = l.ctx.ops.op[k];
            if (g_op[k] != nullptr) l.ctx.ops.op[k] = &timed;
        }
        if (htdemucs_load(path, &l.ctx, lo, &l.model, err) != ModelStatus::Ok) return false;
    }
    return true;
}

void print_ops(double wall_all) {
    double ops = 0;
    for (uint32_t k = 0; k < kOpKindCount; ++k) ops += g_seconds[k];
    for (uint32_t k = 0; k < kOpKindCount; ++k) {
        if (g_calls[k] != 0u) std::printf("  %-11s %8llu calls %8.3f s %5.1f%%  %8.3f CPU-s  %6.2f G outputs\n", kOpNames[k], static_cast<unsigned long long>(g_calls[k]), g_seconds[k], 100 * g_seconds[k] / wall_all, g_cpu[k], static_cast<double>(g_elems[k]) * 1e-9);
    }
    std::printf("  %-11s %14s %8.3f s %5.1f%%\n", "host side", "", wall_all - ops, 100 * (wall_all - ops) / wall_all);
}

int main(int argc, char** argv) {
    if (argc < 2) return std::printf("usage: bench_htdemucs <htdemucs.boltw> [seconds] [workers] [reps] [lanes]\n"), 2;
    const uint32_t seconds = argc > 2 ? static_cast<uint32_t>(std::atoi(argv[2])) : 240u, frames = seconds * 44100u;
    const uint32_t workers = argc > 3 ? static_cast<uint32_t>(std::atoi(argv[3])) : std::thread::hardware_concurrency();
    const int reps = argc > 4 ? std::atoi(argv[4]) : 1;
    const uint32_t lanes = argc > 5 ? static_cast<uint32_t>(std::atoi(argv[5])) : 0u;
    bolt::Scheduler sched;
    if (frames == 0u || !sched.init(workers)) return 1;
    std::vector<Lane> models(lanes == 0u ? 1u : lanes);
    ModelError err;
    const double t0 = now_s();
    if (!load_models(argv[1], lanes == 0u ? &sched : nullptr, &models, &err)) return std::printf("%s\n", err.text), 1;
    std::printf("load %.2f s, arena %zu x %.0f MiB, %u workers, %u lanes\n", now_s() - t0, models.size(),
                static_cast<double>(htdemucs_arena_bytes(models[0].model)) / 1048576.0, workers, lanes);
    const std::vector<float> mix = track(frames);
    std::vector<float> out(8ull * frames);
    const float* in[2] = {mix.data(), mix.data() + frames};
    float* planes[8];
    for (uint32_t p = 0; p < 8; ++p) planes[p] = out.data() + uint64_t{p} * frames;
    std::vector<Htdemucs*> each;
    for (const Lane& l : models) each.push_back(l.model);
    double wall_all = 0;
    for (int r = 0; r < reps; ++r) {
        const double load = load_average(), t = now_s();
        const std::clock_t c = std::clock();
        const ModelStatus st = lanes == 0u ? separate(each[0], in, frames, planes, {}, &err) : separate_lanes(each.data(), lanes, &sched, in, frames, planes, {}, &err);
        if (st != ModelStatus::Ok) return std::printf("%s\n", err.text), 1;
        const double wall = now_s() - t, cpu = static_cast<double>(std::clock() - c) / CLOCKS_PER_SEC;
        std::printf("htdemucs %u s of audio: %.2f s wall, %.1f s CPU, load average %.1f; %.2f s per 4 minutes; stems %016llx\n", seconds, wall, cpu, load, wall * 240.0 / seconds, static_cast<unsigned long long>(hash_of(out)));
        wall_all += wall;
    }
    if (lanes == 0u) print_ops(wall_all);
    for (Lane& l : models) {
        htdemucs_destroy(l.model);
        device_close(&l.ctx);
    }
    sched.shutdown();
    return 0;
}
