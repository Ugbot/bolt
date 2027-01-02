// test_htdemucs_weights.cpp <htdemucs.boltw> — the published HTDemucs
// weights on a synthetic mix (MAXX-107). Research-only weights: registered
// only with BOLT_ALLOW_RESEARCH_WEIGHTS and BOLT_HTDEMUCS_TH.
//
// This is not a parity test: no reference output exists yet. It checks what
// a wrongly wired network cannot do by accident: the four stems add up to
// the mix, a bass line lands in "bass" and a drum loop in "drums". It also
// checks that the bits do not depend on the worker count, and prints times.
// Every compiled GPU backend with a device then runs the same mix twice: at
// least 60 dB SNR against the CPU on every stem, drums and bass SDR within
// 0.1 dB of the CPU's, and the same bits twice
// (MAXX-108, MAXX-109).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "bolt/bolt_scheduler.h"
#include "bolt/models/separation/separate.h"

using namespace bolt::models;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr uint32_t kRate = 44100, kFrames = kRate * 12;

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
double white() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return static_cast<double>(g_rng >> 11) / 4503599627370496.0 - 1.0;
}

// 120 BPM: kick on every beat, noise snare on 2 and 4, eighth-note hats.
std::vector<float> drum_loop() {
    std::vector<float> v(kFrames);
    for (uint32_t i = 0; i < kFrames; ++i) {
        const double t = static_cast<double>(i) / kRate, beat = std::fmod(t, 0.5), bar = std::fmod(t, 1.0), eighth = std::fmod(t, 0.25);
        const double kick = std::exp(-beat * 18) * std::sin(2 * kPi * (50 * beat + 6 * (1 - std::exp(-beat * 40))));
        const double snare = bar >= 0.5 ? std::exp(-(bar - 0.5) * 22) * (0.6 * white() + 0.4 * std::sin(2 * kPi * 190 * (bar - 0.5))) : 0.0;
        v[i] = static_cast<float>(0.5 * kick + 0.35 * snare + 0.1 * std::exp(-eighth * 60) * white());
    }
    return v;
}

// A plucked, low-passed saw line on E1 G1 A1 D2.
std::vector<float> bass_line() {
    const double notes[4] = {41.2, 49.0, 55.0, 73.4};
    std::vector<float> v(kFrames);
    double phase = 0;
    for (uint32_t i = 0; i < kFrames; ++i) {
        const double t = static_cast<double>(i) / kRate, f = notes[static_cast<uint32_t>(t / 0.5) % 4], n = std::fmod(t, 0.5);
        phase += f / kRate;
        double s = 0;
        for (uint32_t h = 1; h <= 12; ++h) s += std::sin(2 * kPi * h * phase) / h * std::exp(-0.25 * h);
        v[i] = static_cast<float>(0.35 * s * std::exp(-n * 3) * std::min(1.0, n * 200));
    }
    return v;
}

struct Separation {
    std::vector<float> out = std::vector<float>(8ull * kFrames);
    double load_s = 0, run_s = 0;
    uint64_t arena = 0;
};

bool run(const char* path, bolt::Device device, uint32_t workers, const std::vector<float>& mix, Separation* r) {
    using clock = std::chrono::steady_clock;
    bolt::Scheduler sched;
    if (!sched.init(workers)) return false;
    bolt::compute::DeviceOpenOptions o;
    o.scheduler = &sched;
    o.wait_timeout_ns = 3600ull * 1000000000ull;  // Mesa's software driver takes minutes for a chunk
    bolt::compute::DeviceCtx ctx;
    if (device_open(device, &o, &ctx) != bolt::compute::DevStatus::Ok) {
        std::printf("device_open: %s\n", ctx.error);
        sched.shutdown();
        return false;
    }
    HtdemucsLoadOptions lo;
    lo.allow_research_weights = true;
    Htdemucs* m = nullptr;
    ModelError err;
    const auto t0 = clock::now();
    ModelStatus st = htdemucs_load(path, &ctx, lo, &m, &err);
    const auto t1 = clock::now();
    if (st == ModelStatus::Ok) {
        const float* in[2] = {mix.data(), mix.data()};
        float* out[8];
        for (uint32_t p = 0; p < 8; ++p) out[p] = r->out.data() + uint64_t{p} * kFrames;
        st = separate(m, in, kFrames, out, {}, &err);
        r->arena = htdemucs_arena_bytes(m);
    }
    r->load_s = std::chrono::duration<double>(t1 - t0).count();
    r->run_s = std::chrono::duration<double>(clock::now() - t1).count();
    if (st != ModelStatus::Ok) std::printf("%s: %s\n", model_status_name(st), err.text);
    htdemucs_destroy(m);
    device_close(&ctx);
    sched.shutdown();
    return st == ModelStatus::Ok;
}

double snr(const std::vector<float>& want, const float* got) {
    double s = 0, e = 0;
    for (uint32_t i = 0; i < kFrames; ++i) s += double{want[i]} * want[i], e += (double{got[i]} - want[i]) * (double{got[i]} - want[i]);
    return 10 * std::log10(s / e);
}

// Lowest SNR of any stem of `got` against `want`.
double worst_stem(const Separation& want, const Separation& got) {
    double worst = 1e9;
    for (uint32_t s = 0; s < 4; ++s) {
        double sig = 0, err = 0;
        for (uint64_t i = 2ull * s * kFrames; i < 2ull * (s + 1) * kFrames; ++i) {
            const double d = double{got.out[i]} - want.out[i];
            sig += double{want.out[i]} * want.out[i], err += d * d;
        }
        worst = std::min(worst, 10 * std::log10(sig / err));
    }
    return worst;
}

bool has_nn(bolt::Device device) {
    bolt::compute::DeviceCtx ctx;
    if (device_open(device, nullptr, &ctx) != bolt::compute::DevStatus::Ok) return true;  // run() reports why
    const bool nn = device_supports(&ctx, bolt::compute::OpKind::Gemm);
    device_close(&ctx);
    return nn;
}

bool check_gpus(const char* path, const std::vector<float>& mix, const std::vector<float>& drums, const std::vector<float>& bass, const Separation& cpu) {
    using namespace bolt::compute;
    DeviceInfo infos[kDeviceMaxProbe];
    const uint32_t n = device_probe(infos, kDeviceMaxProbe);
    bool ok = true;
    for (uint32_t i = 0; i < n; ++i) {
        if (infos[i].device == bolt::Device::CPU || !infos[i].compiled || !infos[i].available || !has_nn(infos[i].device)) continue;
        Separation a, b;
        if (!run(path, infos[i].device, 12, mix, &a) || !run(path, infos[i].device, 12, mix, &b)) {
            ok = false;
            continue;
        }
        const double db = worst_stem(cpu, a);
        const bool same = std::memcmp(a.out.data(), b.out.data(), a.out.size() * 4) == 0;
        std::printf("%s (%s): worst stem %.1f dB against the CPU; same bits on repeat: %s; 12 s of audio in %.2f s, %.2f s; arena %.0f MiB\n",
                    infos[i].device == bolt::Device::Metal ? "Metal" : "Vulkan", infos[i].name, db, same ? "yes" : "no", a.run_s, b.run_s,
                    static_cast<double>(a.arena) / 1048576.0);
        const uint64_t bass_at = 2ull * kFrames;
        const double dd = snr(drums, a.out.data()) - snr(drums, cpu.out.data());
        const double db_bass = snr(bass, a.out.data() + bass_at) - snr(bass, cpu.out.data() + bass_at);
        std::printf("  SDR against the CPU's: drums %+.5f dB, bass %+.5f dB\n", dd, db_bass);
        ok = ok && db >= 60.0 && same && std::fabs(dd) <= 0.1 && std::fabs(db_bass) <= 0.1;
    }
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::vector<float> drums = drum_loop(), bass = bass_line();
    std::vector<float> mix(kFrames), sum(kFrames);
    for (uint32_t i = 0; i < kFrames; ++i) mix[i] = drums[i] + bass[i];
    Separation a, b;
    if (!run(argv[1], bolt::Device::CPU, 12, mix, &a) || !run(argv[1], bolt::Device::CPU, 5, mix, &b)) return 1;
    for (uint32_t p = 0; p < 8; p += 2) for (uint32_t i = 0; i < kFrames; ++i) sum[i] += a.out[uint64_t{p} * kFrames + i];
    const double total = snr(mix, sum.data()), d = snr(drums, a.out.data()), l = snr(bass, a.out.data() + 2ull * kFrames);
    const bool same = std::memcmp(a.out.data(), b.out.data(), a.out.size() * 4) == 0;
    std::printf("stems sum to the mix: %.1f dB; drums %.1f dB; bass %.1f dB; same bits at 12 and 5 workers: %s\n", total, d, l, same ? "yes" : "no");
    std::printf("arena %.0f MiB; load %.2f s; 12 s of audio in %.2f s (12 workers), %.2f s (5 workers)\n",
                static_cast<double>(a.arena) / 1048576.0, a.load_s, a.run_s, b.run_s);
    const bool gpus = check_gpus(argv[1], mix, drums, bass, a);
    return total > 20.0 && d > 10.0 && l > 10.0 && same && gpus ? 0 : 1;
}
