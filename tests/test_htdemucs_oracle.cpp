// test_htdemucs_oracle.cpp — HTDemucs with the published weights against an
// independent implementation (MAXX-107, fixtures from MAXX-110).
//
// The references come from demucs.cpp (MIT, Eigen) run out of process on
// three clips of our own; tools/htdemucs_oracle builds and describes them.
// They and the research-only weights stay outside the repository, so every
// test here skips, saying what is missing, unless
//   - BOLT_ALLOW_RESEARCH_WEIGHTS was ON when this was configured,
//   - BOLT_HTDEMUCS_BOLTW (environment) or -DBOLT_HTDEMUCS_TH names the weights,
//   - BOLT_RESEARCH_FIXTURES_DIR (environment or -D) holds stems/<clip>/.
// tests/data/htdemucs_oracle.sha256 pins every fixture; a file that is there
// but differs is a failure, not a skip.

#include "bolt/models/separation/separate.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "alloc_counter.h"
#include "bolt/bolt_scheduler.h"
#include "bolt/crypto/sha256.h"

#ifndef BOLT_TEST_HTDEMUCS_BOLTW
#define BOLT_TEST_HTDEMUCS_BOLTW ""
#endif
#ifndef BOLT_TEST_RESEARCH_FIXTURES_DIR
#define BOLT_TEST_RESEARCH_FIXTURES_DIR ""
#endif

namespace {

using namespace bolt::models;

constexpr double kMinSnrDb = 60.0;    // stems against the oracle's
constexpr double kMaxSdrDelta = 0.1;  // dB, against the clip's true sources
const char* const kClips[] = {"house", "voice", "metal"};
const char* const kStems[] = {"drums", "bass", "other", "vocals"};

std::string setting(const char* env, const char* built_in) {
    const char* v = std::getenv(env);
    return v != nullptr && v[0] != '\0' ? v : built_in;
}
std::string weights_path() { return setting("BOLT_HTDEMUCS_BOLTW", BOLT_TEST_HTDEMUCS_BOLTW); }
std::string stems_dir() {
    const std::string d = setting("BOLT_RESEARCH_FIXTURES_DIR", BOLT_TEST_RESEARCH_FIXTURES_DIR);
    return d.empty() ? d : d + "/stems";
}

// Why the oracle tests cannot run here; empty when they can.
std::string missing() {
#ifndef BOLT_ALLOW_RESEARCH_WEIGHTS
    return "research weights are off: configure with -DBOLT_ALLOW_RESEARCH_WEIGHTS=ON";
#endif
    std::error_code ec;
    const std::string w = weights_path(), f = stems_dir();
    if (w.empty() || !std::filesystem::exists(w, ec)) return "no htdemucs .boltw at \"" + w + "\": set BOLT_HTDEMUCS_BOLTW";
    if (f.empty() || !std::filesystem::is_directory(f, ec)) return "no oracle fixtures at \"" + f + "\": set BOLT_RESEARCH_FIXTURES_DIR";
    return "";
}
#define BOLT_SKIP_WITHOUT_ORACLE()             \
    do {                                       \
        const std::string why = missing();     \
        if (!why.empty()) GTEST_SKIP() << why; \
    } while (0)

std::vector<uint8_t> read_bytes(const std::string& path) {
    std::error_code ec;
    const auto n = std::filesystem::file_size(path, ec);
    std::FILE* f = ec ? nullptr : std::fopen(path.c_str(), "rb");
    if (f == nullptr) return {};
    std::vector<uint8_t> v(static_cast<size_t>(n));
    if (std::fread(v.data(), 1, v.size(), f) != v.size()) v.clear();
    std::fclose(f);
    return v;
}

std::string sha256(const std::vector<uint8_t>& v) {
    bolt::crypto::Sha256State s;
    uint8_t d[32] = {};
    const bool ok = sha256_stream_init(&s) && sha256_stream_update(&s, v.data(), v.size()) && sha256_stream_final(&s, d);
    std::string hex;
    char two[3];
    for (uint8_t b : d) std::snprintf(two, sizeof(two), "%02x", b), hex += two;
    return ok ? hex : "";
}

// shasum lines, "<hash>  <path under stems/>".
std::map<std::string, std::string> manifest() {
    std::map<std::string, std::string> m;
    std::FILE* f = std::fopen(BOLT_TEST_DATA_DIR "/htdemucs_oracle.sha256", "r");
    char hash[65], path[256];
    while (f != nullptr && std::fscanf(f, "%64s %255s", hash, path) == 2) m[path] = hash;
    if (f != nullptr) std::fclose(f);
    return m;
}

// A float32 file under stems/, checked against the manifest.
std::vector<float> fixture(const std::string& name) {
    static const std::map<std::string, std::string> pinned = manifest();
    const std::vector<uint8_t> bytes = read_bytes(stems_dir() + "/" + name);
    const auto it = pinned.find(name);
    EXPECT_NE(it, pinned.end()) << name << " is not in the manifest";
    if (it == pinned.end()) return {};
    EXPECT_FALSE(bytes.empty()) << "cannot read " << name;
    EXPECT_EQ(sha256(bytes), it->second) << name << " is not the pinned fixture";
    std::vector<float> v(bytes.size() / 4u);
    if (!v.empty()) std::memcpy(v.data(), bytes.data(), v.size() * 4u);
    return v;
}

double power_ratio_db(const float* want, const float* got, size_t n) {
    double s = 0, e = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double{got[i]} - want[i];
        s += double{want[i]} * want[i], e += d * d;
    }
    return e == 0 ? 300.0 : 10 * std::log10(s / e);
}

struct Model {
    bolt::Scheduler sched;
    bool scheduled = false;
    bolt::compute::DeviceCtx ctx;
    Htdemucs* m = nullptr;
    ModelError err;

    explicit Model(uint32_t workers) {
        scheduled = sched.init(workers);
        bolt::compute::DeviceOpenOptions o;
        o.scheduler = &sched;
        HtdemucsLoadOptions lo;
        lo.allow_research_weights = true;
        lo.verify_weights = true;
        if (scheduled && device_open(bolt::Device::CPU, &o, &ctx) == bolt::compute::DevStatus::Ok) {
            (void)htdemucs_load(weights_path().c_str(), &ctx, lo, &m, &err);
        }
    }
    ~Model() {
        htdemucs_destroy(m);
        device_close(&ctx);
        if (scheduled) sched.shutdown();
    }
    // [drums, bass, other, vocals][left, right][frames]
    ModelStatus run(const std::vector<float>& mix, std::vector<float>* out) {
        const size_t n = mix.size() / 2;
        const float* in[2] = {mix.data(), mix.data() + n};
        float* planes[8];
        for (size_t p = 0; p < 8; ++p) planes[p] = out->data() + p * n;
        return separate(m, in, n, planes, {}, &err);
    }
};

uint32_t workers() { return std::clamp(std::thread::hardware_concurrency(), 2u, 32u); }

TEST(HtdemucsOracle, StemsMatchTheOracle) {
    BOLT_SKIP_WITHOUT_ORACLE();
    Model model(workers());
    ASSERT_NE(model.m, nullptr) << model.err.text;
    for (uint32_t s = 0; s < 4; ++s) ASSERT_STREQ(htdemucs_config(model.m).source_names[s], kStems[s]);
    for (const std::string clip : kClips) {
        const std::vector<float> mix = fixture(clip + "/mix.f32");
        ASSERT_FALSE(mix.empty());
        std::vector<float> got(4 * mix.size());
        ASSERT_EQ(model.run(mix, &got), ModelStatus::Ok) << model.err.text;
        for (size_t s = 0; s < 4; ++s) {
            const std::vector<float> want = fixture(clip + "/oracle/" + kStems[s] + ".f32");
            ASSERT_EQ(want.size(), mix.size());
            const float* mine = got.data() + s * mix.size();
            const double snr = power_ratio_db(want.data(), mine, want.size());
            EXPECT_GE(snr, kMinSnrDb) << clip << " " << kStems[s];
            std::printf("%s %-6s  SNR %.1f dB against the oracle", clip.c_str(), kStems[s], snr);
            if (std::filesystem::exists(stems_dir() + "/" + clip + "/source/" + kStems[s] + ".f32")) {
                const std::vector<float> truth = fixture(clip + "/source/" + kStems[s] + ".f32");
                ASSERT_EQ(truth.size(), mix.size());
                const double a = power_ratio_db(truth.data(), mine, truth.size()), b = power_ratio_db(truth.data(), want.data(), truth.size());
                EXPECT_LE(std::fabs(a - b), kMaxSdrDelta) << clip << " " << kStems[s];
                std::printf("; SDR %.3f dB, oracle %.3f dB", a, b);
            }
            std::printf("\n");
        }
    }
}

struct Layers {
    std::string dir;
    uint32_t seen = 0;
};
void compare_layer(void* user, const char* name, const float* data, uint64_t n) noexcept {
    Layers* l = static_cast<Layers*>(user);
    const std::vector<float> want = fixture(l->dir + name + ".f32");
    EXPECT_EQ(want.size(), n) << name;
    if (want.size() != n) return;
    const double snr = power_ratio_db(want.data(), data, want.size());
    EXPECT_GE(snr, kMinSnrDb) << l->dir << name;
    std::printf("%s%s  SNR %.1f dB\n", l->dir.c_str(), name, snr);
    l->seen++;
}

// The first chunk layer by layer, so that a mismatch names its layer.
TEST(HtdemucsOracle, EveryLayerMatchesTheOracle) {
    BOLT_SKIP_WITHOUT_ORACLE();
    Model model(workers());
    ASSERT_NE(model.m, nullptr) << model.err.text;
    for (const std::string clip : kClips) {
        std::vector<float> mix = fixture(clip + "/mix.f32");
        ASSERT_FALSE(mix.empty());
        std::vector<float> got(4 * mix.size());
        Layers l{clip + "/oracle/chunk0/", 0u};
        SeparateOptions first;
        first.user = &model;
        first.progress = [](void* user, uint64_t, uint64_t) noexcept {
            htdemucs_set_tap(static_cast<Model*>(user)->m, nullptr, nullptr);
            return false;  // one chunk is enough
        };
        htdemucs_set_tap(model.m, &compare_layer, &l);
        const size_t n = mix.size() / 2;
        const float* in[2] = {mix.data(), mix.data() + n};
        float* planes[8];
        for (size_t p = 0; p < 8; ++p) planes[p] = got.data() + p * n;
        ASSERT_EQ(separate(model.m, in, n, planes, first, &model.err), ModelStatus::Cancelled) << model.err.text;
        EXPECT_EQ(l.seen, 2u + 4u * htdemucs_config(model.m).depth + 2u);
    }
}

TEST(HtdemucsOracle, RepeatsAreBitIdenticalAtAnyWorkerCount) {
    BOLT_SKIP_WITHOUT_ORACLE();
    const std::vector<float> mix = fixture("voice/mix.f32");
    ASSERT_FALSE(mix.empty());
    std::vector<float> first(4 * mix.size()), again(4 * mix.size());
    {
        Model model(workers());
        ASSERT_NE(model.m, nullptr) << model.err.text;
        ASSERT_EQ(model.run(mix, &first), ModelStatus::Ok) << model.err.text;
        ASSERT_EQ(model.run(mix, &again), ModelStatus::Ok) << model.err.text;
        EXPECT_EQ(std::memcmp(first.data(), again.data(), first.size() * 4u), 0);
    }
    Model other(5);
    ASSERT_NE(other.m, nullptr) << other.err.text;
    ASSERT_EQ(other.run(mix, &again), ModelStatus::Ok) << other.err.text;
    EXPECT_EQ(std::memcmp(first.data(), again.data(), first.size() * 4u), 0);
    // Both chunks at once, each on one thread.
    Model a(1), b(1);
    ASSERT_NE(a.m, nullptr) << a.err.text;
    ASSERT_NE(b.m, nullptr) << b.err.text;
    Htdemucs* const lanes[2] = {a.m, b.m};
    const size_t n = mix.size() / 2;
    const float* in[2] = {mix.data(), mix.data() + n};
    float* planes[8];
    for (size_t p = 0; p < 8; ++p) planes[p] = again.data() + p * n;
    std::fill(again.begin(), again.end(), 0.0f);
    ASSERT_EQ(separate_lanes(lanes, 2, &other.sched, in, n, planes, {}, &a.err), ModelStatus::Ok) << a.err.text;
    EXPECT_EQ(std::memcmp(first.data(), again.data(), first.size() * 4u), 0);
}

TEST(HtdemucsOracle, AllocatesNothingPerChunk) {
    BOLT_SKIP_WITHOUT_ORACLE();
    Model model(workers());
    ASSERT_NE(model.m, nullptr) << model.err.text;
    const std::vector<float> mix = fixture("house/mix.f32");  // two chunks
    ASSERT_FALSE(mix.empty());
    std::vector<float> got(4 * mix.size());
    alloc_counter_settle(&model.sched, workers());
    alloc_counter_start();
    const uint64_t before = alloc_calls();
    const ModelStatus st = model.run(mix, &got);
    const uint64_t after = alloc_calls();
    alloc_counter_stop();
    EXPECT_EQ(st, ModelStatus::Ok) << model.err.text;
    EXPECT_EQ(after - before, 0u) << (alloc_counter_sees_malloc() ? "operator new, malloc and aligned calls" : "operator new calls");
}

}  // namespace
