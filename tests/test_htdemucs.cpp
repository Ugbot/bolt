// test_htdemucs.cpp — the HTDemucs graph and chunked separation (MAXX-107)
// on small random networks, against an independent double-precision forward
// pass (htdemucs_test_util.h). No published weights are needed.

#include "bolt/models/separation/separate.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>

#include "alloc_counter.h"
#include "bolt/bolt_scheduler.h"
#include "htdemucs_test_util.h"

namespace {

using namespace bolt::models;
using namespace htd_test;
using bolt::compute::DeviceCtx;
using bolt::compute::DeviceOpenOptions;
using bolt::compute::DevStatus;

std::vector<float> noise(size_t n, uint64_t seed, float dc = 0.05f) {
    Rng r{seed * 77u + 5u};
    std::vector<float> v(n);
    float low = 0;
    for (float& f : v) f = dc + 0.4f * (low = 0.8f * low + 0.3f * r.next());
    return v;
}

struct Fixture {
    std::string path;
    bolt::Scheduler sched;
    bool scheduled = false;
    DeviceCtx ctx;
    Htdemucs* model = nullptr;
    ModelError err;

    explicit Fixture(uint32_t workers = 0, bolt::Device device = bolt::Device::CPU) {
        static int serial = 0;  // two fixtures of one test map different files
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        path = (std::filesystem::temp_directory_path() / (std::string("bolt_htdemucs_") + info->name() + "_" + std::to_string(serial++) + ".boltw")).string();
        DeviceOpenOptions o;
        if (workers != 0) {
            scheduled = sched.init(workers);
            EXPECT_TRUE(scheduled);
            o.scheduler = &sched;
        }
        const DevStatus st = device_open(device, &o, &ctx);
        // No GPU on this machine: the caller sees a closed context.
        EXPECT_TRUE(st == DevStatus::Ok || (device != bolt::Device::CPU && st == DevStatus::Unavailable)) << ctx.error;
    }
    ~Fixture() {
        htdemucs_destroy(model);
        device_close(&ctx);
        if (scheduled) sched.shutdown();
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    ModelStatus load(const Params& p, const std::vector<WeightsConfigEntry>& config, bool half = true, WeightsLicence l = WeightsLicence::Own,
                     HtdemucsLoadOptions o = {}) {
        EXPECT_EQ(write_model(path, p, config, half, l), WeightsStatus::Ok);
        return htdemucs_load(path.c_str(), &ctx, o, &model, &err);
    }
    std::vector<float> forward(const std::vector<float>& mix) {
        const HtdemucsConfig& c = htdemucs_config(model);
        EXPECT_EQ(mix.size(), size_t{c.audio_channels} * c.segment);
        std::memcpy(htdemucs_input(model), mix.data(), mix.size() * 4);
        EXPECT_EQ(htdemucs_forward(model, &err), ModelStatus::Ok) << err.text;
        const float* y = htdemucs_output(model);
        return std::vector<float>(y, y + mix.size() * c.sources);
    }
};

TEST(Htdemucs, MatchesTheReferenceForwardPass) {
    Spec base;
    Spec deeper = base;  // three layers, mono, one source, other sizes
    deeper.depth = 3, deeper.nfft = 2048, deeper.audio = 1, deeper.sources = 1, deeper.layers = 2;
    deeper.channels = 4, deeper.bottom = 12, deeper.heads = 3, deeper.hidden = 18, deeper.seg_num = 5555;
    for (const Spec& s : {base, deeper}) {
        const Params p = make_params(s, 3);
        const std::vector<float> mix = noise(size_t{s.audio} * s.segment(), 1);
        const D want = Ref{s, p}.forward(mix);
        for (bool half : {true, false}) {
            Fixture f;
            ASSERT_EQ(f.load(p, make_config(s), half), ModelStatus::Ok) << f.err.text;
            const std::vector<float> got = f.forward(mix);
            ASSERT_EQ(got.size(), want.size());
            const double snr = snr_db(got.data(), want.data(), want.size());
            RecordProperty(half ? "snr_db_f16" : "snr_db_f32", std::to_string(snr));
            EXPECT_GT(snr, 100.0) << "depth " << s.depth;
        }
    }
}

TEST(Htdemucs, SameBitsOnRepeatAndAtAnyWorkerCount) {
    const Spec s;
    const Params p = make_params(s, 4);
    const std::vector<float> mix = noise(size_t{2} * s.segment(), 2), other = noise(size_t{2} * s.segment(), 3);
    std::vector<float> first;
    for (uint32_t workers : {0u, 1u, 3u, 4u}) {
        Fixture f(workers);
        ASSERT_EQ(f.load(p, make_config(s)), ModelStatus::Ok) << f.err.text;
        const std::vector<float> a = f.forward(mix);
        (void)f.forward(other);  // nothing carries over between chunks
        const std::vector<float> b = f.forward(mix);
        EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * 4), 0);
        EXPECT_EQ(std::memcmp(htdemucs_input(f.model), mix.data(), mix.size() * 4), 0) << "input was modified";
        if (first.empty()) first = a;
        EXPECT_EQ(std::memcmp(a.data(), first.data(), a.size() * 4), 0) << workers;
    }
}

struct Taps {
    std::vector<std::string> names;
    std::vector<float> last;
};
void on_tap(void* user, const char* name, const float* data, uint64_t n) noexcept {
    Taps* t = static_cast<Taps*>(user);
    t->names.push_back(name);
    t->last.assign(data, data + n);
}

TEST(Htdemucs, TapSeesEveryLayerAndChangesNothing) {
    const Spec s;  // depth 2
    Fixture f;
    ASSERT_EQ(f.load(make_params(s, 4), make_config(s)), ModelStatus::Ok) << f.err.text;
    const std::vector<float> mix = noise(size_t{2} * s.segment(), 2), plain = f.forward(mix);
    Taps t;
    htdemucs_set_tap(f.model, &on_tap, &t);
    EXPECT_EQ(f.forward(mix), plain);
    const std::vector<std::string> want = {"x", "tx", "enc0", "tenc0", "enc1", "tenc1", "cross", "tcross", "dec0", "tdec0", "dec1", "tdec1"};
    EXPECT_EQ(t.names, want);
    EXPECT_EQ(t.last.size(), plain.size());  // tdec<last> is the time branch's output
    htdemucs_set_tap(f.model, nullptr, nullptr);
    t.names.clear();
    EXPECT_EQ(f.forward(mix), plain);
    EXPECT_TRUE(t.names.empty());
}

TEST(Htdemucs, SilenceIsFinite) {
    const Spec s;
    Fixture f;
    ASSERT_EQ(f.load(make_params(s, 5), make_config(s)), ModelStatus::Ok) << f.err.text;
    for (float v : f.forward(std::vector<float>(size_t{2} * s.segment(), 0.0f))) ASSERT_TRUE(std::isfinite(v));
}

// Chunking and weights against demucs' apply_model, written out directly.
TEST(Separate, MatchesOverlapAddOfTheForwardPass) {
    const Spec s;
    Fixture f(3);
    ASSERT_EQ(f.load(make_params(s, 6), make_config(s)), ModelStatus::Ok) << f.err.text;
    const int64_t seg = s.segment(), stride = static_cast<int64_t>(0.75 * static_cast<double>(seg));
    for (int64_t n : {int64_t{2600}, seg, int64_t{300}, int64_t{1}}) {
        const std::vector<float> mix = noise(static_cast<size_t>(2 * n), 7);
        std::vector<D> want(6, D(static_cast<size_t>(n)));
        D sum(static_cast<size_t>(n));
        for (int64_t off = 0; off < n; off += stride) {
            const int64_t len = std::min(seg, n - off), start = off - (seg - len) / 2;
            std::vector<float> chunk(static_cast<size_t>(2 * seg));
            for (int64_t i = 0; i < 2 * seg; ++i) {
                const int64_t t = start + i % seg;
                if (t >= 0 && t < n) chunk[static_cast<size_t>(i)] = mix[static_cast<size_t>(i / seg * n + t)];
            }
            const std::vector<float> y = f.forward(chunk);
            for (int64_t i = 0; i < len; ++i) {
                const double w = static_cast<double>(i < seg / 2 ? i + 1 : seg - i) / static_cast<double>(seg - seg / 2);
                sum[static_cast<size_t>(off + i)] += w;
                for (size_t p = 0; p < 6; ++p) want[p][static_cast<size_t>(off + i)] += w * y[p * static_cast<size_t>(seg) + static_cast<size_t>((seg - len) / 2 + i)];
            }
        }
        std::vector<float> out(static_cast<size_t>(6 * n), 99.0f);
        const float* in[2] = {mix.data(), mix.data() + n};
        float* planes[6];
        for (int64_t p = 0; p < 6; ++p) planes[p] = out.data() + p * n;
        SeparateOptions o;
        o.normalize = false;
        ASSERT_EQ(separate(f.model, in, static_cast<uint64_t>(n), planes, o, &f.err), ModelStatus::Ok) << f.err.text;
        for (size_t p = 0; p < 6; ++p) {
            for (size_t i = 0; i < static_cast<size_t>(n); ++i) ASSERT_NEAR(planes[p][i], want[p][i] / sum[i], 1e-4) << n << " " << p << " " << i;
        }
    }
}

TEST(Separate, NormalisationFollowsTheTrackLevel) {
    const Spec s;
    Fixture f;
    ASSERT_EQ(f.load(make_params(s, 8), make_config(s)), ModelStatus::Ok) << f.err.text;
    const size_t n = 1500;
    std::vector<float> a = noise(2 * n, 9), b = a;
    for (float& v : b) v = v * 0.125f + 0.5f;  // same track, quieter, offset
    std::vector<float> ya(6 * n), yb(6 * n);
    for (auto io : {std::make_pair(&a, &ya), std::make_pair(&b, &yb)}) {
        const float* in[2] = {io.first->data(), io.first->data() + n};
        float* out[6];
        for (size_t p = 0; p < 6; ++p) out[p] = io.second->data() + p * n;
        ASSERT_EQ(separate(f.model, in, n, out, {}, &f.err), ModelStatus::Ok);
    }
    for (size_t i = 0; i < ya.size(); ++i) ASSERT_NEAR(yb[i], ya[i] * 0.125f + 0.5f, 2e-4) << i;
}

struct Progress {
    uint64_t last = 0;
    uint32_t calls = 0, stop_after = ~0u;
};
bool on_progress(void* user, uint64_t done, uint64_t total) noexcept {
    Progress* p = static_cast<Progress*>(user);
    if (done <= p->last || done > total) p->stop_after = 0;  // reported below as a wrong call count
    p->last = done;
    return ++p->calls < p->stop_after;
}

TEST(Separate, ReportsProgressCancelsAndRefusesBadArguments) {
    const Spec s;
    Fixture f;
    ASSERT_EQ(f.load(make_params(s, 8), make_config(s)), ModelStatus::Ok) << f.err.text;
    const uint64_t n = 2600;
    std::vector<float> mix = noise(2 * n, 9), y(6 * n);
    const float* in[2] = {mix.data(), mix.data() + n};
    float* out[6];
    for (size_t p = 0; p < 6; ++p) out[p] = y.data() + p * n;
    Progress p;
    SeparateOptions o;
    o.progress = &on_progress;
    o.user = &p;
    EXPECT_EQ(separate(f.model, in, n, out, o, &f.err), ModelStatus::Ok);
    EXPECT_EQ(p.calls, 4u);  // offsets 0, 752, 1504, 2256
    EXPECT_EQ(p.last, n);
    p = Progress{};
    p.stop_after = 2;
    EXPECT_EQ(separate(f.model, in, n, out, o, &f.err), ModelStatus::Cancelled);
    EXPECT_EQ(p.calls, 2u);
    o.overlap = 1.0f;
    EXPECT_EQ(separate(f.model, in, n, out, o, &f.err), ModelStatus::InvalidArg);
    EXPECT_EQ(separate(f.model, in, 0, out, {}, &f.err), ModelStatus::InvalidArg);
    EXPECT_EQ(separate(nullptr, in, n, out, {}, &f.err), ModelStatus::InvalidArg);
}

TEST(AllocCounter, SeesEveryKindOfAllocation) {
    alloc_counter_start();
    const uint64_t start = alloc_calls();
    int* volatile plain = new int(1);
    const uint64_t after_new = alloc_calls();
    struct alignas(256) Wide { char c[256]; };
    Wide* volatile wide = new Wide;
    const uint64_t after_aligned = alloc_calls();
    void* volatile raw = std::malloc(64);
    const uint64_t after_malloc = alloc_calls();
    void* volatile port = bolt_aligned_alloc(64, 4096);
    const uint64_t after_port = alloc_calls();
    alloc_counter_stop();
    delete plain;
    delete wide;
    std::free(raw);
    bolt_aligned_free(port);
    EXPECT_GT(after_new, start);
    EXPECT_GT(after_aligned, after_new);
    if (!alloc_counter_sees_malloc()) return;  // operator new only on this platform
    EXPECT_GT(after_malloc, after_aligned);
    EXPECT_GT(after_port, after_malloc);
}

TEST(Separate, AllocatesNothingPerChunk) {
    const Spec s;
    Fixture f(3);
    ASSERT_EQ(f.load(make_params(s, 10), make_config(s)), ModelStatus::Ok) << f.err.text;
    const uint64_t n = 5000;
    std::vector<float> mix = noise(2 * n, 11), y(6 * n);
    const float* in[2] = {mix.data(), mix.data() + n};
    float* out[6];
    for (size_t p = 0; p < 6; ++p) out[p] = y.data() + p * n;
    alloc_counter_settle(&f.sched, 3);
    alloc_counter_start();
    const uint64_t before = alloc_calls();
    const ModelStatus st = separate(f.model, in, n, out, {}, &f.err);
    const uint64_t after = alloc_calls();
    alloc_counter_stop();
    EXPECT_EQ(st, ModelStatus::Ok);
    EXPECT_EQ(after, before);
}

// Several chunks at once: the bits of separate(), progress in track order,
// cancelling, and no allocation.
TEST(SeparateLanes, IsSeparateWithChunksInFlight) {
    const Spec s;
    const uint64_t n = 9000;  // twelve chunks
    const std::vector<float> mix = noise(2 * n, 13);
    const float* in[2] = {mix.data(), mix.data() + n};
    std::vector<float> want(6 * n), got(6 * n);
    float *a[6], *b[6];
    for (size_t p = 0; p < 6; ++p) a[p] = want.data() + p * n, b[p] = got.data() + p * n;
    std::array<Fixture, 5> f;
    std::array<Htdemucs*, 5> models{};
    for (size_t i = 0; i < f.size(); ++i) {
        ASSERT_EQ(f[i].load(make_params(s, 14), make_config(s)), ModelStatus::Ok) << f[i].err.text;
        models[i] = f[i].model;
    }
    ASSERT_EQ(separate(f[0].model, in, n, a, {}, &f[0].err), ModelStatus::Ok);
    bolt::Scheduler pool;
    ASSERT_TRUE(pool.init(5));
    alloc_counter_settle(&pool, 5);
    ModelError err;
    for (uint32_t lanes : {1u, 2u, 5u}) {
        Progress p;
        SeparateOptions o;
        o.progress = &on_progress;
        o.user = &p;
        std::fill(got.begin(), got.end(), -1.0f);
        alloc_counter_start();
        const uint64_t before = alloc_calls();
        const ModelStatus st = separate_lanes(models.data(), lanes, &pool, in, n, b, o, &err);
        const uint64_t after = alloc_calls();
        alloc_counter_stop();
        EXPECT_EQ(st, ModelStatus::Ok) << err.text;
        EXPECT_EQ(after, before) << lanes;
        EXPECT_EQ(p.calls, 12u);
        EXPECT_EQ(p.last, n);
        EXPECT_EQ(std::memcmp(got.data(), want.data(), want.size() * sizeof(float)), 0) << lanes;
        p = Progress{};
        p.stop_after = 3;
        EXPECT_EQ(separate_lanes(models.data(), lanes, &pool, in, n, b, o, &err), ModelStatus::Cancelled);
        EXPECT_EQ(p.calls, 3u);
    }
    EXPECT_EQ(separate_lanes(models.data(), 0, &pool, in, n, b, {}, &err), ModelStatus::InvalidArg);
    EXPECT_EQ(separate_lanes(models.data(), 2, nullptr, in, n, b, {}, &err), ModelStatus::InvalidArg);
    models[1] = models[0];
    EXPECT_EQ(separate_lanes(models.data(), 2, &pool, in, n, b, {}, &err), ModelStatus::InvalidArg);
    models[1] = nullptr;
    EXPECT_EQ(separate_lanes(models.data(), 2, &pool, in, n, b, {}, &err), ModelStatus::InvalidArg);
    pool.shutdown();
}

// ---- load refusals ------------------------------------------------------------

TEST(HtdemucsLoad, ResearchWeightsNeedAnOptIn) {
    const Spec s;
    const Params p = make_params(s, 12);
    for (WeightsLicence l : {WeightsLicence::ResearchOnly, WeightsLicence::AuthorDeclaredMit}) {
        Fixture f;
        EXPECT_EQ(f.load(p, make_config(s), true, l), ModelStatus::Licence);
        EXPECT_EQ(f.model, nullptr);
        HtdemucsLoadOptions o;
        o.allow_research_weights = true;
        o.verify_weights = true;
        EXPECT_EQ(f.load(p, make_config(s), true, l, o), ModelStatus::Ok) << f.err.text;
        EXPECT_STREQ(htdemucs_config(f.model).source_names[1], "s1");
        EXPECT_GT(htdemucs_arena_bytes(f.model), 0u);
    }
}

TEST(HtdemucsLoad, EveryMissingOrMisshapenTensorIsRefused) {
    const Spec s;
    const Params good = make_params(s, 13);
    for (const auto& kv : good) {
        Params p = good;
        p.erase(kv.first);
        Fixture f;
        ASSERT_EQ(f.load(p, make_config(s)), ModelStatus::BadWeights) << kv.first;
        ASSERT_NE(std::strstr(f.err.text, kv.first.c_str()), nullptr) << f.err.text;
        p = good;
        p[kv.first].dims[0] += 1;
        p[kv.first].v.resize(p[kv.first].v.size() * 2 + 1);
        ASSERT_EQ(f.load(p, make_config(s)), ModelStatus::BadWeights) << kv.first;
    }
    Params extra = good;
    extra["encoder.9.lstm.weight"] = Param{{1}, {1.0f}};
    Fixture f;
    EXPECT_EQ(f.load(extra, make_config(s)), ModelStatus::Unsupported);
    EXPECT_EQ(htdemucs_load("/nonexistent.boltw", &f.ctx, {}, &f.model, &f.err), ModelStatus::IoError);
}

// Without padding (kernel / 4 == 0) a layer does not keep bins / stride, so
// the layout would not match the convolutions. Every tensor shape agrees here.
TEST(HtdemucsLoad, StrideOneIsRefused) {
    Spec s;
    s.stride = 1, s.kernel = 2;
    Fixture f;
    EXPECT_EQ(f.load(make_params(s, 15), make_config(s)), ModelStatus::Unsupported);
}

// Demucs takes int(segment * samplerate) in double precision; 0.7f * 1000
// is below 700.
TEST(HtdemucsLoad, FloatSegmentIsNotNarrowed) {
    const Spec s;
    std::vector<WeightsConfigEntry> c = make_config(s);
    for (WeightsConfigEntry& e : c) if (std::strcmp(e.key, "segment") == 0) e = entry("segment", WeightsConfigType::Float, 0, 0.7);
    Fixture f;
    ASSERT_EQ(f.load(make_params(s, 16), c), ModelStatus::Ok) << f.err.text;
    EXPECT_EQ(htdemucs_config(f.model).segment, 700u);
}

TEST(HtdemucsLoad, OtherConfigurationsAreRefused) {
    const Spec s;
    const Params p = make_params(s, 14);
    const auto status = [&](const char* key, auto change) {
        std::vector<WeightsConfigEntry> c = make_config(s);
        for (WeightsConfigEntry& e : c) if (std::strcmp(e.key, key) == 0) change(e);
        Fixture f;
        const ModelStatus st = f.load(p, c);
        if (st != ModelStatus::Ok) EXPECT_EQ(f.model, nullptr);
        return st;
    };
    const auto set = [](int64_t v) { return [v](WeightsConfigEntry& e) { e.i[0] = v; }; };
    EXPECT_EQ(status("cac", set(1)), ModelStatus::Ok);
    for (const char* k : {"cac", "rewrite", "t_norm_first", "t_norm_in", "t_norm_out", "t_layer_scale", "t_gelu"}) EXPECT_EQ(status(k, set(0)), ModelStatus::Unsupported) << k;
    for (const char* k : {"t_cross_first", "t_group_norm", "t_sparse_self_attn"}) EXPECT_EQ(status(k, set(1)), ModelStatus::Unsupported) << k;
    EXPECT_EQ(status("norm_starts", set(1)), ModelStatus::Unsupported);
    EXPECT_EQ(status("multi_freqs", set(2)), ModelStatus::Unsupported);
    EXPECT_EQ(status("nfft", set(500)), ModelStatus::Unsupported);
    EXPECT_EQ(status("nfft", set(64)), ModelStatus::Unsupported);
    EXPECT_EQ(status("depth", set(4)), ModelStatus::Unsupported);
    EXPECT_EQ(status("depth", set(int64_t{1} << 40)), ModelStatus::Unsupported);
    EXPECT_EQ(status("t_heads", set(3)), ModelStatus::Unsupported);
    EXPECT_EQ(status("freq_emb", [](WeightsConfigEntry& e) { e.f = 1e300; }), ModelStatus::BadWeights);
    EXPECT_EQ(status("segment", set(1)), ModelStatus::Unsupported);
    EXPECT_EQ(status("sources", set(9)), ModelStatus::BadWeights);
    EXPECT_EQ(status("channels", set(16)), ModelStatus::BadWeights);  // shapes disagree
    EXPECT_EQ(status("klass", [](WeightsConfigEntry& e) { std::memset(e.str, 0, sizeof(e.str)); std::memcpy(e.str, "demucs.hdemucs HDemucs", 22); }), ModelStatus::Unsupported);
    EXPECT_EQ(status("growth", [](WeightsConfigEntry& e) { e.key[0] = 'x'; }), ModelStatus::BadWeights);
}

// ---- GPUs ----------------------------------------------------------------------
// Last, because the tests that count allocations count the whole process, and
// once a GPU has been opened the Metal driver allocates on a timer thread
// (-[IOGPUMetalDevice periodicUpdateResourcePoolPurgeability]).

// Every compiled GPU backend against the CPU and against itself (MAXX-108,
// MAXX-109). The published weights are checked in test_htdemucs_weights.cpp.
TEST(HtdemucsOnGpus, MatchTheCpu) {
    Spec deeper;
    deeper.depth = 3, deeper.nfft = 2048, deeper.layers = 2, deeper.channels = 4, deeper.bottom = 12, deeper.heads = 3, deeper.hidden = 18, deeper.seg_num = 5555;
    uint32_t ran = 0;
    for (bolt::Device d : {bolt::Device::Metal, bolt::Device::Vulkan}) {
        if (!bolt::compute::device_compiled(d)) continue;
        for (const Spec& s : {Spec{}, deeper}) {
            Fixture cpu, gpu(3, d);
            if (!gpu.ctx.open || !device_supports(&gpu.ctx, bolt::compute::OpKind::Gemm)) continue;
            const Params p = make_params(s, 17);
            const std::vector<float> mix = noise(size_t{s.audio} * s.segment(), 18), other = noise(size_t{s.audio} * s.segment(), 19);
            ASSERT_EQ(cpu.load(p, make_config(s)), ModelStatus::Ok) << cpu.err.text;
            ASSERT_EQ(gpu.load(p, make_config(s)), ModelStatus::Ok) << gpu.err.text;
            const std::vector<float> want = cpu.forward(mix), got = gpu.forward(mix);
            (void)gpu.forward(other);
            const std::vector<float> again = gpu.forward(mix);
            const double snr = snr_db(got.data(), D(want.begin(), want.end()).data(), want.size());
            RecordProperty((std::string("snr_db_") + (d == bolt::Device::Metal ? "metal_" : "vulkan_") + std::to_string(s.depth)).c_str(), std::to_string(snr));
            EXPECT_GT(snr, 100.0) << "device " << static_cast<int>(d) << " depth " << s.depth;
            EXPECT_EQ(std::memcmp(got.data(), again.data(), got.size() * 4), 0) << "device " << static_cast<int>(d);
            ++ran;
        }
    }
    if (ran == 0) GTEST_SKIP() << "no GPU backend with a device";
}

// The same bits with one, two and three chunks in flight, and after a cancel
// that leaves a chunk in flight, on every compiled backend.
TEST(HtdemucsOnGpus, LanesDoNotChangeTheOutput) {
    const Spec s;
    const Params p = make_params(s, 12);
    const uint64_t n = 5000;
    const std::vector<float> mix = noise(2 * n, 13);
    const float* in[2] = {mix.data(), mix.data() + n};
    for (bolt::Device d : {bolt::Device::CPU, bolt::Device::Metal, bolt::Device::Vulkan}) {
        if (!bolt::compute::device_compiled(d)) continue;
        SCOPED_TRACE(static_cast<int>(d));
        std::vector<float> first;
        for (uint32_t lanes : {1u, 2u, 3u}) {
            Fixture f(3, d);
            if (!f.ctx.open || !device_supports(&f.ctx, bolt::compute::OpKind::Gemm)) continue;
            HtdemucsLoadOptions lo;
            lo.lanes = lanes;
            ASSERT_EQ(f.load(p, make_config(s), true, WeightsLicence::Own, lo), ModelStatus::Ok) << f.err.text;
            ASSERT_EQ(htdemucs_lanes(f.model), lanes);
            EXPECT_EQ(htdemucs_end(f.model, 0, &f.err), ModelStatus::InvalidArg) << "idle lane";
            EXPECT_EQ(htdemucs_begin(f.model, lanes, &f.err), ModelStatus::InvalidArg) << "no such lane";
            std::vector<float> y(6 * n);
            float* out[6];
            for (size_t k = 0; k < 6; ++k) out[k] = y.data() + k * n;
            Progress stop;
            stop.stop_after = 2;
            SeparateOptions o;
            o.progress = &on_progress, o.user = &stop;
            EXPECT_EQ(separate(f.model, in, n, out, o, &f.err), ModelStatus::Cancelled);
            ASSERT_EQ(separate(f.model, in, n, out, {}, &f.err), ModelStatus::Ok) << f.err.text;
            if (first.empty()) first = y;
            EXPECT_EQ(std::memcmp(y.data(), first.data(), y.size() * 4), 0) << lanes << " lanes";
            ASSERT_EQ(htdemucs_begin(f.model, 0, &f.err), ModelStatus::Ok);
            EXPECT_EQ(htdemucs_begin(f.model, 0, &f.err), ModelStatus::InvalidArg) << "busy lane";
            EXPECT_EQ(htdemucs_end(f.model, 0, &f.err), ModelStatus::Ok);
        }
    }
    Fixture f;
    HtdemucsLoadOptions lo;
    lo.lanes = kHtdemucsMaxLanes + 1u;
    EXPECT_EQ(f.load(p, make_config(s), true, WeightsLicence::Own, lo), ModelStatus::InvalidArg);
}

}  // namespace
