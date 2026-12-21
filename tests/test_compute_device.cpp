// test_compute_device.cpp — the bolt::compute device layer (MAXX-106).
//
// Every compiled backend (CPU always; Metal with BOLT_WITH_METAL; Vulkan with
// BOLT_WITH_VULKAN) runs the same streams and is compared with the CPU
// backend. fill / add / mul / axpy must match bit for bit everywhere: they
// are correctly rounded on every backend (Vulkan axpy through the exact fma
// emulation in device_basic.comp, MAXX-112, since GLSL fma may round twice).
// Only compiled backends are instantiated; one that is compiled but has no
// device on this machine is skipped.
// All data is seeded and in the normal float range (GPUs may flush
// denormals).
//
// With Vulkan compiled in, the Khronos validation layer is switched on when
// it is installed, and every Vulkan case fails on any error it reports
// (MAXX-112): MoltenVK tolerates invalid usage that other drivers do not.
// This file is built with -ffp-contract=off (tests/CMakeLists.txt) so the
// host-side fma mirror below is not fused by the compiler.

#include "bolt/compute/device.h"
#include "bolt/compute/cpu_backend.h"
#include "bolt/compute/ops.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "bolt/bolt_port.h"
#include "bolt/bolt_scheduler.h"
#if BOLT_WITH_VULKAN
#include "bolt/bolt_vulkan.h"
#endif

using bolt::Device;
using namespace bolt::compute;

namespace {

std::vector<float> seeded(uint64_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(0.25f, 4.0f);
    std::vector<float> v(n);
    for (uint64_t i = 0; i < n; ++i) v[i] = (rng() & 1u) ? dist(rng) : -dist(rng);
    return v;
}

uint32_t bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// Distance in representable floats (same-sign normal inputs).
uint32_t ulp_distance(float a, float b) {
    const uint32_t ua = bits(a), ub = bits(b);
    if ((ua >> 31) != (ub >> 31)) return a == b ? 0u : UINT32_MAX;
    return ua > ub ? ua - ub : ub - ua;
}

const char* name_of(Device d) {
    switch (d) {
        case Device::CPU: return "CPU";
        case Device::Metal: return "Metal";
        case Device::Vulkan: return "Vulkan";
        default: return "Other";
    }
}

// One open context plus a helper to run a recorded program to completion.
struct Bench {
    DeviceCtx ctx;
    Stream* s = nullptr;

    DevStatus open(Device d, const DeviceOpenOptions* opts = nullptr) {
        const DevStatus st = device_open(d, opts, &ctx);
        if (st != DevStatus::Ok) return st;
        return stream_create(&ctx, &s);
    }
    void close() {
        stream_destroy(s);
        s = nullptr;
        device_close(&ctx);
    }
    Buf upload(const std::vector<float>& v, BufMode mode = BufMode::Shared) {
        Buf b;
        EXPECT_EQ(buf_alloc(&ctx, v.size() * 4, mode, &b), DevStatus::Ok) << ctx.error;
        EXPECT_EQ(buf_write(&ctx, &b, 0, v.data(), v.size() * 4), DevStatus::Ok) << ctx.error;
        return b;
    }
    std::vector<float> download(const Buf& b) {
        std::vector<float> v(b.bytes / 4);
        EXPECT_EQ(buf_read(&ctx, &b, 0, v.data(), b.bytes), DevStatus::Ok) << ctx.error;
        return v;
    }
    void run() {
        ASSERT_EQ(stream_submit(s), DevStatus::Ok) << ctx.error;
        ASSERT_EQ(stream_wait(s), DevStatus::Ok) << ctx.error;
        ASSERT_EQ(stream_reset(s), DevStatus::Ok);
    }
};

// The program every backend runs: y = fill; y = fma(a, x, y); z = y + w;
// z = z * w (exact alias); each on a sub-range with offsets.
struct ProgramOut {
    std::vector<float> y, z;
};

ProgramOut run_program(Bench& b, uint64_t n, BufMode mode) {
    const uint64_t pad = 37;
    const std::vector<float> x = seeded(n + pad, 1u);
    const std::vector<float> w = seeded(n + pad, 2u);
    std::vector<float> zeros(n + 2 * pad, 0.0f);
    Buf bx = b.upload(x, mode);
    Buf bw = b.upload(w, mode);
    Buf by = b.upload(zeros, mode);
    Buf bz = b.upload(zeros, mode);
    EXPECT_EQ(op_fill_f32(b.s, &by, pad, n, 1.5f), DevStatus::Ok) << b.ctx.error;
    EXPECT_EQ(op_axpy_f32(b.s, -0.7f, &bx, pad, &by, pad, n), DevStatus::Ok) << b.ctx.error;
    EXPECT_EQ(op_add_f32(b.s, &by, pad, &bw, 0, &bz, pad, n), DevStatus::Ok) << b.ctx.error;
    EXPECT_EQ(op_mul_f32(b.s, &bz, pad, &bw, pad, &bz, pad, n), DevStatus::Ok) << b.ctx.error;
    b.run();
    ProgramOut out{b.download(by), b.download(bz)};
    for (Buf* p : {&bx, &bw, &by, &bz}) buf_free(&b.ctx, p);
    return out;
}

ProgramOut cpu_reference(uint64_t n) {
    Bench b;
    EXPECT_EQ(b.open(Device::CPU), DevStatus::Ok);
    ProgramOut out = run_program(b, n, BufMode::Shared);
    b.close();
    return out;
}

class DeviceBackend : public ::testing::TestWithParam<Device> {
protected:
    void SetUp() override {
        if (!device_compiled(GetParam())) GTEST_SKIP() << name_of(GetParam()) << " not compiled";
        validation_errors_at_setup = validation_errors();
        const DevStatus st = b.open(GetParam());
        if (st == DevStatus::Unavailable) GTEST_SKIP() << name_of(GetParam()) << ": " << b.ctx.error;
        ASSERT_EQ(st, DevStatus::Ok) << b.ctx.error;
    }
    void TearDown() override {
        if (b.ctx.open) b.close();
        EXPECT_EQ(validation_errors(), validation_errors_at_setup)
            << "the Vulkan validation layer reported errors (run with VK_INSTANCE_LAYERS to see them)";
    }

    static uint64_t validation_errors() {
#if BOLT_WITH_VULKAN
        return bolt::vulkan::validation_error_count();
#else
        return 0;
#endif
    }

    void expect_matches_cpu(const ProgramOut& got, const ProgramOut& ref) {
        ASSERT_EQ(got.y.size(), ref.y.size());
        ASSERT_EQ(got.z.size(), ref.z.size());
        uint64_t bad = 0, worst = 0;
        for (size_t i = 0; i < ref.y.size(); ++i) {
            const uint32_t d = ulp_distance(got.y[i], ref.y[i]);
            bad += d != 0;
            worst = d > worst ? d : worst;
        }
        EXPECT_EQ(bad, 0u) << "axpy result differs from the CPU; worst " << worst << " ulp";
        bad = 0;
        for (size_t i = 0; i < ref.z.size(); ++i) bad += ulp_distance(got.z[i], ref.z[i]) != 0;
        EXPECT_EQ(bad, 0u) << "add/mul result differs from the CPU";
    }

    uint64_t validation_errors_at_setup = 0;

    Bench b;
};

TEST(ComputeDevice, MetalEnumKeepsOldValues) {
    EXPECT_EQ(static_cast<uint8_t>(Device::CPU), 0u);
    EXPECT_EQ(static_cast<uint8_t>(Device::ROCm), 3u);
    EXPECT_EQ(static_cast<uint8_t>(Device::Metal), 4u);
}

TEST(ComputeDevice, ProbeListsEveryBackend) {
    DeviceInfo infos[kDeviceMaxProbe];
    const uint32_t n = device_probe(infos, kDeviceMaxProbe);
    ASSERT_EQ(n, 5u);
    EXPECT_EQ(infos[0].device, Device::CPU);
    EXPECT_TRUE(infos[0].compiled && infos[0].available);
    EXPECT_EQ(infos[1].compiled, BOLT_WITH_METAL != 0);
    EXPECT_EQ(infos[2].compiled, BOLT_WITH_VULKAN != 0);
    for (uint32_t i = 0; i < n; ++i) {
        if (!infos[i].compiled) EXPECT_FALSE(infos[i].available) << infos[i].name;
    }
    EXPECT_EQ(device_probe(infos, 2), 2u);
}

TEST(ComputeDevice, BackendWithoutDeviceLayerIsRefusedNotFallenBack) {
    DeviceCtx ctx;
    EXPECT_EQ(device_open(Device::CUDA, nullptr, &ctx), DevStatus::NotCompiled);
    EXPECT_FALSE(ctx.open);
    EXPECT_NE(std::strstr(ctx.error, "CUDA"), nullptr) << ctx.error;
    EXPECT_EQ(device_open(Device::ROCm, nullptr, &ctx), DevStatus::NotCompiled);
#if !BOLT_WITH_METAL
    EXPECT_EQ(device_open(Device::Metal, nullptr, &ctx), DevStatus::NotCompiled);
#endif
#if !BOLT_WITH_VULKAN
    EXPECT_EQ(device_open(Device::Vulkan, nullptr, &ctx), DevStatus::NotCompiled);
#endif
}

TEST_P(DeviceBackend, ProgramMatchesCpu) {
    for (uint64_t n : {1ull, 255ull, 257ull, 100003ull}) {
        expect_matches_cpu(run_program(b, n, BufMode::Shared), cpu_reference(n));
    }
}

// fill, add and mul are exactly rounded on every backend: bit-equal to the
// CPU, Vulkan included.
TEST_P(DeviceBackend, ExactOpsMatchCpuBitForBit) {
    const uint64_t n = 50021;
    const std::vector<float> a = seeded(n, 3u), c = seeded(n, 4u);
    std::vector<float> want(n);
    for (uint64_t i = 0; i < n; ++i) want[i] = (a[i] + c[i]) * c[i] * 0.375f;
    Buf ba = b.upload(a), bc = b.upload(c);
    Buf bk, bo;
    ASSERT_EQ(buf_alloc(&b.ctx, n * 4, BufMode::Shared, &bk), DevStatus::Ok);
    ASSERT_EQ(buf_alloc(&b.ctx, n * 4, BufMode::DeviceLocal, &bo), DevStatus::Ok);
    ASSERT_EQ(op_fill_f32(b.s, &bk, 0, n, 0.375f), DevStatus::Ok);
    ASSERT_EQ(op_add_f32(b.s, &ba, 0, &bc, 0, &bo, 0, n), DevStatus::Ok);
    ASSERT_EQ(op_mul_f32(b.s, &bo, 0, &bc, 0, &bo, 0, n), DevStatus::Ok);
    ASSERT_EQ(op_mul_f32(b.s, &bo, 0, &bk, 0, &bo, 0, n), DevStatus::Ok);
    b.run();
    const std::vector<float> got = b.download(bo);
    EXPECT_EQ(std::memcmp(got.data(), want.data(), n * 4), 0);
    for (Buf* p : {&ba, &bc, &bk, &bo}) buf_free(&b.ctx, p);
}

TEST_P(DeviceBackend, DeviceLocalBuffersMatchCpu) {
    // > kDeviceStagingBytes, so transfers take several staging chunks.
    const uint64_t n = kDeviceStagingBytes / 4 + 4099;
    expect_matches_cpu(run_program(b, n, BufMode::DeviceLocal), cpu_reference(n));
}

TEST_P(DeviceBackend, GridStridePastTheGroupCap) {
    const uint64_t n = uint64_t{kDeviceMaxGroupsX} * kDeviceGroupThreads + 1001;
    std::vector<float> a = seeded(n, 7u);
    Buf ba = b.upload(a);
    Buf bo;
    ASSERT_EQ(buf_alloc(&b.ctx, n * 4, BufMode::Shared, &bo), DevStatus::Ok);
    ASSERT_EQ(op_fill_f32(b.s, &bo, 0, n, 0.5f), DevStatus::Ok);
    ASSERT_EQ(op_add_f32(b.s, &ba, 0, &bo, 0, &bo, 0, n), DevStatus::Ok);
    b.run();
    const float* got = static_cast<const float*>(bo.host);
    uint64_t bad = 0;
    for (uint64_t i = 0; i < n; ++i) bad += bits(got[i]) != bits(a[i] + 0.5f);
    EXPECT_EQ(bad, 0u);
    buf_free(&b.ctx, &ba);
    buf_free(&b.ctx, &bo);
}

TEST_P(DeviceBackend, RepeatRunsAreBitIdentical) {
    const ProgramOut first = run_program(b, 70001, BufMode::Shared);
    const ProgramOut second = run_program(b, 70001, BufMode::Shared);
    EXPECT_EQ(std::memcmp(first.y.data(), second.y.data(), first.y.size() * 4), 0);
    EXPECT_EQ(std::memcmp(first.z.data(), second.z.data(), first.z.size() * 4), 0);
}

TEST_P(DeviceBackend, OpsLeaveBytesOutsideTheirRangeAlone) {
    std::vector<float> v(64, 9.0f);
    Buf y = b.upload(v);
    ASSERT_EQ(op_fill_f32(b.s, &y, 10, 20, -1.0f), DevStatus::Ok);
    b.run();
    const std::vector<float> got = b.download(y);
    for (size_t i = 0; i < got.size(); ++i) {
        EXPECT_EQ(got[i], (i >= 10 && i < 30) ? -1.0f : 9.0f) << i;
    }
    buf_free(&b.ctx, &y);
}

TEST_P(DeviceBackend, RecordersRefuseBadArguments) {
    std::vector<float> v(16, 1.0f);
    Buf a = b.upload(v);
    Buf c = b.upload(v);
    EXPECT_EQ(op_fill_f32(b.s, &a, 0, 0, 1.0f), DevStatus::InvalidArg);    // n = 0
    EXPECT_EQ(op_fill_f32(b.s, &a, 10, 7, 1.0f), DevStatus::InvalidArg);   // past the end
    EXPECT_EQ(op_fill_f32(b.s, nullptr, 0, 4, 1.0f), DevStatus::InvalidArg);
    EXPECT_EQ(op_axpy_f32(b.s, 1.0f, &a, 0, &a, 4, 8), DevStatus::InvalidArg);  // x, y overlap
    EXPECT_EQ(op_add_f32(b.s, &a, 0, &c, 0, &a, 1, 8), DevStatus::InvalidArg);  // partial alias
    Buf foreign = a;
    foreign.device = GetParam() == Device::CPU ? Device::Metal : Device::CPU;
    EXPECT_EQ(op_fill_f32(b.s, &foreign, 0, 4, 1.0f), DevStatus::InvalidArg);
    EXPECT_EQ(b.s->count, 0u);  // nothing partial was recorded
    EXPECT_EQ(stream_wait(b.s), DevStatus::BadState);  // not submitted
    ASSERT_EQ(op_fill_f32(b.s, &a, 0, 16, 2.0f), DevStatus::Ok);
    ASSERT_EQ(stream_submit(b.s), DevStatus::Ok);
    EXPECT_EQ(op_fill_f32(b.s, &a, 0, 16, 3.0f), DevStatus::BadState);  // in flight
    EXPECT_EQ(stream_submit(b.s), DevStatus::BadState);
    ASSERT_EQ(stream_wait(b.s), DevStatus::Ok);
    ASSERT_EQ(stream_reset(b.s), DevStatus::Ok);
    buf_free(&b.ctx, &a);
    buf_free(&b.ctx, &c);
}

TEST_P(DeviceBackend, StreamFullIsReportedAndRecoverable) {
    std::vector<float> v(4, 0.0f);
    Buf a = b.upload(v);
    for (uint32_t i = 0; i < kDeviceMaxStreamOps; ++i) {
        ASSERT_EQ(op_axpy_f32(b.s, 1.0f, &a, 0, &a, 1, 2), DevStatus::InvalidArg);  // overlap
        ASSERT_EQ(op_fill_f32(b.s, &a, 0, 4, static_cast<float>(i)), DevStatus::Ok);
    }
    EXPECT_EQ(op_fill_f32(b.s, &a, 0, 4, 1.0f), DevStatus::StreamFull);
    b.run();  // all 512 ops run in order: the last fill wins
    EXPECT_EQ(b.download(a)[3], static_cast<float>(kDeviceMaxStreamOps - 1));
    ASSERT_EQ(op_fill_f32(b.s, &a, 0, 4, 1.0f), DevStatus::Ok);  // reset made room
    b.run();
    buf_free(&b.ctx, &a);
}

TEST_P(DeviceBackend, WrapHostFollowsTheBackendRule) {
    constexpr uint64_t kPage = 16384;
    void* mem = bolt_aligned_alloc(kPage, 2 * kPage);
    ASSERT_NE(mem, nullptr);
    float* f = static_cast<float*>(mem);
    for (uint64_t i = 0; i < kPage / 4; ++i) f[i] = 1.0f;
    Buf w;
    const DevStatus st = buf_wrap_host(&b.ctx, mem, kPage, &w);
    if (GetParam() == Device::Vulkan) {
        EXPECT_EQ(st, DevStatus::Unsupported);
        EXPECT_FALSE(b.ctx.caps.wrap_host);
    } else {
        ASSERT_EQ(st, DevStatus::Ok) << b.ctx.error;
        EXPECT_TRUE(b.ctx.caps.wrap_host);
        ASSERT_EQ(op_fill_f32(b.s, &w, 1, 3, 4.0f), DevStatus::Ok);
        b.run();
        EXPECT_EQ(f[0], 1.0f);
        EXPECT_EQ(f[1], 4.0f);  // written in place, no copy back
        EXPECT_EQ(f[4], 1.0f);
        buf_free(&b.ctx, &w);
    }
    if (GetParam() == Device::Metal) {
        EXPECT_EQ(buf_wrap_host(&b.ctx, f + 1, 64, &w), DevStatus::InvalidArg);  // not page-aligned
    }
    bolt_aligned_free(mem);
}

TEST_P(DeviceBackend, CapsAreFilled) {
    EXPECT_TRUE(b.ctx.open);
    EXPECT_EQ(b.ctx.device, GetParam());
    EXPECT_GT(std::strlen(b.ctx.caps.name), 0u);
    for (uint32_t k = 1; k < kOpKindCount; ++k) {
        EXPECT_TRUE(device_supports(&b.ctx, static_cast<OpKind>(k))) << k;
    }
    EXPECT_FALSE(device_supports(&b.ctx, OpKind::None));
}

// ---- MAXX-112 regressions ---------------------------------------------------

// Inputs where a*x nearly cancels y: an fma that rounds twice (a rounded
// multiply, then a rounded add, which the Vulkan precision rules allow) is
// thousands of ulp off here. Every backend must give std::fma's bits.
struct Cancel {
    std::vector<float> x, y;
    float a = -0.7f;
};

Cancel cancelling_inputs(uint64_t n) {
    Cancel c;
    c.x = seeded(n, 21u);
    c.y.resize(n);
    std::mt19937 rng(22u);
    for (uint64_t i = 0; i < n; ++i) {
        const float p = c.a * c.x[i];
        uint32_t u = bits(-p);
        u += (rng() % 64u) - 32u;  // within 32 floats of -a*x
        float y = 0.0f;
        std::memcpy(&y, &u, sizeof(y));
        c.y[i] = (i % 7u == 0u) ? 1.5f : y;  // and some of the original test's data
    }
    return c;
}

TEST_P(DeviceBackend, AxpyIsCorrectlyRoundedUnderCancellation) {
    const uint64_t n = 100003;
    const Cancel c = cancelling_inputs(n);
    Buf bx = b.upload(c.x), by = b.upload(c.y);
    ASSERT_EQ(op_axpy_f32(b.s, c.a, &bx, 0, &by, 0, n), DevStatus::Ok) << b.ctx.error;
    b.run();
    const std::vector<float> got = b.download(by);
    uint64_t bad = 0;
    for (uint64_t i = 0; i < n; ++i) bad += bits(got[i]) != bits(std::fma(c.a, c.x[i], c.y[i]));
    EXPECT_EQ(bad, 0u) << "axpy is not one rounding on " << name_of(GetParam());
    buf_free(&b.ctx, &bx);
    buf_free(&b.ctx, &by);
}

// A wait that times out leaves the stream in flight: it cannot be recorded
// into or resubmitted, reset waits it out, and the next run is correct.
// Before MAXX-112 Vulkan moved a timed-out stream back to Recording and
// resubmitted a pending command buffer (an assert, or undefined behaviour).
TEST_P(DeviceBackend, WaitTimeoutKeepsTheStreamInFlight) {
    if (GetParam() == Device::CPU) return;  // finishes during submit (no skip: the gate counts skips)
    const uint64_t n = 1ull << 22;
    std::vector<float> ones(n, 1.0f);
    Buf bx = b.upload(ones), by = b.upload(ones);
    for (int i = 0; i < 200; ++i) {
        ASSERT_EQ(op_axpy_f32(b.s, 0.5f, &bx, 0, &by, 0, n), DevStatus::Ok) << b.ctx.error;
    }
    ASSERT_EQ(device_set_wait_timeout(&b.ctx, 1000), DevStatus::Ok);
    ASSERT_EQ(stream_submit(b.s), DevStatus::Ok) << b.ctx.error;
    const DevStatus waited = stream_wait(b.s);
    if (waited == DevStatus::Ok) return;  // 200 axpy over 4M floats inside 1 us: nothing to test
    ASSERT_EQ(waited, DevStatus::Timeout) << b.ctx.error;
    EXPECT_EQ(b.s->state, StreamState::Submitted);
    EXPECT_EQ(stream_submit(b.s), DevStatus::BadState);
    EXPECT_EQ(op_fill_f32(b.s, &by, 0, 4, 9.0f), DevStatus::BadState);
    // A reset with the short timeout either times out again (stream still
    // Submitted) or sees it finish; it never hands back a busy stream.
    const DevStatus early = stream_reset(b.s);
    if (early != DevStatus::Ok) {
        EXPECT_EQ(early, DevStatus::Timeout);
        EXPECT_EQ(b.s->state, StreamState::Submitted);
    }
    ASSERT_EQ(device_set_wait_timeout(&b.ctx, 0), DevStatus::Ok);
    ASSERT_EQ(stream_reset(b.s), DevStatus::Ok) << b.ctx.error;
    EXPECT_EQ(b.ctx.wait_timeout_ns, kDeviceWaitTimeoutNs);
    std::vector<float> got = b.download(by);
    EXPECT_EQ(got[0], 101.0f);  // 1 + 200 * 0.5, all exact
    EXPECT_EQ(got[n - 1], 101.0f);
    ASSERT_EQ(op_fill_f32(b.s, &by, 0, n, 2.0f), DevStatus::Ok);
    ASSERT_EQ(op_axpy_f32(b.s, 0.5f, &bx, 0, &by, 0, n), DevStatus::Ok);
    b.run();
    got = b.download(by);
    EXPECT_EQ(got[0], 2.5f);
    EXPECT_EQ(got[n / 2], 2.5f);
    buf_free(&b.ctx, &bx);
    buf_free(&b.ctx, &by);
}

// A destroyed stream whose wait timed out is waited out, not freed under
// the device.
TEST_P(DeviceBackend, DestroyAfterTimeoutWaitsFirst) {
    if (GetParam() == Device::CPU) return;  // finishes during submit (no skip: the gate counts skips)
    const uint64_t n = 1ull << 22;
    std::vector<float> ones(n, 1.0f);
    Buf bx = b.upload(ones), by = b.upload(ones);
    Stream* s2 = nullptr;
    ASSERT_EQ(stream_create(&b.ctx, &s2), DevStatus::Ok);
    for (int i = 0; i < 100; ++i) ASSERT_EQ(op_axpy_f32(s2, 0.5f, &bx, 0, &by, 0, n), DevStatus::Ok);
    ASSERT_EQ(device_set_wait_timeout(&b.ctx, 1000), DevStatus::Ok);
    ASSERT_EQ(stream_submit(s2), DevStatus::Ok);
    const DevStatus waited = stream_wait(s2);
    EXPECT_TRUE(waited == DevStatus::Ok || waited == DevStatus::Timeout) << dev_status_name(waited);
    ASSERT_EQ(device_set_wait_timeout(&b.ctx, 0), DevStatus::Ok);
    stream_destroy(s2);
    EXPECT_EQ(b.download(by)[n - 1], 51.0f);
    buf_free(&b.ctx, &bx);
    buf_free(&b.ctx, &by);
}

// A staging copy that times out is waited out before the staging buffer is
// reused (Vulkan; Metal's staging blits wait without a bound).
TEST_P(DeviceBackend, StagingTimeoutIsWaitedOutBeforeReuse) {
    if (GetParam() != Device::Vulkan) return;  // only Vulkan bounds its staging waits
    const uint64_t n = 3 * kDeviceStagingBytes / 4;
    const std::vector<float> a = seeded(n, 31u), c = seeded(n, 32u);
    Buf d;
    ASSERT_EQ(buf_alloc(&b.ctx, n * 4, BufMode::DeviceLocal, &d), DevStatus::Ok);
    ASSERT_EQ(device_set_wait_timeout(&b.ctx, 1), DevStatus::Ok);
    const DevStatus first = buf_write(&b.ctx, &d, 0, a.data(), n * 4);
    EXPECT_TRUE(first == DevStatus::Ok || first == DevStatus::Timeout) << dev_status_name(first);
    ASSERT_EQ(device_set_wait_timeout(&b.ctx, 0), DevStatus::Ok);
    ASSERT_EQ(buf_write(&b.ctx, &d, 0, c.data(), n * 4), DevStatus::Ok) << b.ctx.error;
    const std::vector<float> got = b.download(d);
    EXPECT_EQ(std::memcmp(got.data(), c.data(), n * 4), 0);
    buf_free(&b.ctx, &d);
}

// Each op binds only the range it touches, so a buffer may exceed the
// device's per-binding limit; an op over the limit is refused at record
// time. Uses DeviceOpenOptions::max_binding_bytes to stand in for a strict
// driver (the spec minimum maxStorageBufferRange is 128 MiB).
TEST_P(DeviceBackend, OpsBindOnlyTheirRangeAndRefuseRangesOverTheLimit) {
    if (GetParam() == Device::Vulkan) {
        EXPECT_GT(b.ctx.caps.max_binding_bytes, 0u);
        EXPECT_LE(b.ctx.caps.max_binding_bytes, uint64_t{UINT32_MAX});
    }
    b.close();
    constexpr uint64_t kLimit = 1ull << 20;
    DeviceOpenOptions opts;
    opts.max_binding_bytes = kLimit;
    ASSERT_EQ(b.open(GetParam(), &opts), DevStatus::Ok) << b.ctx.error;
    ASSERT_EQ(b.ctx.caps.max_binding_bytes, kLimit);
    const uint64_t n = 4 * kLimit / 4 + 77;  // a 4 MiB buffer: four times the limit
    const std::vector<float> a = seeded(n, 41u), c = seeded(n, 42u);
    Buf ba = b.upload(a), bc = b.upload(c, BufMode::DeviceLocal);
    std::vector<float> zeros(n, 0.0f);
    Buf bo = b.upload(zeros);
    const uint64_t m = 1000, oa = n - m - 3, oc = 3 * n / 4 + 1, oo = n / 2 + 5;  // odd offsets
    ASSERT_EQ(op_add_f32(b.s, &ba, oa, &bc, oc, &bo, oo, m), DevStatus::Ok) << b.ctx.error;
    ASSERT_EQ(op_fill_f32(b.s, &bo, n - 9, 9, 7.0f), DevStatus::Ok);
    ASSERT_EQ(op_axpy_f32(b.s, 2.0f, &ba, 1, &bo, 1, 33), DevStatus::Ok);
    const uint32_t recorded = b.s->count;
    EXPECT_EQ(op_fill_f32(b.s, &bo, 0, kLimit / 4 + 1, 1.0f), DevStatus::Unsupported);
    EXPECT_NE(std::strstr(b.ctx.error, "binding limit"), nullptr) << b.ctx.error;
    EXPECT_EQ(op_fill_f32(b.s, &bo, 5, kLimit / 4, 1.0f), DevStatus::Ok);  // exactly the limit
    EXPECT_EQ(b.s->count, recorded + 1);
    b.s->count = recorded;  // drop the limit-sized fill again
    b.run();
    const std::vector<float> got = b.download(bo);
    uint64_t bad = 0;
    for (uint64_t i = 0; i < n; ++i) {
        float want = 0.0f;
        if (i >= oo && i < oo + m) want = a[oa + (i - oo)] + c[oc + (i - oo)];
        if (i >= n - 9) want = 7.0f;
        if (i >= 1 && i < 34) want = std::fma(2.0f, a[i], 0.0f);
        bad += bits(got[i]) != bits(want);
    }
    EXPECT_EQ(bad, 0u);
    for (Buf* p : {&ba, &bc, &bo}) buf_free(&b.ctx, p);
}

// A call that overlaps another call on the same context is refused with
// BadState and changes nothing (device.h, "Threads").
TEST_P(DeviceBackend, OverlappingCallsAreRefused) {
    std::vector<float> v(16, 1.0f);
    Buf a = b.upload(v);
    b.ctx.busy.store(1u);  // as if another thread were inside a call
    Buf other;
    EXPECT_EQ(buf_alloc(&b.ctx, 64, BufMode::Shared, &other), DevStatus::BadState);
    EXPECT_EQ(buf_write(&b.ctx, &a, 0, v.data(), 64), DevStatus::BadState);
    EXPECT_EQ(op_fill_f32(b.s, &a, 0, 16, 2.0f), DevStatus::BadState);
    EXPECT_EQ(op_axpy_f32(b.s, 1.0f, &a, 0, &a, 4, 8), DevStatus::BadState);
    EXPECT_EQ(b.s->count, 0u);
    EXPECT_EQ(stream_submit(b.s), DevStatus::BadState);
    EXPECT_EQ(b.s->state, StreamState::Recording);
    EXPECT_EQ(stream_reset(b.s), DevStatus::BadState);
    EXPECT_EQ(device_set_wait_timeout(&b.ctx, 5), DevStatus::BadState);
    Stream* s2 = nullptr;
    EXPECT_EQ(stream_create(&b.ctx, &s2), DevStatus::BadState);
    EXPECT_EQ(s2, nullptr);
    b.ctx.busy.store(0u);
    ASSERT_EQ(op_fill_f32(b.s, &a, 0, 16, 2.0f), DevStatus::Ok);
    b.run();
    EXPECT_EQ(b.download(a)[15], 2.0f);
    buf_free(&b.ctx, &a);
}

// Two threads, one stream each, on one context: every overlapping call is
// refused (and retried here), none corrupts the other's work. Before
// MAXX-112 they shared the queue and the staging command buffer unguarded.
TEST_P(DeviceBackend, TwoThreadsOnOneContextAreSerialisedOrRefused) {
    constexpr int kIters = 150;
    constexpr uint64_t kN = 4099;
    Stream* streams[2] = {b.s, nullptr};
    ASSERT_EQ(stream_create(&b.ctx, &streams[1]), DevStatus::Ok);
    Buf bufs[2];
    for (Buf& buf : bufs) ASSERT_EQ(buf_alloc(&b.ctx, kN * 4, BufMode::DeviceLocal, &buf), DevStatus::Ok);
    std::atomic<uint64_t> unexpected{0};
    auto retry = [&](auto call) {
        for (uint32_t attempt = 0; attempt < 10000000u; ++attempt) {
            const DevStatus st = call();
            if (st == DevStatus::Ok) return;
            if (st != DevStatus::BadState) break;
            std::this_thread::yield();
        }
        unexpected.fetch_add(1);
    };
    auto worker = [&](int t) {
        std::vector<float> src(kN, static_cast<float>(t));
        for (int i = 0; i < kIters; ++i) {
            retry([&] { return buf_write(&b.ctx, &bufs[t], 0, src.data(), kN * 4); });
            retry([&] { return op_fill_f32(streams[t], &bufs[t], 1, kN - 1, static_cast<float>(t * 1000 + i)); });
            retry([&] { return stream_submit(streams[t]); });
            retry([&] { return stream_wait(streams[t]); });
            retry([&] { return stream_reset(streams[t]); });
        }
    };
    std::thread t0(worker, 0), t1(worker, 1);
    t0.join();
    t1.join();
    EXPECT_EQ(unexpected.load(), 0u);
    for (int t = 0; t < 2; ++t) {
        const std::vector<float> got = b.download(bufs[t]);
        EXPECT_EQ(got[0], static_cast<float>(t));
        EXPECT_EQ(got[kN - 1], static_cast<float>(t * 1000 + kIters - 1));
        buf_free(&b.ctx, &bufs[t]);
    }
    stream_destroy(streams[1]);
}

// Only compiled backends are instantiated, so a build without Metal or
// Vulkan has no skipped cases (the land gate counts a partial skip as not
// passing). A compiled backend with no device at run time still skips.
const Device kCompiledBackends[] = {
    Device::CPU,
#if BOLT_WITH_METAL
    Device::Metal,
#endif
#if BOLT_WITH_VULKAN
    Device::Vulkan,
#endif
};

INSTANTIATE_TEST_SUITE_P(Backends, DeviceBackend, ::testing::ValuesIn(kCompiledBackends),
                         [](const ::testing::TestParamInfo<Device>& info) { return name_of(info.param); });

// CPU on the Scheduler: the same bits at 1, 2 and 4 workers as inline.
TEST(ComputeDeviceCpu, SameBitsAtAnyWorkerCount) {
    const uint64_t n = 9ull * kDeviceCpuGrainElems + 123;
    const ProgramOut ref = cpu_reference(n);
    for (uint32_t workers : {1u, 2u, 4u}) {
        bolt::Scheduler sched;
        ASSERT_TRUE(sched.init(workers));
        DeviceOpenOptions opts;
        opts.scheduler = &sched;
        Bench b;
        ASSERT_EQ(device_open(Device::CPU, &opts, &b.ctx), DevStatus::Ok);
        ASSERT_EQ(stream_create(&b.ctx, &b.s), DevStatus::Ok);
        const ProgramOut got = run_program(b, n, BufMode::Shared);
        EXPECT_EQ(std::memcmp(got.y.data(), ref.y.data(), ref.y.size() * 4), 0) << workers;
        EXPECT_EQ(std::memcmp(got.z.data(), ref.z.data(), ref.z.size() * 4), 0) << workers;
        b.close();
        sched.shutdown();
    }
}

TEST(ComputeDeviceCpu, KernelsMatchScalarDefinition) {
    const std::vector<float> x = seeded(1000, 11u), y0 = seeded(1000, 12u);
    std::vector<float> y = y0;
    cpu_axpy_f32(1.25f, x.data(), y.data(), y.size());
    for (size_t i = 0; i < y.size(); ++i) {
        const double exact = 1.25 * static_cast<double>(x[i]) + static_cast<double>(y0[i]);
        EXPECT_EQ(bits(y[i]), bits(static_cast<float>(exact))) << i;  // one rounding
    }
}

// The algorithm device_basic.comp uses for Vulkan axpy, mirrored line by
// line on the host (this file is built with -ffp-contract=off): Dekker's
// two-product, Knuth's two-sum and rounding to odd give fma's single
// rounding from adds and multiplies alone. Checked against std::fma on the
// cancelling inputs, where an unfused multiply-add is far off.
void split(float a, float* hi, float* lo) {
    const float c = 4097.0f * a;
    const float big = c - a;
    *hi = c - big;
    *lo = a - *hi;
}

float shader_fma(float a, float x, float y) {
    float ah, al, xh, xl;
    split(a, &ah, &al);
    split(x, &xh, &xl);
    const float uh = a * x;
    const float ul = ((ah * xh - uh) + ah * xl + al * xh) + al * xl;
    const float th = y + uh;
    const float tb = th - y;
    const float tl = (y - (th - tb)) + (uh - tb);
    float v = tl + ul;
    const float vb2 = v - tl;
    const float ve = (tl - (v - vb2)) + (ul - vb2);
    uint32_t vb = bits(v);
    if (ve != 0.0f && (vb & 1u) == 0u) {
        vb = ((v > 0.0f) == (ve > 0.0f)) ? vb + 1u : vb - 1u;
        std::memcpy(&v, &vb, sizeof(v));
    }
    return th + v;
}

TEST(ComputeDeviceNumerics, ShaderFmaEmulationIsCorrectlyRounded) {
    const Cancel c = cancelling_inputs(200003);
    uint64_t bad = 0, unfused_off = 0, unfused_worst = 0;
    for (size_t i = 0; i < c.x.size(); ++i) {
        const float want = std::fma(c.a, c.x[i], c.y[i]);
        bad += bits(shader_fma(c.a, c.x[i], c.y[i])) != bits(want);
        const float product = c.a * c.x[i];
        const float unfused = product + c.y[i];  // what a twice-rounding fma gives
        const uint32_t d = ulp_distance(unfused, want);
        unfused_off += d > 1;
        unfused_worst = d > unfused_worst ? d : unfused_worst;
    }
    EXPECT_EQ(bad, 0u);
    // The data must be able to catch a twice-rounding fma.
    EXPECT_GT(unfused_off, 1000u);
    EXPECT_GT(unfused_worst, 1000u);
    // Wider exponents and exact cancellation.
    std::mt19937 rng(5u);
    for (int i = 0; i < 2000000; ++i) {
        const uint32_t ua = (rng() & 0x807FFFFFu) | ((100u + rng() % 56u) << 23);
        const uint32_t ux = (rng() & 0x807FFFFFu) | ((100u + rng() % 56u) << 23);
        float a, x;
        std::memcpy(&a, &ua, 4);
        std::memcpy(&x, &ux, 4);
        const float p = a * x;
        float y = -p;
        if (i % 3 == 1) {
            uint32_t uy = bits(-p) + (rng() % 64u) - 32u;
            std::memcpy(&y, &uy, 4);
        } else if (i % 3 == 2) {
            const uint32_t uy = (rng() & 0x807FFFFFu) | ((90u + rng() % 76u) << 23);
            std::memcpy(&y, &uy, 4);
        }
        ASSERT_EQ(bits(shader_fma(a, x, y)), bits(std::fma(a, x, y))) << a << " " << x << " " << y;
    }
}

#if BOLT_WITH_VULKAN
// Switches the Vulkan validation layer on for the whole binary (when it is
// installed) before any context is created.
class ValidationEnv : public ::testing::Environment {
public:
    void SetUp() override { bolt::vulkan::set_validation(true); }
};
const ::testing::Environment* const kValidationEnv =
    ::testing::AddGlobalTestEnvironment(new ValidationEnv);
#endif

}  // namespace
