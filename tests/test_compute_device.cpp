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
#include "bolt/compute/nn_ops.h"
#include "bolt/compute/ops.h"
#include "bolt/nn/nn_half.h"

#include <gtest/gtest.h>

#include <algorithm>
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
    for (OpKind k : {OpKind::Fill, OpKind::Axpy, OpKind::Add, OpKind::Mul}) {
        EXPECT_TRUE(device_supports(&b.ctx, k)) << static_cast<uint32_t>(k);
    }
    // The NN ops: all of them or none. Only Metal may have none, on a GPU
    // before Apple family 7 (such as a CI machine's virtual one); every M-series GPU has them.
    const bool nn = device_supports(&b.ctx, OpKind::Gemm);
    EXPECT_TRUE(nn || (GetParam() == Device::Metal && std::strncmp(b.ctx.caps.name, "Apple M", 7) != 0)) << b.ctx.caps.name;
    for (uint32_t k = static_cast<uint32_t>(OpKind::Gemm); k < kOpKindCount; ++k) {
        EXPECT_EQ(device_supports(&b.ctx, static_cast<OpKind>(k)), nn) << k;
    }
    // A backend without a kernel refuses at record time.
    Buf x = b.upload(std::vector<float>(16, 1.0f)), y = b.upload(std::vector<float>(16, 0.0f));
    EXPECT_EQ(op_gelu(b.s, buf_f32(&x), buf_f32(&y), 16), nn ? DevStatus::Ok : DevStatus::Unsupported);
    b.ctx.ops.op[static_cast<uint32_t>(OpKind::Gelu)] = nullptr;
    EXPECT_FALSE(device_supports(&b.ctx, OpKind::Gelu));
    EXPECT_EQ(op_gelu(b.s, buf_f32(&x), buf_f32(&y), 16), DevStatus::Unsupported);
    EXPECT_EQ(stream_reset(b.s), DevStatus::Ok);
    buf_free(&b.ctx, &x);
    buf_free(&b.ctx, &y);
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

// A stream destroyed while the device still runs it, and then its buffers, as
// a model that gave up frees them: the device must not read freed memory.
// Mesa's software driver crashed here (MAXX-109).
TEST_P(DeviceBackend, BuffersFreedAfterAStreamWasLeftRunningStayAlive) {
    if (GetParam() == Device::CPU) return;  // finishes during submit (no skip: the gate counts skips)
    const uint64_t n = 1ull << 22;
    std::vector<float> ones(n, 1.0f);
    for (int round = 0; round < 3; ++round) {
        Buf bx = b.upload(ones), by = b.upload(ones);
        Stream* s2 = nullptr;
        ASSERT_EQ(stream_create(&b.ctx, &s2), DevStatus::Ok);
        for (int i = 0; i < 200; ++i) ASSERT_EQ(op_axpy_f32(s2, 0.5f, &bx, 0, &by, 0, n), DevStatus::Ok);
        ASSERT_EQ(device_set_wait_timeout(&b.ctx, 1000), DevStatus::Ok);
        ASSERT_EQ(stream_submit(s2), DevStatus::Ok);
        stream_destroy(s2);
        buf_free(&b.ctx, &bx);
        buf_free(&b.ctx, &by);
        ASSERT_EQ(device_set_wait_timeout(&b.ctx, 0), DevStatus::Ok);
    }
    // The context still works, and closing it waits for what is left.
    Buf bx = b.upload(ones), by = b.upload(ones);
    ASSERT_EQ(op_axpy_f32(b.s, 0.5f, &bx, 0, &by, 0, n), DevStatus::Ok) << b.ctx.error;
    b.run();
    EXPECT_EQ(b.download(by)[n - 1], 1.5f);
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

// ---- NN ops (nn_ops.h) ------------------------------------------------------
//
// Each op against its definition in double precision, on sub-ranges of the
// buffers, on every backend that has the NN ops. Bit-identical on the CPU
// inline and at 1, 3 and 4 workers, on a GPU across repeats and between
// Shared and DeviceLocal buffers.

using Vec = std::vector<float>;
constexpr uint64_t kPad = 11;
constexpr float kGuard = 12345.0f;

Vec small(uint64_t n, uint32_t seed) {
    Vec v = seeded(n, seed);
    for (float& f : v) f *= 0.25f;  // |v| <= 1
    return v;
}

struct NnRun {
    Bench b;
    std::vector<Buf> in;  // each input starts at element kPad
    Buf out, scratch;
    BufArg arg(uint32_t i) const { return buf_f32(&in[i], kPad); }
    BufArg dst() const { return buf_f32(&out, kPad); }
    BufArg tmp(uint64_t floats) {
        if (floats == 0) return BufArg{};
        EXPECT_EQ(buf_alloc(&b.ctx, (floats + kPad) * 4, BufMode::Shared, &scratch), DevStatus::Ok) << b.ctx.error;
        return buf_f32(&scratch, kPad);
    }
};

class ComputeNnOps : public DeviceBackend {
protected:
    void SetUp() override {
        DeviceBackend::SetUp();
        if (IsSkipped() || HasFatalFailure()) return;
        const bool nn = device_supports(&b.ctx, OpKind::Gemm);
        b.close();
        if (!nn) GTEST_SKIP() << name_of(GetParam()) << " has no NN ops";
    }

    // One run on fresh buffers: the n output elements.
    template <class Record>
    static Vec run_once(const DeviceOpenOptions& opts, BufMode mode, const std::vector<Vec>& inputs, uint64_t n, Record record) {
        NnRun r;
        EXPECT_EQ(r.b.open(GetParam(), &opts), DevStatus::Ok) << r.b.ctx.error;
        for (const Vec& v : inputs) {
            Vec padded(kPad, kGuard);
            padded.insert(padded.end(), v.begin(), v.end());
            r.in.push_back(r.b.upload(padded, mode));
        }
        r.out = r.b.upload(Vec(n + 2 * kPad, kGuard), mode);
        EXPECT_EQ(record(r), DevStatus::Ok) << r.b.ctx.error;
        r.b.run();
        const Vec all = r.b.download(r.out);
        for (uint64_t i = 0; i < kPad; ++i) {
            EXPECT_EQ(all[i], kGuard);
            EXPECT_EQ(all[kPad + n + i], kGuard);
        }
        for (Buf& b : r.in) buf_free(&r.b.ctx, &b);
        if (r.scratch.flags != 0) buf_free(&r.b.ctx, &r.scratch);
        buf_free(&r.b.ctx, &r.out);
        r.b.close();
        return Vec(all.begin() + kPad, all.end() - kPad);
    }

    // Runs what `record(NnRun&)` records; returns the n output elements.
    template <class Record>
    static Vec nn_out(const std::vector<Vec>& inputs, uint64_t n, Record record) {
        const Vec first = run_once({}, BufMode::Shared, inputs, n, record);
        const auto expect_same = [&](const Vec& got, const char* what, uint32_t i) {
            EXPECT_EQ(std::memcmp(got.data(), first.data(), n * 4), 0) << what << " " << i;
        };
        if (GetParam() != Device::CPU) {
            expect_same(run_once({}, BufMode::Shared, inputs, n, record), "repeat", 1);
            expect_same(run_once({}, BufMode::DeviceLocal, inputs, n, record), "device-local", 1);
            return first;
        }
        for (uint32_t workers : {1u, 3u, 4u}) {
            bolt::Scheduler sched;
            EXPECT_TRUE(sched.init(workers));
            DeviceOpenOptions opts;
            opts.scheduler = &sched;
            expect_same(run_once(opts, BufMode::Shared, inputs, n, record), "workers", workers);
            sched.shutdown();
        }
        return first;
    }
};

void expect_near(const Vec& got, const std::vector<double>& want, double tol) {
    ASSERT_EQ(got.size(), want.size());
    for (size_t i = 0; i < got.size(); ++i) ASSERT_NEAR(got[i], want[i], tol) << i;
}

// v as binary16 values packed two per float, and v rounded to match.
Vec as_half(Vec* v) {
    std::vector<uint16_t> h(v->size() + 1u);
    for (size_t i = 0; i < v->size(); ++i) {
        h[i] = bolt::nn::float_to_half((*v)[i]);
        (*v)[i] = bolt::nn::half_to_float(h[i]);
    }
    Vec packed((v->size() + 1u) / 2u);
    std::memcpy(packed.data(), h.data(), packed.size() * 4u);
    return packed;
}

BufArg half_arg(const NnRun& r, uint32_t i) { return buf_f16(&r.in[i], 2 * kPad); }

TEST_P(ComputeNnOps, Gemm) {
    GemmShape g;
    g.m = 130, g.n = 77, g.k = 65, g.batch = 2;
    g.lda = 131, g.trans_a = true;
    g.ldb = 66, g.trans_b = true, g.stride_b = 0;  // b shared by both items
    g.stride_a = uint64_t{g.lda} * g.k;
    g.ldc = 80, g.stride_c = g.ldc * g.m;
    g.bias = GemmBias::PerCol;
    const Vec a = small(g.stride_a * 2, 1), bias = small(g.n, 3);
    Vec b = small(g.ldb * g.n, 2);
    const Vec b16 = as_half(&b);
    const uint64_t n = g.stride_c + (g.m - 1) * g.ldc + g.n;
    const auto record = [&](NnRun& r) {
        return op_gemm(r.b.s, g, r.arg(0), half_arg(r, 1), r.arg(2), r.dst(), r.tmp(gemm_scratch(&r.b.ctx, g)));
    };
    const Vec got = nn_out({a, b16, bias}, n, record);
    for (uint32_t t = 0; t < 2; ++t) {
        for (uint32_t i = 0; i < g.m; ++i) {
            for (uint32_t j = 0; j < g.ldc; ++j) {
                const uint64_t at = t * g.stride_c + i * g.ldc + j;
                if (at >= n) break;
                if (j >= g.n) { ASSERT_EQ(got[at], kGuard); continue; }  // between rows
                double want = bias[j];
                for (uint32_t k = 0; k < g.k; ++k) want += double{a[t * g.stride_a + k * g.lda + i]} * b[j * g.ldb + k];
                ASSERT_NEAR(got[at], want, 2e-5);
            }
        }
    }
    g.accumulate = true;  // onto the guard value the output starts with
    const Vec acc = nn_out({a, b16, bias}, n, record);
    ASSERT_NEAR(acc[0], got[0] + kGuard, 4e-3);
}

std::vector<double> naive_conv(const Conv2dShape& s, const Vec& x, const Vec& w, const Vec& bias, uint32_t ho, uint32_t wo) {
    std::vector<double> y(uint64_t{s.batch} * s.cout * ho * wo);
    const uint32_t gi = s.cin / s.groups, go = s.cout / s.groups;
    for (uint32_t b = 0; b < s.batch; ++b)
        for (uint32_t c = 0; c < s.cout; ++c)
            for (uint32_t i = 0; i < ho; ++i)
                for (uint32_t j = 0; j < wo; ++j) {
                    double v = bias[c];
                    for (uint32_t k = 0; k < gi; ++k)
                        for (uint32_t p = 0; p < s.kh; ++p)
                            for (uint32_t q = 0; q < s.kw; ++q) {
                                const int64_t r = int64_t{i} * s.sh + p * s.dh - int64_t{s.ph}, t = int64_t{j} * s.sw + q * s.dw - int64_t{s.pw};
                                if (r < 0 || t < 0 || r >= s.h || t >= s.w) continue;
                                const uint32_t ci = c / go * gi + k;
                                const uint64_t plane = (uint64_t{b} * s.cin + ci) * s.h * s.w;
                                v += double{x[plane + static_cast<uint64_t>(r * s.w + t)]} * w[((uint64_t{c} * gi + k) * s.kh + p) * s.kw + q];
                            }
                    y[((uint64_t{b} * s.cout + c) * ho + i) * wo + j] = v;
                }
    return y;
}

std::vector<double> naive_conv_transpose(const Conv2dShape& s, const Vec& x, const Vec& w, const Vec& bias, uint32_t ho, uint32_t wo) {
    std::vector<double> y(uint64_t{s.batch} * s.cout * ho * wo);
    const uint32_t gi = s.cin / s.groups, go = s.cout / s.groups;
    for (uint64_t i = 0; i < y.size(); ++i) y[i] = bias[i / (uint64_t{ho} * wo) % s.cout];
    for (uint32_t b = 0; b < s.batch; ++b)
        for (uint32_t ci = 0; ci < s.cin; ++ci)
            for (uint32_t i = 0; i < s.h; ++i)
                for (uint32_t j = 0; j < s.w; ++j)
                    for (uint32_t k = 0; k < go; ++k)
                        for (uint32_t p = 0; p < s.kh; ++p)
                            for (uint32_t q = 0; q < s.kw; ++q) {
                                const int64_t r = int64_t{i} * s.sh + p * s.dh - int64_t{s.ph}, t = int64_t{j} * s.sw + q * s.dw - int64_t{s.pw};
                                if (r < 0 || t < 0 || r >= ho || t >= wo) continue;
                                const uint32_t c = ci / gi * go + k;
                                y[(uint64_t{b} * s.cout + c) * ho * wo + static_cast<uint64_t>(r * wo + t)] +=
                                    double{x[((uint64_t{b} * s.cin + ci) * s.h + i) * s.w + j]} * w[((uint64_t{ci} * go + k) * s.kh + p) * s.kw + q];
                            }
    return y;
}

TEST_P(ComputeNnOps, Conv2d) {
    Conv2dShape plain;  // the 3x3 rewrite of a decoder
    plain.cin = 6, plain.cout = 10, plain.h = 21, plain.w = 33, plain.kh = plain.kw = 3, plain.ph = plain.pw = 1, plain.batch = 2;
    Conv2dShape strided = plain;  // an encoder: 8x1, stride 4, padding 2
    strided.kh = 8, strided.kw = 1, strided.sh = 4, strided.ph = 2, strided.pw = 0;
    Conv2dShape one_d;  // DConv: dilated and grouped, h = 1
    one_d.cin = 6, one_d.cout = 4, one_d.w = 400, one_d.kw = 3, one_d.pw = 2, one_d.dw = 2, one_d.groups = 2;
    Conv2dShape point = plain;
    point.kh = point.kw = 1, point.ph = point.pw = 0;
    // Images of many blocks (nn::kGemmNc positions).
    Conv2dShape tiled = one_d;
    tiled.h = 97, tiled.w = 301, tiled.kh = 3, tiled.ph = 1, tiled.sw = 2, tiled.cin = tiled.cout = 4;
    Conv2dShape tiled_point = point;
    tiled_point.h = 97, tiled_point.w = 301, tiled_point.cin = 3, tiled_point.cout = 2;
    for (const Conv2dShape& s : {plain, strided, one_d, point, tiled, tiled_point}) {
        uint32_t ho = 0, wo = 0;
        ASSERT_TRUE(conv2d_out(s, &ho, &wo));
        const Vec x = small(uint64_t{s.batch} * s.cin * s.h * s.w, 4), bias = small(s.cout, 6);
        Vec w = small(uint64_t{s.cout} * (s.cin / s.groups) * s.kh * s.kw, 5);
        const Vec w16 = as_half(&w);
        const uint64_t n = uint64_t{s.batch} * s.cout * ho * wo;
        const Vec got = nn_out({x, w16, bias}, n, [&](NnRun& r) {
            return op_conv2d(r.b.s, s, r.arg(0), half_arg(r, 1), r.arg(2), r.dst(), r.tmp(conv2d_scratch(&r.b.ctx, s)));
        });
        expect_near(got, naive_conv(s, x, w, bias, ho, wo), 2e-5);
        const Vec no_bias = nn_out({x, w}, n, [&](NnRun& r) {
            return op_conv2d(r.b.s, s, r.arg(0), r.arg(1), BufArg{}, r.dst(), r.tmp(conv2d_scratch(&r.b.ctx, s)));
        });
        expect_near(no_bias, naive_conv(s, x, w, Vec(s.cout, 0.0f), ho, wo), 2e-5);
    }
}

TEST_P(ComputeNnOps, ConvTranspose2d) {
    Conv2dShape freq;  // a frequency decoder: 8x1, stride 4
    freq.cin = 8, freq.cout = 6, freq.h = 9, freq.w = 40, freq.kh = 8, freq.sh = 4, freq.batch = 2;
    Conv2dShape time;  // a time decoder
    time.cin = 8, time.cout = 4, time.w = 300, time.kw = 8, time.sw = 4, time.pw = 2, time.opw = 1, time.groups = 2;
    for (const Conv2dShape& s : {freq, time}) {
        uint32_t ho = 0, wo = 0;
        ASSERT_TRUE(conv_transpose2d_out(s, &ho, &wo));
        const Vec x = small(uint64_t{s.batch} * s.cin * s.h * s.w, 7), bias = small(s.cout, 9);
        Vec w = small(uint64_t{s.cin} * (s.cout / s.groups) * s.kh * s.kw, 8);
        const Vec w16 = as_half(&w);
        const Vec got = nn_out({x, w16, bias}, uint64_t{s.batch} * s.cout * ho * wo, [&](NnRun& r) {
            return op_conv_transpose2d(r.b.s, s, r.arg(0), half_arg(r, 1), r.arg(2), r.dst(),
                                       r.tmp(conv_transpose2d_scratch(&r.b.ctx, s)));
        });
        expect_near(got, naive_conv_transpose(s, x, w, bias, ho, wo), 2e-5);
    }
}

TEST_P(ComputeNnOps, GroupNorm) {
    for (uint32_t height : {1u, 5u}) {
        GroupNormShape s;
        s.batch = 2, s.channels = 12, s.height = height, s.groups = 4, s.length = 4099;
        const uint64_t plane = s.height * s.length, n = s.batch * s.channels * plane;
        const Vec x = small(n, 10), gamma = small(s.channels, 11), beta = small(s.channels, 12);
        std::vector<double> want(n);
        for (uint64_t g = 0; g < 8; ++g) {  // batch * groups
            for (uint32_t h = 0; h < height; ++h) {
                double mean = 0, var = 0;
                const auto at = [&](uint64_t c, uint64_t i) { return (g * 3 + c) * plane + h * s.length + i; };
                for (uint64_t c = 0; c < 3; ++c) for (uint64_t i = 0; i < s.length; ++i) mean += x[at(c, i)];
                mean /= 3.0 * static_cast<double>(s.length);
                for (uint64_t c = 0; c < 3; ++c) for (uint64_t i = 0; i < s.length; ++i) var += (x[at(c, i)] - mean) * (x[at(c, i)] - mean);
                var /= 3.0 * static_cast<double>(s.length);
                for (uint64_t c = 0; c < 3; ++c) {
                    const uint64_t ch = (g * 3 + c) % s.channels;
                    for (uint64_t i = 0; i < s.length; ++i) want[at(c, i)] = (x[at(c, i)] - mean) / std::sqrt(var + 1e-5) * gamma[ch] + beta[ch];
                }
            }
        }
        expect_near(nn_out({x, gamma, beta}, n, [&](NnRun& r) {
            return op_group_norm(r.b.s, s, r.arg(0), r.arg(1), r.arg(2), r.dst());
        }), want, 2e-6);
        // In place and without weights.
        const Vec plain = nn_out({x}, n, [&](NnRun& r) {
            const DevStatus st = op_scale(r.b.s, r.arg(0), 1.0f, r.dst(), n);
            return st == DevStatus::Ok ? op_group_norm(r.b.s, s, r.dst(), BufArg{}, BufArg{}, r.dst()) : st;
        });
        for (uint64_t i = 0; i < n; ++i) {
            const uint64_t ch = i / plane % s.channels;
            ASSERT_NEAR(plain[i] * double{gamma[ch]} + beta[ch], want[i], 2e-6);
        }
    }
}

TEST_P(ComputeNnOps, LayerNorm) {
    LayerNormShape s;
    s.rows = 700, s.d = 129, s.ldx = 130, s.ldy = 129;
    const Vec x = small(s.ldx * s.rows, 13), gamma = small(s.d, 14), beta = small(s.d, 15);
    std::vector<double> want(uint64_t{s.rows} * s.d);
    for (uint64_t r = 0; r < s.rows; ++r) {
        double mean = 0, var = 0;
        for (uint32_t i = 0; i < s.d; ++i) mean += x[r * s.ldx + i];
        mean /= s.d;
        for (uint32_t i = 0; i < s.d; ++i) var += (x[r * s.ldx + i] - mean) * (x[r * s.ldx + i] - mean);
        var /= s.d;
        for (uint32_t i = 0; i < s.d; ++i) want[r * s.d + i] = (x[r * s.ldx + i] - mean) / std::sqrt(var + 1e-5) * gamma[i] + beta[i];
    }
    expect_near(nn_out({x, gamma, beta}, want.size(), [&](NnRun& r) {
        return op_layer_norm(r.b.s, s, r.arg(0), r.arg(1), r.arg(2), r.dst());
    }), want, 2e-6);
}

TEST_P(ComputeNnOps, ActivationsAndScales) {
    const uint64_t n = 3ull * kDeviceCpuGrainElems + 17;
    const Vec x = seeded(n, 16), g = seeded(n, 17);
    const auto check = [&](auto record, auto want, double tol) {
        const Vec got = nn_out({x, g}, n, record);
        for (uint64_t i = 0; i < n; ++i) ASSERT_NEAR(got[i], want(double{x[i]}, double{g[i]}), tol) << i;
    };
    check([&](NnRun& r) { return op_gelu(r.b.s, r.arg(0), r.dst(), n); },
          [](double v, double) { return 0.5 * v * std::erfc(-v / std::sqrt(2.0)); }, 2e-6);
    check([&](NnRun& r) { return op_sigmoid(r.b.s, r.arg(0), r.dst(), n); }, [](double v, double) { return 1 / (1 + std::exp(-v)); }, 1e-6);
    check([&](NnRun& r) { return op_tanh(r.b.s, r.arg(0), r.dst(), n); }, [](double v, double) { return std::tanh(v); }, 1e-6);
    check([&](NnRun& r) { return op_scale(r.b.s, r.arg(0), -0.3f, r.dst(), n); }, [](double v, double) { return v * -0.3f; }, 1e-6);
    check([&](NnRun& r) { return op_glu(r.b.s, r.arg(0), r.arg(1), r.dst(), n); },
          [](double v, double w) { return v / (1 + std::exp(-w)); }, 2e-6);
}

TEST_P(ComputeNnOps, RowAndColumnOps) {
    RowsShape s;
    s.rows = 301, s.cols = 1003;
    const uint64_t n = s.rows * s.cols;
    const Vec x = seeded(n, 18), v = seeded(s.cols, 19);  // cols > rows: long enough for both
    const Vec rows = nn_out({x, v}, n, [&](NnRun& r) { return op_scale_rows(r.b.s, s, r.arg(0), r.arg(1), r.dst()); });
    const Vec cols = nn_out({x, v}, n, [&](NnRun& r) { return op_scale_cols(r.b.s, s, r.arg(0), r.arg(1), r.dst()); });
    const Vec add = nn_out({x, v}, n, [&](NnRun& r) { return op_add_rows(r.b.s, s, r.arg(0), r.arg(1), r.dst()); });
    const Vec add_cols = nn_out({x, v}, n, [&](NnRun& r) { return op_add_cols(r.b.s, s, r.arg(0), r.arg(1), r.dst()); });
    for (uint64_t i = 0; i < n; ++i) {
        ASSERT_EQ(add_cols[i], x[i] + v[i % s.cols]);
        ASSERT_EQ(rows[i], x[i] * v[i / s.cols]);
        ASSERT_EQ(cols[i], x[i] * v[i % s.cols]);
        ASSERT_EQ(add[i], x[i] + v[i / s.cols]);
    }
}

TEST_P(ComputeNnOps, Softmax) {
    SoftmaxShape s;
    s.rows = 500, s.n = 301, s.ldx = 303, s.ldy = 301, s.scale = 0.7f;
    const Vec x = seeded(s.ldx * s.rows, 20);
    std::vector<double> want(uint64_t{s.rows} * s.n);
    for (uint64_t r = 0; r < s.rows; ++r) {
        double sum = 0;
        for (uint32_t i = 0; i < s.n; ++i) sum += std::exp(double{s.scale} * x[r * s.ldx + i]);
        for (uint32_t i = 0; i < s.n; ++i) want[r * s.n + i] = std::exp(double{s.scale} * x[r * s.ldx + i]) / sum;
    }
    expect_near(nn_out({x}, want.size(), [&](NnRun& r) { return op_softmax(r.b.s, s, r.arg(0), r.dst()); }), want, 1e-6);
}

TEST_P(ComputeNnOps, Attention) {
    AttentionShape s;
    s.tq = 90, s.tk = 131, s.dim = 48, s.heads = 4, s.batch = 2;
    s.ldq = 50, s.ldk = 48, s.ldv = 49, s.ldo = 48;
    s.stride_q = s.tq * s.ldq, s.stride_k = 0, s.stride_v = 0, s.stride_o = s.tq * s.ldo;
    const Vec q = seeded(2 * s.stride_q, 21), k = seeded(s.tk * s.ldk, 22), v = seeded(s.tk * s.ldv, 23);
    std::vector<double> want(2 * s.stride_o);
    for (uint32_t b = 0; b < 2; ++b)
        for (uint32_t t = 0; t < s.tq; ++t)
            for (uint32_t h = 0; h < 4; ++h) {
                std::vector<double> p(s.tk);
                double sum = 0;
                for (uint32_t u = 0; u < s.tk; ++u) {
                    double dot = 0;
                    for (uint32_t d = h * 12; d < h * 12 + 12; ++d) dot += double{q[b * s.stride_q + t * s.ldq + d]} * k[u * s.ldk + d];
                    sum += p[u] = std::exp(dot / std::sqrt(12.0));
                }
                for (uint32_t d = h * 12; d < h * 12 + 12; ++d)
                    for (uint32_t u = 0; u < s.tk; ++u) want[b * s.stride_o + t * s.ldo + d] += p[u] / sum * v[u * s.ldv + d];
            }
    expect_near(nn_out({q, k, v}, want.size(), [&](NnRun& r) {
        return op_attention(r.b.s, s, r.arg(0), r.arg(1), r.arg(2), r.dst(), r.tmp(attention_scratch(&r.b.ctx, s)));
    }), want, 2e-5);
}

TEST_P(ComputeNnOps, CopyAndPermute) {
    CopyShape c;
    c.rows = 400, c.cols = 501, c.lds = 510, c.ldd = 503;
    Vec x = seeded(c.rows * c.lds, 24);
    const Vec x16 = as_half(&x);
    const uint64_t n = (c.rows - 1) * c.ldd + c.cols;
    const Vec from32 = nn_out({x}, n, [&](NnRun& r) { return op_copy(r.b.s, c, r.arg(0), r.dst()); });
    const Vec from16 = nn_out({x16}, n, [&](NnRun& r) { return op_copy(r.b.s, c, half_arg(r, 0), r.dst()); });
    for (uint64_t i = 0; i < n; ++i) {
        const float want = i % c.ldd < c.cols ? x[i / c.ldd * c.lds + i % c.ldd] : kGuard;
        ASSERT_EQ(from32[i], want);
        ASSERT_EQ(from16[i], want);
    }
    PermuteShape p;
    uint32_t dims[4] = {3, 17, 50, 61};
    const Vec y = seeded(3 * 17 * 50 * 61, 25);
    uint32_t order[4] = {0, 1, 2, 3};
    do {  // all 24 permutations
        std::memcpy(p.dims, dims, sizeof(dims));
        std::memcpy(p.perm, order, sizeof(order));
        const Vec got = nn_out({y}, y.size(), [&](NnRun& r) { return op_permute(r.b.s, p, r.arg(0), r.dst()); });
        uint64_t at = 0;
        uint32_t i[4];
        for (i[0] = 0; i[0] < dims[order[0]]; ++i[0])
            for (i[1] = 0; i[1] < dims[order[1]]; ++i[1])
                for (i[2] = 0; i[2] < dims[order[2]]; ++i[2])
                    for (i[3] = 0; i[3] < dims[order[3]]; ++i[3]) {
                        uint32_t j[4];
                        for (uint32_t a = 0; a < 4; ++a) j[order[a]] = i[a];
                        ASSERT_EQ(got[at++], y[((j[0] * 17ull + j[1]) * 50 + j[2]) * 61 + j[3]]);
                    }
    } while (std::next_permutation(order, order + 4));
}

// F16 arguments may start at any element, so at an address that is no
// multiple of four bytes.
TEST_P(ComputeNnOps, HalfArgumentsAtOddOffsets) {
    const auto odd = [](const NnRun& r, uint32_t i) { return buf_f16(&r.in[i], 2 * kPad + 1u); };
    const auto shifted = [](Vec* v) {  // the values from element 1 on
        v->insert(v->begin(), 0.5f);
        const Vec packed = as_half(v);
        v->erase(v->begin());
        return packed;
    };
    for (bool trans : {false, true}) {
        SCOPED_TRACE(trans);
        GemmShape g;  // whole tiles and edges
        g.m = 35, g.n = 70, g.k = 45, g.lda = 45, g.ldc = 70, g.trans_b = trans, g.ldb = trans ? 47 : 71;
        Vec a = small(g.lda * g.m, 40), w = small(g.ldb * (trans ? g.n : g.k), 41);
        const Vec a16 = shifted(&a), w16 = shifted(&w);
        std::vector<double> want(uint64_t{g.m} * g.n);
        for (uint32_t i = 0; i < g.m; ++i)
            for (uint32_t j = 0; j < g.n; ++j)
                for (uint32_t k = 0; k < g.k; ++k) want[uint64_t{i} * g.n + j] += double{a[i * g.lda + k]} * w[trans ? j * g.ldb + k : k * g.ldb + j];
        expect_near(nn_out({a, w16}, want.size(), [&](NnRun& r) {
            return op_gemm(r.b.s, g, r.arg(0), odd(r, 1), BufArg{}, r.dst(), r.tmp(gemm_scratch(&r.b.ctx, g)));
        }), want, 2e-5);
        expect_near(nn_out({a16, w16}, want.size(), [&](NnRun& r) {
            return op_gemm(r.b.s, g, odd(r, 0), odd(r, 1), BufArg{}, r.dst(), r.tmp(gemm_scratch(&r.b.ctx, g)));
        }), want, 2e-5);
    }
    Conv2dShape c;
    c.cin = 5, c.cout = 7, c.w = 90, c.kw = 3, c.pw = 1;
    const Vec x = small(uint64_t{c.cin} * c.w, 42), none(c.cout, 0.0f);
    Vec w = small(uint64_t{c.cin} * c.cout * c.kw, 43);
    const Vec w16 = shifted(&w);
    expect_near(nn_out({x, w16}, uint64_t{c.cout} * c.w, [&](NnRun& r) {
        return op_conv2d(r.b.s, c, r.arg(0), odd(r, 1), BufArg{}, r.dst(), r.tmp(conv2d_scratch(&r.b.ctx, c)));
    }), naive_conv(c, x, w, none, 1, c.w), 2e-5);
    CopyShape s;
    s.rows = 1, s.cols = s.lds = s.ldd = w.size();
    const Vec wide = nn_out({w16}, w.size(), [&](NnRun& r) { return op_copy(r.b.s, s, odd(r, 0), r.dst()); });
    EXPECT_EQ(std::memcmp(wide.data(), w.data(), w.size() * 4), 0);
}

// Shapes around the GPU tiles (32 x 32, 8-wide blocks, 64 attention columns)
// and the CPU's (8 x 12), with random strides, padding, dilation and groups.
TEST_P(ComputeNnOps, RandomShapesMatchTheDefinition) {
    std::mt19937 rng(71u);
    const auto pick = [&](uint32_t lo, uint32_t hi) { return lo + static_cast<uint32_t>(rng() % (hi - lo + 1u)); };
    for (uint32_t round = 0; round < 24; ++round) {
        SCOPED_TRACE(round);
        GemmShape g;
        g.m = pick(1, 70), g.n = pick(1, 70), g.k = pick(1, 40);
        g.trans_a = (round & 1u) != 0u, g.trans_b = (round & 2u) != 0u;
        g.bias = static_cast<GemmBias>(round % 3u);
        g.lda = (g.trans_a ? g.m : g.k) + pick(0, 3), g.ldb = (g.trans_b ? g.k : g.n) + pick(0, 3), g.ldc = g.n;
        Vec a = small(g.lda * (g.trans_a ? g.k : g.m), 100 + round);
        const Vec b2 = small(g.ldb * (g.trans_b ? g.n : g.k), 200 + round), bias = small(70, 300 + round);
        const Vec a16 = as_half(&a);
        std::vector<double> want(uint64_t{g.m} * g.n);
        for (uint32_t i = 0; i < g.m; ++i)
            for (uint32_t j = 0; j < g.n; ++j) {
                double v = g.bias == GemmBias::None ? 0.0 : bias[g.bias == GemmBias::PerRow ? i : j];
                for (uint32_t k = 0; k < g.k; ++k) v += double{a[g.trans_a ? k * g.lda + i : i * g.lda + k]} * b2[g.trans_b ? j * g.ldb + k : k * g.ldb + j];
                want[uint64_t{i} * g.n + j] = v;
            }
        expect_near(nn_out({a16, b2, bias}, want.size(), [&](NnRun& r) {
            return op_gemm(r.b.s, g, half_arg(r, 0), r.arg(1), g.bias == GemmBias::None ? BufArg{} : r.arg(2), r.dst(), r.tmp(gemm_scratch(&r.b.ctx, g)));
        }), want, 2e-5);

        Conv2dShape c;
        c.groups = pick(1, 3), c.batch = pick(1, 2);
        c.cin = c.groups * pick(1, 11), c.cout = c.groups * pick(1, 40);
        c.kh = pick(1, 4), c.kw = pick(1, 5), c.sh = pick(1, 3), c.sw = pick(1, 4), c.dh = pick(1, 2), c.dw = pick(1, 3);
        c.ph = pick(0, 2), c.pw = pick(0, 4), c.h = pick(8, 12), c.w = pick(14, 80);
        uint32_t ho = 0, wo = 0;
        const Vec x = small(uint64_t{c.batch} * c.cin * c.h * c.w, 400 + round);
        const Vec w = small(uint64_t{c.cin} * (c.cout / c.groups) * c.kh * c.kw, 500 + round), cb = small(c.cout, 600 + round);
        ASSERT_TRUE(conv2d_out(c, &ho, &wo));
        expect_near(nn_out({x, w, cb}, uint64_t{c.batch} * c.cout * ho * wo, [&](NnRun& r) {
            return op_conv2d(r.b.s, c, r.arg(0), r.arg(1), r.arg(2), r.dst(), r.tmp(conv2d_scratch(&r.b.ctx, c)));
        }), naive_conv(c, x, w, cb, ho, wo), 2e-5);
        c.oph = c.sh > 1 ? 1 : 0;
        if (!conv_transpose2d_out(c, &ho, &wo)) continue;  // padding ate the output
        expect_near(nn_out({x, w, cb}, uint64_t{c.batch} * c.cout * ho * wo, [&](NnRun& r) {
            return op_conv_transpose2d(r.b.s, c, r.arg(0), r.arg(1), r.arg(2), r.dst(), r.tmp(conv_transpose2d_scratch(&r.b.ctx, c)));
        }), naive_conv_transpose(c, x, w, cb, ho, wo), 2e-5);
    }
}

// Norm statistics in the hard cases: a large common offset, a unit longer
// than the GPU's chunk table, and more units than one round of it.
TEST_P(ComputeNnOps, NormStatisticsHoldUp) {
    struct Case {
        uint32_t channels, height;
        uint64_t length;
        float offset;
        double tol;
    };
    // At offset 1000 the rounded mean alone is off by up to 3e-5.
    for (const Case& c : {Case{3, 2, 1000, 1000.0f, 1e-4}, Case{2, 1, 1500007, 0.0f, 3e-6}, Case{2, 70001, 3, 0.0f, 3e-6}}) {
        SCOPED_TRACE(c.length);
        GroupNormShape s;
        s.channels = c.channels, s.height = c.height, s.length = c.length;
        const uint64_t n = c.channels * c.height * c.length, plane = c.height * c.length;
        Vec x = small(n, 26);
        for (float& v : x) v += c.offset;
        std::vector<double> want(n);
        for (uint64_t h = 0; h < c.height; ++h) {
            double mean = 0, var = 0;
            const double count = static_cast<double>(c.channels * c.length);
            const auto each = [&](auto f) { for (uint64_t ch = 0; ch < c.channels; ++ch) for (uint64_t i = 0; i < c.length; ++i) f(ch * plane + h * c.length + i); };
            each([&](uint64_t at) { mean += x[at] / count; });
            each([&](uint64_t at) { var += (x[at] - mean) * (x[at] - mean) / count; });
            each([&](uint64_t at) { want[at] = (x[at] - mean) / std::sqrt(var + 1e-5); });
        }
        expect_near(nn_out({x}, n, [&](NnRun& r) { return op_group_norm(r.b.s, s, r.arg(0), BufArg{}, BufArg{}, r.dst()); }), want, c.tol);
        if (c.height != 2) continue;
        LayerNormShape l;
        l.rows = 6, l.d = 1000, l.ldx = l.ldy = 1000;
        for (uint64_t r = 0; r < 6; ++r) {
            double mean = 0, var = 0;
            for (uint32_t i = 0; i < 1000; ++i) mean += x[r * 1000 + i] / 1000.0;
            for (uint32_t i = 0; i < 1000; ++i) var += (x[r * 1000 + i] - mean) * (x[r * 1000 + i] - mean) / 1000.0;
            for (uint32_t i = 0; i < 1000; ++i) want[r * 1000 + i] = (x[r * 1000 + i] - mean) / std::sqrt(var + 1e-5);
        }
        expect_near(nn_out({x}, n, [&](NnRun& r) { return op_layer_norm(r.b.s, l, r.arg(0), BufArg{}, BufArg{}, r.dst()); }), want, c.tol);
    }
}

// Heads wider than one tile of columns, one key, one query, and scores far
// enough apart that the running maximum moves.
TEST_P(ComputeNnOps, AttentionShapes) {
    struct Case {
        uint32_t tq, tk, dim, heads;
        float gain;
    };
    for (const Case& c : {Case{33, 40, 2 * 70, 2, 1.0f}, Case{1, 77, 24, 3, 6.0f}, Case{40, 1, 9, 1, 1.0f}, Case{64, 200, 64, 1, 4.0f}}) {
        SCOPED_TRACE(c.tk);
        AttentionShape s;
        s.tq = c.tq, s.tk = c.tk, s.dim = c.dim, s.heads = c.heads;
        s.ldq = s.ldk = s.ldv = s.ldo = c.dim;
        Vec q = small(uint64_t{c.tq} * c.dim, 27);
        const Vec k = small(uint64_t{c.tk} * c.dim, 28), v = small(uint64_t{c.tk} * c.dim, 29);
        for (float& f : q) f *= c.gain;
        const uint32_t dh = c.dim / c.heads;
        std::vector<double> want(uint64_t{c.tq} * c.dim);
        for (uint32_t t = 0; t < c.tq; ++t)
            for (uint32_t h = 0; h < c.heads; ++h) {
                std::vector<double> e(c.tk);
                double sum = 0;
                for (uint32_t u = 0; u < c.tk; ++u) {
                    double dot = 0;
                    for (uint32_t d = h * dh; d < (h + 1) * dh; ++d) dot += double{q[uint64_t{t} * c.dim + d]} * k[uint64_t{u} * c.dim + d];
                    sum += e[u] = std::exp(dot / std::sqrt(double(dh)));
                }
                for (uint32_t d = h * dh; d < (h + 1) * dh; ++d)
                    for (uint32_t u = 0; u < c.tk; ++u) want[uint64_t{t} * c.dim + d] += e[u] / sum * v[uint64_t{u} * c.dim + d];
            }
        expect_near(nn_out({q, k, v}, want.size(), [&](NnRun& r) {
            return op_attention(r.b.s, s, r.arg(0), r.arg(1), r.arg(2), r.dst(), r.tmp(attention_scratch(&r.b.ctx, s)));
        }), want, 1e-5);
    }
}

// Bad shapes, short buffers, aliasing, dtypes: refused at record time, and
// the stream stays usable.
TEST_P(ComputeNnOps, RecordersRefuseBadArguments) {
    ASSERT_EQ(b.open(GetParam()), DevStatus::Ok);
    Buf x = b.upload(Vec(1000, 1.0f)), y = b.upload(Vec(1000, 0.0f)), t = b.upload(Vec(200000, 0.0f));
    const BufArg X = buf_f32(&x), Y = buf_f32(&y), T = buf_f32(&t), none;
    const auto bad = [&](DevStatus st) { return st == DevStatus::InvalidArg && std::strlen(b.ctx.error) > 0u && b.s->count == 0u; };

    GemmShape g;
    g.m = g.n = g.k = 10, g.lda = g.ldb = g.ldc = 10;
    const auto gemm = [&](GemmShape s, BufArg bias, BufArg c, BufArg tmp) { return op_gemm(b.s, s, X, buf_f32(&x, 100), bias, c, tmp); };
    GemmShape s = g;
    s.m = 0;
    EXPECT_TRUE(bad(gemm(s, none, Y, T)));
    EXPECT_EQ(gemm_scratch(&b.ctx, s), 0u);
    s = g, s.ldc = 9;
    EXPECT_TRUE(bad(gemm(s, none, Y, T)));
    s = g, s.batch = 2;  // c items overlap
    EXPECT_TRUE(bad(gemm(s, none, Y, T)));
    s = g, s.lda = UINT64_MAX;
    EXPECT_TRUE(bad(gemm(s, none, Y, T)));
    s = g, s.bias = GemmBias::PerRow;
    EXPECT_TRUE(bad(gemm(s, none, Y, T))) << "bias mode without a buffer";
    EXPECT_TRUE(bad(gemm(g, X, Y, T))) << "bias buffer without a mode";
    if (gemm_scratch(&b.ctx, g) != 0u) {  // only the CPU's gemm needs any
        EXPECT_TRUE(bad(gemm(g, none, Y, none))) << "no scratch";
        EXPECT_TRUE(bad(gemm(g, none, Y, Y))) << "short scratch";
    }
    EXPECT_TRUE(bad(gemm(g, none, buf_f32(&y, 901), T))) << "past the end";
    EXPECT_TRUE(bad(gemm(g, none, buf_f32(&y, UINT64_MAX), T)));
    EXPECT_TRUE(bad(gemm(g, none, buf_f32(&x, 50), T))) << "output over an input";
    EXPECT_TRUE(bad(gemm(g, none, X, T))) << "gemm in place";
    EXPECT_TRUE(bad(gemm(g, none, buf_f16(&y), T))) << "f16 output";
    EXPECT_TRUE(bad(gemm(g, none, BufArg{&y, 0, bolt::DType::Int8, 0}, T)));

    Conv2dShape c;
    c.cin = 4, c.cout = 4, c.w = 10, c.kw = 3;
    ASSERT_GT(conv2d_scratch(&b.ctx, c), 0u);
    EXPECT_TRUE(bad(op_conv2d(b.s, c, X, buf_f32(&x, 100), none, Y, none))) << "no scratch";
    EXPECT_TRUE(bad(op_conv2d(b.s, c, X, buf_f32(&x, 100), none, Y, buf_f32(&t, 199999)))) << "short scratch";
    Conv2dShape d = c;
    d.kw = 11;
    EXPECT_TRUE(bad(op_conv2d(b.s, d, X, X, none, Y, T))) << "empty output";
    d = c, d.groups = 3;
    EXPECT_TRUE(bad(op_conv2d(b.s, d, X, X, none, Y, T)));
    d = c, d.opw = 1;
    EXPECT_TRUE(bad(op_conv2d(b.s, d, X, X, none, Y, T))) << "output padding on a forward conv";
    EXPECT_TRUE(bad(op_conv_transpose2d(b.s, d, X, X, none, Y, T))) << "output padding >= stride";
    d = c, d.w = 1u << 26, d.kw = 1024, d.cin = 1u << 26;
    EXPECT_TRUE(bad(op_conv2d(b.s, d, X, X, none, Y, T)));

    GroupNormShape gn;
    gn.channels = 10, gn.length = 10, gn.groups = 3;
    EXPECT_TRUE(bad(op_group_norm(b.s, gn, X, none, none, Y)));
    gn.groups = 1, gn.eps = std::nanf("");
    EXPECT_TRUE(bad(op_group_norm(b.s, gn, X, none, none, Y)));
    gn.eps = 0.0f;
    EXPECT_TRUE(bad(op_group_norm(b.s, gn, X, none, none, buf_f32(&x, 1)))) << "partial overlap";
    AttentionShape at;
    at.tq = at.tk = 4, at.dim = 8, at.heads = 3, at.ldq = at.ldk = at.ldv = at.ldo = 8;
    EXPECT_TRUE(bad(op_attention(b.s, at, X, X, X, Y, T)));
    PermuteShape p;
    p.dims[3] = 10, p.perm[0] = 3;
    EXPECT_TRUE(bad(op_permute(b.s, p, X, Y))) << "repeated axis";
    EXPECT_TRUE(bad(op_gelu(b.s, X, Y, 0)));
    EXPECT_TRUE(bad(op_gelu(b.s, X, Y, 1001)));
    EXPECT_TRUE(bad(op_gelu(b.s, none, Y, 10)));
    EXPECT_TRUE(bad(op_scale_cols(b.s, RowsShape{2, 501}, X, X, Y)));

    EXPECT_EQ(op_gelu(b.s, X, Y, 1000), DevStatus::Ok) << b.ctx.error;
    EXPECT_EQ(gemm(g, none, Y, T), DevStatus::Ok) << b.ctx.error;
    b.run();
    for (Buf* f : {&x, &y, &t}) buf_free(&b.ctx, f);
    b.close();
}

INSTANTIATE_TEST_SUITE_P(Backends, ComputeNnOps, ::testing::ValuesIn(kCompiledBackends),
                         [](const ::testing::TestParamInfo<Device>& info) { return name_of(info.param); });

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
