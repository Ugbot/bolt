// test_compute_device.cpp — the bolt::compute device layer (MAXX-106).
//
// Every compiled backend (CPU always; Metal with BOLT_WITH_METAL; Vulkan with
// BOLT_WITH_VULKAN) runs the same streams and is compared with the CPU
// backend. fill / add / mul must match bit for bit everywhere (they are
// exactly rounded); axpy must match bit for bit on CPU and Metal (fma rounds
// once) and within 1 ulp on Vulkan (its spec lets fma round twice). Only
// compiled backends are instantiated; one that is compiled but has no device
// on this machine is skipped.
// All data is seeded and in the normal float range (GPUs may flush
// denormals).

#include "bolt/compute/device.h"
#include "bolt/compute/cpu_backend.h"
#include "bolt/compute/ops.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "bolt/bolt_port.h"
#include "bolt/bolt_scheduler.h"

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

    DevStatus open(Device d) {
        const DevStatus st = device_open(d, nullptr, &ctx);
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
        const DevStatus st = b.open(GetParam());
        if (st == DevStatus::Unavailable) GTEST_SKIP() << name_of(GetParam()) << ": " << b.ctx.error;
        ASSERT_EQ(st, DevStatus::Ok) << b.ctx.error;
    }
    void TearDown() override {
        if (b.ctx.open) b.close();
    }
    bool exact_fma() const { return GetParam() != Device::Vulkan; }

    void expect_matches_cpu(const ProgramOut& got, const ProgramOut& ref) {
        ASSERT_EQ(got.y.size(), ref.y.size());
        ASSERT_EQ(got.z.size(), ref.z.size());
        uint64_t bad = 0;
        for (size_t i = 0; i < ref.y.size(); ++i) {
            const uint32_t d = ulp_distance(got.y[i], ref.y[i]);
            bad += exact_fma() ? (d != 0) : (d > 1);
        }
        EXPECT_EQ(bad, 0u) << "axpy result differs from the CPU";
        // z = (y + w) * w is exact given y; on Vulkan y may be 1 ulp off,
        // which (y + w) * w can grow to a few ulp, never more.
        bad = 0;
        for (size_t i = 0; i < ref.z.size(); ++i) {
            const uint32_t d = ulp_distance(got.z[i], ref.z[i]);
            bad += exact_fma() ? (d != 0) : (d > 4);
        }
        EXPECT_EQ(bad, 0u) << "add/mul result differs from the CPU";
    }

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

}  // namespace
