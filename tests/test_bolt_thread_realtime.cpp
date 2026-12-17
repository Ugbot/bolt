// test_bolt_thread_realtime.cpp: MM-4. Parameter derivation (pure), realtime
// enter/leave on an isolated thread (macOS must configure; Linux/Windows may
// truthfully refuse without privilege or the MMCSS service), workgroup
// join/leave (macOS), Scheduler worker hooks, page prefault/lock, and a
// no-allocation check over every cold call.
#include "bolt/thread/bolt_thread_realtime.h"
#include "bolt/bolt_arena.h"
#include "bolt/bolt_scheduler.h"
#include <gtest/gtest.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <thread>
#if defined(__APPLE__)
#include <os/workgroup.h>
#endif

namespace {
std::atomic<std::uint64_t> g_alloc_count{0};
}  // namespace

void* operator new(std::size_t n) {
    g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(n == 0 ? 1 : n);
    if (!p) std::abort();
    return p;
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    return std::malloc(n == 0 ? 1 : n);
}
void* operator new[](std::size_t n, const std::nothrow_t& t) noexcept { return ::operator new(n, t); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }

namespace {
using bolt::RealtimeParams;
using bolt::RealtimeStatus;

RealtimeParams audio(std::uint32_t frames, std::uint32_t rate) {
    bolt::RealtimeAudioSpec spec{};
    spec.frames_per_buffer = frames;
    spec.sample_rate_hz = rate;
    RealtimeParams p{};
    EXPECT_TRUE(bolt::realtime_params_from_audio(spec, &p));
    return p;
}

void* make_workgroup() {
#if defined(__APPLE__)
    if (__builtin_available(macOS 11.0, *)) {
        return os_workgroup_parallel_create("bolt.test.realtime", nullptr);
    }
#endif
    return nullptr;
}

void release_workgroup(void* wg) {
#if defined(__APPLE__)
    if (wg != nullptr) os_release(static_cast<os_workgroup_t>(wg));
#else
    (void)wg;
#endif
}
} // namespace

TEST(RealtimeParams, DerivesPeriodComputationConstraintFromBuffer) {
    const RealtimeParams p = audio(128, 48000);
    EXPECT_EQ(p.period_ns, 2'666'666u);
    EXPECT_EQ(p.computation_ns, 1'333'333u);
    EXPECT_EQ(p.constraint_ns, 2'666'666u);
    EXPECT_TRUE(bolt::realtime_params_valid(p));

    bolt::RealtimeAudioSpec spec{};
    spec.frames_per_buffer = 512;
    spec.sample_rate_hz = 44100;
    spec.computation_permille = 250;
    spec.constraint_permille = 750;
    RealtimeParams q{};
    ASSERT_TRUE(bolt::realtime_params_from_audio(spec, &q));
    EXPECT_EQ(q.period_ns, 11'609'977u);
    EXPECT_EQ(q.computation_ns, 2'902'494u);
    EXPECT_EQ(q.constraint_ns, 8'707'482u);
}

TEST(RealtimeParams, ClampsComputationToKernelQuantum) {
    // 8192 @ 44.1k: half the period is 92.9 ms, above the 50 ms quantum cap.
    const RealtimeParams big = audio(8192, 44100);
    EXPECT_EQ(big.computation_ns, bolt::kRealtimeMaxComputationNs);
    EXPECT_EQ(big.constraint_ns, big.period_ns);
    // 4 frames @ 48k: 83 us period, half is under the 50 us floor: raised.
    const RealtimeParams small = audio(4, 48000);
    EXPECT_EQ(small.computation_ns, bolt::kRealtimeMinComputationNs);
    EXPECT_GE(small.constraint_ns, small.computation_ns);
    EXPECT_LE(small.constraint_ns, small.period_ns);
}

TEST(RealtimeParams, RefusesImpossibleSpecs) {
    RealtimeParams out{};
    out.period_ns = 7;
    const auto refused = [&](std::uint32_t frames, std::uint32_t rate, std::uint32_t comp, std::uint32_t cons) {
        bolt::RealtimeAudioSpec s{};
        s.frames_per_buffer = frames; s.sample_rate_hz = rate;
        s.computation_permille = comp; s.constraint_permille = cons;
        return !bolt::realtime_params_from_audio(s, &out);
    };
    EXPECT_TRUE(refused(0, 48000, 500, 1000));
    EXPECT_TRUE(refused(128, 0, 500, 1000));
    EXPECT_TRUE(refused(128, 48000, 0, 1000));
    EXPECT_TRUE(refused(128, 48000, 600, 500));      // computation past constraint
    EXPECT_TRUE(refused(128, 48000, 500, 1001));
    EXPECT_TRUE(refused(96000, 48000, 500, 1000));   // two-second period
    EXPECT_TRUE(refused(2, 48000, 500, 1000));       // 41 us period < 50 us quantum
    EXPECT_EQ(out.period_ns, 7u);                    // untouched on refusal

    RealtimeParams bad = audio(128, 48000);
    bad.constraint_ns = bad.period_ns + 1;
    EXPECT_FALSE(bolt::realtime_params_valid(bad));
    bad = audio(128, 48000);
    bad.computation_ns = bad.constraint_ns + 1;
    EXPECT_FALSE(bolt::realtime_params_valid(bad));
}

TEST(RealtimeParams, ConvertsToMachAbsoluteUnits) {
    const RealtimeParams p = audio(128, 48000);
    bolt::RealtimeAbsParams a{};
    ASSERT_TRUE(bolt::realtime_params_to_abs(p, 125, 3, &a));   // Apple Silicon 24 MHz timebase
    EXPECT_EQ(a.period, 63'999u);
    EXPECT_EQ(a.computation, 31'999u);
    EXPECT_EQ(a.constraint, 63'999u);
    ASSERT_TRUE(bolt::realtime_params_to_abs(p, 1, 1, &a));     // Intel: ns
    EXPECT_EQ(a.period, 2'666'666u);
    EXPECT_FALSE(bolt::realtime_params_to_abs(p, 0, 1, &a));
    EXPECT_FALSE(bolt::realtime_params_to_abs(p, 1, 0, &a));
    const RealtimeParams longp = audio(40000, 48000);            // 833 ms
    EXPECT_FALSE(bolt::realtime_params_to_abs(longp, 1, 10, &a)); // > 2^32 units
}

TEST(RealtimeThread, EntersAndLeavesOnIsolatedThread) {
    std::thread t([] {
        const RealtimeParams p = audio(128, 48000);
        ASSERT_FALSE(bolt::thread_realtime_is_current());
        const bolt::RealtimeResult in = bolt::thread_realtime_enter_current(p);
#if defined(__APPLE__)
        ASSERT_EQ(in.status, RealtimeStatus::Configured) << "kern_return " << in.os_error;
        EXPECT_EQ(in.platform, bolt::RealtimePlatform::MacTimeConstraint);
        EXPECT_EQ(in.observed.period, in.requested.period);
        EXPECT_EQ(in.observed.computation, in.requested.computation);
        EXPECT_EQ(in.observed.constraint, in.requested.constraint);
#else
        if (in.status != RealtimeStatus::Configured) {
            EXPECT_EQ(in.status, RealtimeStatus::Failed);   // no privilege / no MMCSS service
            GTEST_SKIP() << "realtime refused here, os_error " << in.os_error;
        }
#endif
        EXPECT_TRUE(bolt::thread_realtime_is_current());
        const bolt::RealtimeResult out = bolt::thread_realtime_leave_current(in);
        EXPECT_EQ(out.status, RealtimeStatus::Configured) << out.os_error;
        EXPECT_FALSE(bolt::thread_realtime_is_current());
    });
    t.join();
}

TEST(RealtimeThread, RefusesInvalidInputWithoutOsCall) {
    std::thread t([] {
        RealtimeParams bad = audio(128, 48000);
        bad.computation_ns = 1;   // under the quantum floor
        const bolt::RealtimeResult r = bolt::thread_realtime_enter_current(bad);
        EXPECT_EQ(r.status, RealtimeStatus::InvalidInput);
        EXPECT_FALSE(bolt::thread_realtime_is_current());
        const bolt::RealtimeResult l = bolt::thread_realtime_leave_current(r);
        EXPECT_EQ(l.status, RealtimeStatus::InvalidInput);
    });
    t.join();
}

TEST(RealtimeWorkgroup, JoinAndLeaveOnMacOrUnsupported) {
    bolt::WorkgroupJoinToken token{};
    EXPECT_EQ(bolt::workgroup_join_current(nullptr, &token).status, bolt::WorkgroupStatus::InvalidInput);
    EXPECT_EQ(bolt::workgroup_leave_current(&token).status, bolt::WorkgroupStatus::InvalidInput);
#if defined(__APPLE__)
    void* wg = make_workgroup();
    ASSERT_NE(wg, nullptr);
    std::thread t([wg] {
        bolt::WorkgroupJoinToken tok{};
        const bolt::WorkgroupResult j = bolt::workgroup_join_current(wg, &tok);
        ASSERT_EQ(j.status, bolt::WorkgroupStatus::Joined) << j.os_error;
        EXPECT_EQ(bolt::workgroup_join_current(wg, &tok).status, bolt::WorkgroupStatus::InvalidInput);
        EXPECT_EQ(bolt::workgroup_leave_current(&tok).status, bolt::WorkgroupStatus::Left);
        EXPECT_EQ(tok.joined, 0u);
    });
    t.join();
    release_workgroup(wg);
#else
    int dummy = 0;
    EXPECT_EQ(bolt::workgroup_join_current(&dummy, &token).status, bolt::WorkgroupStatus::Unsupported);
#endif
}

namespace {
struct HookCounts {
    std::atomic<std::uint32_t> started{0}, stopped{0};
};
void count_start(void* ctx, std::uint32_t) noexcept {
    static_cast<HookCounts*>(ctx)->started.fetch_add(1);
}
void count_stop(void* ctx, std::uint32_t) noexcept {
    static_cast<HookCounts*>(ctx)->stopped.fetch_add(1);
}
bool wait_for(const std::atomic<std::uint32_t>& v, std::uint32_t want) {
    for (int i = 0; i < 2000 && v.load() < want; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return v.load() >= want;
}
} // namespace

TEST(RealtimePool, SchedulerRunsWorkerHooksOnEveryWorker) {
    HookCounts counts;
    bolt::SchedulerConfig cfg{};
    cfg.num_workers = 3;
    cfg.on_worker_start = count_start;
    cfg.on_worker_stop = count_stop;
    cfg.worker_hook_ctx = &counts;
    bolt::Scheduler sched;
    ASSERT_TRUE(sched.init(cfg));
    EXPECT_TRUE(wait_for(counts.started, 3));
    sched.shutdown();
    EXPECT_EQ(counts.started.load(), 3u);
    EXPECT_EQ(counts.stopped.load(), 3u);
}

TEST(RealtimePool, SchedulerWorkersJoinWorkgroupAndEnterRealtime) {
#if !defined(__APPLE__)
    GTEST_SKIP() << "audio workgroups are macOS-only";
#else
    void* wg = make_workgroup();
    ASSERT_NE(wg, nullptr);
    static bolt::RealtimePool pool;   // 30+ KB: not on the test stack
    pool.workgroup = wg;
    pool.enter_realtime = 1;
    pool.params = audio(256, 48000);
    bolt::SchedulerConfig cfg{};
    cfg.num_workers = 2;
    cfg.on_worker_start = bolt::realtime_pool_on_worker_start;
    cfg.on_worker_stop = bolt::realtime_pool_on_worker_stop;
    cfg.worker_hook_ctx = &pool;
    bolt::Scheduler sched;
    ASSERT_TRUE(sched.init(cfg));
    EXPECT_TRUE(wait_for(pool.joined, 2));
    EXPECT_TRUE(wait_for(pool.realtime, 2));
    sched.shutdown();
    EXPECT_EQ(pool.failed.load(), 0u);
    for (std::uint32_t i = 0; i < 2; ++i) {
        EXPECT_EQ(pool.tokens[i].joined, 0u) << i;
        EXPECT_NE(pool.entered[i].status, RealtimeStatus::Configured) << i;
    }
    release_workgroup(wg);
#endif
}

TEST(RealtimePrefault, TouchesEveryPageAndKeepsContent) {
    constexpr std::size_t kBytes = (1u << 20) + 123;
    auto* raw = static_cast<unsigned char*>(std::malloc(kBytes + 1));
    ASSERT_NE(raw, nullptr);
    unsigned char* buf = raw + 1;   // deliberately not page aligned
    for (std::size_t i = 0; i < kBytes; ++i) buf[i] = static_cast<unsigned char>(i * 31u);
    const bolt::PrefaultResult r = bolt::memory_prefault(buf, kBytes, false);
    EXPECT_EQ(r.status, bolt::PrefaultStatus::Touched);
    EXPECT_GE(r.pages_touched, kBytes / 16384u);
    EXPECT_LE(r.pages_touched, kBytes / 4096u + 2u);
    bool same = true;
    for (std::size_t i = 0; i < kBytes; ++i) same = same && buf[i] == static_cast<unsigned char>(i * 31u);
    EXPECT_TRUE(same);

    const bolt::PrefaultResult l = bolt::memory_prefault(buf, kBytes, true);
    EXPECT_TRUE(l.status == bolt::PrefaultStatus::Locked || l.status == bolt::PrefaultStatus::LockFailed);
    if (l.status == bolt::PrefaultStatus::Locked) {
        EXPECT_EQ(l.bytes_locked, kBytes);
        EXPECT_EQ(bolt::memory_unlock(buf, kBytes), 0u);
    }
    EXPECT_EQ(bolt::memory_prefault(nullptr, 1, false).status, bolt::PrefaultStatus::InvalidInput);
    std::free(raw);
}

TEST(RealtimePrefault, ArenaBlocksAreTouchedAndLockable) {
    bolt::ArenaConfig cfg{};
    cfg.initial_block_size = 2u << 20;
    bolt::Arena arena(cfg);
    arena.set_growth_enabled(false);
    ASSERT_GE(arena.num_blocks(), 1u);
    void* live = arena.allocate(64);
    ASSERT_NE(live, nullptr);
    std::memset(live, 0x5A, 64);
    const bolt::PrefaultResult r = bolt::arena_prefault(arena, true);
    EXPECT_TRUE(r.status == bolt::PrefaultStatus::Locked || r.status == bolt::PrefaultStatus::LockFailed);
    EXPECT_GE(r.pages_touched, (2u << 20) / 16384u);
    EXPECT_EQ(static_cast<unsigned char*>(live)[63], 0x5A);   // live allocation intact
    if (r.status == bolt::PrefaultStatus::Locked) EXPECT_EQ(bolt::arena_unlock(arena), 0u);
}

TEST(RealtimeNoAlloc, ColdCallsNeverReachOperatorNew) {
    void* wg = make_workgroup();
    std::thread t([wg] {
        static unsigned char buf[64 * 1024];
        const RealtimeParams p = audio(128, 48000);
        bolt::WorkgroupJoinToken tok{};
        const std::uint64_t before = g_alloc_count.load();
        const bolt::RealtimeResult in = bolt::thread_realtime_enter_current(p);
        (void)bolt::thread_realtime_is_current();
        (void)bolt::thread_realtime_leave_current(in);
        if (wg != nullptr) {
            (void)bolt::workgroup_join_current(wg, &tok);
            (void)bolt::workgroup_leave_current(&tok);
        }
        (void)bolt::memory_prefault(buf, sizeof(buf), false);
        EXPECT_EQ(g_alloc_count.load(), before);
    });
    t.join();
    release_workgroup(wg);
}
