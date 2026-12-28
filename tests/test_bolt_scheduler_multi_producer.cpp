// test_bolt_scheduler_multi_producer.cpp — G2ICE-189: bolt::Scheduler must run
// every task exactly once when several threads submit at the same time.
//
// Real callers do this: marbledb's maintenance pool had three producers
// (G2ICE-187) and chukonu's shared warm pool is borrowed by concurrent
// top-level operators. Against the single-producer ring two producers could
// store one slot (a task silently lost) or move `head` backwards, after which
// every later submit wedges in submit_wait. Both show up here as a census
// miss or as the watchdog firing; the watchdog exits the process because a
// wedged producer cannot be joined.

#include <bolt/bolt_scheduler.h>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <thread>
#include <vector>

namespace {

constexpr std::uint32_t kProducers        = 4;
constexpr std::uint32_t kPerProducer      = 50000;
constexpr std::uint32_t kTotal            = kProducers * kPerProducer;
constexpr std::uint32_t kWorkers          = 4;
constexpr std::uint32_t kWatchdogSeconds  = 60;

std::atomic<std::uint32_t> g_runs[kTotal];
std::atomic<std::uint64_t> g_executed{0};

void census_task(void* arg) noexcept {
    const std::uintptr_t idx = reinterpret_cast<std::uintptr_t>(arg);
    assert(idx < kTotal);
    g_runs[idx].fetch_add(1, std::memory_order_relaxed);
    g_executed.fetch_add(1, std::memory_order_release);
}

struct RangeCtx {
    std::uint32_t base;
};

void census_range(void* user, std::uint32_t start, std::uint32_t end,
                  std::uint32_t) noexcept {
    const RangeCtx* c = static_cast<const RangeCtx*>(user);
    assert(c != nullptr);
    assert(end > start);
    for (std::uint32_t i = start; i < end; ++i) {
        census_task(reinterpret_cast<void*>(
            static_cast<std::uintptr_t>(c->base + i)));
    }
}

void reset_census() {
    for (std::uint32_t i = 0; i < kTotal; ++i) {
        g_runs[i].store(0, std::memory_order_relaxed);
    }
    g_executed.store(0, std::memory_order_relaxed);
}

// Waits for kTotal executions; on timeout reports and exits (a wedged producer
// cannot be joined, so returning would hang the test binary instead).
void wait_or_die(const char* what) {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::seconds(kWatchdogSeconds);
    while (g_executed.load(std::memory_order_acquire) < kTotal) {
        if (std::chrono::steady_clock::now() > deadline) {
            std::fprintf(stderr,
                "[G2ICE-189] %s: WEDGED — %llu of %u tasks executed after %us\n",
                what,
                static_cast<unsigned long long>(g_executed.load()),
                kTotal, kWatchdogSeconds);
            std::fflush(stderr);
            std::_Exit(3);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

void expect_exactly_once(const char* what) {
    std::uint32_t never = 0, dup = 0;
    for (std::uint32_t i = 0; i < kTotal; ++i) {
        const std::uint32_t k = g_runs[i].load(std::memory_order_relaxed);
        if (k == 0) ++never;
        else if (k > 1) ++dup;
    }
    EXPECT_EQ(never, 0u) << what << ": tasks never run";
    EXPECT_EQ(dup, 0u) << what << ": tasks run more than once";
}

TEST(BoltSchedulerMultiProducer, ConcurrentSubmitRunsEveryTaskOnce) {
    static bolt::Scheduler sched;
    ASSERT_TRUE(sched.init(kWorkers));
    reset_census();

    std::atomic<bool> go{false};
    std::vector<std::thread> producers;
    for (std::uint32_t p = 0; p < kProducers; ++p) {
        producers.emplace_back([p, &go] {
            while (!go.load(std::memory_order_acquire)) bolt::cpu_pause();
            for (std::uint32_t i = 0; i < kPerProducer; ++i) {
                const std::uintptr_t idx = std::uintptr_t{p} * kPerProducer + i;
                sched.submit(&census_task, reinterpret_cast<void*>(idx));
            }
        });
    }
    go.store(true, std::memory_order_release);
    wait_or_die("submit");
    for (auto& t : producers) t.join();
    // No wait_all(): it counts completions only for range/column tasks.
    expect_exactly_once("submit");
    EXPECT_EQ(sched.stats.tasks_submitted.load(), std::uint64_t{kTotal});
    sched.shutdown();
}

TEST(BoltSchedulerMultiProducer, ConcurrentSubmitRangeRunsEveryTaskOnce) {
    static bolt::Scheduler sched;
    ASSERT_TRUE(sched.init(kWorkers));
    reset_census();

    RangeCtx ctx[kProducers];
    for (std::uint32_t p = 0; p < kProducers; ++p) ctx[p].base = p * kPerProducer;

    std::atomic<bool> go{false};
    std::vector<std::thread> producers;
    for (std::uint32_t p = 0; p < kProducers; ++p) {
        producers.emplace_back([p, &go, &ctx] {
            while (!go.load(std::memory_order_acquire)) bolt::cpu_pause();
            // grain 1: one pool acquire + one ring slot per index, so the
            // payload pool's pop path is contended as hard as the ring.
            sched.submit_range(&census_range, &ctx[p], kPerProducer, 1u);
        });
    }
    go.store(true, std::memory_order_release);
    wait_or_die("submit_range");
    for (auto& t : producers) t.join();
    sched.wait_all();
    expect_exactly_once("submit_range");
    sched.shutdown();
}

// One submitter's wait_all must not return while its own range tasks run,
// however many tasks other threads complete meanwhile. With the barrier on the
// shared executed count, a second submitter's short tasks stood in for the
// first's slow one: two query stages in one chukonu process lost join matches.
std::atomic<std::uint32_t> g_slow_done{0};

void slow_range(void*, std::uint32_t, std::uint32_t, std::uint32_t) noexcept {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    g_slow_done.store(1, std::memory_order_release);
}

void quick_range(void*, std::uint32_t, std::uint32_t, std::uint32_t) noexcept {}

TEST(BoltSchedulerMultiProducer, WaitAllWaitsForTheCallersOwnTasks) {
    static bolt::Scheduler sched;
    ASSERT_TRUE(sched.init(kWorkers));
    std::atomic<bool> stop{false};
    std::thread noise([&] {
        while (!stop.load(std::memory_order_acquire)) {
            sched.submit_range(&quick_range, nullptr, 64, 1);
            sched.wait_all();
        }
    });
    std::uint32_t early = 0;
    for (std::uint32_t round = 0; round < 20; ++round) {
        g_slow_done.store(0, std::memory_order_relaxed);
        sched.submit_range(&slow_range, nullptr, 1, 1);
        sched.wait_all();
        early += g_slow_done.load(std::memory_order_acquire) == 0u ? 1u : 0u;
    }
    stop.store(true, std::memory_order_release);
    noise.join();
    sched.shutdown();
    EXPECT_EQ(early, 0u) << "wait_all returned before the caller's own task finished";
}

// A task that waits for its submitter must not hold that thread's wait_all (G2CHK-1506).
struct WaitsForSubmitter {
    std::atomic<bool> released{false};
    std::atomic<bool> gave_up{false};
    std::atomic<bool> done{false};
};

void waits_for_submitter(void* p) noexcept {
    auto* w = static_cast<WaitsForSubmitter*>(p);
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!w->released.load(std::memory_order_acquire) && !w->gave_up.load()) {
        if (std::chrono::steady_clock::now() >= until) w->gave_up.store(true);
        std::this_thread::yield();
    }
    w->done.store(true, std::memory_order_release);
}

TEST(BoltSchedulerMultiProducer, WaitAllLeavesDetachedTasksAlone) {
    static bolt::Scheduler sched;
    ASSERT_TRUE(sched.init(kWorkers));
    static WaitsForSubmitter w;
    std::atomic<std::uint32_t> ran{0};
    sched.submit_detached(&waits_for_submitter, &w);
    sched.submit([](void* p) noexcept { static_cast<std::atomic<std::uint32_t>*>(p)->fetch_add(1); }, &ran);
    sched.wait_all();
    EXPECT_EQ(ran.load(), 1u);
    EXPECT_FALSE(w.gave_up.load()) << "wait_all waited for the detached task";
    w.released.store(true, std::memory_order_release);
    while (!w.done.load(std::memory_order_acquire)) std::this_thread::yield();
    sched.shutdown();
}

}  // namespace

#if !defined(_WIN32)   // needs a per-thread CPU clock
// A caller waiting on long tasks gives its core back (G2LAUNCH-314: every process of a cluster burned one).
TEST(BoltSchedulerMultiProducer, WaitAllParks) {
    bolt::Scheduler sched;
    ASSERT_TRUE(sched.init(2));
    sched.submit([](void*) noexcept { std::this_thread::sleep_for(std::chrono::milliseconds(300)); }, nullptr);
    timespec a{}, b{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &a);
    sched.wait_all();
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &b);
    const long long cpu_us = (b.tv_sec - a.tv_sec) * 1000000ll + (b.tv_nsec - a.tv_nsec) / 1000;
    EXPECT_LT(cpu_us, 30000);
    sched.shutdown();
}
#endif

// No wake is lost however the last task and the waiter's park interleave.
TEST(BoltSchedulerMultiProducer, WaitAllNeverMissesTheLastTask) {
    bolt::Scheduler sched;
    ASSERT_TRUE(sched.init(2));
    std::atomic<uint32_t> ran{0};
    auto body = [&](uint32_t salt) {
        for (uint32_t i = 0; i < 20000; ++i) {
            for (uint32_t k = 0; k < 1u + (i + salt) % 3u; ++k)
                sched.submit([](void* p) noexcept { static_cast<std::atomic<uint32_t>*>(p)->fetch_add(1); }, &ran);
            sched.wait_all();
        }
    };
    std::thread other(body, 1u);
    body(0u);
    other.join();
    uint32_t want = 0;
    for (uint32_t i = 0; i < 20000; ++i) want += 2u + i % 3u + (i + 1u) % 3u;
    EXPECT_EQ(ran.load(), want);
    sched.shutdown();
}
