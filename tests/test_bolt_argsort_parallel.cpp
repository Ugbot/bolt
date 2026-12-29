// Tests for bolt::kernels::parallel_merge_sort_indirect_u32 — the PARALLEL
// multi-block indirect (argsort) sort. Verifies that for large random u32 and
// i64 key arrays the produced permutation is (a) a valid permutation of [0,n),
// (b) fully non-decreasing under the comparator, and (c) byte-identical in
// ordering to a std::sort reference (stable order on equal keys). Also prints
// ns/element single-threaded vs parallel at N = 1,000,000 and the speedup.
//
// The ns/element figures are a REPORTED MEASUREMENT, not an assertion — see
// `bolt_timing_gate.h` for why, and for how to make them gate on a box the
// repo's own `quiet_box()` has certified quiet.

#include "bolt/kernels/bolt_argsort.h"
#include "bolt/kernels/bolt_argsort_parallel.h"
#include "bolt/bolt_scheduler.h"
#include "bolt_timing_gate.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using bolt::kernels::merge_sort_indirect_u32;
using bolt::kernels::parallel_merge_sort_indirect_u32;

// A valid permutation of [0,n): every index appears exactly once.
template <typename T>
bool is_permutation_of_range(const std::vector<T>& perm) {
    std::vector<uint8_t> seen(perm.size(), 0);
    for (T v : perm) {
        if (v >= perm.size()) return false;
        if (seen[v]) return false;
        seen[v] = 1;
    }
    return true;
}

// std::stable_sort reference permutation under `keys` (ascending, stable).
template <typename Key>
std::vector<uint32_t> reference_perm(const std::vector<Key>& keys) {
    std::vector<uint32_t> ref(keys.size());
    for (uint32_t i = 0; i < keys.size(); ++i) ref[i] = i;
    std::stable_sort(ref.begin(), ref.end(),
                     [&](uint32_t a, uint32_t b) { return keys[a] < keys[b]; });
    return ref;
}

template <typename Key>
void check_fully_sorted(const std::vector<uint32_t>& perm,
                        const std::vector<Key>& keys) {
    for (size_t i = 1; i < perm.size(); ++i) {
        ASSERT_FALSE(keys[perm[i]] < keys[perm[i - 1]])
            << "not non-decreasing at i=" << i;
    }
}

}  // namespace

TEST(ArgsortParallel, U32KeysPermutationSortedAndStable) {
    constexpr int64_t kN = 1'200'000;  // the G2FEAT-115 ORDER BY size
    std::mt19937 rng(12345);
    std::uniform_int_distribution<uint32_t> dist(0, 5000);  // many ties → stable
    std::vector<uint32_t> keys(kN);
    for (auto& k : keys) k = dist(rng);

    bolt::Scheduler sched;
    ASSERT_TRUE(sched.init(0));  // 0 -> hardware concurrency

    std::vector<uint32_t> perm(kN), scratch(kN);
    auto less = [&](uint32_t a, uint32_t b) { return keys[a] < keys[b]; };
    parallel_merge_sort_indirect_u32(perm.data(), scratch.data(), kN, less, &sched);

    EXPECT_TRUE(is_permutation_of_range(perm));
    check_fully_sorted(perm, keys);
    EXPECT_EQ(perm, reference_perm(keys));  // identical stable ordering

    sched.shutdown();
}

TEST(ArgsortParallel, I64KeysPermutationSortedAndStable) {
    constexpr int64_t kN = 1'000'000;
    std::mt19937_64 rng(987654321ULL);
    std::uniform_int_distribution<int64_t> dist(-1'000'000, 1'000'000);
    std::vector<int64_t> keys(kN);
    for (auto& k : keys) k = dist(rng);

    bolt::Scheduler sched;
    ASSERT_TRUE(sched.init(0));

    std::vector<uint32_t> perm(kN), scratch(kN);
    auto less = [&](uint32_t a, uint32_t b) { return keys[a] < keys[b]; };
    parallel_merge_sort_indirect_u32(perm.data(), scratch.data(), kN, less, &sched);

    EXPECT_TRUE(is_permutation_of_range(perm));
    check_fully_sorted(perm, keys);
    EXPECT_EQ(perm, reference_perm(keys));

    sched.shutdown();
}

TEST(ArgsortParallel, SmallInputFallsBackCorrectly) {
    // Below kParallelSortMinRows → single-threaded fallback path.
    constexpr int64_t kN = 1000;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int64_t> dist(0, 100);
    std::vector<int64_t> keys(kN);
    for (auto& k : keys) k = dist(rng);

    bolt::Scheduler sched;
    ASSERT_TRUE(sched.init(0));

    std::vector<uint32_t> perm(kN), scratch(kN);
    auto less = [&](uint32_t a, uint32_t b) { return keys[a] < keys[b]; };
    parallel_merge_sort_indirect_u32(perm.data(), scratch.data(), kN, less, &sched);

    EXPECT_TRUE(is_permutation_of_range(perm));
    EXPECT_EQ(perm, reference_perm(keys));
    sched.shutdown();
}

TEST(ArgsortParallel, Benchmark1MSingleVsParallel) {
    constexpr int64_t kN = 1'000'000;
    std::mt19937_64 rng(2024);
    std::uniform_int_distribution<int64_t> dist(-(1LL << 40), (1LL << 40));
    std::vector<int64_t> keys(kN);
    for (auto& k : keys) k = dist(rng);
    auto less = [&](uint32_t a, uint32_t b) { return keys[a] < keys[b]; };

    std::vector<uint32_t> perm_s(kN), scratch_s(kN);
    std::vector<uint32_t> perm_p(kN), scratch_p(kN);

    using Clock = std::chrono::steady_clock;

    // Single-threaded reference (the existing kernel).
    double best_single = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        for (int64_t i = 0; i < kN; ++i) perm_s[i] = static_cast<uint32_t>(i);
        auto t0 = Clock::now();
        merge_sort_indirect_u32(perm_s.data(), scratch_s.data(), kN, less);
        auto t1 = Clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        best_single = std::min(best_single, ns);
    }

    // Parallel.
    bolt::Scheduler sched;
    ASSERT_TRUE(sched.init(0));
    const uint32_t workers = sched.thread_count();
    double best_par = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        auto t0 = Clock::now();
        parallel_merge_sort_indirect_u32(perm_p.data(), scratch_p.data(), kN,
                                         less, &sched);
        auto t1 = Clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        best_par = std::min(best_par, ns);
    }
    sched.shutdown();

    // THE CORRECTNESS ASSERTION.  This is what gates, always: the parallel
    // kernel must produce byte-identical output to the single-threaded one.
    // It is the only claim in this test that a busy machine cannot change.
    EXPECT_EQ(perm_s, perm_p);

    const double ns_per_elem_single = best_single / static_cast<double>(kN);
    const double ns_per_elem_par = best_par / static_cast<double>(kN);
    std::printf(
        "\n[argsort N=%lld] workers=%u  single=%.3f ns/elem  parallel=%.3f "
        "ns/elem  speedup=%.2fx  [%s]\n",
        static_cast<long long>(kN), workers,
        ns_per_elem_single, ns_per_elem_par, best_single / best_par,
        bolt_test::timing_gate_reason());
    std::fflush(stdout);

    // THE TIMING OBSERVATION.  "parallel must be faster" is a wall-clock
    // claim, and this used to be an unconditional EXPECT_LT sitting in the
    // correctness suite.  It failed about one run in six under load — on a
    // box whose own performance boards refuse to publish a timing because
    // `provenance.quiet_box()` has never once returned quiet on it — while
    // the permutation-parity assertion above passed every single time.  A
    // timing assertion that reds the correctness gate on a noisy box teaches
    // the reader that reds are routine, and this campaign has twice had a
    // real red dismissed for exactly that reason.
    //
    // So it is now reported by default and asserted only when a caller has
    // certified the box quiet by the repo's own definition.  The measurement
    // is printed either way, so nothing is lost by not asserting it: a
    // regression is still visible in the log, it just no longer fails a suite
    // that is answering a different question.
    if (bolt_test::timing_gate_enabled()) {
        EXPECT_LT(ns_per_elem_par, ns_per_elem_single);
    }
}

// ---- the *_until forms (bolt_stop.h) --------------------------------------

namespace {

// Says stop once `after` rows were reported, from whichever thread.
struct StopAfterRows {
    std::atomic<int64_t>* seen;
    std::atomic<int64_t>* widest;
    int64_t after;
    bool operator()(int64_t rows) const noexcept {
        int64_t w = widest->load();
        while (rows > w && !widest->compare_exchange_weak(w, rows)) {}
        return seen->fetch_add(rows) + rows >= after;
    }
};

struct StopCase {
    std::vector<uint64_t> keys;
    std::vector<uint32_t> perm, scratch;
    explicit StopCase(int64_t n) : keys(n), perm(n), scratch(n) {
        std::mt19937_64 rng(7);
        for (auto& k : keys) k = rng() % 100000;
        for (int64_t i = 0; i < n; ++i) perm[i] = static_cast<uint32_t>(i);
    }
};

constexpr int64_t kStopN = 3'000'000;

}  // namespace

TEST(ArgsortStop, SerialStopsWithinTheBoundAndSortsWhenNotStopped) {
    StopCase c(kStopN);
    auto less = [&](uint32_t a, uint32_t b) { return c.keys[a] < c.keys[b]; };
    std::atomic<int64_t> seen{0}, widest{0};
    // Past every small pass, so the stop lands inside one large merge.
    const int64_t after = 20 * kStopN;
    EXPECT_FALSE(bolt::kernels::merge_sort_indirect_until_u32(c.perm.data(), c.scratch.data(), kStopN, less,
                                                              StopAfterRows{&seen, &widest, after}));
    EXPECT_LT(seen.load(), after + 2 * bolt::kStopCheckRows);
    EXPECT_LE(widest.load(), 2 * bolt::kStopCheckRows);
    StopCase d(kStopN);
    auto less_d = [&](uint32_t a, uint32_t b) { return d.keys[a] < d.keys[b]; };
    EXPECT_TRUE(bolt::kernels::merge_sort_indirect_until_u32(d.perm.data(), d.scratch.data(), kStopN, less_d,
                                                             StopAfterRows{&seen, &widest, INT64_MAX}));
    EXPECT_EQ(d.perm, reference_perm(d.keys));
}

// Keys that run one side of a merge dry early: the calls follow the rows
// handled, not how evenly the two runs drain.
TEST(ArgsortStop, OutlierKeysDoNotMakeItAskPerRow) {
    struct CountsCalls {
        int64_t* calls;
        bool operator()(int64_t) const noexcept { ++*calls; return false; }
    };
    int64_t passes = 0;
    for (int64_t w = 1; w < kStopN; w <<= 1) ++passes;
    for (const int64_t every : {int64_t{0}, int64_t{100'000}, int64_t{1'000}, int64_t{20}}) {
        StopCase c(kStopN);
        for (int64_t i = 0; i < kStopN; ++i)
            c.keys[i] = every != 0 && i % every == 0 ? UINT64_MAX : static_cast<uint64_t>(i);
        auto less = [&](uint32_t a, uint32_t b) { return c.keys[a] < c.keys[b]; };
        int64_t calls = 0;
        ASSERT_TRUE(bolt::kernels::merge_sort_indirect_until_u32(c.perm.data(), c.scratch.data(), kStopN, less,
                                                                 CountsCalls{&calls}));
        EXPECT_LE(calls, passes * (2 * kStopN / bolt::kStopCheckRows + 1)) << every;
        EXPECT_EQ(c.perm, reference_perm(c.keys)) << every;
    }
}

TEST(ArgsortStop, ParallelStopsInBlocksAndInMerges) {
    bolt::Scheduler sched;
    ASSERT_TRUE(sched.init(4));
    // Four blocks sort in 20 passes less their copied tails; 21 n is inside the last merge.
    for (const int64_t after : {int64_t{1}, 10 * kStopN, 21 * kStopN}) {
        StopCase c(kStopN);
        auto less = [&](uint32_t a, uint32_t b) { return c.keys[a] < c.keys[b]; };
        std::atomic<int64_t> seen{0}, widest{0};
        EXPECT_FALSE(bolt::kernels::parallel_merge_sort_indirect_until_u32(
            c.perm.data(), c.scratch.data(), kStopN, less, &sched, StopAfterRows{&seen, &widest, after}));
        EXPECT_LT(seen.load(), after + 64 * bolt::kStopCheckRows) << after;
        for (const uint32_t p : c.perm) ASSERT_LT(p, static_cast<uint32_t>(kStopN));
    }
    StopCase d(kStopN);
    auto less = [&](uint32_t a, uint32_t b) { return d.keys[a] < d.keys[b]; };
    std::atomic<int64_t> seen{0}, widest{0};
    EXPECT_TRUE(bolt::kernels::parallel_merge_sort_indirect_until_u32(
        d.perm.data(), d.scratch.data(), kStopN, less, &sched, StopAfterRows{&seen, &widest, INT64_MAX}));
    sched.shutdown();   // its workers outlive the object otherwise
    EXPECT_EQ(d.perm, reference_perm(d.keys));
}

// A sort nobody asked to stop finishes on a cancelled query's thread: a storage
// flush or a shared index build must never see an unsorted result.
TEST(ArgsortStop, PlainSortsIgnoreACancelledQuery) {
    std::atomic<uint32_t> cancel{1};
    bolt::QueryCtx* q = bolt::query_ctx_acquire(bolt::QueryLimits{}, &cancel);
    ASSERT_NE(q, nullptr);
    bolt::Scheduler sched;
    ASSERT_TRUE(sched.init(4));
    {
        bolt::QueryCtxScope scope(q);
        ASSERT_TRUE(bolt::query_poll_now());
        StopCase c(kStopN);
        auto less = [&](uint32_t a, uint32_t b) { return c.keys[a] < c.keys[b]; };
        const std::vector<uint32_t> want = reference_perm(c.keys);
        parallel_merge_sort_indirect_u32(c.perm.data(), c.scratch.data(), kStopN, less, &sched);
        EXPECT_EQ(c.perm, want);
        for (int64_t i = 0; i < kStopN; ++i) c.perm[i] = static_cast<uint32_t>(i);
        merge_sort_indirect_u32(c.perm.data(), c.scratch.data(), kStopN, less);
        EXPECT_EQ(c.perm, want);
        std::vector<int64_t> k64(c.keys.begin(), c.keys.end());
        std::vector<int32_t> p32(kStopN), s32(kStopN);
        bolt::kernels::sort_indirect_i64_scratch(p32.data(), k64.data(), s32.data(), kStopN, true);
        for (int64_t i = 0; i < kStopN; ++i) ASSERT_EQ(static_cast<uint32_t>(p32[i]), want[i]) << i;
    }
    sched.shutdown();
    bolt::query_ctx_release(q);
}
