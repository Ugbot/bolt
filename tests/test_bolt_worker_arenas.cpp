// Worker arenas per query (G2CHK-1511): what overlapping queries take from a shared pool comes back when
// each one ends, and no task ever allocates from another query's arena.

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <thread>

#include "bolt/bolt_query_ctx.h"
#include "bolt/bolt_scheduler.h"
#include "bolt/bolt_worker_arenas.h"

namespace {

using namespace bolt;
constexpr uint64_t kMiB = 1024ull * 1024ull;
constexpr uint32_t kWorkers = 4;

struct Pool {
    Scheduler sched;
    explicit Pool(bool query_arenas) {
        SchedulerConfig cfg = SchedulerConfig::with_profile(TuneProfile::Balanced);
        cfg.num_workers = kWorkers;
        cfg.query_arenas = query_arenas;
        EXPECT_TRUE(sched.init(cfg));
    }
    ~Pool() { sched.shutdown(); }
};

// One query: a context and a leased set, as a pool scope opens them.
struct Query {
    WorkerArenaSet* set = worker_arenas_lease(kWorkers);
    QueryCtx* ctx = query_ctx_acquire(QueryLimits{}, nullptr);
    Query() { ctx->worker_arenas = set; }
    void end(uint64_t keep_each, uint64_t keep_total) {
        query_ctx_release(ctx);
        worker_arenas_release(set, keep_each, keep_total);
    }
};

struct Seen {
    std::atomic<Arena*> arena[kWorkers] = {};
    std::atomic<uint32_t> failed{0};
    size_t bytes = 0;
};

void allocate_task(void* user, uint32_t, uint32_t, uint32_t worker) noexcept {
    auto* seen = static_cast<Seen*>(user);
    void* p = tl_arena->allocate(seen->bytes);
    if (p == nullptr) { seen->failed.fetch_add(1); return; }
    std::memset(p, 1, 64);
    seen->arena[worker].store(tl_arena);
}

void run(Scheduler* sched, QueryCtx* ctx, Seen* seen, size_t bytes, uint32_t tasks) {
    const QueryCtxScope scope(ctx);
    seen->bytes = bytes;
    sched->submit_range(&allocate_task, seen, tasks, 1);
    sched->wait_all();
}

TEST(BoltWorkerArenas, EachQueryAllocatesFromItsOwnSet) {
    Pool pool(true);
    Query a, b;
    ASSERT_NE(a.set, nullptr);
    ASSERT_NE(a.set, b.set);
    Seen sa, sb, none;
    run(&pool.sched, a.ctx, &sa, 64, 256);
    run(&pool.sched, b.ctx, &sb, 64, 256);
    run(&pool.sched, nullptr, &none, 64, 256);
    for (uint32_t w = 0; w < kWorkers; ++w) {
        if (Arena* x = sa.arena[w].load()) EXPECT_EQ(x, a.set->arenas[w]);
        if (Arena* x = sb.arena[w].load()) EXPECT_EQ(x, b.set->arenas[w]);
        if (Arena* x = none.arena[w].load()) EXPECT_EQ(x, pool.sched.worker_arena(w));
    }
    EXPECT_EQ(sa.failed + sb.failed + none.failed, 0u);
    a.end(0, 0);
    b.end(0, 0);
}

TEST(BoltWorkerArenas, APoolThatDoesNotAskKeepsItsWorkersArenas) {
    Pool pool(false);
    Query q;
    Seen seen;
    run(&pool.sched, q.ctx, &seen, 64, 256);
    for (uint32_t w = 0; w < kWorkers; ++w) {
        if (Arena* x = seen.arena[w].load()) EXPECT_EQ(x, pool.sched.worker_arena(w));
        EXPECT_EQ(q.set->capacity > w ? q.set->arenas[w] : nullptr, nullptr);
    }
    q.end(0, 0);
}

// There is always a query running, so the pool is never idle. Before, this grew by 32 MiB a round.
TEST(BoltWorkerArenas, MemoryLevelsOffWhileQueriesAlwaysOverlap) {
    Pool pool(true);
    const uint64_t before = scheduler_worker_mem_owner()->reserved.load();
    uint64_t peak = 0;
    Query* running = new Query();
    for (int round = 0; round < 200; ++round) {
        Query* next = new Query();
        Seen seen;
        run(&pool.sched, next->ctx, &seen, 4 * kMiB, 8);
        ASSERT_EQ(seen.failed.load(), 0u);
        running->end(16 * kMiB, 64 * kMiB);
        delete running;
        running = next;
        const uint64_t held = scheduler_worker_mem_owner()->reserved.load() - before;
        peak = held > peak ? held : peak;
    }
    running->end(16 * kMiB, 64 * kMiB);
    delete running;
    EXPECT_LE(peak, 512 * kMiB);
    EXPECT_LE(worker_arenas_warm_bytes(), 64 * kMiB);
}

TEST(BoltWorkerArenas, AllSetsShareOneWarmBudget) {
    Pool pool(true);
    constexpr int kQueries = 8;
    Query q[kQueries];
    Seen seen;
    for (Query& x : q) run(&pool.sched, x.ctx, &seen, 4 * kMiB, 8);
    for (Query& x : q) x.end(256 * kMiB, 100 * kMiB);
    EXPECT_LE(worker_arenas_warm_bytes(), 100 * kMiB);
    EXPECT_GT(worker_arenas_warm_bytes(), 0u);   // the first to end stays warm
    Query again;
    EXPECT_EQ(again.set, q[0].set) << "the lowest free set comes first";
    again.end(0, 0);
}

TEST(BoltWorkerArenas, AContextAcquiredInsideAPoolScopeTakesItsSet) {
    WorkerArenaSet* set = worker_arenas_lease(kWorkers);
    detail::tl_worker_arenas = set;
    QueryCtx* inside = query_ctx_acquire(QueryLimits{}, nullptr);
    detail::tl_worker_arenas = nullptr;
    QueryCtx* outside = query_ctx_acquire(QueryLimits{}, nullptr);
    EXPECT_EQ(inside->worker_arenas, set);
    EXPECT_EQ(outside->worker_arenas, nullptr);
    query_ctx_release(inside);
    query_ctx_release(outside);
    worker_arenas_release(set, 0, 0);
}

// Queries start and end on several threads against one pool. Run under TSan and ASan too.
TEST(BoltWorkerArenas, ConcurrentQueriesNeverShareAnArena) {
    Pool pool(true);
    std::atomic<uint32_t> wrong{0};
    std::thread clients[4];
    for (std::thread& t : clients) {
        t = std::thread([&] {
            for (int i = 0; i < 300; ++i) {
                Query q;
                Seen seen;
                run(&pool.sched, q.ctx, &seen, 64 * 1024, 16);
                for (uint32_t w = 0; w < kWorkers; ++w) {
                    if (Arena* x = seen.arena[w].load(); x != nullptr && x != q.set->arenas[w]) wrong.fetch_add(1);
                }
                wrong.fetch_add(seen.failed.load());
                q.end(kMiB, 16 * kMiB);
            }
        });
    }
    for (std::thread& t : clients) t.join();
    EXPECT_EQ(wrong.load(), 0u);
    EXPECT_LE(worker_arenas_warm_bytes(), 16 * kMiB);
}

}  // namespace
