// bolt_worker_arenas.h: the arenas one query uses on the workers of a shared pool.
//
// RULES: No exceptions. noexcept throughout.
//
// A worker's own arena outlives every query, so on a pool that queries share it can be rewound only while
// no query runs. Under steady load that never comes and the memory only grows (G2CHK-1511). So a query leases
// a WorkerArenaSet, one arena per worker, and returns it when it ends, whatever else is running.
//
// A task finds its set through the QueryCtx it carries. A pool with SchedulerConfig::query_arenas points
// tl_arena at the set's arena for the length of the task: two loads and a branch per task. A task without
// a query, or whose query has no set, uses the worker's own arena.
//
// Lowest free set first, so a process running one query at a time always gets the same warm one.
#pragma once

#include <atomic>
#include <cassert>
#include <cstdint>
#include <new>

#include "bolt/bolt_arena.h"
#include "bolt/bolt_config.h"
#include "bolt/bolt_mem_owner.h"
#include "bolt/bolt_query_ctx.h"

namespace bolt {

/// Every arena that backs work on a scheduler's workers is charged here.
inline MemOwner* scheduler_worker_mem_owner() noexcept {
    static MemOwner owner;
    static const bool registered = mem_owner_register("bolt.scheduler.worker_arenas", &owner);
    (void)registered;
    return &owner;
}

// Deliberate config, not the default: a pool worker arena backs whole
// OPERATOR states (join builds, aggregate tables), and with the default 64 MB
// max block the block table caps total capacity, measured as spurious
// allocation failures on 60M-row aggregates whose memory budget said 51 GiB
// was fine. reset_keep() still trims the warm set back between queries.
inline ArenaConfig worker_arena_config() noexcept {
    ArenaConfig cfg{};
    cfg.max_block_size = 512ull * 1024 * 1024;
    cfg.owner = scheduler_worker_mem_owner();
    return cfg;
}

struct alignas(64) WorkerArenaSet {
    std::atomic<uint32_t> in_use{0};
    std::atomic<uint32_t> touched{0};     // a worker took an arena since the lease
    uint32_t              workers = 0;
    uint64_t              kept = 0;       // this set's share of g_worker_arenas_warm
    uint32_t              capacity = 0;   // slots in `arenas`, at least `workers`
    Arena**               arenas = nullptr;   // slot i is made and bumped by worker i only

    /// Worker `i`'s arena, on that worker's thread. Null: no such worker, or no memory.
    Arena* for_worker(uint32_t i) noexcept {
        assert(in_use.load(std::memory_order_relaxed) != 0u);
        assert(workers <= capacity);
        if (i >= workers) return nullptr;
        if (touched.load(std::memory_order_relaxed) == 0u) touched.store(1u, std::memory_order_relaxed);
        if (arenas[i] == nullptr) {
            arenas[i] = new (std::nothrow) Arena(worker_arena_config());
            if (arenas[i] == nullptr) return nullptr;
        }
        (void)arenas[i]->bind_owner_thread();
        return arenas[i];
    }

    /// Makes room for `n` workers. The lease holder only, before any task runs.
    bool reserve(uint32_t n) noexcept {
        assert(n >= 1u && n <= config::kMaxWorkers);
        if (n <= capacity) return true;
        Arena** more = new (std::nothrow) Arena*[n]{};
        if (more == nullptr) return false;
        for (uint32_t i = 0; i < capacity; ++i) more[i] = arenas[i];
        delete[] arenas;
        arenas = more;
        capacity = n;
        assert(capacity >= n);
        return true;
    }
};

/// Queries that can hold a set at once. One past it runs on the workers' own arenas.
inline constexpr uint32_t kWorkerArenaSets = 1024;

namespace detail {
inline std::atomic<WorkerArenaSet*> g_worker_arena_sets[kWorkerArenaSets] = {};
inline std::atomic<uint64_t>        g_worker_arenas_warm{0};   // bytes all sets kept when last returned
}  // namespace detail

inline uint64_t worker_arenas_warm_bytes() noexcept {
    return detail::g_worker_arenas_warm.load(std::memory_order_relaxed);
}

/// Takes a free set for `workers` workers. Null when none is left.
inline WorkerArenaSet* worker_arenas_lease(uint32_t workers) noexcept {
    assert(workers >= 1u && workers <= config::kMaxWorkers);
    for (uint32_t i = 0; i < kWorkerArenaSets; ++i) {
        WorkerArenaSet* s = detail::g_worker_arena_sets[i].load(std::memory_order_acquire);
        if (s == nullptr) {
            WorkerArenaSet* made = new (std::nothrow) WorkerArenaSet{};
            if (made == nullptr) return nullptr;
            if (detail::g_worker_arena_sets[i].compare_exchange_strong(s, made, std::memory_order_acq_rel,
                                                                      std::memory_order_acquire)) {
                s = made;
            } else {
                delete made;   // s is the winner's
            }
        }
        uint32_t idle = 0;
        if (s->in_use.load(std::memory_order_relaxed) != 0u ||
            !s->in_use.compare_exchange_strong(idle, 1u, std::memory_order_acquire, std::memory_order_relaxed)) continue;
        if (!s->reserve(workers)) {
            s->in_use.store(0u, std::memory_order_release);
            return nullptr;
        }
        s->workers = workers;
        s->touched.store(0u, std::memory_order_relaxed);
        return s;
    }
    return nullptr;
}

/// Gives the set back. No task of its query may be running, and nothing may read its memory again.
/// It keeps up to `keep_each` bytes per worker for the next query, and nothing when all sets would
/// then keep more than `keep_total`.
inline void worker_arenas_release(WorkerArenaSet* s, uint64_t keep_each, uint64_t keep_total) noexcept {
    assert(s != nullptr);
    assert(s->in_use.load(std::memory_order_relaxed) == 1u);
    if (s->touched.load(std::memory_order_relaxed) != 0u) {
        uint64_t now = 0;
        for (uint32_t i = 0; i < s->capacity; ++i) {
            if (s->arenas[i] == nullptr) continue;
            s->arenas[i]->reset_keep(static_cast<size_t>(keep_each));
            now += s->arenas[i]->total_reserved();
        }
        const uint64_t change = now - s->kept;   // may wrap; the sum does not
        if (detail::g_worker_arenas_warm.fetch_add(change, std::memory_order_relaxed) + change > keep_total) {
            for (uint32_t i = 0; i < s->capacity; ++i) {
                delete s->arenas[i];
                s->arenas[i] = nullptr;
            }
            detail::g_worker_arenas_warm.fetch_sub(now, std::memory_order_relaxed);
            now = 0;
        }
        s->kept = now;
    }
    s->in_use.store(0u, std::memory_order_release);
}

/// This thread's worker index on a pool with SchedulerConfig::query_arenas; UINT32_MAX elsewhere.
inline thread_local uint32_t tl_query_arena_worker = UINT32_MAX;

/// Points tl_arena at the query's arena while one of its tasks runs.
class QueryArenaScope {
public:
    explicit QueryArenaScope(const QueryCtx* q) noexcept : prev_(tl_arena) {
        if (tl_query_arena_worker == UINT32_MAX || q == nullptr || q->worker_arenas == nullptr) return;
        if (Arena* a = q->worker_arenas->for_worker(tl_query_arena_worker); a != nullptr) tl_arena = a;
        assert(tl_arena != nullptr);
    }
    ~QueryArenaScope() noexcept { tl_arena = prev_; }
    QueryArenaScope(const QueryArenaScope&) = delete;
    QueryArenaScope& operator=(const QueryArenaScope&) = delete;

private:
    Arena* prev_;
};

}  // namespace bolt
