// bolt_scheduler.h — Lock-free task scheduler with configurable spin policy
//
// Combines Venus job system patterns (MPMC ring, CAS claim, spin-then-yield,
// job pools, range subdivision, phase barriers) with FasterAPI's I/O dispatch.
//
// RULES: No exceptions. No RTTI. No smart pointers. No heap on hot path.
// All task data from pre-allocated pools. Ring buffer pre-allocated at init.

#pragma once

#include "bolt/bolt_arena.h"
#include "bolt/bolt_budget.h"
#include "bolt/bolt_channel.h"
#include "bolt/bolt_config.h"
#include "bolt/bolt_event_count.h"
#include "bolt/bolt_park.h"
#include "bolt/bolt_port.h"
#include "bolt/bolt_topology.h"
#include "bolt/api/core/stacked_thread.h"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <thread>

namespace bolt {

// ============================================================================
// Spin Policy
// ============================================================================

enum class SpinPolicy : uint8_t {
    BusySpin,     // Pure spin. Pin to core. Latency-critical (< 1μs).
    SpinYield,    // Spin N then yield(). Default for compute workers.
    ParkWait,     // Condvar-backed park. Sleeps on the scheduler's
                  // idle_cv_ when the ring is empty; woken by
                  // scheduler_notify_submit() after a push. Real impl
                  // requires a Scheduler*, so callers should prefer
                  // scheduler_worker_idle(sched, worker_id) — this
                  // enum slot is still accepted by spin_wait() which
                  // falls back to yield for back-compat.
};

static constexpr uint32_t kDefaultSpinCount = config::kDefaultSpinCount;

// Scheduler-less spin_wait. Keeps back-compat for callers that don't
// have a Scheduler* handy (submit_wait, wait_all). The ParkWait path
// here falls back to yield — real parking lives in scheduler_worker_idle.
inline void spin_wait(SpinPolicy policy, uint32_t& spin_count, uint32_t max_spins) noexcept {
    switch (policy) {
        case SpinPolicy::BusySpin:
            cpu_pause();
            break;
        case SpinPolicy::SpinYield:
            if (++spin_count > max_spins) {
                std::this_thread::yield();
                spin_count = 0;
            } else {
                cpu_pause();
            }
            break;
        case SpinPolicy::ParkWait:
            // No Scheduler* here — worst case a yield. Hot path uses
            // scheduler_worker_idle which has the real cv-backed wait.
            std::this_thread::yield();
            break;
    }
}

// ============================================================================
// Tuning Profiles & SchedulerConfig
// ============================================================================

enum class TuneProfile : uint8_t {
    Latency,     // HFT / streaming: lowest tail; burn CPU to get it.
    Balanced,    // Default. Analytics-friendly, predictable.
    Throughput,  // Bulk analytics: biggest grain, coop scheduling.
};

/// Compute the number of rows that fit into a grain of `grain_bytes`, given
/// per-row element size. Never returns 0 (element > budget collapses to 1 row).
BOLT_FORCE_INLINE uint32_t bolt_grain_rows(uint32_t grain_bytes, size_t elem_size) noexcept {
    assert(elem_size > 0);
    assert(grain_bytes > 0);
    if (elem_size == 0) return 1;
    uint32_t g = static_cast<uint32_t>(grain_bytes / elem_size);
    if (g == 0) g = 1;
    return g;
}

// Every scheduler's per-worker arenas, process-wide: the warm query pool and
// any per-query scheduler. Registered for /metrics on first use.
inline MemOwner* scheduler_worker_mem_owner() noexcept {
    static MemOwner owner;
    static const bool registered = mem_owner_register("bolt.scheduler.worker_arenas", &owner);
    (void)registered;
    return &owner;
}

struct SchedulerConfig {
    TuneProfile tune           = TuneProfile::Balanced;
    uint32_t    num_workers    = 0;              // 0 -> bolt_get_hardware_concurrency()
    SpinPolicy  spin           = SpinPolicy::SpinYield;
    bool        pin_workers    = false;
    bool        numa_bind      = false;
    bool        prefer_p_cores = true;
    uint32_t    grain_bytes    = 256u * 1024u;   // morsel = 256 KB of column payload
    uint32_t    dispatch_batch = 1;              // reserved for coalesced submit (Wave G)

    // Optional cold per-worker hooks, run ON the worker thread: start after
    // pinning and before the first task, stop after the final drain. Used to
    // join an audio workgroup or enter realtime scheduling per worker
    // (bolt/thread/bolt_thread_realtime.h: realtime_pool_on_worker_start/stop).
    // nullptr = none. worker_hook_ctx must outlive shutdown().
    void (*on_worker_start)(void* ctx, uint32_t worker_id) noexcept = nullptr;
    void (*on_worker_stop)(void* ctx, uint32_t worker_id) noexcept = nullptr;
    void*       worker_hook_ctx = nullptr;

    // Factory: return a config populated from a TuneProfile preset.
    static SchedulerConfig with_profile(TuneProfile p) noexcept;
};

inline SchedulerConfig SchedulerConfig::with_profile(TuneProfile p) noexcept {
    SchedulerConfig c{};
    c.tune = p;
    switch (p) {
        case TuneProfile::Latency:
            c.spin           = SpinPolicy::BusySpin;
            c.pin_workers    = true;
            c.numa_bind      = true;
            c.prefer_p_cores = true;
            c.grain_bytes    = config::kLatencyGrainBytes;
            c.dispatch_batch = config::kLatencyDispatchBatch;
            break;
        case TuneProfile::Balanced:
            c.spin           = SpinPolicy::SpinYield;
            c.pin_workers    = false;
            c.numa_bind      = false;
            c.prefer_p_cores = true;
            c.grain_bytes    = config::kBalancedGrainBytes;
            c.dispatch_batch = config::kBalancedDispatchBatch;
            break;
        case TuneProfile::Throughput:
            c.spin           = SpinPolicy::SpinYield;
            c.pin_workers    = false;
            c.numa_bind      = true;
            c.prefer_p_cores = false;
            c.grain_bytes    = config::kThroughputGrainBytes;
            c.dispatch_batch = config::kThroughputDispatchBatch;
            break;
    }
    return c;
}

// ============================================================================
// Task — function pointer + argument, no std::function, no heap
// ============================================================================

/// Task function signature. Takes opaque arg, returns nothing.
/// All state passed via arg pointer (arena-allocated or pool-allocated).
typedef void (*TaskFn)(void* arg) noexcept;

/// Range task function signature. Operates on [start, end) of a data range.
/// thread_id for per-thread resources (arena, counters).
typedef void (*RangeTaskFn)(void* user_data, uint32_t start, uint32_t end,
                            uint32_t thread_id) noexcept;

/// Column task function signature. Operates on BoltBatch columns [start, end).
/// read/write buffers for Venus tick-tock COW pattern.
typedef void (*ColumnTaskFn)(const void* read_batch, void* write_batch,
                             uint32_t start, uint32_t end,
                             float delta_time, uint32_t thread_id) noexcept;

namespace sched_group { struct Slot; }

struct Task {
    TaskFn fn;
    void*  arg;
    sched_group::Slot* group;       // submitter's completion group, or nullptr
    QueryCtx* query;                // submitter's running query, or nullptr
};

// Per-thread completion groups (G2CHK-761). Scheduler::wait_all waits for the
// calling thread's own tasks, whichever scheduler ran them, not for a ring-wide
// count another borrower can satisfy. Slots are static so a task can outlive
// its submitting thread; two threads sharing a slot only wait for each other.
namespace sched_group {
inline constexpr uint32_t kSlots = 4096;
inline constexpr uint32_t kClaimProbes = 64;

struct alignas(bolt::config::kCacheIsolationBytes) Slot {
    std::atomic<uint64_t> pending{0};
    std::atomic<uint32_t> owned{0};
    EventCount            idle;   // wait_all parks here; notified when pending reaches 0

    // One task of the group is done. The slot is static, so the notify may outlive the waiter it lets go.
    void done() noexcept {
        const uint64_t before = pending.fetch_sub(1, std::memory_order_release);
        assert(before != 0);
        if (before == 1) idle.notify_all();
    }

    // Until every task of the group is done, by the pool wait policy (busy, spin then park, park).
    void wait() noexcept {
        auto ready = [this]() noexcept { return pending.load(std::memory_order_acquire) == 0; };
        if (ready()) return;
        const park::WaitPolicy p = park::policy(park::WaitClass::kPool);
        if (p.mode != park::WaitMode::kPark && park::spin_enter()) {
            const uint64_t until = park::now_ns() + p.spin_ns;
            bool hit = false;
            for (uint32_t i = 1; !hit; ++i) {   // bounded: spin_ns, unless the policy is busy
                BOLT_PAUSE();
                hit = ready();
                if (p.mode != park::WaitMode::kBusy && (i & 63u) == 0 && park::now_ns() >= until) break;
            }
            park::spin_leave();
            if (hit) return;
        }
        idle.await(0, ready);
        assert(ready());
    }
};

constinit inline Slot g_slots[kSlots];
inline std::atomic<uint32_t> g_next{0};

struct ThreadGroup {
    Slot* slot = nullptr;
    bool  claimed = false;
    bool  submitted = false;   // this thread has submitted: wait_all is per-thread

    Slot* get() noexcept {
        if (slot != nullptr) return slot;
        const uint32_t start = g_next.fetch_add(1, std::memory_order_relaxed);
        for (uint32_t i = 0; i < kClaimProbes; ++i) {
            Slot* s = &g_slots[(start + i) % kSlots];
            uint32_t free_slot = 0;
            if (s->owned.compare_exchange_strong(free_slot, 1, std::memory_order_acq_rel)) {
                slot = s;
                claimed = true;
                return slot;
            }
        }
        slot = &g_slots[start % kSlots];
        return slot;
    }
    ~ThreadGroup() {
        if (claimed) slot->owned.store(0, std::memory_order_release);
    }
};

inline thread_local ThreadGroup tl_group;

inline Slot* enter() noexcept {
    tl_group.submitted = true;
    Slot* s = tl_group.get();
    s->pending.fetch_add(1, std::memory_order_relaxed);
    return s;
}
}  // namespace sched_group

// ============================================================================
// Task Pool — Treiber stack, lock-free, zero-alloc in steady state
// ============================================================================

/// Lock-free object pool using Treiber stack (same as Venus job_pool).
/// Pre-populates on init. acquire() pops, release() pushes. No malloc
/// after warmup.
struct TaskPool {
    struct Node { Node* next; };

    std::atomic<uintptr_t> head;
    std::atomic<bool> pop_latch;
    size_t obj_size;

    static TaskPool* create(size_t data_size, uint32_t capacity) noexcept {
        TaskPool* p = static_cast<TaskPool*>(malloc(sizeof(TaskPool)));
        if (!p) return nullptr;
        p->obj_size = (data_size < sizeof(Node)) ? sizeof(Node) : data_size;
        p->head.store(0, std::memory_order_relaxed);
        p->pop_latch.store(false, std::memory_order_relaxed);

        // Pre-populate
        for (uint32_t i = 0; i < capacity; ++i) {
            void* obj = calloc(1, p->obj_size);
            if (obj) p->release(obj);
        }
        return p;
    }

    void destroy() noexcept {
        Node* n;
        while ((n = pop()) != nullptr) free(n);
        free(this);
    }

    void* acquire() noexcept {
        // Poppers are serialised: a Treiber pop is ABA-free only with one
        // popper at a time, and Scheduler producers may be concurrent
        // (G2ICE-189). Pushers (workers releasing) stay lock-free.
        uint32_t spins = 0;
        while (pop_latch.exchange(true, std::memory_order_acquire)) {
            spin_wait(SpinPolicy::SpinYield, spins, kDefaultSpinCount);
        }
        Node* n = pop();
        pop_latch.store(false, std::memory_order_release);
        if (n) return static_cast<void*>(n);
        return calloc(1, obj_size);  // Pool exhausted, fallback
    }

    void release(void* obj) noexcept {
        push(static_cast<Node*>(obj));
    }

private:
    Node* pop() noexcept {
        uintptr_t old = head.load(std::memory_order_acquire);
        Node* ptr = reinterpret_cast<Node*>(old);
        while (ptr && !head.compare_exchange_weak(
                old, reinterpret_cast<uintptr_t>(ptr->next),
                std::memory_order_release, std::memory_order_acquire)) {
            // Acquire: the retry takes a node another thread has just released.
            ptr = reinterpret_cast<Node*>(old);
        }
        return ptr;
    }

    void push(Node* n) noexcept {
        uintptr_t old = head.load(std::memory_order_relaxed);
        do {
            n->next = reinterpret_cast<Node*>(old);
        } while (!head.compare_exchange_weak(
                old, reinterpret_cast<uintptr_t>(n),
                std::memory_order_release, std::memory_order_relaxed));
    }
};

// ============================================================================
// Task Ring — MPMC ring buffer (Venus jobs.c claim + ordered multi-producer publish)
// ============================================================================

static constexpr uint32_t kTaskRingSize = config::kTaskRingSize;
static constexpr uint32_t kTaskRingMask = kTaskRingSize - 1;

// ---------------------------------------------------------------------------
// Interleaving points — the seam the deterministic simulator schedules on.
// ---------------------------------------------------------------------------
//
// The ring's failure modes live BETWEEN two adjacent instructions of submit()
// and try_claim_and_execute() (the W4-L1 defect was exactly one such gap), so a
// simulator that can only preempt between whole calls cannot reach them. These
// ids name every gap that a second thread can be observed in.
//
// The policy is a COMPILE-TIME template parameter, never a runtime branch, and
// production instantiates `SchedSimNoop` whose `point()` is an empty static
// function: it inlines away to nothing — no branch, no load, no call. The
// simulator instantiates the SAME function bodies with a different policy, so
// what runs under simulation is the code that SHIPS rather than a re-write of
// it. (A macro would have been simpler and was rejected: two translation units
// including this header with different macro definitions is an ODR violation,
// and the linker would silently keep one body — a vacuously green simulator.)
namespace sched_point {
enum : unsigned {
    kSubmitEnter = 0,       // head loaded; before the backpressure tail load
    kSubmitSpaceOk,         // space confirmed; BEFORE the slot store
    kSubmitSlotWritten,     // slot stored; before head is published
    kSubmitPublished,       // head published; submit is done
    kSubmitReserveLost,     // lost the reservation CAS to another producer
    kSubmitPublishWait,     // slot stored; waiting for predecessors to publish
    kClaimTailLoaded,       // tail loaded; before the head load
    kClaimNonEmpty,         // non-empty proven; before the slot copy
    kClaimCopied,           // slot copied; before the claiming CAS
    kClaimWon,              // CAS won; before running the body
    kClaimLost,             // CAS lost; the copy is discarded
    kPointCount
};
}  // namespace sched_point

/// Production interleaving policy: no points, no cost.
struct SchedSimNoop {
    BOLT_FORCE_INLINE static void point(unsigned) noexcept {}
};

static constexpr uint32_t kTaskRingReserveRetries = 64;

/// MPMC: any number of threads may submit concurrently (G2ICE-189). Producers
/// reserve a sequence with a CAS on `reserve`, store their slot, then publish
/// `head` strictly in reservation order, so every slot below `head` is written
/// and the consumer protocol (copy-then-claim on `tail`) is unchanged.
struct alignas(bolt::config::kCacheIsolationBytes) TaskRing {
    Task ring[kTaskRingSize];

    alignas(bolt::config::kCacheIsolationBytes) std::atomic<uint64_t> head;     // Published: slots < head are written
    alignas(bolt::config::kCacheIsolationBytes) std::atomic<uint64_t> tail;     // Last claimed slot
    alignas(bolt::config::kCacheIsolationBytes) std::atomic<uint64_t> reserve;  // Next sequence a producer may take
    alignas(bolt::config::kCacheIsolationBytes) std::atomic<uint64_t> executed; // Task bodies that have returned

    void init() noexcept {
        memset(ring, 0, sizeof(ring));
        head.store(0, std::memory_order_relaxed);
        tail.store(0, std::memory_order_relaxed);
        reserve.store(0, std::memory_order_relaxed);
        executed.store(0, std::memory_order_relaxed);
    }

    /// Submit a task (producer side). Returns false if ring is full.
    ///
    /// `Sim` is the interleaving policy (see SchedSimNoop). It is a template
    /// parameter so that the deterministic simulator drives THIS body rather
    /// than a copy of it; with the default policy every `Sim::point()` is an
    /// empty static function and the emitted code is byte-identical to the
    /// un-instrumented version.
    ///
    /// Space is checked against `tail` BEFORE the reservation CAS: tail only
    /// grows, so a sequence reserved with `seq - tail < kTaskRingSize` still
    /// satisfies it afterwards, and the slot it overwrites was copied by its
    /// claimer (the invariant try_claim_and_execute_sim relies on). A lost CAS
    /// means another producer advanced; after kTaskRingReserveRetries losses
    /// this returns false and submit_wait retries, keeping each call bounded.
    template <class Sim>
    BOLT_FORCE_INLINE bool submit_sim(TaskFn fn, void* arg,
                                      sched_group::Slot* group = nullptr) noexcept {
        uint64_t seq = reserve.load(std::memory_order_relaxed);
        Sim::point(sched_point::kSubmitEnter);

        bool reserved = false;
        for (uint32_t attempt = 0; attempt < kTaskRingReserveRetries; ++attempt) {
            if (seq - tail.load(std::memory_order_acquire) >= kTaskRingSize)
                return false;  // Backpressure: ring is full.
            if (reserve.compare_exchange_weak(seq, seq + 1,
                    std::memory_order_relaxed, std::memory_order_relaxed)) {
                reserved = true;
                break;
            }
            Sim::point(sched_point::kSubmitReserveLost);
        }
        if (!reserved) return false;
        Sim::point(sched_point::kSubmitSpaceOk);

        ring[seq & kTaskRingMask] = Task{fn, arg, group, current_query_ctx()};
        Sim::point(sched_point::kSubmitSlotWritten);

        // Publish in reservation order. The acquire load chains each
        // predecessor's slot store into our release store of head.
        uint32_t spins = 0;
        while (head.load(std::memory_order_acquire) != seq) {
            Sim::point(sched_point::kSubmitPublishWait);
            spin_wait(SpinPolicy::SpinYield, spins, kDefaultSpinCount);
        }
        assert(reserve.load(std::memory_order_relaxed) > seq);
        head.store(seq + 1, std::memory_order_release);
        Sim::point(sched_point::kSubmitPublished);
        return true;
    }

    bool submit(TaskFn fn, void* arg, sched_group::Slot* group = nullptr) noexcept {
        return submit_sim<SchedSimNoop>(fn, arg, group);
    }

    /// Submit with backpressure wait (spins until space available).
    void submit_wait(TaskFn fn, void* arg, SpinPolicy policy,
                     sched_group::Slot* group = nullptr) noexcept {
        uint32_t spins = 0;
        while (!submit(fn, arg, group)) {
            spin_wait(policy, spins, kDefaultSpinCount);
        }
    }

    /// Claim and execute one task (consumer/worker side).
    /// Returns true if a task was executed.
    ///
    /// COPY-THEN-CLAIM (the ordering is load-bearing; do not "simplify" it
    /// back to claim-then-read). `submit()`'s only backpressure is
    /// `seq - tail >= kTaskRingSize`, and `tail` advances at CLAIM time — so
    /// the instant a worker bumps tail from t to t+1, the producer is free to
    /// overwrite `ring[t & kTaskRingMask]` with sequence t + kTaskRingSize.
    /// Reading the slot AFTER the claim therefore races the producer for one
    /// full lap of the ring, and on a saturated ring (producer faster than the
    /// workers, which is the normal state for a long-running fan-out) that
    /// window is open on essentially every claim: the worker runs the
    /// producer's NEW task and the task it actually claimed is never run at
    /// all. The failure is silent — exactly one duplicate execution per lost
    /// one, so task-count bookkeeping still balances and `wait_all()` is
    /// satisfied. Measured on this ring at 26,364 tasks / grain 1 / 6 workers:
    /// up to 19,710 of 26,364 tasks NOT RUN with an exactly equal number of
    /// duplicate executions (see test_bolt_scheduler_ring_exactly_once).
    ///
    /// Copying first closes it with no extra synchronization: the producer may
    /// only overwrite slot `t` once tail > t, and a SUCCESSFUL
    /// compare_exchange with expected == t proves tail was still t at claim
    /// time — hence the copy, sequenced before the release CAS, read the slot
    /// while it was still ours. A FAILED CAS means some other worker owns t;
    /// our copy is simply discarded unused. The release CAS also forbids
    /// sinking the copy below it.
    ///
    /// `Sim` is the interleaving policy — see submit_sim().
    template <class Sim>
    BOLT_FORCE_INLINE bool try_claim_and_execute_sim() noexcept {
        uint64_t t = tail.load(std::memory_order_acquire);
        Sim::point(sched_point::kClaimTailLoaded);
        const uint64_t h = head.load(std::memory_order_acquire);
        if (t >= h) return false;  // Empty
        Sim::point(sched_point::kClaimNonEmpty);
        // NOTE: do NOT assert (h - t <= kTaskRingSize) here. `t` and `h` are
        // loaded at different instants; another consumer can advance tail
        // between the two loads, so a stale `t` legitimately trails `h` by more
        // than one ring. Measured: that assert fires within a second under a
        // saturated multi-consumer ring. (Under the deterministic simulator the
        // two loads ARE a consistent snapshot, because exactly one participant
        // runs at a time, and there the bound IS checked — see
        // tests/sim/bolt_sim_sched.h.)

        // Copy BEFORE claiming — see the contract above.
        const Task task = ring[t & kTaskRingMask];
        Sim::point(sched_point::kClaimCopied);

        if (!tail.compare_exchange_weak(t, t + 1,
                std::memory_order_release, std::memory_order_relaxed)) {
            Sim::point(sched_point::kClaimLost);
            return false;  // Another worker claimed it; discard the copy.
        }
        Sim::point(sched_point::kClaimWon);

        if (task.fn) {
            QueryCtxScope query_scope(task.query);
            task.fn(task.arg);
        }
        if (task.group != nullptr) task.group->done();
        // Release pairs with wait_all()'s acquire: the body's stores are
        // visible once the count covers it. Counts every claimed slot, raw
        // or trampolined, whoever executes it.
        executed.fetch_add(1, std::memory_order_release);
        return true;
    }

    bool try_claim_and_execute() noexcept {
        return try_claim_and_execute_sim<SchedSimNoop>();
    }

    /// Wait until as many task bodies have returned as were published at
    /// entry. Tasks published concurrently with the call may be counted in
    /// place of earlier ones still running, so the barrier is exact only when
    /// the caller's own submits are the last before the call. Must not be
    /// called from inside a task on this ring (it would wait on itself).
    void wait_all(SpinPolicy policy) noexcept {
        const uint64_t target = head.load(std::memory_order_acquire);
        assert(target <= reserve.load(std::memory_order_relaxed));
        uint32_t spins = 0;
        while (executed.load(std::memory_order_acquire) < target) {
            spin_wait(policy, spins, kDefaultSpinCount);
        }
        assert(tail.load(std::memory_order_relaxed) >= target);
    }
};

// ============================================================================
// Worker Configuration
// ============================================================================

struct WorkerConfig {
    uint32_t   worker_id;
    int        cpu_affinity;    // -1 = no affinity
    SpinPolicy spin_policy;
    uint32_t   spin_count;      // Max spins before escalation
};

static constexpr uint32_t kMaxWorkers = config::kMaxWorkers;

// ============================================================================
// Scheduler — owns workers, ring, pools, arenas
// ============================================================================

/// Bolt task scheduler. Init once, submit tasks, shutdown.
///
/// Workers spin on the TaskRing, claim tasks via CAS, execute.
/// Each worker has its own Arena for per-task temporaries.
///
/// Usage:
///   Scheduler sched;
///   sched.init(num_cores);
///   sched.submit(my_fn, my_arg);
///   sched.submit_range(range_fn, data, count, grain_size);
///   sched.wait_all();
///   sched.shutdown();
struct Scheduler {
    TaskRing ring;

    // Worker threads, spawned with an EXPLICIT stack size (G2ICE-166).
    // A bare std::thread takes the platform default, and on glibc that
    // default is RLIMIT_STACK (8 MiB) with the whole static-TLS block carved
    // out of it. Once a linking binary's static TLS exceeds the rlimit
    // (chukonu's thread_local scratch tables are ~11.3 MiB), glibc clamps the
    // default to its minimum and a worker is left with ~4.5 KiB of real
    // stack: the first task with a 4 KiB frame (marbledb's
    // flush_zone_write_open) runs off the end into the guard page.
    //
    // Every per-worker array is allocated by init() for exactly the resolved
    // worker count and freed by shutdown(); kMaxWorkers only validates.
    bolt::api::core::StackedThread* workers;
    uint32_t    num_workers;
    uint32_t    worker_slots;     // length of every per-worker array below
    std::atomic<bool> shutdown_flag;

    Arena**       worker_arenas;
    WorkerConfig* worker_configs;

    // Applied scheduler-level config (from init()).
    SchedulerConfig cfg;

    // Observed placement: UINT32_MAX means floating / not bound.
    uint32_t* worker_cpus;
    uint32_t* worker_numa;

    // Task pools for range/column tasks
    TaskPool*  range_task_pool;
    TaskPool*  column_task_pool;

    // Stats
    struct {
        std::atomic<uint64_t> tasks_submitted;
        std::atomic<uint64_t> tasks_completed;
    } stats;

    // ParkWait machinery (Wave 18a). Lock-free via std::atomic::wait /
    // notify (C++20), which maps to WaitOnAddress on Windows and futex
    // on Linux — no std::mutex or condition_variable. `submit_seq_` is
    // bumped on every task submission (and on shutdown) so parked
    // workers observing the old value are woken.
    alignas(bolt::config::kCacheIsolationBytes) std::atomic<uint64_t> submit_seq_;

    // E2 — adaptive morsel sizing (opt-in feedback).
    //
    // Callers may record the observed ns-per-row of their most recent
    // morsel; `recommended_grain_bytes()` uses an exponentially-weighted
    // average of those observations to suggest a grain within the
    // profile's bounded range [grain_bytes/4, grain_bytes*4]. The
    // default `submit_range` DOES NOT read the recommendation — callers
    // opt in by passing `recommended_grain_bytes(elem_size)` instead of
    // the static `grain_bytes()`. Keeps the hot path unchanged.
    //
    // Reset by `init()`; thread-safe via atomic<double> on platforms
    // that provide it (all supported compilers do for IEEE 64-bit).
    struct {
        std::atomic<double>  ns_per_row_ewma;  // 0.0 until first observation
        std::atomic<uint64_t> samples;         // monotonic observation count
    } adaptive;

    // Record one observation. Typical call site: wrap a kernel invocation
    // in a Clock::now() pair, compute `(t1-t0).count() / rows`, call this
    // once per morsel. alpha = 0.25 → fast enough to track shape changes
    // across 4-8 morsels, slow enough not to chase single-morsel noise.
    void record_morsel_ns_per_row(double observed) noexcept {
        assert(observed >= 0.0);
        if (!(observed > 0.0)) return;  // guard NaN / zero
        double cur = adaptive.ns_per_row_ewma.load(std::memory_order_relaxed);
        double next = (cur > 0.0) ? (0.75 * cur + 0.25 * observed) : observed;
        adaptive.ns_per_row_ewma.store(next, std::memory_order_relaxed);
        adaptive.samples.fetch_add(1u, std::memory_order_relaxed);
    }

    // Suggest a morsel grain size (bytes) for the next submit_range. Uses
    // the EWMA observed ns/row to keep each morsel in the 1-10 ms band:
    //   target_rows = clamp(10 ms / ns_per_row, 1024, grain_bytes * 64 / elem_size)
    // and returns target_rows * elem_size clamped to
    // [grain_bytes/4, grain_bytes*4]. Returns the profile static if no
    // observations exist yet.
    uint32_t recommended_grain_bytes(size_t elem_size) const noexcept {
        assert(elem_size > 0);
        const uint32_t base = cfg.grain_bytes;
        const uint64_t samples = adaptive.samples.load(std::memory_order_relaxed);
        if (samples == 0u) return base;
        const double ns_per_row = adaptive.ns_per_row_ewma.load(std::memory_order_relaxed);
        if (!(ns_per_row > 0.0)) return base;

        // Target band: 1 ms lower bound (avoid per-morsel overhead
        // dominating), 10 ms upper bound (keep scheduler responsive).
        constexpr double kLowerNs = 1'000'000.0;
        constexpr double kUpperNs = 10'000'000.0;
        const double current_rows = static_cast<double>(base) / static_cast<double>(elem_size);
        const double current_ns   = current_rows * ns_per_row;

        double target_rows = current_rows;
        if (current_ns < kLowerNs) target_rows *= 2.0;
        else if (current_ns > kUpperNs) target_rows *= 0.5;

        const double min_rows = static_cast<double>(base / 4u) / static_cast<double>(elem_size);
        const double max_rows = static_cast<double>(base * 4u) / static_cast<double>(elem_size);
        if (target_rows < min_rows) target_rows = min_rows;
        if (target_rows > max_rows) target_rows = max_rows;

        const uint64_t grain = static_cast<uint64_t>(target_rows) * elem_size;
        // Keep within the caller's 32-bit grain contract.
        if (grain > 0xFFFFFFFFu) return 0xFFFFFFFFu;
        if (grain < 64u) return 64u;
        return static_cast<uint32_t>(grain);
    }

    // =====================================================================
    // Init / Shutdown
    // =====================================================================

    // init refuses (false, reason on stderr) a worker count above kMaxWorkers
    // or an invalid BOLT_WORKERS; it never clamps an explicit request.
    bool init(uint32_t num_threads, SpinPolicy default_policy = SpinPolicy::SpinYield) noexcept;
    bool init(const SchedulerConfig& cfg) noexcept;
    void shutdown() noexcept;

    // =====================================================================
    // Submit (all noexcept, never allocate on hot path)
    // =====================================================================

    /// Fire-and-forget task. Safe from any number of threads concurrently.
    void submit(TaskFn fn, void* arg) noexcept { submit_to_group(fn, arg, sched_group::enter()); }

    /// A task the caller's wait_all does not wait for. For a task that waits for its submitter (a scan worker
    /// blocked until the consumer drains it): in the group, any wait_all by that thread would never return.
    /// The submitter needs its own way to know the task is over.
    void submit_detached(TaskFn fn, void* arg) noexcept { submit_to_group(fn, arg, nullptr); }

    void submit_to_group(TaskFn fn, void* arg, sched_group::Slot* group) noexcept {
        ring.submit_wait(fn, arg, SpinPolicy::SpinYield, group);
        stats.tasks_submitted.fetch_add(1, std::memory_order_relaxed);
        // Wave 18a — wake any ParkWait worker that may be sleeping on
        // `submit_seq_`. Release-order bump ensures the ring push above
        // happens-before the wake observer's acquire-load in the worker.
        submit_seq_.fetch_add(1, std::memory_order_release);
        submit_seq_.notify_one();
    }

    /// Range task — auto-subdivides [0, count) across workers.
    void submit_range(RangeTaskFn fn, void* user_data,
                      uint32_t count, uint32_t grain_size = 512) noexcept;

    /// Column task — range task specialized for (BoltBatch, start, end).
    void submit_column_task(ColumnTaskFn fn, const void* read_batch,
                            void* write_batch, uint32_t entity_count,
                            float delta_time, uint32_t grain_size = 512) noexcept;

    /// Wait for the calling thread's submitted tasks (raw, range and column)
    /// to complete, so concurrent borrowers neither satisfy nor stretch each
    /// other's barrier. A thread that has submitted nothing waits on the ring's
    /// executed count instead; `stats` are diagnostics only and never gate this.
    /// The wait spins park_pool_spin_ns, then parks.
    void wait_all() noexcept {
        if (!sched_group::tl_group.submitted) {
            ring.wait_all(SpinPolicy::SpinYield);
            return;
        }
        sched_group::tl_group.get()->wait();
    }

    /// Get the arena for a specific worker thread.
    Arena* worker_arena(uint32_t worker_id) noexcept {
        assert(worker_id < num_workers);
        return worker_arenas[worker_id];
    }

    /// Reset (bump-pointer rewind, not free) every worker arena for reuse.
    /// MUST be called only when NO tasks are in flight — it does not
    /// synchronize. A long-lived warm pool otherwise only reclaims per-task
    /// worker-arena allocations at shutdown(); a borrowing operator that
    /// allocates output from tl_arena would grow memory per call. Callers that
    /// reset between work units (e.g. per query, between scheduler-free points)
    /// keep worker-arena usage bounded. (G2FEAT-146)
    /// Retained warm bytes per worker arena across queries. Covers the full
    /// natural doubling progression (4+8+16+32+64+64+64 MB ≈ 252 MB) so a
    /// steady workload never re-mallocs, while bespoke oversize blocks from a
    /// heavy query are returned. Without trimming, the 32-slot block table
    /// ratchets monotonically for the process lifetime — measured saturation
    /// in ~3 heavy queries, after which allocations FAIL and, before that,
    /// throughput quietly degrades ~2.8x (most reserved bytes stranded).
    static constexpr size_t kWorkerArenaKeepBytes = 256ull * 1024 * 1024;

    void reset_worker_arenas() noexcept {
        assert(num_workers <= worker_slots);
        for (uint32_t i = 0; i < num_workers; ++i) {
            if (worker_arenas[i] != nullptr) {
                worker_arenas[i]->reset_keep(kWorkerArenaKeepBytes);
            }
        }
    }

    uint32_t thread_count() const noexcept { return num_workers; }

    uint32_t worker_cpu (uint32_t worker_id) const noexcept {
        assert(worker_id < num_workers);
        return worker_cpus[worker_id];
    }
    uint32_t worker_node(uint32_t worker_id) const noexcept {
        assert(worker_id < num_workers);
        return worker_numa[worker_id];
    }
    uint32_t grain_bytes() const noexcept { return cfg.grain_bytes; }
    const SchedulerConfig& config() const noexcept { return cfg; }
};

// ============================================================================
// Scheduler implementation
// ============================================================================

/// Payload stored in range_task_pool. Also reused by submit_column_task via a
/// discriminated layout — column tasks carry extra pointers but fit in the
/// same pool node size (128 bytes). We keep two pools to avoid cross-type
/// contention on the Treiber stack.
struct RangeTaskPayload {
    // First field must be TaskPool::Node-compatible (pointer-sized) for pool reuse.
    void*         pool_next_slot;  // Unused after acquire; preserved for layout.
    RangeTaskFn   fn;
    void*         user_data;
    uint32_t      start;
    uint32_t      end;
    uint32_t      thread_id;
    uint32_t      chunk;           // grain, when stride is set
    uint64_t      stride;          // 0 = this one chunk only
    uint32_t      limit;           // end of the whole range, when stride is set
    uint32_t      _pad0;
    TaskPool*     owning_pool;
    Scheduler*    owning_sched;
};
static_assert(sizeof(RangeTaskPayload) <= 128, "RangeTaskPayload must fit pool slot");

struct ColumnTaskPayload {
    void*         pool_next_slot;
    ColumnTaskFn  fn;
    const void*   read_batch;
    void*         write_batch;
    uint32_t      start;
    uint32_t      end;
    float         delta_time;
    uint32_t      thread_id;
    TaskPool*     owning_pool;
    Scheduler*    owning_sched;
};
static_assert(sizeof(ColumnTaskPayload) <= 128, "ColumnTaskPayload must fit pool slot");

static constexpr size_t   kSchedulerPoolSlot     = config::kSchedulerPoolSlotBytes;
static constexpr uint32_t kSchedulerPoolCapacity = config::kSchedulerPoolCapacity;

/// Worker index of the current scheduler thread (UINT32_MAX off-pool).
/// Set by scheduler_worker_loop alongside tl_arena; the task trampolines
/// pass it as the RangeTaskFn/ColumnTaskFn `thread_id` so tasks can index
/// per-worker resources. Before this existed every task received the
/// payload's constant 0 ("not per-worker yet") — callers that indexed
/// per-thread scratch by thread_id silently shared slot 0 across ALL
/// workers (measured: chukonu W-J5 parallel-probe pair-buffer race -> AV).
inline thread_local uint32_t tl_worker_index = UINT32_MAX;

inline void scheduler_range_trampoline(void* arg) noexcept {
    assert(arg != nullptr);
    RangeTaskPayload* p = static_cast<RangeTaskPayload*>(arg);
    assert(p->fn != nullptr);
    assert(p->end >= p->start);
    const uint32_t tid =
        (tl_worker_index != UINT32_MAX) ? tl_worker_index : p->thread_id;
    p->fn(p->user_data, p->start, p->end, tid);
    // A query capped at k workers runs k of these, each taking every k-th chunk.
    for (uint64_t at = uint64_t{p->start} + p->stride; p->stride != 0u && at < p->limit; at += p->stride) {
        const uint32_t start = static_cast<uint32_t>(at);
        const uint64_t end = at + p->chunk;
        p->fn(p->user_data, start, end < p->limit ? static_cast<uint32_t>(end) : p->limit, tid);
    }
    Scheduler* sched = p->owning_sched;
    TaskPool* pool = p->owning_pool;
    pool->release(p);
    if (sched) {
        // Diagnostic only; wait_all() synchronises on TaskRing::executed.
        sched->stats.tasks_completed.fetch_add(1, std::memory_order_relaxed);
    }
}

inline void scheduler_column_trampoline(void* arg) noexcept {
    assert(arg != nullptr);
    ColumnTaskPayload* p = static_cast<ColumnTaskPayload*>(arg);
    assert(p->fn != nullptr);
    assert(p->end >= p->start);
    const uint32_t tid =
        (tl_worker_index != UINT32_MAX) ? tl_worker_index : p->thread_id;
    p->fn(p->read_batch, p->write_batch, p->start, p->end, p->delta_time, tid);
    Scheduler* sched = p->owning_sched;
    TaskPool* pool = p->owning_pool;
    pool->release(p);
    if (sched) {
        // Diagnostic only; wait_all() synchronises on TaskRing::executed.
        sched->stats.tasks_completed.fetch_add(1, std::memory_order_relaxed);
    }
}

inline void scheduler_worker_loop(Scheduler* sched, uint32_t worker_id) noexcept {
    assert(sched != nullptr);
    assert(worker_id < sched->worker_slots);

    // ------------------------------------------------------------------------
    // Pinning + NUMA binding: MUST happen before tl_arena is set so that the
    // arena's first-touch pages land on the correct NUMA node (first-touch
    // policy on Linux; Windows uses the preferred node hint for VirtualAlloc).
    // ------------------------------------------------------------------------
    const uint32_t intended_cpu = sched->worker_cpus[worker_id];
    if (intended_cpu != UINT32_MAX) {
        if (!bolt_pin_current_thread(intended_cpu)) {
            // Honest diagnostics: record the failure.
            sched->worker_cpus[worker_id] = UINT32_MAX;
        } else if (sched->cfg.numa_bind) {
            uint32_t node = 0;
            if (intended_cpu < kTopologyMaxCpus) {
                // cpu_to_node was captured into worker_numa during init as a
                // pre-computed hint; fall back to 0 if unset.
                uint32_t n = sched->worker_numa[worker_id];
                if (n != UINT32_MAX) node = n;
            }
            if (!bolt_set_numa_preferred(static_cast<int>(node))) {
                sched->worker_numa[worker_id] = UINT32_MAX;
            }
        }
    }

    if (sched->cfg.on_worker_start != nullptr) {
        sched->cfg.on_worker_start(sched->cfg.worker_hook_ctx, worker_id);
    }
    tl_arena = sched->worker_arenas[worker_id];
    (void)tl_arena->bind_owner_thread();
    tl_worker_index = worker_id;   // per-worker task thread_id (see trampolines)
    const SpinPolicy policy = sched->worker_configs[worker_id].spin_policy;
    const uint32_t max_spins = sched->worker_configs[worker_id].spin_count;
    uint32_t spins = 0;

    if (policy == SpinPolicy::ParkWait) {
        // Wave 18a — real park/unpark via std::atomic::wait. No mutex,
        // no condition_variable. Submitters bump `submit_seq_` + call
        // notify_one / notify_all; shutdown() calls notify_all.
        // Re-check ring after wake to cover the race where notify fires
        // between the ring check and the wait() call.
        //
        // Spin-then-park (2026-07-10): a bounded spin grace before each
        // park. Pure ParkWait measured two-faced on the TAQ board: long
        // idle stretches parked (idle spin was 57-75% of process CPU under
        // SpinYield) but fork-join-heavy queries paid a futex wake per
        // task wave (+15% on small queries — the same effect as the W-J
        // neutral result on TPC-H). The grace (max_spins cpu_pause ~30 us,
        // then kParkGraceYields yields) bridges intra-query task gaps at
        // spin cost while whole-process idle still parks.
        constexpr uint32_t kParkGraceYields = 16;
        uint32_t grace = 0;
        const uint32_t grace_max = max_spins + kParkGraceYields;
        while (!sched->shutdown_flag.load(std::memory_order_acquire)) {
            if (sched->ring.try_claim_and_execute()) { grace = 0; continue; }
            if (grace < grace_max) {
                if (grace < max_spins) cpu_pause();
                else                   std::this_thread::yield();
                ++grace;
                continue;
            }
            const uint64_t seen = sched->submit_seq_.load(std::memory_order_acquire);
            // Re-check once after sampling the seq so we don't miss work
            // that arrived between the first try and the sample.
            if (sched->ring.try_claim_and_execute()) { grace = 0; continue; }
            if (sched->shutdown_flag.load(std::memory_order_acquire)) break;
            sched->submit_seq_.wait(seen, std::memory_order_acquire);
            grace = 0;
        }
    } else {
        while (!sched->shutdown_flag.load(std::memory_order_acquire)) {
            if (sched->ring.try_claim_and_execute()) {
                spins = 0;
            } else {
                spin_wait(policy, spins, max_spins);
            }
        }
    }

    // Drain any remaining tasks so wait_all() callers see completion even if
    // shutdown races with submission. Bounded drain; no new work can land after
    // shutdown_flag observe because callers must quiesce before shutdown().
    while (sched->ring.try_claim_and_execute()) { /* drain */ }

    if (sched->cfg.on_worker_stop != nullptr) {
        sched->cfg.on_worker_stop(sched->cfg.worker_hook_ctx, worker_id);
    }
    tl_arena->restore_owner_thread(nullptr);
    tl_arena = nullptr;
    tl_worker_index = UINT32_MAX;
}

// Build the CPU assignment list: prefer P-cores first when requested, then
// E-cores, then any remaining logical CPU. Unused slots are UINT32_MAX.
// Writes exactly `want` entries into `out[0..want)`.
inline void scheduler_assign_cpus(const CpuTopology& topo,
                                  uint32_t want, bool prefer_p_cores,
                                  uint32_t* out) noexcept {
    assert(out != nullptr);
    assert(topo.logical_cpus >= 1u);

    const uint32_t ncpu = (topo.logical_cpus < kTopologyMaxCpus)
        ? topo.logical_cpus : kTopologyMaxCpus;
    uint32_t filled = 0;

    if (prefer_p_cores && topo.performance_cores > 0) {
        for (uint32_t c = 0; c < ncpu && filled < want; ++c) {
            if (topo.cpu_is_perf[c]) out[filled++] = c;
        }
        for (uint32_t c = 0; c < ncpu && filled < want; ++c) {
            if (!topo.cpu_is_perf[c]) out[filled++] = c;
        }
    } else {
        for (uint32_t c = 0; c < ncpu && filled < want; ++c) {
            out[filled++] = c;
        }
    }
    while (filled < want) out[filled++] = UINT32_MAX;
}

inline bool Scheduler::init(uint32_t num_threads, SpinPolicy default_policy) noexcept {
    // 0 is the auto-size sentinel (see init(SchedulerConfig)).
    SchedulerConfig c{};
    c.num_workers = num_threads;
    c.spin        = default_policy;
    return init(c);
}

// Resolve the worker count: an explicit request is validated, never clamped;
// 0 takes bolt_auto_workers(). Returns 0 on refusal after printing why.
inline uint32_t scheduler_resolve_workers(uint32_t requested) noexcept {
    static_assert(kMaxWorkers >= 1u, "worker ceiling");
    if (requested > kMaxWorkers) {
        std::fprintf(stderr,
                     "bolt::Scheduler: %u workers requested, above the "
                     "BOLT_MAX_WORKERS ceiling %u\n", requested, kMaxWorkers);
        return 0;
    }
    if (requested != 0) return requested;
    const uint32_t w = bolt_auto_workers();
    if (w == 0) std::fprintf(stderr, "bolt::Scheduler: %s\n", bolt_limits().error);
    assert(w <= kMaxWorkers);
    return w;
}

inline void scheduler_free_slots(Scheduler* s) noexcept {
    assert(s != nullptr);
    delete[] s->workers;        s->workers        = nullptr;
    delete[] s->worker_arenas;  s->worker_arenas  = nullptr;
    delete[] s->worker_configs; s->worker_configs = nullptr;
    delete[] s->worker_cpus;    s->worker_cpus    = nullptr;
    delete[] s->worker_numa;    s->worker_numa    = nullptr;
    s->worker_slots = 0;
}

// Startup allocation of every per-worker array, sized to n.
inline bool scheduler_alloc_slots(Scheduler* s, uint32_t n) noexcept {
    assert(s != nullptr);
    assert(n >= 1u && n <= kMaxWorkers);
    s->workers        = new (std::nothrow) bolt::api::core::StackedThread[n];
    s->worker_arenas  = new (std::nothrow) Arena*[n];
    s->worker_configs = new (std::nothrow) WorkerConfig[n];
    s->worker_cpus    = new (std::nothrow) uint32_t[n];
    s->worker_numa    = new (std::nothrow) uint32_t[n];
    s->worker_slots   = n;
    if (!s->workers || !s->worker_arenas || !s->worker_configs ||
        !s->worker_cpus || !s->worker_numa) {
        scheduler_free_slots(s);
        return false;
    }
    for (uint32_t i = 0; i < n; ++i) {
        s->worker_arenas[i] = nullptr;
        s->worker_configs[i] = WorkerConfig{ i, -1, SpinPolicy::SpinYield, kDefaultSpinCount };
        s->worker_cpus[i]   = UINT32_MAX;
        s->worker_numa[i]   = UINT32_MAX;
    }
    return true;
}

inline void scheduler_free_arenas(Scheduler* s) noexcept {
    assert(s != nullptr);
    for (uint32_t i = 0; i < s->worker_slots; ++i) {
        delete s->worker_arenas[i];
        s->worker_arenas[i] = nullptr;
    }
}

inline bool Scheduler::init(const SchedulerConfig& in_cfg) noexcept {
    assert(in_cfg.grain_bytes > 0);
    assert(in_cfg.dispatch_batch > 0);

    cfg = in_cfg;
    range_task_pool = nullptr;
    column_task_pool = nullptr;
    workers = nullptr; worker_arenas = nullptr; worker_configs = nullptr;
    worker_cpus = nullptr; worker_numa = nullptr; worker_slots = 0;
    num_workers = 0;

    const uint32_t num_threads = scheduler_resolve_workers(cfg.num_workers);
    if (num_threads == 0) return false;
    if (!scheduler_alloc_slots(this, num_threads)) return false;

    ring.init();
    shutdown_flag.store(false, std::memory_order_relaxed);
    stats.tasks_submitted.store(0, std::memory_order_relaxed);
    stats.tasks_completed.store(0, std::memory_order_relaxed);
    submit_seq_.store(0, std::memory_order_relaxed);
    adaptive.ns_per_row_ewma.store(0.0, std::memory_order_relaxed);
    adaptive.samples.store(0, std::memory_order_relaxed);

    CpuTopology topo;
    bolt_detect_topology(&topo);
    if (cfg.pin_workers) {
        scheduler_assign_cpus(topo, num_threads, cfg.prefer_p_cores, worker_cpus);
    }

    for (uint32_t i = 0; i < num_threads; ++i) {
        // Deliberate config, not the default: a pool worker arena backs whole
        // OPERATOR states (join builds, aggregate tables) for the process
        // lifetime, and with the default 64 MB max block the 32-slot table
        // caps total capacity near ~1.8 GB — measured as spurious allocation
        // failures on 60M-row aggregates whose memory budget said 51 GiB was
        // fine. A 512 MB max block raises the ceiling to ~14 GB per worker;
        // reset_keep() (kWorkerArenaKeepBytes) still trims the warm set back
        // between queries, so steady-state footprint is unchanged.
        ArenaConfig wa_cfg{};
        wa_cfg.max_block_size = 512ull * 1024 * 1024;
        wa_cfg.owner = scheduler_worker_mem_owner();
        worker_arenas[i] = new (std::nothrow) Arena(wa_cfg);
        if (!worker_arenas[i]) {
            scheduler_free_arenas(this);
            scheduler_free_slots(this);
            return false;
        }
        worker_configs[i] = WorkerConfig{ i, -1, cfg.spin, kDefaultSpinCount };
        // The worker applies this placement and overwrites it with
        // UINT32_MAX on failure, for honest diagnostics.
        const uint32_t cpu = worker_cpus[i];
        worker_numa[i] = (cfg.numa_bind && cpu != UINT32_MAX && cpu < kTopologyMaxCpus)
            ? topo.cpu_to_node[cpu] : UINT32_MAX;
    }

    range_task_pool  = TaskPool::create(kSchedulerPoolSlot, kSchedulerPoolCapacity);
    column_task_pool = TaskPool::create(kSchedulerPoolSlot, kSchedulerPoolCapacity);
    if (!range_task_pool || !column_task_pool) {
        if (range_task_pool)  { range_task_pool->destroy();  range_task_pool  = nullptr; }
        if (column_task_pool) { column_task_pool->destroy(); column_task_pool = nullptr; }
        scheduler_free_arenas(this);
        scheduler_free_slots(this);
        return false;
    }

    // Spawn workers last so they see fully-initialised state.
    num_workers = num_threads;
    for (uint32_t i = 0; i < num_threads; ++i) {
        workers[i] = bolt::api::core::StackedThread(
            bolt::api::core::kDefaultStackBytes,
            scheduler_worker_loop, this, i);
        if (!workers[i].joinable()) {
            num_workers = i;
            shutdown();
            return false;
        }
    }
    assert(num_workers == num_threads && worker_slots == num_threads);
    return true;
}

inline void Scheduler::shutdown() noexcept {
    assert(num_workers <= worker_slots);
    assert(worker_slots <= kMaxWorkers);

    shutdown_flag.store(true, std::memory_order_release);
    // Wave 18a — wake any ParkWait workers sleeping on submit_seq_ so
    // they observe shutdown_flag. Bump + notify_all handles all workers
    // including those that sampled a stale seq value.
    submit_seq_.fetch_add(1, std::memory_order_release);
    submit_seq_.notify_all();
    for (uint32_t i = 0; i < num_workers; ++i) {
        if (workers[i].joinable()) workers[i].join();
    }
    num_workers = 0;

    if (range_task_pool)  { range_task_pool->destroy();  range_task_pool  = nullptr; }
    if (column_task_pool) { column_task_pool->destroy(); column_task_pool = nullptr; }

    if (worker_arenas != nullptr) scheduler_free_arenas(this);
    scheduler_free_slots(this);
}

inline void Scheduler::submit_range(RangeTaskFn fn, void* user_data,
                                    uint32_t count, uint32_t grain_size) noexcept {
    assert(fn != nullptr);
    assert(grain_size > 0);
    assert(range_task_pool != nullptr);

    if (count == 0) return;

    // workers = k holds on every fan-out: k tasks, each striding over the chunks.
    const QueryCtx* query = current_query_ctx();
    const uint32_t cap = query != nullptr ? query->limits.workers : 0u;
    const uint64_t chunks = (uint64_t{count} + grain_size - 1u) / grain_size;
    const uint64_t stride = cap != 0u && chunks > cap ? uint64_t{grain_size} * cap : 0u;
    const uint64_t first_end = stride != 0u ? stride : count;

    for (uint64_t at = 0; at < first_end && at < count; at += grain_size) {
        const uint32_t start = static_cast<uint32_t>(at);
        uint32_t end = at + grain_size < count ? static_cast<uint32_t>(at + grain_size) : count;

        void* slot = range_task_pool->acquire();
        if (!slot) return;  // Pool & fallback exhausted; caller's count stats will diverge.

        RangeTaskPayload* p = static_cast<RangeTaskPayload*>(slot);
        p->fn            = fn;
        p->user_data     = user_data;
        p->start         = start;
        p->end           = end;
        p->thread_id     = 0;  // Set by worker via tl_arena; not per-worker yet.
        p->chunk         = grain_size;
        p->stride        = stride;
        p->limit         = count;
        p->owning_pool   = range_task_pool;
        p->owning_sched  = this;

        ring.submit_wait(&scheduler_range_trampoline, p, SpinPolicy::SpinYield, sched_group::enter());
        stats.tasks_submitted.fetch_add(1, std::memory_order_relaxed);
        // Wave 18a — wake any ParkWait worker that may be sleeping on
        // `submit_seq_`. Release-order bump ensures the ring push above
        // happens-before the wake observer's acquire-load in the worker.
        submit_seq_.fetch_add(1, std::memory_order_release);
        submit_seq_.notify_one();
    }
}

inline void Scheduler::submit_column_task(ColumnTaskFn fn, const void* read_batch,
                                          void* write_batch, uint32_t entity_count,
                                          float delta_time, uint32_t grain_size) noexcept {
    assert(fn != nullptr);
    assert(grain_size > 0);
    assert(column_task_pool != nullptr);

    if (entity_count == 0) return;

    for (uint32_t start = 0; start < entity_count; start += grain_size) {
        uint32_t end = start + grain_size;
        if (end > entity_count) end = entity_count;

        void* slot = column_task_pool->acquire();
        if (!slot) return;

        ColumnTaskPayload* p = static_cast<ColumnTaskPayload*>(slot);
        p->fn            = fn;
        p->read_batch    = read_batch;
        p->write_batch   = write_batch;
        p->start         = start;
        p->end           = end;
        p->delta_time    = delta_time;
        p->thread_id     = 0;
        p->owning_pool   = column_task_pool;
        p->owning_sched  = this;

        ring.submit_wait(&scheduler_column_trampoline, p, SpinPolicy::SpinYield, sched_group::enter());
        stats.tasks_submitted.fetch_add(1, std::memory_order_relaxed);
        // Wave 18a — wake any ParkWait worker that may be sleeping on
        // `submit_seq_`. Release-order bump ensures the ring push above
        // happens-before the wake observer's acquire-load in the worker.
        submit_seq_.fetch_add(1, std::memory_order_release);
        submit_seq_.notify_one();
    }
}

// ============================================================================
// Phase Barrier — multi-phase execution (Venus pattern)
// ============================================================================

/// Execution phases for structured pipeline processing.
/// Same pattern as Venus JOB_PHASE_PRE_SIM / SIM / POST_SIM / RENDER.
enum class Phase : uint8_t {
    Scan      = 0,   // Read from sources (Parquet, CDC, MarbleDB)
    Compute   = 1,   // Filter, project, join, aggregate
    Emit      = 2,   // Write to sinks (MarbleDB, Flight, Parquet)
    Housekeep = 3,   // Stats update, arena compact, GC
    NUM_PHASES
};

/// Phase barrier: submit tasks tagged with a phase, wait for phase completion.
struct PhaseBarrier {
    std::atomic<uint64_t> phase_submitted[static_cast<int>(Phase::NUM_PHASES)];
    std::atomic<uint64_t> phase_completed[static_cast<int>(Phase::NUM_PHASES)];

    void init() noexcept {
        for (int i = 0; i < static_cast<int>(Phase::NUM_PHASES); ++i) {
            phase_submitted[i].store(0, std::memory_order_relaxed);
            phase_completed[i].store(0, std::memory_order_relaxed);
        }
    }

    void submit(Phase p) noexcept {
        phase_submitted[static_cast<int>(p)].fetch_add(1, std::memory_order_relaxed);
    }

    void complete(Phase p) noexcept {
        phase_completed[static_cast<int>(p)].fetch_add(1, std::memory_order_relaxed);
    }

    void wait_phase(Phase p) noexcept {
        uint64_t target = phase_submitted[static_cast<int>(p)].load(std::memory_order_acquire);
        uint32_t spins = 0;
        while (phase_completed[static_cast<int>(p)].load(std::memory_order_acquire) < target) {
            spin_wait(SpinPolicy::SpinYield, spins, kDefaultSpinCount);
        }
    }

    void reset_all() noexcept {
        for (int i = 0; i < static_cast<int>(Phase::NUM_PHASES); ++i) {
            phase_submitted[i].store(0, std::memory_order_relaxed);
            phase_completed[i].store(0, std::memory_order_relaxed);
        }
    }
};

}  // namespace bolt
