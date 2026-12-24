// bolt/nn/nn_parallel.h — how a bolt::nn kernel fans out (MAXX-104).
//
// A kernel splits its work into a fixed list of tasks that depends only on
// the shapes. Slots claim the tasks one by one (nn_for), so a slot whose
// thread is late, or on a slower core, takes fewer. Every task computes its
// outputs completely and alone, whoever runs it: the result is bit-identical
// for any slot count, including 1.
//
// NnParallel is a POD hook so the kernels do not depend on any one thread
// pool. A null hook, a null `run`, or slots <= 1 runs everything inline on
// the caller (the 1-worker rule: no thread, no hop). The bolt::Scheduler
// adapter is in nn_parallel_scheduler.h.

#pragma once

#include "bolt/nn/nn_limits.h"

#include <atomic>
#include <cassert>
#include <cstdint>

namespace bolt {
namespace nn {

// One slot's share of a kernel. `slot` < `num_slots`.
typedef void (*NnSlotFn)(void* ctx, uint32_t slot, uint32_t num_slots) noexcept;

struct NnParallel {
    void* impl;
    // Runs fn(ctx, s, num_slots) for every s in [0, num_slots) and returns
    // when all have finished. The caller may run some slots itself.
    void (*run)(void* impl, NnSlotFn fn, void* ctx, uint32_t num_slots) noexcept;
    uint32_t slots;  // parallel width this hook offers (>= 1)
};

// Slots a call with `tasks` independent tasks will use.
inline uint32_t nn_slots_for(const NnParallel* par, uint64_t tasks) noexcept {
    if (par == nullptr || par->run == nullptr || par->slots <= 1u || tasks <= 1u) return 1u;
    uint64_t s = par->slots < kNnMaxSlots ? par->slots : kNnMaxSlots;
    if (s > tasks) s = tasks;
    assert(s >= 1u && s <= kNnMaxSlots);
    return static_cast<uint32_t>(s);
}

inline void nn_run(const NnParallel* par, NnSlotFn fn, void* ctx, uint32_t num_slots) noexcept {
    assert(fn != nullptr);
    assert(num_slots >= 1u && num_slots <= kNnMaxSlots);
    if (num_slots == 1u || par == nullptr || par->run == nullptr) {
        fn(ctx, 0u, 1u);
        return;
    }
    par->run(par->impl, fn, ctx, num_slots);
}

// Upper bound on the slots a call can use with this hook (for sizing
// per-slot workspaces before the call).
inline uint32_t nn_max_slots(const NnParallel* par) noexcept {
    if (par == nullptr || par->run == nullptr || par->slots <= 1u) return 1u;
    return par->slots < kNnMaxSlots ? par->slots : kNnMaxSlots;
}

// One task of a kernel, run on slot `slot`: the slot only picks scratch space.
typedef void (*NnTaskFn)(const void* job, uint64_t task, uint32_t slot) noexcept;

namespace parallel_detail {

struct ForJob {
    NnTaskFn fn;
    const void* job;
    uint64_t tasks;
    std::atomic<uint64_t> next;
};

inline void for_slot(void* ctx, uint32_t slot, uint32_t num_slots) noexcept {
    ForJob* f = static_cast<ForJob*>(ctx);
    assert(f != nullptr && slot < num_slots);
    for (uint64_t t = f->next.fetch_add(1u, std::memory_order_relaxed); t < f->tasks;
         t = f->next.fetch_add(1u, std::memory_order_relaxed)) {
        f->fn(f->job, t, slot);
    }
}

}  // namespace parallel_detail

// fn(job, t, slot) for every t < tasks, on at most `max_slots` slots (as many
// as the caller has scratch space for).
inline void nn_for(const NnParallel* par, uint64_t tasks, NnTaskFn fn, const void* job, uint32_t max_slots = kNnMaxSlots) noexcept {
    assert(fn != nullptr && max_slots >= 1u);
    if (tasks == 0u) return;
    const uint32_t slots = nn_slots_for(par, tasks);
    parallel_detail::ForJob f{fn, job, tasks, {0u}};
    nn_run(par, &parallel_detail::for_slot, &f, slots < max_slots ? slots : max_slots);
}

}  // namespace nn
}  // namespace bolt
