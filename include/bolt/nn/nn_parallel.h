// bolt/nn/nn_parallel.h — how a bolt::nn kernel fans out (MAXX-104).
//
// A kernel splits its work into a fixed list of tasks that depends only on
// the shapes. Tasks are striped over `slots`: slot s runs tasks s, s + slots,
// s + 2*slots, ... in order. Every task computes its outputs completely and
// alone (no atomics, no shared accumulators), so the result is bit-identical
// for any slot count, including 1.
//
// NnParallel is a POD hook so the kernels do not depend on any one thread
// pool. A null hook, a null `run`, or slots <= 1 runs everything inline on
// the caller (the 1-worker rule: no thread, no hop). The bolt::Scheduler
// adapter is in nn_parallel_scheduler.h.

#pragma once

#include "bolt/nn/nn_limits.h"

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

}  // namespace nn
}  // namespace bolt
