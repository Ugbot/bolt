// bolt/nn/nn_parallel_scheduler.h — NnParallel over a bolt::Scheduler.
//
// The calling thread runs slot 0 itself and the Scheduler's workers run the
// rest (submit_range with grain 1, then wait_all). A Scheduler with one
// worker, or none, runs everything inline. Do not call a parallel kernel from
// inside a task of the same Scheduler: wait_all would wait on itself.

#pragma once

#include "bolt/bolt_scheduler.h"
#include "bolt/nn/nn_parallel.h"

#include <cassert>
#include <cstdint>

namespace bolt {
namespace nn {

namespace parallel_detail {

struct SchedRun {
    NnSlotFn fn;
    void* ctx;
    uint32_t num_slots;
};

inline void sched_range(void* user_data, uint32_t start, uint32_t end, uint32_t) noexcept {
    const SchedRun* r = static_cast<const SchedRun*>(user_data);
    assert(r != nullptr && r->fn != nullptr);
    assert(end + 1u <= r->num_slots);
    for (uint32_t s = start; s < end; ++s) r->fn(r->ctx, s + 1u, r->num_slots);
}

inline void sched_run(void* impl, NnSlotFn fn, void* ctx, uint32_t num_slots) noexcept {
    ::bolt::Scheduler* sched = static_cast<::bolt::Scheduler*>(impl);
    assert(sched != nullptr && fn != nullptr);
    assert(num_slots >= 2u);
    SchedRun r{fn, ctx, num_slots};
    // Slots 1..n-1 go to the workers (range index i is slot i + 1).
    sched->submit_range(&sched_range, &r, num_slots - 1u, 1u);
    fn(ctx, 0u, num_slots);
    sched->wait_all();
}

}  // namespace parallel_detail

// One slot per worker; the caller runs slot 0 while one worker idles, so no
// slot ever waits for a core (striping assumes all slots run at once).
inline NnParallel nn_parallel_from_scheduler(::bolt::Scheduler* sched) noexcept {
    NnParallel p{};
    if (sched == nullptr || sched->thread_count() <= 1u) {
        p.impl = nullptr;
        p.run = nullptr;
        p.slots = 1u;
        return p;
    }
    p.impl = sched;
    p.run = &parallel_detail::sched_run;
    p.slots = sched->thread_count();
    return p;
}

}  // namespace nn
}  // namespace bolt
