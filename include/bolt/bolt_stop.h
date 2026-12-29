// The `stop` argument of long kernels: a functor called with the rows handled
// since its last call, on whichever thread handled them, true meaning abandon
// the work. A kernel stops only for a caller that passed one. The same kernels
// run inside storage flushes and shared index builds on a query's thread, and
// those must finish even when that query is cancelled.
#pragma once

#include <cassert>
#include <cstdint>

#include "bolt/bolt_kernel_limits.h"
#include "bolt/bolt_port.h"
#include "bolt/bolt_query_ctx.h"

namespace bolt {

struct NeverStops {
    constexpr bool operator()(int64_t) const noexcept { return false; }
};

// Stops with the thread's query. For a kernel whose result only that query sees.
struct StopsWithQuery {
    bool operator()(int64_t) const noexcept { return query_poll_now(); }
};

// End of the block starting at `lo` of a loop over [0, n) that asks its stop
// between blocks, so that no row pays for it.
BOLT_FORCE_INLINE uint64_t stop_block_end(uint64_t lo, uint64_t n) noexcept {
    assert(lo < n);
    const uint64_t block = static_cast<uint64_t>(kStopCheckRows);
    const uint64_t end = n - lo < block ? n : lo + block;
    assert(end > lo && end <= n);
    return end;
}

}  // namespace bolt
