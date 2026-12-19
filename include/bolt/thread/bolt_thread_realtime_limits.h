// bolt_thread_realtime_limits.h — bounds of the realtime thread policy (bolt_thread_realtime.h, MAXX-4).
#pragma once

#include <cstdint>

namespace bolt {

// Kind A: xnu's bounds on a time-constraint computation quantum (min_rt_quantum / max_rt_quantum),
// fixed by the kernel, never set. Derivation clamps into this range.
inline constexpr std::uint64_t kRealtimeMinComputationNs = 50'000;
inline constexpr std::uint64_t kRealtimeMaxComputationNs = 50'000'000;

// Kind A: the longest period accepted, one second. Longer is not an audio buffer; refused as InvalidInput.
inline constexpr std::uint64_t kRealtimeMaxPeriodNs = 1'000'000'000;

// Kind B: Scheduler workers one RealtimePool tracks (inline token/result slots; a worker index at or past
// it is refused, not joined).
inline constexpr std::uint32_t kRealtimePoolMaxWorkers = 256;

}  // namespace bolt
