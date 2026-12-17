#pragma once
// bolt_thread_realtime.h: realtime (time-constraint) scheduling for the
// current thread, audio workgroup join/leave, Scheduler worker hooks that
// join a workgroup, and page prefault/lock for memory an RT thread touches.
//
// Why: ThreadQos::Latency is a QoS class (macOS USER_INTERACTIVE), not a
// realtime policy. An audio render thread needs the kernel to guarantee it
// `computation` of CPU inside every `period`, and its parallel helpers must be
// scheduled with the device's IO thread (macOS audio workgroups). MM-4.
//
// Rules: cold calls, made once per thread at setup, never per callback.
// noexcept, no exceptions, no heap. Every call reports a result; nothing falls
// back silently. Public header carries no platform SDK headers; macOS-only
// pieces return Unsupported elsewhere, so Windows and Linux always build.
//
// Platforms:
//   macOS   thread_policy_set(THREAD_TIME_CONSTRAINT_POLICY), mach_timebase
//           units; leave restores THREAD_STANDARD_POLICY. Workgroups via
//           os_workgroup_join / os_workgroup_leave (macOS 11+).
//   Linux   SCHED_FIFO at `fifo_priority` (needs CAP_SYS_NICE or an RLIMIT_RTPRIO
//           allowance; EPERM is returned as Failed). The period/computation
//           numbers are not used. Leave restores the policy saved at enter.
//   Windows MMCSS AvSetMmThreadCharacteristicsW(L"Pro Audio") plus
//           AvSetMmThreadPriority(AVRT_PRIORITY_CRITICAL); avrt is a system
//           library. Leave reverts the MMCSS handle.
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace bolt {
class Arena;

enum class RealtimeStatus : std::uint32_t { Configured, Unsupported, Failed, InvalidInput };
enum class RealtimePlatform : std::uint32_t { None, MacTimeConstraint, LinuxFifo, WindowsMmcss };

/// Kernel bounds on a macOS time-constraint computation quantum (xnu
/// min_rt_quantum / max_rt_quantum). Derivation clamps into this range.
inline constexpr std::uint64_t kRealtimeMinComputationNs = 50'000;
inline constexpr std::uint64_t kRealtimeMaxComputationNs = 50'000'000;
/// Upper bound on a period: one second. Longer is not an audio buffer.
inline constexpr std::uint64_t kRealtimeMaxPeriodNs = 1'000'000'000;
inline constexpr std::uint32_t kRealtimeDefaultFifoPriority = 70;

/// Realtime request in nanoseconds. Valid when
/// 0 < computation <= constraint <= period <= kRealtimeMaxPeriodNs and
/// computation is within [kRealtimeMinComputationNs, kRealtimeMaxComputationNs].
struct RealtimeParams {
    std::uint64_t period_ns = 0;
    std::uint64_t computation_ns = 0;
    std::uint64_t constraint_ns = 0;
    std::uint32_t preemptible = 1;     // macOS: let the kernel preempt within the constraint
    std::uint32_t fifo_priority = kRealtimeDefaultFifoPriority;  // Linux SCHED_FIFO priority
};

/// An audio buffer: period = frames / rate. computation and constraint are
/// per-mille of the period (defaults: half the period to compute, the whole
/// period as the deadline, the usual CoreAudio IO-thread shape).
struct RealtimeAudioSpec {
    std::uint32_t frames_per_buffer = 0;
    std::uint32_t sample_rate_hz = 0;
    std::uint32_t computation_permille = 500;
    std::uint32_t constraint_permille = 1000;
};

/// The same request in mach absolute-time units.
struct RealtimeAbsParams {
    std::uint32_t period = 0, computation = 0, constraint = 0;
};

struct RealtimeResult {
    RealtimeStatus status = RealtimeStatus::Unsupported;
    RealtimePlatform platform = RealtimePlatform::None;
    std::uint32_t os_error = 0;
    std::int32_t saved_policy = 0;       // Linux: policy before enter
    std::int32_t saved_priority = 0;     // Linux: priority before enter
    std::uint32_t mmcss_task_index = 0;  // Windows
    std::uint64_t mmcss_handle = 0;      // Windows: HANDLE to revert at leave
    RealtimeAbsParams requested{};       // macOS: what was sent
    RealtimeAbsParams observed{};        // macOS: immediate readback
};

/// Pure: validates p against the bounds above.
bool realtime_params_valid(const RealtimeParams& p) noexcept;
/// Pure: derive params from an audio buffer. Computation is clamped to the
/// kernel quantum bounds and constraint raised to at least computation.
/// Returns false (out untouched) on zero frames/rate, permille > 1000,
/// computation_permille > constraint_permille or a period over one second.
bool realtime_params_from_audio(const RealtimeAudioSpec& spec, RealtimeParams* out) noexcept;
/// Pure: ns to mach absolute units with timebase numer/denom
/// (abs = ns * denom / numer). False on zero timebase or 32-bit overflow.
bool realtime_params_to_abs(const RealtimeParams& p, std::uint32_t timebase_numer,
                            std::uint32_t timebase_denom, RealtimeAbsParams* out) noexcept;

/// Put the calling thread into realtime scheduling. Configured means the
/// setter succeeded and the readback matched (macOS/Linux). Keep the result:
/// thread_realtime_leave_current needs it.
RealtimeResult thread_realtime_enter_current(const RealtimeParams& p) noexcept;
/// Return the calling thread to ordinary scheduling. `entered` is the result
/// of the enter call on this same thread.
RealtimeResult thread_realtime_leave_current(const RealtimeResult& entered) noexcept;
/// Readback: is the calling thread under a realtime policy now?
bool thread_realtime_is_current() noexcept;

// ---------------------------------------------------------------------------
// macOS audio workgroups
// ---------------------------------------------------------------------------

enum class WorkgroupStatus : std::uint32_t { Joined, Left, Unsupported, Failed, InvalidInput };

/// Caller-owned storage for an os_workgroup_join_token_s plus the handle it
/// was joined with. Zero-initialise; one per joined thread.
struct WorkgroupJoinToken {
    alignas(8) unsigned char storage[64];
    void* workgroup;
    std::uint32_t joined;
    std::uint32_t pad;
};

struct WorkgroupResult {
    WorkgroupStatus status = WorkgroupStatus::Unsupported;
    std::uint32_t os_error = 0;
};

/// Join `workgroup` (an opaque os_workgroup_t, e.g. CoreAudio's
/// kAudioDevicePropertyIOThreadOSWorkgroup) from the calling thread. The
/// caller keeps the workgroup retained until the matching leave.
WorkgroupResult workgroup_join_current(void* workgroup, WorkgroupJoinToken* token) noexcept;
/// Leave the workgroup joined with `token`, on the same thread.
WorkgroupResult workgroup_leave_current(WorkgroupJoinToken* token) noexcept;

// ---------------------------------------------------------------------------
// Scheduler worker hooks: a pool whose workers join a workgroup and/or enter
// realtime scheduling. Wire it with
//   cfg.on_worker_start = bolt::realtime_pool_on_worker_start;
//   cfg.on_worker_stop  = bolt::realtime_pool_on_worker_stop;
//   cfg.worker_hook_ctx = &pool;
// The pool must outlive Scheduler::shutdown(). Each worker writes only its own
// slot; the counters are the only shared state.
// ---------------------------------------------------------------------------

inline constexpr std::uint32_t kRealtimePoolMaxWorkers = 256;

struct RealtimePool {
    void* workgroup = nullptr;            // nullptr: do not join
    std::uint32_t enter_realtime = 0;     // 1: enter `params` on each worker
    RealtimeParams params{};
    WorkgroupJoinToken tokens[kRealtimePoolMaxWorkers]{};
    RealtimeResult entered[kRealtimePoolMaxWorkers]{};
    alignas(64) std::atomic<std::uint32_t> joined{0};
    alignas(64) std::atomic<std::uint32_t> realtime{0};
    alignas(64) std::atomic<std::uint32_t> failed{0};
};

void realtime_pool_on_worker_start(void* pool, std::uint32_t worker_id) noexcept;
void realtime_pool_on_worker_stop(void* pool, std::uint32_t worker_id) noexcept;

// ---------------------------------------------------------------------------
// Prefault / lock pages so the first RT access does not page-fault.
// ---------------------------------------------------------------------------

enum class PrefaultStatus : std::uint32_t { Touched, Locked, LockFailed, InvalidInput };

struct PrefaultResult {
    PrefaultStatus status = PrefaultStatus::InvalidInput;
    std::uint32_t os_error = 0;
    std::uint64_t pages_touched = 0;
    std::uint64_t bytes_locked = 0;
};

/// Write-touch every page of [base, base+bytes) (content is preserved: each
/// touched byte is read and written back), then mlock/VirtualLock it when
/// `lock` is set. A refused lock (RLIMIT_MEMLOCK, working-set quota) returns
/// LockFailed with the pages still touched. Not concurrent with writers.
PrefaultResult memory_prefault(void* base, std::size_t bytes, bool lock) noexcept;
/// memory_prefault over every block the arena holds. Freeze the arena first
/// (set_growth_enabled(false)) so no new untouched block appears later.
PrefaultResult arena_prefault(const Arena& arena, bool lock) noexcept;
/// Undo the lock taken by memory_prefault / arena_prefault (pages stay
/// resident until the OS reclaims them). Returns 0 or the OS error.
std::uint32_t memory_unlock(void* base, std::size_t bytes) noexcept;
std::uint32_t arena_unlock(const Arena& arena) noexcept;
} // namespace bolt
