// bolt_thread_realtime.cpp: platform halves of bolt_thread_realtime.h.
// Cold per-thread setup; see the header for the contract. No heap anywhere.
#include "bolt/thread/bolt_thread_realtime.h"
#include "bolt/bolt_arena.h"
#include <cassert>
#include <cerrno>
#include <cstring>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <avrt.h>
#elif defined(__APPLE__)
#include <AvailabilityMacros.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <os/workgroup.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#else
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace bolt {

bool realtime_params_valid(const RealtimeParams& p) noexcept {
    const bool ordered = p.computation_ns > 0 && p.computation_ns <= p.constraint_ns &&
                         p.constraint_ns <= p.period_ns;
    const bool bounded = p.period_ns <= kRealtimeMaxPeriodNs &&
                         p.computation_ns >= kRealtimeMinComputationNs &&
                         p.computation_ns <= kRealtimeMaxComputationNs;
    return ordered && bounded && p.preemptible <= 1u;
}

bool realtime_params_from_audio(const RealtimeAudioSpec& spec, RealtimeParams* out) noexcept {
    assert(out != nullptr);
    if (out == nullptr || spec.frames_per_buffer == 0 || spec.sample_rate_hz == 0) return false;
    if (spec.constraint_permille > 1000u || spec.computation_permille == 0) return false;
    if (spec.computation_permille > spec.constraint_permille) return false;
    // frames < 2^32 and 1e9 < 2^30, so the product fits in 64 bits.
    const std::uint64_t period =
        static_cast<std::uint64_t>(spec.frames_per_buffer) * 1'000'000'000ull / spec.sample_rate_hz;
    if (period == 0 || period > kRealtimeMaxPeriodNs) return false;
    std::uint64_t computation = period * spec.computation_permille / 1000u;
    std::uint64_t constraint = period * spec.constraint_permille / 1000u;
    computation = computation < kRealtimeMinComputationNs ? kRealtimeMinComputationNs : computation;
    computation = computation > kRealtimeMaxComputationNs ? kRealtimeMaxComputationNs : computation;
    constraint = constraint < computation ? computation : constraint;
    if (constraint > period) return false;   // buffer shorter than the minimum quantum
    RealtimeParams p{};
    p.period_ns = period;
    p.computation_ns = computation;
    p.constraint_ns = constraint;
    assert(realtime_params_valid(p));
    *out = p;
    return true;
}

namespace {
bool ns_to_abs(std::uint64_t ns, std::uint32_t numer, std::uint32_t denom, std::uint32_t* out) noexcept {
    // ns <= 1e9 and denom < 2^32: the product fits in 64 bits.
    const std::uint64_t v = ns * denom / numer;
    if (v > 0xFFFFFFFFull) return false;
    *out = static_cast<std::uint32_t>(v);
    return true;
}
} // namespace

bool realtime_params_to_abs(const RealtimeParams& p, std::uint32_t timebase_numer,
                            std::uint32_t timebase_denom, RealtimeAbsParams* out) noexcept {
    assert(out != nullptr);
    if (out == nullptr || timebase_numer == 0 || timebase_denom == 0) return false;
    if (!realtime_params_valid(p)) return false;
    RealtimeAbsParams a{};
    const bool ok = ns_to_abs(p.period_ns, timebase_numer, timebase_denom, &a.period) &&
                    ns_to_abs(p.computation_ns, timebase_numer, timebase_denom, &a.computation) &&
                    ns_to_abs(p.constraint_ns, timebase_numer, timebase_denom, &a.constraint);
    if (!ok) return false;
    assert(a.computation <= a.constraint && a.constraint <= a.period);
    *out = a;
    return true;
}

// ---------------------------------------------------------------------------
// Realtime policy
// ---------------------------------------------------------------------------
namespace {
#if defined(__APPLE__)
bool mac_read_tc(thread_time_constraint_policy_data_t* out) noexcept {
    mach_msg_type_number_t count = THREAD_TIME_CONSTRAINT_POLICY_COUNT;
    boolean_t get_default = FALSE;
    const kern_return_t kr = thread_policy_get(pthread_mach_thread_np(pthread_self()),
        THREAD_TIME_CONSTRAINT_POLICY, reinterpret_cast<thread_policy_t>(out), &count, &get_default);
    return kr == KERN_SUCCESS && get_default == FALSE;
}

RealtimeResult mac_enter(const RealtimeParams& p) noexcept {
    RealtimeResult r{};
    r.platform = RealtimePlatform::MacTimeConstraint;
    r.status = RealtimeStatus::InvalidInput;
    mach_timebase_info_data_t tb{};
    if (mach_timebase_info(&tb) != KERN_SUCCESS) { r.status = RealtimeStatus::Failed; return r; }
    if (!realtime_params_to_abs(p, tb.numer, tb.denom, &r.requested)) return r;
    thread_time_constraint_policy_data_t policy{};
    policy.period = r.requested.period;
    policy.computation = r.requested.computation;
    policy.constraint = r.requested.constraint;
    policy.preemptible = p.preemptible != 0 ? TRUE : FALSE;
    r.status = RealtimeStatus::Failed;
    const kern_return_t kr = thread_policy_set(pthread_mach_thread_np(pthread_self()),
        THREAD_TIME_CONSTRAINT_POLICY, reinterpret_cast<thread_policy_t>(&policy),
        THREAD_TIME_CONSTRAINT_POLICY_COUNT);
    if (kr != KERN_SUCCESS) { r.os_error = static_cast<std::uint32_t>(kr); return r; }
    thread_time_constraint_policy_data_t seen{};
    if (!mac_read_tc(&seen)) return r;
    r.observed = RealtimeAbsParams{seen.period, seen.computation, seen.constraint};
    const bool match = seen.period == policy.period && seen.computation == policy.computation &&
                       seen.constraint == policy.constraint;
    r.status = match ? RealtimeStatus::Configured : RealtimeStatus::Failed;
    return r;
}

RealtimeResult mac_leave() noexcept {
    RealtimeResult r{};
    r.platform = RealtimePlatform::MacTimeConstraint;
    thread_standard_policy_data_t standard{};
    const kern_return_t kr = thread_policy_set(pthread_mach_thread_np(pthread_self()),
        THREAD_STANDARD_POLICY, reinterpret_cast<thread_policy_t>(&standard),
        THREAD_STANDARD_POLICY_COUNT);
    r.os_error = static_cast<std::uint32_t>(kr);
    thread_time_constraint_policy_data_t seen{};
    r.status = (kr == KERN_SUCCESS && !mac_read_tc(&seen)) ? RealtimeStatus::Configured
                                                           : RealtimeStatus::Failed;
    return r;
}
#elif defined(_WIN32)
thread_local bool tl_mmcss_active = false;

RealtimeResult win_enter(const RealtimeParams& p) noexcept {
    RealtimeResult r{};
    r.platform = RealtimePlatform::WindowsMmcss;
    if (!realtime_params_valid(p)) { r.status = RealtimeStatus::InvalidInput; return r; }
    r.status = RealtimeStatus::Failed;
    DWORD task_index = 0;
    const HANDLE h = AvSetMmThreadCharacteristicsW(L"Pro Audio", &task_index);
    if (h == nullptr) { r.os_error = GetLastError(); return r; }
    r.mmcss_handle = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(h));
    r.mmcss_task_index = task_index;
    if (!AvSetMmThreadPriority(h, AVRT_PRIORITY_CRITICAL)) {
        r.os_error = GetLastError();
        (void)AvRevertMmThreadCharacteristics(h);
        r.mmcss_handle = 0;
        return r;
    }
    tl_mmcss_active = true;
    r.status = RealtimeStatus::Configured;
    return r;
}

RealtimeResult win_leave(const RealtimeResult& entered) noexcept {
    RealtimeResult r{};
    r.platform = RealtimePlatform::WindowsMmcss;
    if (entered.mmcss_handle == 0) { r.status = RealtimeStatus::InvalidInput; return r; }
    const HANDLE h = reinterpret_cast<HANDLE>(static_cast<std::uintptr_t>(entered.mmcss_handle));
    if (!AvRevertMmThreadCharacteristics(h)) {
        r.os_error = GetLastError();
        r.status = RealtimeStatus::Failed;
        return r;
    }
    tl_mmcss_active = false;
    r.status = RealtimeStatus::Configured;
    return r;
}
#elif defined(__linux__)
RealtimeResult linux_enter(const RealtimeParams& p) noexcept {
    RealtimeResult r{};
    r.platform = RealtimePlatform::LinuxFifo;
    const int lo = sched_get_priority_min(SCHED_FIFO);
    const int hi = sched_get_priority_max(SCHED_FIFO);
    const int prio = static_cast<int>(p.fifo_priority);
    if (!realtime_params_valid(p) || prio < lo || prio > hi) {
        r.status = RealtimeStatus::InvalidInput;
        return r;
    }
    r.status = RealtimeStatus::Failed;
    int old_policy = 0;
    sched_param old{};
    int err = pthread_getschedparam(pthread_self(), &old_policy, &old);
    if (err != 0) { r.os_error = static_cast<std::uint32_t>(err); return r; }
    r.saved_policy = old_policy;
    r.saved_priority = old.sched_priority;
    sched_param want{};
    want.sched_priority = prio;
    err = pthread_setschedparam(pthread_self(), SCHED_FIFO, &want);
    if (err != 0) { r.os_error = static_cast<std::uint32_t>(err); return r; }
    int seen_policy = 0;
    sched_param seen{};
    err = pthread_getschedparam(pthread_self(), &seen_policy, &seen);
    if (err != 0) { r.os_error = static_cast<std::uint32_t>(err); return r; }
    const bool match = seen_policy == SCHED_FIFO && seen.sched_priority == prio;
    r.status = match ? RealtimeStatus::Configured : RealtimeStatus::Failed;
    return r;
}

RealtimeResult linux_leave(const RealtimeResult& entered) noexcept {
    RealtimeResult r{};
    r.platform = RealtimePlatform::LinuxFifo;
    sched_param back{};
    back.sched_priority = entered.saved_priority;
    const int err = pthread_setschedparam(pthread_self(), entered.saved_policy, &back);
    r.os_error = static_cast<std::uint32_t>(err);
    r.status = err == 0 ? RealtimeStatus::Configured : RealtimeStatus::Failed;
    return r;
}
#endif
} // namespace

RealtimeResult thread_realtime_enter_current(const RealtimeParams& p) noexcept {
#if defined(__APPLE__)
    const RealtimeResult r = mac_enter(p);
#elif defined(_WIN32)
    const RealtimeResult r = win_enter(p);
#elif defined(__linux__)
    const RealtimeResult r = linux_enter(p);
#else
    RealtimeResult r{};
    r.status = realtime_params_valid(p) ? RealtimeStatus::Unsupported : RealtimeStatus::InvalidInput;
#endif
    assert(r.status != RealtimeStatus::Configured || realtime_params_valid(p));
    return r;
}

RealtimeResult thread_realtime_leave_current(const RealtimeResult& entered) noexcept {
    if (entered.status != RealtimeStatus::Configured) {
        RealtimeResult r{};
        r.platform = entered.platform;
        r.status = RealtimeStatus::InvalidInput;
        return r;
    }
#if defined(__APPLE__)
    return mac_leave();
#elif defined(_WIN32)
    return win_leave(entered);
#elif defined(__linux__)
    return linux_leave(entered);
#else
    return RealtimeResult{};
#endif
}

bool thread_realtime_is_current() noexcept {
#if defined(__APPLE__)
    thread_time_constraint_policy_data_t seen{};
    return mac_read_tc(&seen);
#elif defined(_WIN32)
    return tl_mmcss_active;
#elif defined(__linux__)
    int policy = 0;
    sched_param sp{};
    if (pthread_getschedparam(pthread_self(), &policy, &sp) != 0) return false;
    return policy == SCHED_FIFO || policy == SCHED_RR;
#else
    return false;
#endif
}

// ---------------------------------------------------------------------------
// Workgroups (macOS 11+)
// ---------------------------------------------------------------------------
#if defined(__APPLE__)
static_assert(sizeof(os_workgroup_join_token_s) <= sizeof(WorkgroupJoinToken{}.storage));
static_assert(alignof(os_workgroup_join_token_s) <= 8);
#endif

WorkgroupResult workgroup_join_current(void* workgroup, WorkgroupJoinToken* token) noexcept {
    WorkgroupResult r{};
    if (workgroup == nullptr || token == nullptr || token->joined != 0) {
        r.status = WorkgroupStatus::InvalidInput;
        return r;
    }
#if defined(__APPLE__)
    if (__builtin_available(macOS 11.0, *)) {
        std::memset(token->storage, 0, sizeof(token->storage));
        auto* t = reinterpret_cast<os_workgroup_join_token_t>(token->storage);
        const int err = os_workgroup_join(static_cast<os_workgroup_t>(workgroup), t);
        if (err != 0) {
            r.status = WorkgroupStatus::Failed;
            r.os_error = static_cast<std::uint32_t>(err);
            return r;
        }
        token->workgroup = workgroup;
        token->joined = 1;
        r.status = WorkgroupStatus::Joined;
    }
#endif
    assert(r.status == WorkgroupStatus::Joined || r.status == WorkgroupStatus::Unsupported);
    return r;
}

WorkgroupResult workgroup_leave_current(WorkgroupJoinToken* token) noexcept {
    WorkgroupResult r{};
    if (token == nullptr || token->joined == 0 || token->workgroup == nullptr) {
        r.status = WorkgroupStatus::InvalidInput;
        return r;
    }
#if defined(__APPLE__)
    if (__builtin_available(macOS 11.0, *)) {
        auto* t = reinterpret_cast<os_workgroup_join_token_t>(token->storage);
        os_workgroup_leave(static_cast<os_workgroup_t>(token->workgroup), t);
        token->joined = 0;
        token->workgroup = nullptr;
        r.status = WorkgroupStatus::Left;
    }
#endif
    assert(r.status == WorkgroupStatus::Left || r.status == WorkgroupStatus::Unsupported);
    return r;
}

// ---------------------------------------------------------------------------
// Scheduler worker hooks
// ---------------------------------------------------------------------------
void realtime_pool_on_worker_start(void* ctx, std::uint32_t worker_id) noexcept {
    auto* pool = static_cast<RealtimePool*>(ctx);
    assert(pool != nullptr);
    if (pool == nullptr) return;
    if (worker_id >= kRealtimePoolMaxWorkers) {
        pool->failed.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (pool->workgroup != nullptr) {
        const WorkgroupResult w = workgroup_join_current(pool->workgroup, &pool->tokens[worker_id]);
        auto& counter = w.status == WorkgroupStatus::Joined ? pool->joined : pool->failed;
        counter.fetch_add(1, std::memory_order_relaxed);
    }
    if (pool->enter_realtime != 0) {
        pool->entered[worker_id] = thread_realtime_enter_current(pool->params);
        const bool ok = pool->entered[worker_id].status == RealtimeStatus::Configured;
        (ok ? pool->realtime : pool->failed).fetch_add(1, std::memory_order_relaxed);
    }
}

void realtime_pool_on_worker_stop(void* ctx, std::uint32_t worker_id) noexcept {
    auto* pool = static_cast<RealtimePool*>(ctx);
    assert(pool != nullptr);
    if (pool == nullptr || worker_id >= kRealtimePoolMaxWorkers) return;
    if (pool->entered[worker_id].status == RealtimeStatus::Configured) {
        (void)thread_realtime_leave_current(pool->entered[worker_id]);
        pool->entered[worker_id] = RealtimeResult{};
    }
    if (pool->tokens[worker_id].joined != 0) {
        (void)workgroup_leave_current(&pool->tokens[worker_id]);
    }
}

// ---------------------------------------------------------------------------
// Prefault / lock
// ---------------------------------------------------------------------------
namespace {
std::size_t page_bytes() noexcept {
#if defined(_WIN32)
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    return si.dwPageSize;
#else
    const long v = sysconf(_SC_PAGESIZE);
    return v > 0 ? static_cast<std::size_t>(v) : 4096u;
#endif
}

std::uint32_t lock_range(void* base, std::size_t bytes) noexcept {
#if defined(_WIN32)
    return VirtualLock(base, bytes) ? 0u : static_cast<std::uint32_t>(GetLastError());
#else
    return mlock(base, bytes) == 0 ? 0u : static_cast<std::uint32_t>(errno);
#endif
}
} // namespace

PrefaultResult memory_prefault(void* base, std::size_t bytes, bool lock) noexcept {
    PrefaultResult r{};
    if (base == nullptr || bytes == 0) return r;
    const std::size_t page = page_bytes();
    assert(page > 0 && (page & (page - 1)) == 0);
    volatile unsigned char* p = static_cast<volatile unsigned char*>(base);
    const auto addr = reinterpret_cast<std::uintptr_t>(base);
    // The first byte, then the first byte of every later page in range.
    std::size_t off = 0;
    while (off < bytes) {
        p[off] = p[off];
        ++r.pages_touched;
        off = ((addr + off) / page + 1) * page - addr;
    }
    r.status = PrefaultStatus::Touched;
    if (!lock) return r;
    r.os_error = lock_range(base, bytes);
    r.status = r.os_error == 0 ? PrefaultStatus::Locked : PrefaultStatus::LockFailed;
    r.bytes_locked = r.os_error == 0 ? bytes : 0;
    return r;
}

std::uint32_t memory_unlock(void* base, std::size_t bytes) noexcept {
    assert(base != nullptr || bytes == 0);
    if (base == nullptr || bytes == 0) return 0;
#if defined(_WIN32)
    return VirtualUnlock(base, bytes) ? 0u : static_cast<std::uint32_t>(GetLastError());
#else
    return munlock(base, bytes) == 0 ? 0u : static_cast<std::uint32_t>(errno);
#endif
}

std::uint32_t arena_unlock(const Arena& arena) noexcept {
    std::uint32_t first_error = 0;
    const std::uint32_t n = arena.num_blocks();
    assert(n <= kArenaMaxBlocks);
    for (std::uint32_t i = 0; i < n; ++i) {
        const std::uint32_t e = memory_unlock(arena.block_base(i), arena.block_size(i));
        first_error = first_error == 0 ? e : first_error;
    }
    return first_error;
}

PrefaultResult arena_prefault(const Arena& arena, bool lock) noexcept {
    PrefaultResult total{};
    total.status = PrefaultStatus::InvalidInput;
    const std::uint32_t n = arena.num_blocks();
    assert(n <= kArenaMaxBlocks);
    for (std::uint32_t i = 0; i < n; ++i) {
        const PrefaultResult b = memory_prefault(arena.block_base(i), arena.block_size(i), lock);
        if (b.status == PrefaultStatus::InvalidInput) continue;
        total.pages_touched += b.pages_touched;
        total.bytes_locked += b.bytes_locked;
        const bool first_fail = b.status == PrefaultStatus::LockFailed &&
                                total.status != PrefaultStatus::LockFailed;
        if (first_fail) total.os_error = b.os_error;
        if (total.status != PrefaultStatus::LockFailed) total.status = b.status;
    }
    return total;
}
} // namespace bolt
