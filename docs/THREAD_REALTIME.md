# Realtime threads, audio workgroups and page prefault (MM-4)

Header `bolt/thread/bolt_thread_realtime.h`, library `bolt::thread`
(`src/thread/bolt_thread_realtime.cpp`). Tests: `test_bolt_thread_realtime`.

## When to use it

Use it for a thread that must finish a fixed amount of work inside every
period, with no slack for a missed deadline: an audio render callback, its
parallel DSP helpers, a hard-deadline control loop. Do not use it for
throughput workers, query pools or anything that may block: a realtime
thread that spins or blocks starves the rest of the machine, and macOS
demotes a time-constraint thread that overruns its computation. For "run
soon, interactive" work, `ThreadQos::Latency` ([THREAD_QOS.md](THREAD_QOS.md))
is the right tool; it is a QoS class, not a realtime policy.

All calls are cold: make them once per thread at setup, never per callback.
They are `noexcept`, never allocate, and return a result; nothing falls back
silently.

## API

```cpp
// Parameters
bool realtime_params_from_audio(const RealtimeAudioSpec&, RealtimeParams*) noexcept;
bool realtime_params_valid(const RealtimeParams&) noexcept;
bool realtime_params_to_abs(const RealtimeParams&, uint32_t numer, uint32_t denom,
                            RealtimeAbsParams*) noexcept;
// Current-thread policy
RealtimeResult thread_realtime_enter_current(const RealtimeParams&) noexcept;
RealtimeResult thread_realtime_leave_current(const RealtimeResult& entered) noexcept;
bool thread_realtime_is_current() noexcept;
// macOS audio workgroups (os_workgroup_t passed as void*)
WorkgroupResult workgroup_join_current(void* workgroup, WorkgroupJoinToken*) noexcept;
WorkgroupResult workgroup_leave_current(WorkgroupJoinToken*) noexcept;
// Scheduler worker hooks (SchedulerConfig::on_worker_start/on_worker_stop)
void realtime_pool_on_worker_start(void* RealtimePool, uint32_t worker_id) noexcept;
void realtime_pool_on_worker_stop(void* RealtimePool, uint32_t worker_id) noexcept;
// Page prefault / lock
PrefaultResult memory_prefault(void* base, size_t bytes, bool lock) noexcept;
PrefaultResult arena_prefault(const Arena&, bool lock) noexcept;
uint32_t memory_unlock(void* base, size_t bytes) noexcept;
uint32_t arena_unlock(const Arena&) noexcept;
```

`RealtimeAudioSpec{frames_per_buffer, sample_rate_hz, computation_permille=500,
constraint_permille=1000}` gives period = frames / rate, computation = half the
period, constraint = the whole period (the CoreAudio IO-thread shape).
Computation is clamped to the xnu quantum bounds [50 us, 50 ms]; a buffer
whose period is shorter than 50 us, or longer than one second, is refused.
128 frames at 48 kHz: period 2 666 666 ns, computation 1 333 333 ns.

## Platforms

| Platform | Enter | Leave | Readback |
|---|---|---|---|
| macOS | `thread_policy_set(THREAD_TIME_CONSTRAINT_POLICY)` with mach_timebase units | `THREAD_STANDARD_POLICY` | `thread_policy_get`, must match what was sent |
| Linux | `SCHED_FIFO` at `fifo_priority` (default 70); period/computation unused | the saved policy and priority | `pthread_getschedparam` |
| Windows | MMCSS `AvSetMmThreadCharacteristicsW(L"Pro Audio")` + `AVRT_PRIORITY_CRITICAL` (system `avrt.lib`) | `AvRevertMmThreadCharacteristics` | thread-local flag |

Linux needs `CAP_SYS_NICE` or an `RLIMIT_RTPRIO` allowance; without it enter
returns `Failed` with `EPERM`. Windows returns `Failed` when the MMCSS service
is off. Workgroups exist on macOS 11+ only; elsewhere join/leave return
`Unsupported`, so the same caller code builds on all three.

## Audio workgroup

On macOS, get the device's workgroup from CoreAudio
(`kAudioDevicePropertyIOThreadOSWorkgroup`) and pass it as `void*`. The caller
keeps it retained until every thread has left. To put a Bolt `Scheduler`'s
workers in the workgroup (so the kernel schedules them with the device IO
thread), and optionally in realtime:

```cpp
static bolt::RealtimePool pool;          // ~35 KB: static or init-time heap
pool.workgroup = device_workgroup;
pool.enter_realtime = 1;
bolt::realtime_params_from_audio({256, 48000}, &pool.params);
bolt::SchedulerConfig cfg{};
cfg.num_workers = 2;
cfg.on_worker_start = bolt::realtime_pool_on_worker_start;
cfg.on_worker_stop  = bolt::realtime_pool_on_worker_stop;
cfg.worker_hook_ctx = &pool;
sched.init(cfg);                          // pool.joined / .realtime / .failed count outcomes
```

The hooks run on each worker thread after pinning and before its first task,
and after its final drain at shutdown. `SchedulerConfig::on_worker_start` /
`on_worker_stop` are generic: any cold per-worker setup can use them.

## Prefault and lock

A frozen arena (`set_growth_enabled(false)`) still faults on first touch of
each page. `arena_prefault(arena, lock)` write-touches every page of every
block (content is preserved) and then `mlock`/`VirtualLock`s it. A refused
lock (`RLIMIT_MEMLOCK`, working-set quota) returns `LockFailed` with the pages
still touched. Do it at setup, with no concurrent writer. `Arena` gained
read-only `block_base(i)` / `block_size(i)` for this.

## Verified

2026-12-17, macOS (Apple Silicon), Apple Clang, Release with asserts live: all
12 cases of `test_bolt_thread_realtime` pass, including a real enter/leave of
THREAD_TIME_CONSTRAINT_POLICY with exact readback, os_workgroup join/leave
on a parallel workgroup, two Scheduler workers joining a workgroup and
entering realtime, and no `operator new` from any call. The Linux and Windows
paths are compiled and run by CI; their enter/leave test skips when the host
refuses realtime.
