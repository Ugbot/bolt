// bolt/compute/device.h — the bolt::compute device layer (MAXX-106): one
// POD + free-function API over the CPU, Metal and Vulkan backends.
//
// Shape (same pattern as bolt_compute.h, no virtuals): a DeviceCtx holds the
// device id, its caps and a DeviceOps table of function pointers that the
// backend fills once at device_open(). Every call after that is one
// indirect call through the table.
//
//   DeviceCtx ctx;
//   if (device_open(Device::Metal, nullptr, &ctx) != DevStatus::Ok) ...
//   Buf x, y;  buf_alloc(&ctx, bytes, BufMode::Shared, &x);  ...
//   Stream* s = nullptr;  stream_create(&ctx, &s);
//   op_axpy_f32(s, 2.0f, &x, 0, &y, 0, n);         // record (ops.h)
//   stream_submit(s);  stream_wait(s);              // run, then sync
//   stream_reset(s);                                // record the next batch
//
// Backends are optional and probed at run time. device_probe() lists every
// backend with whether it was compiled in (BOLT_WITH_METAL /
// BOLT_WITH_VULKAN) and whether a device is present. Nothing falls back
// silently: opening an absent backend fails with NotCompiled/Unavailable,
// and recording an op the backend has no kernel for fails with Unsupported
// at record time. The caller picks the device; the layer never does.
//
// Buffers: Buf is a POD handle {device, mode, host ptr if mappable, opaque
// backend handles, bytes}. BufMode::Shared is CPU-visible and the device
// reads it directly (CPU memory; MTLStorageModeShared on Metal; a
// HOST_VISIBLE|HOST_COHERENT allocation on Vulkan, which is device-local
// too on UMA parts). BufMode::DeviceLocal may not be CPU-visible; buf_write
// and buf_read then copy through the context's staging buffer.
// buf_wrap_host() wraps caller memory (e.g. memory-mapped weights) without
// a copy where the backend can (CPU always; Metal when the pointer is
// page-aligned). Vulkan reports Unsupported, because zero-copy import needs
// VK_EXT_external_memory_host, which MoltenVK and many drivers lack; the
// caller allocates and copies instead, knowingly.
//
// Streams: a Stream is a bounded list of recorded ops (kDeviceMaxStreamOps).
// stream_submit() hands the whole list to the device in recording order:
//   CPU     runs the ops in order during submit (on the Scheduler given at
//           open, or inline with none / one worker); stream_wait returns.
//   Metal   encodes them into one MTLCommandBuffer with one serial compute
//           encoder, then commits; stream_wait waits on that buffer.
//   Vulkan  records one VkCommandBuffer, a compute->compute barrier between
//           dispatches, then submits with one fence; stream_wait waits on it.
// Ops in a stream see the results of earlier ops in the same stream. The
// host may touch Shared buffers only while no submitted stream uses them
// (after stream_wait). Every Buf an op names must outlive the stream_wait
// for that op: records hold the Buf pointer, not a copy.
//
// Determinism contract:
//   - Same device + same build + same inputs = same bits, at any CPU worker
//     count: kernels use a fixed reduction order and a fixed tile order,
//     never atomics in a reduction, never a result that depends on
//     threadgroup, subgroup or worker count (GPU kernels loop grid-stride).
//   - Metal kernels compile with MTLMathModeSafe (fastMathEnabled=NO before
//     macOS 15); Vulkan kernels never use subgroup ops.
//   - Across devices only a tolerance is promised, op by op (ops.h says
//     which ops are exactly rounded and therefore equal everywhere).
//   - Denormal inputs may be flushed to zero on GPUs; results are only
//     compared for normal-range data.
//   - Anything that caches device results keys on (device, precision).
//
// Error handling: every call returns a DevStatus. The backend writes a
// one-line reason into ctx->error (the last failure wins). A stream whose
// submit fails, or whose wait fails for a reason other than Timeout, is left
// in StreamState::Failed until reset.
//
// Timeouts (MAXX-112): stream_wait waits at most ctx->wait_timeout_ns
// (DeviceOpenOptions::wait_timeout_ns, device_set_wait_timeout). On Timeout
// the work is still running on the device, so the stream stays Submitted:
// it cannot be recorded into or resubmitted until a later stream_wait or
// stream_reset sees it finish. stream_reset never moves an in-flight stream
// back to Recording; it waits, and on Timeout returns Timeout with the
// stream still Submitted. stream_destroy waits too and, if the device still
// has not finished, keeps the stream's device objects, and every buffer freed
// after that, until device_close, which waits for the device (Vulkan; Metal's
// command buffers hold on to their own). Staging copies (buf_write / buf_read on
// DeviceLocal buffers) follow the same rule: a timed-out copy is waited out
// before the staging buffer is touched again.
//
// Threads (MAXX-112): a DeviceCtx, its buffers and its streams are used
// from one thread at a time. Different threads may take turns (hand the
// context over with the usual happens-before), but two calls on one
// context must never overlap: backends share one queue, one staging buffer
// and ctx->error across all streams. The layer checks this with an atomic
// busy flag on every call that touches the context: an overlapping call is
// refused with BadState (ctx->error is left alone, since the other thread
// owns it) and does nothing. buf_free, stream_destroy and device_close
// cannot report a status: on overlap they assert, and in release builds
// return without freeing (a leak, never a use-after-free). Callers that
// share a device across threads serialise around it or open one context per
// thread.
//
// Binding limits (MAXX-112): a GPU binds each op's buffer arguments as
// sub-ranges covering only the elements the op touches. The bytes one op
// may address in one buffer are capped by caps.max_binding_bytes (Vulkan:
// maxStorageBufferRange less the offset alignment; 128 MiB is the spec
// minimum, 4 GiB on MoltenVK). An op over the cap is refused at record time
// with Unsupported, never truncated. Buffers themselves may be larger (one
// weight blob), as long as each op's range fits.
//
// The existing bolt_compute.h GEMV table and the bolt::vulkan entry points
// are unchanged; this layer sits beside them and reuses bolt::vulkan's
// Context for the Vulkan instance, device, queue and allocations.

#pragma once

#include <atomic>
#include <cstdint>

#include "bolt/bolt_tensor.h"
#include "bolt/compute/device_limits.h"

namespace bolt {
struct Scheduler;
}

namespace bolt {
namespace compute {

enum class DevStatus : uint8_t {
    Ok = 0,
    NotCompiled = 1,   // backend not built into this binary
    Unavailable = 2,   // built, but no usable device / driver at run time
    InvalidArg = 3,    // bad pointer, size, offset, device mismatch, bounds
    OutOfMemory = 4,
    StreamFull = 5,    // kDeviceMaxStreamOps reached; submit and reset
    Unsupported = 6,   // the backend has no kernel / path for this request
    BadState = 7,      // e.g. recording into a submitted stream
    BackendError = 8,  // driver or API failure; see DeviceCtx::error
    Timeout = 9,       // kDeviceWaitTimeoutNs passed
};

const char* dev_status_name(DevStatus status) noexcept;

enum class BufMode : uint8_t {
    Shared = 0,       // CPU-visible; Buf::host is set
    DeviceLocal = 1,  // may be GPU-only; Buf::host may be null
};

inline constexpr uint8_t kBufOwned = 1u;    // freed by buf_free
inline constexpr uint8_t kBufWrapped = 2u;  // caller memory; buf_free drops the handle only

struct Buf {
    Device device = Device::CPU;
    BufMode mode = BufMode::Shared;
    uint8_t flags = 0;
    void* host = nullptr;    // CPU pointer when mappable, else null
    void* handle = nullptr;  // MTLBuffer / VkBuffer; CPU: same as host
    void* aux = nullptr;     // VkDeviceMemory; unused elsewhere
    uint64_t bytes = 0;
};

struct DeviceCaps {
    char name[kDeviceNameBytes] = {};
    uint64_t memory_bytes = 0;      // recommended working set / largest heap
    uint32_t max_group_threads = 0; // 0 on CPU
    bool unified_memory = false;    // CPU and device share physical memory
    bool host_visible_device_local = false;  // Shared buffers are device-local too
    bool wrap_host = false;         // buf_wrap_host works (with its alignment rules)
    bool fp16 = false;              // native half arithmetic in kernels
    // Most bytes one op may address in one buffer argument; 0 = no limit
    // beyond the buffer (CPU, Metal). See "Binding limits" above.
    uint64_t max_binding_bytes = 0;
};

// One recorded op. OpKind values are append-only: new ops take the next
// numbers and add a recorder (ops.h, nn_ops.h) plus a table entry per backend
// that implements them. Fill..Mul exist on every backend; the NN ops
// (nn_ops.h) on the CPU, Vulkan, and Metal from Apple family 7 on.
enum class OpKind : uint16_t {
    None = 0,
    Fill = 1,  // y[i] = value
    Axpy = 2,  // y[i] = fma(a, x[i], y[i])
    Add = 3,   // out[i] = a[i] + b[i]
    Mul = 4,   // out[i] = a[i] * b[i]
    // ---- NN ops, nn_ops.h ----
    Gemm = 5,
    Conv2d = 6,
    ConvTranspose2d = 7,
    GroupNorm = 8,
    LayerNorm = 9,
    Gelu = 10,
    Sigmoid = 11,
    Tanh = 12,
    Glu = 13,
    Scale = 14,
    ScaleRows = 15,
    ScaleCols = 16,
    AddRows = 17,
    Softmax = 18,
    Attention = 19,
    Copy = 20,
    Permute = 21,
    AddCols = 22,
    Count = 23,
};
inline constexpr uint32_t kOpKindCount = static_cast<uint32_t>(OpKind::Count);

struct BufArg {
    const Buf* buf = nullptr;
    uint64_t offset = 0;       // in elements of `dtype`
    DType dtype = DType::F32;
    // Elements the op spans from `offset`; 0 = OpRecord::n. stream_record
    // fills it for the NN ops, so a backend can bind exactly that range.
    uint64_t elems = 0;
};

struct OpRecord {
    OpKind kind = OpKind::None;
    DType dtype = DType::F32;
    uint8_t nbufs = 0;
    uint64_t n = 0;  // elements (elementwise) or the op's own work count
    BufArg bufs[kDeviceMaxOpBufs] = {};
    int64_t i[kDeviceMaxOpInts] = {};  // NN ops: the op's shape struct (nn_ops.h)
    float f[kDeviceMaxOpFloats] = {};
};

enum class StreamState : uint8_t {
    Recording = 0,
    Submitted = 1,
    Done = 2,
    Failed = 3,
};

struct DeviceCtx;
struct Stream;

// Runs (CPU) or encodes (GPU) one record. `encoder` is backend-private: null
// on CPU, the compute command encoder on Metal, the stream's recording state
// on Vulkan.
using OpFn = DevStatus (*)(DeviceCtx* ctx, void* encoder, const OpRecord* op) noexcept;

struct DeviceOps {
    DevStatus (*buf_alloc)(DeviceCtx*, uint64_t bytes, BufMode mode, Buf* out) noexcept = nullptr;
    DevStatus (*buf_wrap_host)(DeviceCtx*, void* host, uint64_t bytes, Buf* out) noexcept = nullptr;
    void (*buf_free)(DeviceCtx*, Buf* buf) noexcept = nullptr;
    DevStatus (*buf_write)(DeviceCtx*, const Buf* dst, uint64_t offset, const void* src,
                           uint64_t bytes) noexcept = nullptr;
    DevStatus (*buf_read)(DeviceCtx*, const Buf* src, uint64_t offset, void* dst,
                          uint64_t bytes) noexcept = nullptr;
    DevStatus (*stream_init)(DeviceCtx*, Stream*) noexcept = nullptr;
    void (*stream_release)(DeviceCtx*, Stream*) noexcept = nullptr;
    DevStatus (*stream_submit)(DeviceCtx*, Stream*) noexcept = nullptr;
    DevStatus (*stream_wait)(DeviceCtx*, Stream*) noexcept = nullptr;
    void (*close)(DeviceCtx*) noexcept = nullptr;
    // Scratch floats a valid NN record needs on this device; null = none.
    uint64_t (*scratch_floats)(const DeviceCtx*, const OpRecord*) noexcept = nullptr;
    OpFn op[kOpKindCount] = {};  // null = this backend has no such kernel
};

struct DeviceOpenOptions {
    // Optional. The CPU backend runs ops on it; a GPU backend only keeps it in
    // DeviceCtx::scheduler for the caller's host-side work (e.g. an STFT).
    Scheduler* scheduler = nullptr;
    bool prefer_low_power = false;   // Metal: pick a low-power GPU when several exist
    // Longest stream_wait / staging wait before Timeout; 0 = kDeviceWaitTimeoutNs.
    uint64_t wait_timeout_ns = 0;
    // Lowers caps.max_binding_bytes to this when non-zero and smaller than
    // the device's own limit (to hold a stream to a stricter driver's rule).
    uint64_t max_binding_bytes = 0;
};

struct DeviceCtx {
    Device device = Device::CPU;
    bool open = false;
    DeviceCaps caps;
    DeviceOps ops;
    Scheduler* scheduler = nullptr;
    uint64_t wait_timeout_ns = kDeviceWaitTimeoutNs;
    void* impl = nullptr;  // backend state
    char error[kDeviceErrorBytes] = {};
    // Non-zero while a call is using the context (see "Threads" above).
    alignas(64) std::atomic<uint32_t> busy{0};
};

struct Stream {
    DeviceCtx* ctx = nullptr;
    StreamState state = StreamState::Recording;
    uint32_t count = 0;
    void* impl = nullptr;  // backend state (command buffer, fence, ...)
    OpRecord ops[kDeviceMaxStreamOps];
};

struct DeviceInfo {
    Device device = Device::CPU;
    bool compiled = false;
    bool available = false;
    char name[kDeviceNameBytes] = {};
};

// ---- discovery -------------------------------------------------------------

// True when this binary carries a device-layer backend for `device`.
bool device_compiled(Device device) noexcept;

// Fills up to `cap` entries (CPU, Metal, Vulkan, CUDA, ROCm) and returns the
// count. Probing a GPU creates and drops a device/instance: call it at
// startup, not per op.
uint32_t device_probe(DeviceInfo* out, uint32_t cap) noexcept;

// ---- context ---------------------------------------------------------------

// Opens `device` into `*ctx` (which must not be open). `options` may be
// null. On failure `*ctx` stays closed and ctx->error says why.
DevStatus device_open(Device device, const DeviceOpenOptions* options, DeviceCtx* ctx) noexcept;

// Closes an open context; a closed one is left as is. Every Buf and Stream
// made from it must be freed first.
void device_close(DeviceCtx* ctx) noexcept;

// Sets the stream_wait / staging timeout of an open context (0 = the default).
DevStatus device_set_wait_timeout(DeviceCtx* ctx, uint64_t ns) noexcept;

// True when `ctx`'s backend has a kernel for `kind`.
bool device_supports(const DeviceCtx* ctx, OpKind kind) noexcept;

// ---- buffers ---------------------------------------------------------------

DevStatus buf_alloc(DeviceCtx* ctx, uint64_t bytes, BufMode mode, Buf* out) noexcept;
DevStatus buf_wrap_host(DeviceCtx* ctx, void* host, uint64_t bytes, Buf* out) noexcept;
void buf_free(DeviceCtx* ctx, Buf* buf) noexcept;  // zeroes *buf
DevStatus buf_write(DeviceCtx* ctx, const Buf* dst, uint64_t offset, const void* src,
                    uint64_t bytes) noexcept;
DevStatus buf_read(DeviceCtx* ctx, const Buf* src, uint64_t offset, void* dst,
                   uint64_t bytes) noexcept;

// ---- streams ---------------------------------------------------------------

// Allocates a stream (once, at startup) and its backend resources.
DevStatus stream_create(DeviceCtx* ctx, Stream** out) noexcept;
void stream_destroy(Stream* stream) noexcept;  // waits for a submitted stream first

// Appends one validated record. ops.h wraps this per op; new ops use it.
DevStatus stream_record(Stream* stream, const OpRecord* op) noexcept;

DevStatus stream_submit(Stream* stream) noexcept;
// Timeout leaves the stream Submitted (still in flight); see "Timeouts".
DevStatus stream_wait(Stream* stream) noexcept;
// Back to Recording with no ops. Waits first if the stream is in flight (or
// failed); if that wait fails the stream keeps its state and the status is
// returned.
DevStatus stream_reset(Stream* stream) noexcept;

// ---- backend helpers (used by the backends, not by callers) ----------------

// Writes a formatted reason into ctx->error and returns `status`.
DevStatus device_fail(DeviceCtx* ctx, DevStatus status, const char* fmt, ...) noexcept;

// Takes the context's busy flag; false when another call holds it.
bool device_enter(DeviceCtx* ctx) noexcept;
void device_leave(DeviceCtx* ctx) noexcept;

// Backend contract for DeviceOps::stream_wait: returns Ok at once when the
// stream has nothing in flight (never submitted, or already waited); on
// Timeout the stream stays in flight; on any other failure the backend
// either still tracks it as in flight (a later wait retries) or knows the
// device dropped it (device lost).

}  // namespace compute
}  // namespace bolt
