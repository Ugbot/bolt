// device.cpp — the bolt::compute device layer front end (MAXX-106):
// discovery, open/close, buffer and stream calls, record validation.
// Backends live in cpu_backend.cpp, ../metal/bolt_metal.mm and
// ../vulkan/bolt_vk_backend.cpp; see bolt/compute/device.h for the contract.

#include "bolt/compute/device.h"

#include <atomic>
#include <cassert>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <new>

#include "bolt/bolt_port.h"
#include "bolt/compute/cpu_backend.h"
#include "bolt/compute/ops.h"

#ifndef BOLT_WITH_METAL
#define BOLT_WITH_METAL 0
#endif
#ifndef BOLT_WITH_VULKAN
#define BOLT_WITH_VULKAN 0
#endif

#if BOLT_WITH_METAL
#include "bolt/compute/metal_backend.h"
#endif
#if BOLT_WITH_VULKAN
#include "bolt/compute/vulkan_backend.h"
#endif

namespace bolt {
namespace compute {

const char* dev_status_name(DevStatus status) noexcept {
    switch (status) {
        case DevStatus::Ok: return "Ok";
        case DevStatus::NotCompiled: return "NotCompiled";
        case DevStatus::Unavailable: return "Unavailable";
        case DevStatus::InvalidArg: return "InvalidArg";
        case DevStatus::OutOfMemory: return "OutOfMemory";
        case DevStatus::StreamFull: return "StreamFull";
        case DevStatus::Unsupported: return "Unsupported";
        case DevStatus::BadState: return "BadState";
        case DevStatus::BackendError: return "BackendError";
        case DevStatus::Timeout: return "Timeout";
    }
    return "Unknown";
}

DevStatus device_fail(DeviceCtx* ctx, DevStatus status, const char* fmt, ...) noexcept {
    assert(fmt != nullptr);
    assert(status != DevStatus::Ok);
    if (ctx == nullptr) return status;
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(ctx->error, sizeof(ctx->error), fmt, args);
    va_end(args);
    return status;
}

bool device_enter(DeviceCtx* ctx) noexcept {
    assert(ctx != nullptr);
    uint32_t idle = 0;
    return ctx->busy.compare_exchange_strong(idle, 1u, std::memory_order_acquire,
                                             std::memory_order_relaxed);
}

void device_leave(DeviceCtx* ctx) noexcept {
    assert(ctx != nullptr);
    assert(ctx->busy.load(std::memory_order_relaxed) == 1u);
    ctx->busy.store(0u, std::memory_order_release);
}

namespace {

// Holds the context's busy flag for one front-end call (zero allocation,
// like ArenaGuard). `held` is false when another thread is inside a call.
struct CtxUse {
    DeviceCtx* ctx;
    bool held;
    explicit CtxUse(DeviceCtx* c) noexcept : ctx(c), held(device_enter(c)) {}
    ~CtxUse() noexcept {
        if (held) device_leave(ctx);
    }
    CtxUse(const CtxUse&) = delete;
    CtxUse& operator=(const CtxUse&) = delete;
};

const char* device_label(Device device) noexcept {
    switch (device) {
        case Device::CPU: return "CPU";
        case Device::Vulkan: return "Vulkan";
        case Device::CUDA: return "CUDA";
        case Device::ROCm: return "ROCm";
        case Device::Metal: return "Metal";
    }
    return "Unknown";
}

void copy_name(char* dst, const char* src) noexcept {
    assert(dst != nullptr);
    std::snprintf(dst, kDeviceNameBytes, "%s", src != nullptr ? src : "");
}

bool open_ctx(const DeviceCtx* ctx) noexcept { return ctx != nullptr && ctx->open; }

}  // namespace

bool device_compiled(Device device) noexcept {
    switch (device) {
        case Device::CPU: return true;
        case Device::Metal: return BOLT_WITH_METAL != 0;
        case Device::Vulkan: return BOLT_WITH_VULKAN != 0;
        case Device::CUDA: return false;
        case Device::ROCm: return false;
    }
    return false;
}

uint32_t device_probe(DeviceInfo* out, uint32_t cap) noexcept {
    assert(out != nullptr || cap == 0);
    const Device order[] = {Device::CPU, Device::Metal, Device::Vulkan, Device::CUDA, Device::ROCm};
    uint32_t count = 0;
    for (Device d : order) {
        if (count >= cap || count >= kDeviceMaxProbe) break;
        DeviceInfo info;
        info.device = d;
        info.compiled = device_compiled(d);
        copy_name(info.name, device_label(d));
        if (d == Device::CPU) info.available = true;
#if BOLT_WITH_METAL
        if (d == Device::Metal) info.available = metal_backend_probe(info.name, kDeviceNameBytes);
#endif
#if BOLT_WITH_VULKAN
        if (d == Device::Vulkan) info.available = vulkan_backend_probe(info.name, kDeviceNameBytes);
#endif
        out[count++] = info;
    }
    assert(count <= cap);
    return count;
}

DevStatus device_open(Device device, const DeviceOpenOptions* options, DeviceCtx* ctx) noexcept {
    if (ctx == nullptr) return DevStatus::InvalidArg;
    if (ctx->open) return device_fail(ctx, DevStatus::BadState, "device_open: context already open");
    const DeviceOpenOptions defaults;
    const DeviceOpenOptions* opts = options != nullptr ? options : &defaults;
    CtxUse use(ctx);
    if (!use.held) return DevStatus::BadState;
    // Field by field: the busy flag is an atomic and is not reassigned.
    ctx->device = device;
    ctx->open = false;
    ctx->caps = DeviceCaps{};
    ctx->ops = DeviceOps{};
    ctx->scheduler = nullptr;
    ctx->wait_timeout_ns = opts->wait_timeout_ns != 0 ? opts->wait_timeout_ns : kDeviceWaitTimeoutNs;
    ctx->impl = nullptr;
    ctx->error[0] = '\0';
    DevStatus st = DevStatus::NotCompiled;
    switch (device) {
        case Device::CPU: st = cpu_backend_open(opts, ctx); break;
#if BOLT_WITH_METAL
        case Device::Metal: st = metal_backend_open(opts, ctx); break;
#endif
#if BOLT_WITH_VULKAN
        case Device::Vulkan: st = vulkan_backend_open(opts, ctx); break;
#endif
        default:
            st = device_fail(ctx, DevStatus::NotCompiled,
                             "device_open: no device-layer backend for %s in this build",
                             device_label(device));
            break;
    }
    if (st != DevStatus::Ok) {
        ctx->open = false;
        return st;
    }
    assert(ctx->ops.buf_alloc != nullptr && ctx->ops.stream_submit != nullptr);
    const uint64_t cap = opts->max_binding_bytes;
    if (cap != 0 && (ctx->caps.max_binding_bytes == 0 || cap < ctx->caps.max_binding_bytes)) {
        ctx->caps.max_binding_bytes = cap;
    }
    ctx->open = true;
    return DevStatus::Ok;
}

void device_close(DeviceCtx* ctx) noexcept {
    if (!open_ctx(ctx)) return;
    CtxUse use(ctx);
    assert(use.held && "device_close: context in use on another thread");
    if (!use.held) return;
    assert(ctx->ops.close != nullptr);
    ctx->ops.close(ctx);
    ctx->open = false;
    ctx->impl = nullptr;
}

DevStatus device_set_wait_timeout(DeviceCtx* ctx, uint64_t ns) noexcept {
    if (!open_ctx(ctx)) return DevStatus::InvalidArg;
    CtxUse use(ctx);
    if (!use.held) return DevStatus::BadState;
    ctx->wait_timeout_ns = ns != 0 ? ns : kDeviceWaitTimeoutNs;
    return DevStatus::Ok;
}

bool device_supports(const DeviceCtx* ctx, OpKind kind) noexcept {
    const uint32_t k = static_cast<uint32_t>(kind);
    if (!open_ctx(ctx) || k == 0 || k >= kOpKindCount) return false;
    return ctx->ops.op[k] != nullptr;
}

// ---- buffers ---------------------------------------------------------------

DevStatus buf_alloc(DeviceCtx* ctx, uint64_t bytes, BufMode mode, Buf* out) noexcept {
    if (!open_ctx(ctx) || out == nullptr) return DevStatus::InvalidArg;
    *out = Buf{};
    CtxUse use(ctx);
    if (!use.held) return DevStatus::BadState;
    if (bytes == 0 || bytes > kDeviceMaxBufBytes) {
        return device_fail(ctx, DevStatus::InvalidArg, "buf_alloc: %llu bytes is outside 1..%llu",
                           static_cast<unsigned long long>(bytes),
                           static_cast<unsigned long long>(kDeviceMaxBufBytes));
    }
    const DevStatus st = ctx->ops.buf_alloc(ctx, bytes, mode, out);
    assert(st != DevStatus::Ok || out->bytes == bytes);
    assert(st != DevStatus::Ok || mode != BufMode::Shared || out->host != nullptr);
    return st;
}

DevStatus buf_wrap_host(DeviceCtx* ctx, void* host, uint64_t bytes, Buf* out) noexcept {
    if (!open_ctx(ctx) || out == nullptr) return DevStatus::InvalidArg;
    *out = Buf{};
    CtxUse use(ctx);
    if (!use.held) return DevStatus::BadState;
    if (host == nullptr || bytes == 0 || bytes > kDeviceMaxBufBytes) {
        return device_fail(ctx, DevStatus::InvalidArg, "buf_wrap_host: null pointer or bad size");
    }
    if (ctx->ops.buf_wrap_host == nullptr) {
        return device_fail(ctx, DevStatus::Unsupported, "buf_wrap_host: not supported on %s",
                           device_label(ctx->device));
    }
    return ctx->ops.buf_wrap_host(ctx, host, bytes, out);
}

void buf_free(DeviceCtx* ctx, Buf* buf) noexcept {
    if (buf == nullptr || buf->flags == 0) return;
    assert(open_ctx(ctx));
    assert(buf->device == ctx->device);
    CtxUse use(ctx);
    assert(use.held && "buf_free: context in use on another thread");
    if (!use.held) return;
    ctx->ops.buf_free(ctx, buf);
    *buf = Buf{};
}

namespace {

DevStatus check_range(DeviceCtx* ctx, const Buf* buf, uint64_t offset, const void* host,
                      uint64_t bytes, const char* what) noexcept {
    if (buf == nullptr || host == nullptr || buf->flags == 0) {
        return device_fail(ctx, DevStatus::InvalidArg, "%s: null or freed buffer", what);
    }
    if (buf->device != ctx->device) {
        return device_fail(ctx, DevStatus::InvalidArg, "%s: buffer belongs to %s, context is %s",
                           what, device_label(buf->device), device_label(ctx->device));
    }
    if (offset > buf->bytes || bytes > buf->bytes - offset) {
        return device_fail(ctx, DevStatus::InvalidArg, "%s: range past the end of the buffer", what);
    }
    return DevStatus::Ok;
}

}  // namespace

DevStatus buf_write(DeviceCtx* ctx, const Buf* dst, uint64_t offset, const void* src,
                    uint64_t bytes) noexcept {
    if (!open_ctx(ctx)) return DevStatus::InvalidArg;
    CtxUse use(ctx);
    if (!use.held) return DevStatus::BadState;
    const DevStatus st = check_range(ctx, dst, offset, src, bytes, "buf_write");
    if (st != DevStatus::Ok || bytes == 0) return st;
    return ctx->ops.buf_write(ctx, dst, offset, src, bytes);
}

DevStatus buf_read(DeviceCtx* ctx, const Buf* src, uint64_t offset, void* dst,
                   uint64_t bytes) noexcept {
    if (!open_ctx(ctx)) return DevStatus::InvalidArg;
    CtxUse use(ctx);
    if (!use.held) return DevStatus::BadState;
    const DevStatus st = check_range(ctx, src, offset, dst, bytes, "buf_read");
    if (st != DevStatus::Ok || bytes == 0) return st;
    return ctx->ops.buf_read(ctx, src, offset, dst, bytes);
}

// ---- streams ---------------------------------------------------------------

DevStatus stream_create(DeviceCtx* ctx, Stream** out) noexcept {
    if (!open_ctx(ctx) || out == nullptr) return DevStatus::InvalidArg;
    *out = nullptr;
    CtxUse use(ctx);
    if (!use.held) return DevStatus::BadState;
    void* mem = bolt_aligned_alloc(alignof(Stream) < 64 ? 64 : alignof(Stream), sizeof(Stream));
    if (mem == nullptr) return device_fail(ctx, DevStatus::OutOfMemory, "stream_create: no memory");
    Stream* s = new (mem) Stream();
    s->ctx = ctx;
    const DevStatus st = ctx->ops.stream_init != nullptr ? ctx->ops.stream_init(ctx, s) : DevStatus::Ok;
    if (st != DevStatus::Ok) {
        s->~Stream();
        bolt_aligned_free(mem);
        return st;
    }
    assert(s->state == StreamState::Recording && s->count == 0);
    *out = s;
    return DevStatus::Ok;
}

namespace {

// The backend wait, with the state rules of device.h ("Timeouts"): Ok ->
// Done; Timeout -> still Submitted; anything else -> Failed. The caller
// holds the busy flag.
DevStatus wait_held(Stream* stream) noexcept {
    DeviceCtx* ctx = stream->ctx;
    assert(stream->state == StreamState::Submitted || stream->state == StreamState::Failed);
    const DevStatus st = ctx->ops.stream_wait(ctx, stream);
    if (st == DevStatus::Ok) {
        stream->state = StreamState::Done;
    } else if (st != DevStatus::Timeout) {
        stream->state = StreamState::Failed;
    }
    assert(st != DevStatus::Timeout || stream->state != StreamState::Done);
    return st;
}

}  // namespace

void stream_destroy(Stream* stream) noexcept {
    if (stream == nullptr) return;
    DeviceCtx* ctx = stream->ctx;
    assert(open_ctx(ctx));
    CtxUse use(ctx);
    assert(use.held && "stream_destroy: context in use on another thread");
    if (!use.held) return;
    if (stream->state == StreamState::Submitted) (void)wait_held(stream);
    // The backend release waits again for anything still in flight and leaks
    // its device objects rather than freeing them under the device.
    if (ctx->ops.stream_release != nullptr) ctx->ops.stream_release(ctx, stream);
    stream->~Stream();
    bolt_aligned_free(stream);
}

DevStatus stream_submit(Stream* stream) noexcept {
    if (stream == nullptr || !open_ctx(stream->ctx)) return DevStatus::InvalidArg;
    DeviceCtx* ctx = stream->ctx;
    CtxUse use(ctx);
    if (!use.held) return DevStatus::BadState;
    if (stream->state != StreamState::Recording) {
        return device_fail(ctx, DevStatus::BadState, "stream_submit: stream is not recording");
    }
    assert(stream->count <= kDeviceMaxStreamOps);
    const DevStatus st = ctx->ops.stream_submit(ctx, stream);
    stream->state = st == DevStatus::Ok ? StreamState::Submitted : StreamState::Failed;
    return st;
}

DevStatus stream_wait(Stream* stream) noexcept {
    if (stream == nullptr || !open_ctx(stream->ctx)) return DevStatus::InvalidArg;
    DeviceCtx* ctx = stream->ctx;
    CtxUse use(ctx);
    if (!use.held) return DevStatus::BadState;
    if (stream->state == StreamState::Done) return DevStatus::Ok;
    if (stream->state != StreamState::Submitted) {
        return device_fail(ctx, DevStatus::BadState, "stream_wait: stream was not submitted");
    }
    return wait_held(stream);
}

DevStatus stream_reset(Stream* stream) noexcept {
    if (stream == nullptr || !open_ctx(stream->ctx)) return DevStatus::InvalidArg;
    CtxUse use(stream->ctx);
    if (!use.held) return DevStatus::BadState;
    // A Failed stream may still have work on the device (a wait that failed
    // for a reason other than Timeout); the backend wait returns Ok at once
    // when nothing is in flight.
    if (stream->state == StreamState::Submitted || stream->state == StreamState::Failed) {
        const DevStatus st = wait_held(stream);
        if (st != DevStatus::Ok) return st;
    }
    stream->state = StreamState::Recording;
    stream->count = 0;
    return DevStatus::Ok;
}

}  // namespace compute
}  // namespace bolt
