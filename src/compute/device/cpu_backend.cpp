// cpu_backend.cpp — the CPU backend of the bolt::compute device layer
// (MAXX-106). Buffers are 64-byte aligned host allocations; a submit runs
// the recorded ops in order, each split into fixed morsels on the
// Scheduler when it has two or more workers, inline otherwise.

#include "bolt/compute/cpu_backend.h"

#include <cassert>
#include <cstdio>
#include <cstring>

#include "bolt/bolt_scheduler.h"

namespace bolt {
namespace compute {

namespace {

constexpr size_t kCpuBufAlign = 64;

float* f32_at(const BufArg& arg) noexcept {
    assert(arg.buf != nullptr && arg.buf->host != nullptr);
    return static_cast<float*>(arg.buf->host) + arg.offset;
}

// One op's morsel body: [start, end) elements of `op`.
void run_range(const OpRecord* op, uint64_t start, uint64_t end) noexcept {
    assert(start <= end && end <= op->n);
    const uint64_t len = end - start;
    switch (op->kind) {
        case OpKind::Fill:
            cpu_fill_f32(f32_at(op->bufs[0]) + start, len, op->f[0]);
            break;
        case OpKind::Axpy:
            cpu_axpy_f32(op->f[0], f32_at(op->bufs[0]) + start, f32_at(op->bufs[1]) + start, len);
            break;
        case OpKind::Add:
            cpu_add_f32(f32_at(op->bufs[0]) + start, f32_at(op->bufs[1]) + start,
                        f32_at(op->bufs[2]) + start, len);
            break;
        case OpKind::Mul:
            cpu_mul_f32(f32_at(op->bufs[0]) + start, f32_at(op->bufs[1]) + start,
                        f32_at(op->bufs[2]) + start, len);
            break;
        default:
            assert(false && "cpu backend: op without a kernel reached run_range");
            break;
    }
}

void range_task(void* user_data, uint32_t start, uint32_t end, uint32_t) noexcept {
    run_range(static_cast<const OpRecord*>(user_data), start, end);
}

// Elementwise op: split into fixed morsels of kDeviceCpuGrainElems. The
// split never changes a result (no reductions), only who computes it.
DevStatus run_elementwise(DeviceCtx* ctx, void*, const OpRecord* op) noexcept {
    assert(op != nullptr && op->n > 0);
    Scheduler* sched = ctx->scheduler;
    const bool parallel = sched != nullptr && sched->num_workers > 1 &&
                          op->n >= 2ull * kDeviceCpuGrainElems;
    if (!parallel) {
        run_range(op, 0, op->n);
        return DevStatus::Ok;
    }
    // n <= kDeviceMaxOpElems (2^31), checked at record time.
    assert(op->n <= UINT32_MAX);
    sched->submit_range(&range_task, const_cast<OpRecord*>(op), static_cast<uint32_t>(op->n),
                        kDeviceCpuGrainElems);
    sched->wait_all();
    return DevStatus::Ok;
}

DevStatus cpu_buf_alloc(DeviceCtx* ctx, uint64_t bytes, BufMode mode, Buf* out) noexcept {
    void* p = bolt_aligned_alloc(kCpuBufAlign, static_cast<size_t>(bytes));
    if (p == nullptr) return device_fail(ctx, DevStatus::OutOfMemory, "cpu buf_alloc: no memory");
    out->device = Device::CPU;
    out->mode = mode;
    out->flags = kBufOwned;
    out->host = p;
    out->handle = p;
    out->bytes = bytes;
    return DevStatus::Ok;
}

DevStatus cpu_buf_wrap(DeviceCtx*, void* host, uint64_t bytes, Buf* out) noexcept {
    out->device = Device::CPU;
    out->mode = BufMode::Shared;
    out->flags = kBufWrapped;
    out->host = host;
    out->handle = host;
    out->bytes = bytes;
    return DevStatus::Ok;
}

void cpu_buf_free(DeviceCtx*, Buf* buf) noexcept {
    assert(buf != nullptr);
    if ((buf->flags & kBufOwned) != 0) bolt_aligned_free(buf->host);
}

DevStatus cpu_buf_write(DeviceCtx*, const Buf* dst, uint64_t offset, const void* src,
                        uint64_t bytes) noexcept {
    std::memcpy(static_cast<uint8_t*>(dst->host) + offset, src, static_cast<size_t>(bytes));
    return DevStatus::Ok;
}

DevStatus cpu_buf_read(DeviceCtx*, const Buf* src, uint64_t offset, void* dst,
                       uint64_t bytes) noexcept {
    std::memcpy(dst, static_cast<const uint8_t*>(src->host) + offset, static_cast<size_t>(bytes));
    return DevStatus::Ok;
}

// The CPU runs the whole stream at submit; wait has nothing left to do.
DevStatus cpu_stream_submit(DeviceCtx* ctx, Stream* s) noexcept {
    assert(s->count <= kDeviceMaxStreamOps);
    for (uint32_t i = 0; i < s->count; ++i) {
        const OpRecord* op = &s->ops[i];
        const DevStatus st = ctx->ops.op[static_cast<uint32_t>(op->kind)](ctx, nullptr, op);
        if (st != DevStatus::Ok) return st;
    }
    return DevStatus::Ok;
}

DevStatus cpu_stream_wait(DeviceCtx*, Stream*) noexcept { return DevStatus::Ok; }

void cpu_close(DeviceCtx*) noexcept {}

}  // namespace

DevStatus cpu_backend_open(const DeviceOpenOptions* options, DeviceCtx* ctx) noexcept {
    assert(options != nullptr && ctx != nullptr);
    ctx->device = Device::CPU;
    ctx->scheduler = options->scheduler;
    std::snprintf(ctx->caps.name, sizeof(ctx->caps.name), "CPU (%u workers)",
                  ctx->scheduler != nullptr ? ctx->scheduler->num_workers : 1u);
    ctx->caps.unified_memory = true;
    ctx->caps.host_visible_device_local = true;
    ctx->caps.wrap_host = true;
    ctx->ops.buf_alloc = &cpu_buf_alloc;
    ctx->ops.buf_wrap_host = &cpu_buf_wrap;
    ctx->ops.buf_free = &cpu_buf_free;
    ctx->ops.buf_write = &cpu_buf_write;
    ctx->ops.buf_read = &cpu_buf_read;
    ctx->ops.stream_submit = &cpu_stream_submit;
    ctx->ops.stream_wait = &cpu_stream_wait;
    ctx->ops.close = &cpu_close;
    ctx->ops.op[static_cast<uint32_t>(OpKind::Fill)] = &run_elementwise;
    ctx->ops.op[static_cast<uint32_t>(OpKind::Axpy)] = &run_elementwise;
    ctx->ops.op[static_cast<uint32_t>(OpKind::Add)] = &run_elementwise;
    ctx->ops.op[static_cast<uint32_t>(OpKind::Mul)] = &run_elementwise;
    cpu_nn_register(&ctx->ops);
    return DevStatus::Ok;
}

}  // namespace compute
}  // namespace bolt
