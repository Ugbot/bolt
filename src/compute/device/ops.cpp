// ops.cpp — stream_record() and the op recorders of bolt/compute/ops.h
// (MAXX-106). Validation lives here, once, so every backend sees only
// records that are in bounds, on its device and supported.

#include "bolt/compute/ops.h"

#include <cassert>

#include "bolt/compute/nn_ops.h"

namespace bolt {
namespace compute {

namespace {

uint64_t dtype_bytes(DType dtype) noexcept {
    switch (dtype) {
        case DType::F32: return 4;
        case DType::F16: return 2;
        case DType::BF16: return 2;
        case DType::Int8: return 1;
        case DType::Int4: return 1;  // packed types: callers count bytes
        case DType::Int2: return 1;
    }
    return 0;
}

DevStatus check_arg(DeviceCtx* ctx, const OpRecord* op, uint32_t index) noexcept {
    const BufArg& arg = op->bufs[index];
    const Buf* buf = arg.buf;
    // An optional NN argument that was not given (nn_record_prepare refuses a
    // missing required one).
    if (buf == nullptr && op_is_nn(op->kind)) return DevStatus::Ok;
    const uint64_t n = arg.elems != 0u ? arg.elems : op->n;
    if (buf == nullptr || buf->flags == 0 || buf->handle == nullptr) {
        return device_fail(ctx, DevStatus::InvalidArg, "op %u: buffer %u is null or freed",
                           static_cast<unsigned>(op->kind), index);
    }
    if (buf->device != ctx->device) {
        return device_fail(ctx, DevStatus::InvalidArg, "op %u: buffer %u is on another device",
                           static_cast<unsigned>(op->kind), index);
    }
    const uint64_t esize = dtype_bytes(arg.dtype);
    if (esize == 0u) return device_fail(ctx, DevStatus::InvalidArg, "stream_record: bad buffer dtype");
    const uint64_t elems = buf->bytes / esize;
    if (arg.offset > elems || n > elems - arg.offset || arg.offset + n > kDeviceMaxElemEnd) {
        return device_fail(ctx, DevStatus::InvalidArg, "op %u: buffer %u range is out of bounds",
                           static_cast<unsigned>(op->kind), index);
    }
    // The device binds this range; refuse it when the binding would pass the
    // device's limit rather than let the GPU read short (device.h, "Binding
    // limits"). n <= 2^31 and esize <= 4, so the product cannot overflow.
    const uint64_t limit = ctx->caps.max_binding_bytes;
    if (limit != 0 && n * esize > limit) {
        return device_fail(ctx, DevStatus::Unsupported,
                           "op %u: buffer %u range of %llu bytes is over this device's binding limit (%llu)",
                           static_cast<unsigned>(op->kind), index,
                           static_cast<unsigned long long>(n * esize),
                           static_cast<unsigned long long>(limit));
    }
    return DevStatus::Ok;
}

// Two ranges of the same buffer either coincide or do not overlap.
bool overlaps_partially(const BufArg& a, const BufArg& b, uint64_t n) noexcept {
    if (a.buf->handle != b.buf->handle) return false;
    if (a.offset == b.offset) return false;
    return a.offset < b.offset + n && b.offset < a.offset + n;
}

bool overlaps(const BufArg& a, const BufArg& b, uint64_t n) noexcept {
    if (a.buf->handle != b.buf->handle) return false;
    return a.offset < b.offset + n && b.offset < a.offset + n;
}

// A recorder's own refusal: writes ctx->error under the busy flag.
DevStatus refuse(Stream* s, const char* why) noexcept {
    if (s == nullptr || s->ctx == nullptr) return DevStatus::InvalidArg;
    if (!device_enter(s->ctx)) return DevStatus::BadState;
    const DevStatus st = device_fail(s->ctx, DevStatus::InvalidArg, "%s", why);
    device_leave(s->ctx);
    return st;
}

DevStatus record_held(Stream* stream, const OpRecord* op) noexcept;

}  // namespace

DevStatus stream_record(Stream* stream, const OpRecord* op) noexcept {
    if (stream == nullptr || op == nullptr || stream->ctx == nullptr) return DevStatus::InvalidArg;
    if (!device_enter(stream->ctx)) return DevStatus::BadState;
    const DevStatus st = record_held(stream, op);
    device_leave(stream->ctx);
    return st;
}

namespace {

DevStatus record_held(Stream* stream, const OpRecord* record) noexcept {
    OpRecord prepared = *record;
    OpRecord* op = &prepared;
    DeviceCtx* ctx = stream->ctx;
    assert(ctx->open);
    if (stream->state != StreamState::Recording) {
        return device_fail(ctx, DevStatus::BadState, "stream_record: stream is not recording");
    }
    const uint32_t kind = static_cast<uint32_t>(op->kind);
    if (kind == 0 || kind >= kOpKindCount || op->nbufs > kDeviceMaxOpBufs) {
        return device_fail(ctx, DevStatus::InvalidArg, "stream_record: bad op kind or buffer count");
    }
    if (ctx->ops.op[kind] == nullptr) {
        return device_fail(ctx, DevStatus::Unsupported, "stream_record: op %u has no kernel on this device",
                           kind);
    }
    if (op_is_nn(op->kind)) {
        const DevStatus st = nn_record_prepare(ctx, op);
        if (st != DevStatus::Ok) return st;
    } else {
        // The basic ops are f32 and touch n elements of every buffer.
        for (uint32_t i = 0; i < op->nbufs; ++i) {
            op->bufs[i].elems = 0;
            if (op->bufs[i].dtype != op->dtype) return device_fail(ctx, DevStatus::InvalidArg, "stream_record: buffer dtype");
        }
    }
    if (op->n == 0 || op->n > kDeviceMaxOpElems || dtype_bytes(op->dtype) == 0) {
        return device_fail(ctx, DevStatus::InvalidArg, "stream_record: n must be in 1..2^31");
    }
    for (uint32_t i = 0; i < op->nbufs; ++i) {
        const DevStatus st = check_arg(ctx, op, i);
        if (st != DevStatus::Ok) return st;
    }
    if (stream->count >= kDeviceMaxStreamOps) {
        return device_fail(ctx, DevStatus::StreamFull, "stream_record: %u ops recorded; submit first",
                           kDeviceMaxStreamOps);
    }
    stream->ops[stream->count] = *op;
    stream->count++;
    assert(stream->count <= kDeviceMaxStreamOps);
    return DevStatus::Ok;
}

}  // namespace

DevStatus op_fill_f32(Stream* s, const Buf* y, uint64_t y_off, uint64_t n, float value) noexcept {
    OpRecord op;
    op.kind = OpKind::Fill;
    op.n = n;
    op.nbufs = 1;
    op.bufs[0] = BufArg{y, y_off};
    op.f[0] = value;
    return stream_record(s, &op);
}

DevStatus op_axpy_f32(Stream* s, float a, const Buf* x, uint64_t x_off, const Buf* y,
                      uint64_t y_off, uint64_t n) noexcept {
    OpRecord op;
    op.kind = OpKind::Axpy;
    op.n = n;
    op.nbufs = 2;
    op.bufs[0] = BufArg{x, x_off};
    op.bufs[1] = BufArg{y, y_off};
    op.f[0] = a;
    if (x != nullptr && y != nullptr && x->handle != nullptr && overlaps(op.bufs[0], op.bufs[1], n)) {
        return refuse(s, "op_axpy_f32: x and y overlap");
    }
    return stream_record(s, &op);
}

namespace {

DevStatus record_binary(Stream* s, OpKind kind, const Buf* a, uint64_t a_off, const Buf* b,
                        uint64_t b_off, const Buf* out, uint64_t out_off, uint64_t n) noexcept {
    OpRecord op;
    op.kind = kind;
    op.n = n;
    op.nbufs = 3;
    op.bufs[0] = BufArg{a, a_off};
    op.bufs[1] = BufArg{b, b_off};
    op.bufs[2] = BufArg{out, out_off};
    const bool bufs_ok = a != nullptr && b != nullptr && out != nullptr && out->handle != nullptr;
    if (bufs_ok && (overlaps_partially(op.bufs[2], op.bufs[0], n) ||
                    overlaps_partially(op.bufs[2], op.bufs[1], n))) {
        return refuse(s, "binary op: out partially overlaps an input");
    }
    return stream_record(s, &op);
}

}  // namespace

DevStatus op_add_f32(Stream* s, const Buf* a, uint64_t a_off, const Buf* b, uint64_t b_off,
                     const Buf* out, uint64_t out_off, uint64_t n) noexcept {
    return record_binary(s, OpKind::Add, a, a_off, b, b_off, out, out_off, n);
}

DevStatus op_mul_f32(Stream* s, const Buf* a, uint64_t a_off, const Buf* b, uint64_t b_off,
                     const Buf* out, uint64_t out_off, uint64_t n) noexcept {
    return record_binary(s, OpKind::Mul, a, a_off, b, b_off, out, out_off, n);
}

}  // namespace compute
}  // namespace bolt
