// bolt_metal.mm — the Metal backend of the bolt::compute device layer
// (MAXX-106 layer, MAXX-108 groundwork). See bolt/compute/metal_backend.h.
//
// Objective-C++ with ARC. Metal objects cross into the POD structs as
// retained void* (CFBridgingRetain) and come back out with
// CFBridgingRelease, so ownership stays explicit: whoever holds the void*
// owns one reference. metal-cpp is not used (Bolt takes no external code).

#include "bolt/compute/metal_backend.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dispatch/dispatch.h>
#include <unistd.h>

#include <cassert>
#include <cstdio>
#include <cstring>
#include <new>

#include "bolt/bolt_port.h"
#include "bolt/metal_kernels/device_basic_msl.h"

namespace bolt {
namespace compute {

namespace {

// Kernel ids; the pipeline cache is indexed by these.
enum MetalKernel : uint32_t {
    kMkFill = 0,
    kMkAxpy = 1,
    kMkAdd = 2,
    kMkMul = 3,
    kMkCount = 4,
};
static_assert(kMkCount <= kDeviceMaxKernels, "Metal kernel table");

const char* const kMetalKernelNames[kMkCount] = {
    "bolt_dev_fill_f32",
    "bolt_dev_axpy_f32",
    "bolt_dev_add_f32",
    "bolt_dev_mul_f32",
};

// Mirrors BoltDevParams in device_basic.metal.
struct MetalParams {
    uint32_t n;
    uint32_t off0;
    uint32_t off1;
    uint32_t off2;
    float a;
    uint32_t pad[3];
};
static_assert(sizeof(MetalParams) == 32, "MetalParams layout");
static_assert(sizeof(MetalParams) <= kDeviceMaxParamBytes, "MetalParams size");

constexpr uint32_t kMetalParamsIndex = 4;

struct MetalImpl {
    void* device = nullptr;   // id<MTLDevice>
    void* queue = nullptr;    // id<MTLCommandQueue>
    void* staging = nullptr;  // id<MTLBuffer>, shared, kDeviceStagingBytes
    void* pipelines[kDeviceMaxKernels] = {};  // id<MTLComputePipelineState>
    uint32_t group_threads[kDeviceMaxKernels] = {};
};

struct MetalStream {
    void* cb = nullptr;         // id<MTLCommandBuffer> in flight, or null
    void* semaphore = nullptr;  // dispatch_semaphore_t, signalled on completion
};

MetalImpl* impl_of(DeviceCtx* ctx) noexcept {
    assert(ctx != nullptr && ctx->impl != nullptr);
    return static_cast<MetalImpl*>(ctx->impl);
}

id<MTLDevice> device_of(DeviceCtx* ctx) noexcept { return (__bridge id<MTLDevice>)impl_of(ctx)->device; }

void release_ref(void** ref) noexcept {
    if (*ref != nullptr) CFRelease(*ref);
    *ref = nullptr;
}

id<MTLDevice> pick_device(bool prefer_low_power) noexcept {
    id<MTLDevice> fallback = MTLCreateSystemDefaultDevice();
    if (!prefer_low_power) return fallback;
#if TARGET_OS_OSX
    NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
    for (id<MTLDevice> d in all) {
        if (d.isLowPower) return d;
    }
#endif
    return fallback;
}

MTLCompileOptions* safe_compile_options() noexcept {
    MTLCompileOptions* opts = [MTLCompileOptions new];
#if defined(__MAC_15_0) || defined(__IPHONE_18_0)
    if (@available(macOS 15.0, iOS 18.0, *)) {
        opts.mathMode = MTLMathModeSafe;
        return opts;
    }
#endif
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    return opts;
}

DevStatus build_pipelines(DeviceCtx* ctx, MetalImpl* impl) noexcept {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)impl->device;
    NSError* err = nil;
    NSString* src = [NSString stringWithUTF8String:kDeviceBasicMsl];
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:safe_compile_options() error:&err];
    if (lib == nil) {
        return device_fail(ctx, DevStatus::BackendError, "metal: kernel compile failed: %s",
                           err != nil ? err.localizedDescription.UTF8String : "?");
    }
    for (uint32_t k = 0; k < kMkCount; ++k) {
        id<MTLFunction> fn = [lib newFunctionWithName:@(kMetalKernelNames[k])];
        if (fn == nil) {
            return device_fail(ctx, DevStatus::BackendError, "metal: no function %s", kMetalKernelNames[k]);
        }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (pso == nil) {
            return device_fail(ctx, DevStatus::BackendError, "metal: pipeline %s failed: %s",
                               kMetalKernelNames[k], err != nil ? err.localizedDescription.UTF8String : "?");
        }
        const NSUInteger max_threads = pso.maxTotalThreadsPerThreadgroup;
        impl->group_threads[k] = max_threads < kDeviceGroupThreads ? static_cast<uint32_t>(max_threads)
                                                                   : kDeviceGroupThreads;
        impl->pipelines[k] = (void*)CFBridgingRetain(pso);
    }
    return DevStatus::Ok;
}

uint32_t kernel_for(OpKind kind) noexcept {
    switch (kind) {
        case OpKind::Fill: return kMkFill;
        case OpKind::Axpy: return kMkAxpy;
        case OpKind::Add: return kMkAdd;
        case OpKind::Mul: return kMkMul;
        default: return kMkCount;
    }
}

// Encodes one elementwise record into the stream's compute encoder.
DevStatus metal_encode_elementwise(DeviceCtx* ctx, void* encoder, const OpRecord* op) noexcept {
    assert(encoder != nullptr && op != nullptr);
    const uint32_t k = kernel_for(op->kind);
    assert(k < kMkCount);
    MetalImpl* impl = impl_of(ctx);
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)impl->pipelines[k]];
    MetalParams p{};
    p.n = static_cast<uint32_t>(op->n);
    uint32_t* offs[3] = {&p.off0, &p.off1, &p.off2};
    for (uint32_t i = 0; i < op->nbufs && i < 3; ++i) {
        [enc setBuffer:(__bridge id<MTLBuffer>)op->bufs[i].buf->handle offset:0 atIndex:i];
        *offs[i] = static_cast<uint32_t>(op->bufs[i].offset);
    }
    p.a = op->f[0];
    [enc setBytes:&p length:sizeof(p) atIndex:kMetalParamsIndex];
    const uint64_t threads = impl->group_threads[k];
    uint64_t groups = (op->n + threads - 1) / threads;
    if (groups > kDeviceMaxGroupsX) groups = kDeviceMaxGroupsX;
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(groups), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(threads), 1, 1)];
    return DevStatus::Ok;
}

// ---- buffers ---------------------------------------------------------------

DevStatus metal_buf_alloc(DeviceCtx* ctx, uint64_t bytes, BufMode mode, Buf* out) noexcept {
    const MTLResourceOptions opts =
        mode == BufMode::Shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
    id<MTLBuffer> buf = [device_of(ctx) newBufferWithLength:static_cast<NSUInteger>(bytes) options:opts];
    if (buf == nil) return device_fail(ctx, DevStatus::OutOfMemory, "metal buf_alloc: %llu bytes",
                                       static_cast<unsigned long long>(bytes));
    out->device = Device::Metal;
    out->mode = mode;
    out->flags = kBufOwned;
    out->host = mode == BufMode::Shared ? buf.contents : nullptr;
    out->bytes = bytes;
    out->handle = (void*)CFBridgingRetain(buf);
    return DevStatus::Ok;
}

DevStatus metal_buf_wrap(DeviceCtx* ctx, void* host, uint64_t bytes, Buf* out) noexcept {
    const uint64_t page = static_cast<uint64_t>(getpagesize());
    if ((reinterpret_cast<uintptr_t>(host) % page) != 0) {
        return device_fail(ctx, DevStatus::InvalidArg, "metal buf_wrap_host: pointer is not %llu-aligned",
                           static_cast<unsigned long long>(page));
    }
    const uint64_t len = (bytes + page - 1) / page * page;
    id<MTLBuffer> buf = [device_of(ctx) newBufferWithBytesNoCopy:host
                                                          length:static_cast<NSUInteger>(len)
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];
    if (buf == nil) return device_fail(ctx, DevStatus::BackendError, "metal buf_wrap_host failed");
    out->device = Device::Metal;
    out->mode = BufMode::Shared;
    out->flags = kBufWrapped;
    out->host = host;
    out->bytes = bytes;
    out->handle = (void*)CFBridgingRetain(buf);
    return DevStatus::Ok;
}

void metal_buf_free(DeviceCtx*, Buf* buf) noexcept {
    assert(buf != nullptr && buf->handle != nullptr);
    release_ref(&buf->handle);  // a wrapped buffer has no deallocator: caller memory stays
}

// One blit between the staging buffer and a private buffer, waited on.
DevStatus staging_blit(DeviceCtx* ctx, id<MTLBuffer> src, uint64_t src_off, id<MTLBuffer> dst,
                       uint64_t dst_off, uint64_t bytes) noexcept {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [(__bridge id<MTLCommandQueue>)impl_of(ctx)->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:src sourceOffset:static_cast<NSUInteger>(src_off) toBuffer:dst
            destinationOffset:static_cast<NSUInteger>(dst_off) size:static_cast<NSUInteger>(bytes)];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return device_fail(ctx, DevStatus::BackendError, "metal staging copy failed");
        }
    }
    return DevStatus::Ok;
}

DevStatus metal_buf_write(DeviceCtx* ctx, const Buf* dst, uint64_t offset, const void* src,
                          uint64_t bytes) noexcept {
    if (dst->host != nullptr) {
        std::memcpy(static_cast<uint8_t*>(dst->host) + offset, src, static_cast<size_t>(bytes));
        return DevStatus::Ok;
    }
    id<MTLBuffer> staging = (__bridge id<MTLBuffer>)impl_of(ctx)->staging;
    for (uint64_t done = 0; done < bytes;) {
        const uint64_t chunk = bytes - done < kDeviceStagingBytes ? bytes - done : kDeviceStagingBytes;
        std::memcpy(staging.contents, static_cast<const uint8_t*>(src) + done, static_cast<size_t>(chunk));
        const DevStatus st =
            staging_blit(ctx, staging, 0, (__bridge id<MTLBuffer>)dst->handle, offset + done, chunk);
        if (st != DevStatus::Ok) return st;
        done += chunk;
    }
    return DevStatus::Ok;
}

DevStatus metal_buf_read(DeviceCtx* ctx, const Buf* src, uint64_t offset, void* dst,
                         uint64_t bytes) noexcept {
    if (src->host != nullptr) {
        std::memcpy(dst, static_cast<const uint8_t*>(src->host) + offset, static_cast<size_t>(bytes));
        return DevStatus::Ok;
    }
    id<MTLBuffer> staging = (__bridge id<MTLBuffer>)impl_of(ctx)->staging;
    for (uint64_t done = 0; done < bytes;) {
        const uint64_t chunk = bytes - done < kDeviceStagingBytes ? bytes - done : kDeviceStagingBytes;
        const DevStatus st =
            staging_blit(ctx, (__bridge id<MTLBuffer>)src->handle, offset + done, staging, 0, chunk);
        if (st != DevStatus::Ok) return st;
        std::memcpy(static_cast<uint8_t*>(dst) + done, staging.contents, static_cast<size_t>(chunk));
        done += chunk;
    }
    return DevStatus::Ok;
}

// ---- streams ---------------------------------------------------------------

DevStatus metal_stream_init(DeviceCtx* ctx, Stream* s) noexcept {
    void* mem = bolt_aligned_alloc(64, sizeof(MetalStream));
    if (mem == nullptr) return device_fail(ctx, DevStatus::OutOfMemory, "metal stream_init");
    MetalStream* ms = new (mem) MetalStream();
    ms->semaphore = (void*)CFBridgingRetain(dispatch_semaphore_create(0));
    s->impl = ms;
    return DevStatus::Ok;
}

// Waits out a command buffer a timed-out wait left behind, so the
// semaphore count is back to zero before the stream is reused.
void drain_in_flight(MetalStream* ms) noexcept {
    if (ms->cb == nullptr) return;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)ms->cb;
    [cb waitUntilCompleted];
    dispatch_semaphore_wait((__bridge dispatch_semaphore_t)ms->semaphore, DISPATCH_TIME_FOREVER);
    release_ref(&ms->cb);
}

void metal_stream_release(DeviceCtx*, Stream* s) noexcept {
    MetalStream* ms = static_cast<MetalStream*>(s->impl);
    if (ms == nullptr) return;
    drain_in_flight(ms);
    release_ref(&ms->semaphore);
    ms->~MetalStream();
    bolt_aligned_free(ms);
    s->impl = nullptr;
}

DevStatus metal_stream_submit(DeviceCtx* ctx, Stream* s) noexcept {
    MetalStream* ms = static_cast<MetalStream*>(s->impl);
    assert(ms != nullptr && s->count <= kDeviceMaxStreamOps);
    drain_in_flight(ms);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [(__bridge id<MTLCommandQueue>)impl_of(ctx)->queue commandBuffer];
        if (cb == nil) return device_fail(ctx, DevStatus::BackendError, "metal: no command buffer");
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (uint32_t i = 0; i < s->count; ++i) {
            const OpRecord* op = &s->ops[i];
            const DevStatus st = ctx->ops.op[static_cast<uint32_t>(op->kind)](ctx, (__bridge void*)enc, op);
            if (st != DevStatus::Ok) {
                [enc endEncoding];
                return st;
            }
        }
        [enc endEncoding];
        dispatch_semaphore_t sem = (__bridge dispatch_semaphore_t)ms->semaphore;
        [cb addCompletedHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(sem); }];
        [cb commit];
        ms->cb = (void*)CFBridgingRetain(cb);
    }
    return DevStatus::Ok;
}

DevStatus metal_stream_wait(DeviceCtx* ctx, Stream* s) noexcept {
    MetalStream* ms = static_cast<MetalStream*>(s->impl);
    assert(ms != nullptr);
    assert(ctx->wait_timeout_ns != 0);
    if (ms->cb == nullptr) return DevStatus::Ok;  // nothing in flight (device.h backend contract)
    const uint64_t ns = ctx->wait_timeout_ns < static_cast<uint64_t>(INT64_MAX) ? ctx->wait_timeout_ns
                                                                                : static_cast<uint64_t>(INT64_MAX);
    const dispatch_time_t deadline = dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(ns));
    if (dispatch_semaphore_wait((__bridge dispatch_semaphore_t)ms->semaphore, deadline) != 0) {
        return device_fail(ctx, DevStatus::Timeout, "metal: stream did not finish in time");
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)ms->cb;
    const bool ok = cb.status == MTLCommandBufferStatusCompleted;
    DevStatus st = DevStatus::Ok;
    if (!ok) {
        st = device_fail(ctx, DevStatus::BackendError, "metal: command buffer failed: %s",
                         cb.error != nil ? cb.error.localizedDescription.UTF8String : "?");
    }
    release_ref(&ms->cb);
    return st;
}

void metal_close(DeviceCtx* ctx) noexcept {
    MetalImpl* impl = impl_of(ctx);
    for (uint32_t k = 0; k < kDeviceMaxKernels; ++k) release_ref(&impl->pipelines[k]);
    release_ref(&impl->staging);
    release_ref(&impl->queue);
    release_ref(&impl->device);
    impl->~MetalImpl();
    bolt_aligned_free(impl);
    ctx->impl = nullptr;
}

void fill_table(DeviceCtx* ctx) noexcept {
    ctx->ops.buf_alloc = &metal_buf_alloc;
    ctx->ops.buf_wrap_host = &metal_buf_wrap;
    ctx->ops.buf_free = &metal_buf_free;
    ctx->ops.buf_write = &metal_buf_write;
    ctx->ops.buf_read = &metal_buf_read;
    ctx->ops.stream_init = &metal_stream_init;
    ctx->ops.stream_release = &metal_stream_release;
    ctx->ops.stream_submit = &metal_stream_submit;
    ctx->ops.stream_wait = &metal_stream_wait;
    ctx->ops.close = &metal_close;
    ctx->ops.op[static_cast<uint32_t>(OpKind::Fill)] = &metal_encode_elementwise;
    ctx->ops.op[static_cast<uint32_t>(OpKind::Axpy)] = &metal_encode_elementwise;
    ctx->ops.op[static_cast<uint32_t>(OpKind::Add)] = &metal_encode_elementwise;
    ctx->ops.op[static_cast<uint32_t>(OpKind::Mul)] = &metal_encode_elementwise;
}

void fill_caps(DeviceCtx* ctx, id<MTLDevice> dev) noexcept {
    std::snprintf(ctx->caps.name, sizeof(ctx->caps.name), "%s", dev.name.UTF8String);
    ctx->caps.memory_bytes = dev.recommendedMaxWorkingSetSize;
    ctx->caps.max_group_threads = static_cast<uint32_t>(dev.maxThreadsPerThreadgroup.width);
    ctx->caps.unified_memory = dev.hasUnifiedMemory;
    ctx->caps.host_visible_device_local = dev.hasUnifiedMemory;
    ctx->caps.wrap_host = true;
    ctx->caps.fp16 = true;
}

}  // namespace

bool metal_backend_probe(char* name, uint32_t cap) noexcept {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) return false;
        if (name != nullptr && cap > 0) std::snprintf(name, cap, "%s", dev.name.UTF8String);
        return true;
    }
}

DevStatus metal_backend_open(const DeviceOpenOptions* options, DeviceCtx* ctx) noexcept {
    assert(options != nullptr && ctx != nullptr);
    @autoreleasepool {
        id<MTLDevice> dev = pick_device(options->prefer_low_power);
        if (dev == nil) return device_fail(ctx, DevStatus::Unavailable, "metal: no Metal device");
        void* mem = bolt_aligned_alloc(64, sizeof(MetalImpl));
        if (mem == nullptr) return device_fail(ctx, DevStatus::OutOfMemory, "metal: open");
        MetalImpl* impl = new (mem) MetalImpl();
        ctx->impl = impl;
        ctx->device = Device::Metal;
        fill_table(ctx);  // close() is valid from here on
        impl->device = (void*)CFBridgingRetain(dev);
        impl->queue = (void*)CFBridgingRetain([dev newCommandQueue]);
        id<MTLBuffer> staging = [dev newBufferWithLength:kDeviceStagingBytes
                                                 options:MTLResourceStorageModeShared];
        impl->staging = staging != nil ? (void*)CFBridgingRetain(staging) : nullptr;
        DevStatus st = impl->queue != nullptr && impl->staging != nullptr
                           ? build_pipelines(ctx, impl)
                           : device_fail(ctx, DevStatus::BackendError, "metal: queue or staging failed");
        if (st != DevStatus::Ok) {
            metal_close(ctx);
            return st;
        }
        fill_caps(ctx, dev);
    }
    return DevStatus::Ok;
}

}  // namespace compute
}  // namespace bolt
