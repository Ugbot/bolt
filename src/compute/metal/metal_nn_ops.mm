// metal_nn_ops.mm — the NN ops of the Metal backend (MAXX-108): dispatches
// what gpu_nn_plan.h plans, with the kernels of nn_ops.metal.

#include "metal_internal.h"

#include "bolt/compute/nn_ops.h"
#include "bolt/metal_kernels/nn_ops_msl.h"

namespace bolt {
namespace compute {

namespace {

// In GpuNnKernel order.
const char* const kNnKernelNames[kGpuNnKernelCount] = {
    "bolt_nn_gemm",       "bolt_nn_conv_pack",  "bolt_nn_conv",      "bolt_nn_norm_part", "bolt_nn_norm_stats",
    "bolt_nn_norm_apply", "bolt_nn_layer_norm", "bolt_nn_unary",     "bolt_nn_glu",       "bolt_nn_rows",
    "bolt_nn_softmax",    "bolt_nn_attention",  "bolt_nn_copy",      "bolt_nn_permute",
};

constexpr NSUInteger kNnParamsIndex = kDeviceMaxOpBufs;

// Kernels indexed by [[thread_position_in_grid]]; the rest run one SIMD-group
// per threadgroup and one tile per threadgroup.
bool is_flat(GpuNnKernel k) noexcept {
    switch (k) {
        case GpuNnKernel::ConvPack:
        case GpuNnKernel::NormApply:
        case GpuNnKernel::Unary:
        case GpuNnKernel::Glu:
        case GpuNnKernel::Rows:
        case GpuNnKernel::Copy:
        case GpuNnKernel::Permute: return true;
        default: return false;
    }
}

struct Encoding {
    MetalImpl* impl;
    id<MTLComputeCommandEncoder> enc;
};

DevStatus encode_dispatch(void* user, const GpuDispatch& d) noexcept {
    const Encoding* e = static_cast<const Encoding*>(user);
    const uint32_t k = kMkNn + static_cast<uint32_t>(d.kernel);
    assert(k < kMkCount && e->impl->pipelines[k] != nullptr);
    assert(d.groups >= 1u && d.param_bytes <= sizeof(d.params));
    [e->enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)e->impl->pipelines[k]];
    [e->enc setBytes:d.params length:d.param_bytes atIndex:kNnParamsIndex];
    [e->enc dispatchThreadgroups:MTLSizeMake(d.groups, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(e->impl->group_threads[k], 1, 1)];
    return DevStatus::Ok;
}

// Binds each argument at its first element, an F16 one at the word that holds
// it (the kernels declare float pointers, so Metal wants multiples of 4; the
// plan's kGpuOdd flags carry the rest). An argument that was not given,
// and the GroupNorm passes' working buffer, bind the stats buffer.
DevStatus metal_encode_nn(DeviceCtx* ctx, void* encoder, const OpRecord* op) noexcept {
    assert(encoder != nullptr && op != nullptr);
    MetalImpl* impl = metal_impl(ctx);
    Encoding e{impl, (__bridge id<MTLComputeCommandEncoder>)encoder};
    id<MTLBuffer> stats = (__bridge id<MTLBuffer>)impl->nn_stats;
    for (uint32_t i = 0; i < kDeviceMaxOpBufs; ++i) {
        const bool given = i < op->nbufs && op->bufs[i].buf != nullptr;
        const uint64_t esize = given && op->bufs[i].dtype == DType::F16 ? 2u : 4u;
        [e.enc setBuffer:given ? (__bridge id<MTLBuffer>)op->bufs[i].buf->handle : stats
                  offset:given ? static_cast<NSUInteger>(op->bufs[i].offset * esize / 4u * 4u) : 0
                 atIndex:i];
    }
    return gpu_nn_plan(*op, &encode_dispatch, &e);
}

}  // namespace

DevStatus metal_nn_register(DeviceCtx* ctx, MetalImpl* impl) noexcept {
    assert(ctx != nullptr && impl != nullptr);
    id<MTLDevice> dev = (__bridge id<MTLDevice>)impl->device;
    if (![dev supportsFamily:MTLGPUFamilyApple7]) return DevStatus::Ok;
    DevStatus st = metal_build_library(ctx, impl, kNnOpsMsl, kNnKernelNames, kMkNn, kGpuNnKernelCount);
    if (st != DevStatus::Ok) return st;
    for (uint32_t i = 0; i < kGpuNnKernelCount; ++i) {
        if (is_flat(static_cast<GpuNnKernel>(i))) continue;
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)impl->pipelines[kMkNn + i];
        if (pso.threadExecutionWidth != kGpuTile) return DevStatus::Ok;  // the slots stay null
        impl->group_threads[kMkNn + i] = kGpuTile;
    }
    id<MTLBuffer> stats = [dev newBufferWithLength:static_cast<NSUInteger>(kGpuNormStatsFloats * sizeof(float))
                                           options:MTLResourceStorageModePrivate];
    if (stats == nil) return device_fail(ctx, DevStatus::OutOfMemory, "metal: norm buffer");
    impl->nn_stats = (void*)CFBridgingRetain(stats);
    for (uint32_t k = static_cast<uint32_t>(OpKind::Gemm); k < kOpKindCount; ++k) ctx->ops.op[k] = &metal_encode_nn;
    ctx->ops.scratch_floats = &gpu_nn_scratch_floats;
    return DevStatus::Ok;
}

}  // namespace compute
}  // namespace bolt
