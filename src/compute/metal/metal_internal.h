// metal_internal.h — state shared by the Metal backend's two files:
// bolt_metal.mm (device, buffers, streams, basic ops) and metal_nn_ops.mm
// (NN ops). Objective-C++ only; private to src/compute/metal.

#pragma once

#import <Metal/Metal.h>

#include <cassert>
#include <cstdint>

#include "../device/gpu_nn_plan.h"
#include "bolt/compute/device.h"

namespace bolt {
namespace compute {

// Kernel ids; the pipeline cache is indexed by these.
enum MetalKernel : uint32_t {
    kMkFill = 0,
    kMkAxpy = 1,
    kMkAdd = 2,
    kMkMul = 3,
    kMkBasicCount = 4,
    kMkNn = kMkBasicCount,  // + GpuNnKernel
    kMkCount = kMkNn + kGpuNnKernelCount,
};
static_assert(kMkCount <= kDeviceMaxKernels, "Metal kernel table");

struct MetalImpl {
    void* device = nullptr;    // id<MTLDevice>
    void* queue = nullptr;     // id<MTLCommandQueue>
    void* staging = nullptr;   // id<MTLBuffer>, shared, kDeviceStagingBytes
    void* nn_stats = nullptr;  // id<MTLBuffer>, private, kGpuNormStatsFloats; null without NN ops
    void* pipelines[kDeviceMaxKernels] = {};  // id<MTLComputePipelineState>
    uint32_t group_threads[kDeviceMaxKernels] = {};
};

inline MetalImpl* metal_impl(DeviceCtx* ctx) noexcept {
    assert(ctx != nullptr && ctx->impl != nullptr);
    return static_cast<MetalImpl*>(ctx->impl);
}

// Compiles `source` and fills pipelines [first, first + count) from `names`.
DevStatus metal_build_library(DeviceCtx* ctx, MetalImpl* impl, const char* source, const char* const* names,
                              uint32_t first, uint32_t count) noexcept;

// Builds the NN kernels and fills their op slots. A GPU without SIMD-group
// matrices of width 32 (before Apple family 7, or not Apple's) keeps the
// slots null: recording an NN op there is Unsupported.
DevStatus metal_nn_register(DeviceCtx* ctx, MetalImpl* impl) noexcept;

}  // namespace compute
}  // namespace bolt
