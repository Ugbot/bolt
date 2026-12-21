// bolt/compute/vulkan_backend.h — the Vulkan backend of the bolt::compute
// device layer (MAXX-109 groundwork, MAXX-106 layer). Compiled only when
// BOLT_WITH_VULKAN=1 (CMake BOLT_BUILD_VULKAN with a shader compiler);
// callers go through device.h and never include this directly.
//
// Built on bolt::vulkan::Context (bolt_vulkan.h): its instance, device,
// compute queue and buffer allocator. On top it adds one descriptor set
// layout and pipeline layout shared by every device-layer kernel, a pipeline
// per kernel built at open from embedded SPIR-V (shaders/device/*.comp), a
// staging buffer for DeviceLocal transfers, and per stream one command
// pool, command buffer, descriptor pool and fence.
//
// A stream records one command buffer: per op a descriptor set, push
// constants (element counts and offsets; buffers are always bound whole, so
// minStorageBufferOffsetAlignment never applies), a dispatch and a
// compute->compute memory barrier; then one barrier to host reads. It is
// submitted with one fence; stream_wait waits on it with a bounded timeout.
//
// Kernels never use subgroup operations, so results do not depend on the
// driver's subgroup size. MoltenVK (macOS) is used for tests only; the real
// targets are Linux and Windows GPUs.
//
// buf_wrap_host reports Unsupported: zero-copy import needs
// VK_EXT_external_memory_host, which MoltenVK and many drivers lack.

#pragma once

#include <cstdint>

#include "bolt/compute/device.h"

namespace bolt {
namespace compute {

// True when a Vulkan device with a compute queue exists; writes its name.
bool vulkan_backend_probe(char* name, uint32_t cap) noexcept;

DevStatus vulkan_backend_open(const DeviceOpenOptions* options, DeviceCtx* ctx) noexcept;

}  // namespace compute
}  // namespace bolt
