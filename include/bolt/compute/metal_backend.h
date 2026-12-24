// bolt/compute/metal_backend.h — the Metal backend of the bolt::compute
// device layer (MAXX-106 layer, MAXX-108 NN ops). Compiled only when
// BOLT_WITH_METAL=1 (CMake BOLT_BUILD_METAL, Apple only); callers go
// through device.h and never include this directly.
//
// No Objective-C here: the implementation (src/compute/metal/bolt_metal.mm,
// metal_nn_ops.mm)
// holds the id<MTLDevice>, queue and pipeline states behind DeviceCtx::impl
// and Buf::handle (bridged id<MTLBuffer>). Kernels are Metal Shading
// Language source embedded in the library and compiled once at open with
// MTLMathModeSafe (fastMathEnabled = NO before macOS 15), so results are
// IEEE-rounded and repeatable on one device and build.
//
// Buffers: BufMode::Shared is MTLStorageModeShared (CPU pointer, device
// reads it in place: Apple silicon is unified memory). BufMode::DeviceLocal
// is MTLStorageModePrivate, filled and read back by blits through the
// context's staging buffer. buf_wrap_host uses newBufferWithBytesNoCopy: the
// pointer must be page-aligned (16 KiB on Apple silicon) and the
// page-rounded range must be mapped memory, as an mmap'd weights file is.

#pragma once

#include <cstdint>

#include "bolt/compute/device.h"

namespace bolt {
namespace compute {

// True when a Metal device exists; writes its name into `name` (cap bytes).
bool metal_backend_probe(char* name, uint32_t cap) noexcept;

DevStatus metal_backend_open(const DeviceOpenOptions* options, DeviceCtx* ctx) noexcept;

}  // namespace compute
}  // namespace bolt
