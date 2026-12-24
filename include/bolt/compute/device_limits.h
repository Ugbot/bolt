// bolt/compute/device_limits.h — hard upper bounds for the bolt::compute
// device layer (MAXX-106): streams, op records, kernels and transfers.
//
// Tiger Style: every stream, record and staging buffer has a constexpr cap.
// Streams and staging buffers are sized once at stream_create / device_open;
// recording and submitting never allocate on the CPU backend, and the GPU
// backends only allocate what their driver API requires per submit (one
// MTLCommandBuffer on Metal; nothing on Vulkan, whose command buffer, fence
// and descriptor pool are created with the stream).

#pragma once

#include <cstdint>

namespace bolt {
namespace compute {

// Ops one stream can hold between stream_reset() calls. A stream of
// htdemucs-sized layers needs a few hundred; 512 leaves headroom while
// keeping a Stream at ~160 KiB (it lives on the heap, from stream_create).
inline constexpr uint32_t kDeviceMaxStreamOps = 512u;

// Buffer arguments, integer parameters and float parameters one op record
// carries. The NN ops (gemm, conv, attention) need up to 5 buffers
// (A, B, bias, out, scratch) and ~12 shape/stride integers.
inline constexpr uint32_t kDeviceMaxOpBufs = 6u;
inline constexpr uint32_t kDeviceMaxOpInts = 12u;
inline constexpr uint32_t kDeviceMaxOpFloats = 4u;

// Elements one op touches, and the end (offset + n) of any element range an
// op names. GPU kernels index with 32-bit unsigned integers, so every
// backend refuses anything past these at record time (the same rule
// everywhere, so a stream that records on the CPU also records on a GPU).
inline constexpr uint64_t kDeviceMaxOpElems = 1ull << 31;
inline constexpr uint64_t kDeviceMaxElemEnd = 1ull << 32;

// One allocation: 16 GiB. Larger requests are refused, not truncated.
inline constexpr uint64_t kDeviceMaxBufBytes = 1ull << 34;

// Device names (driver strings) and the per-context last-error message.
inline constexpr uint32_t kDeviceNameBytes = 128u;
inline constexpr uint32_t kDeviceErrorBytes = 256u;

// Backends a probe reports: CPU, Metal, Vulkan (CUDA/ROCm have no
// device-layer backend yet and are reported as not compiled).
inline constexpr uint32_t kDeviceMaxProbe = 8u;

// Compiled kernels (Metal pipeline states / Vulkan pipelines) one context
// caches. Indexed by the backend's kernel id; resolved once at open.
inline constexpr uint32_t kDeviceMaxKernels = 64u;

// GPU elementwise kernels: threads per threadgroup / workgroup, and the
// largest group count one dispatch asks for (Vulkan guarantees 65535 in X).
// Kernels loop grid-stride past it, so the result never depends on either.
inline constexpr uint32_t kDeviceGroupThreads = 256u;
inline constexpr uint32_t kDeviceMaxGroupsX = 65535u;

// Kind A: GroupNorm chunks one normalised unit is summed in on a GPU; a longer
// unit gets longer chunks. The chunk sizes decide the result's bits.
inline constexpr uint32_t kGpuNormMaxChunks = 1024u;

// Bytes of push constants / setBytes parameters one dispatch passes. Vulkan
// guarantees 128.
inline constexpr uint32_t kDeviceMaxParamBytes = 128u;

// Host <-> device-local copies go through one staging buffer per context,
// in chunks of this size.
inline constexpr uint64_t kDeviceStagingBytes = 4ull << 20;

// Longest stream_wait() / staging copy wait before it reports Timeout.
inline constexpr uint64_t kDeviceWaitTimeoutNs = 120ull * 1000ull * 1000ull * 1000ull;

// CPU backend: elements per scheduler morsel. Below 2x this an op runs
// inline on the caller (and always with one worker: the 1-worker rule).
inline constexpr uint32_t kDeviceCpuGrainElems = 1u << 16;

// CPU backend: output positions (h * w) a forward conv handles per tile. Its
// scratch is one tile of im2col columns, not the whole image; a multiple of
// the GEMM's NC, so tiles split into whole GEMM blocks.
inline constexpr uint32_t kDeviceCpuConvTile = 12288u;

// CPU backend: multiply-adds below which a gemm / conv / attention op runs
// inline on the caller; waking the workers costs more than it saves.
inline constexpr uint64_t kDeviceCpuMinParallelMacs = 1ull << 19;

}  // namespace compute
}  // namespace bolt
