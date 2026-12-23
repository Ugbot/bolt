// bolt/io/bolt_weights_limits.h — hard caps of the .boltw weight file
// (bolt_weights.h) and of the PyTorch checkpoint reader that feeds it
// (bolt_torch_zip.h), MAXX-102.
//
// Everything a file can claim is bounded here before it sizes an allocation
// or a loop. The torch reader faces untrusted input, so it also never
// allocates more than a small multiple of the bytes it was given.

#pragma once

#include <cstdint>

namespace bolt {
namespace io {

// ---- .boltw ----------------------------------------------------------------
inline constexpr uint32_t kWeightsVersion = 1u;
// Data region and file length granularity: the Apple Silicon page, so Metal
// can wrap the mapping without a copy. A multiple of the 4 KiB page as well.
inline constexpr uint64_t kWeightsPageBytes = 16384u;
// Each tensor starts on a cache line.
inline constexpr uint64_t kWeightsTensorAlign = 64u;
inline constexpr uint32_t kWeightsMaxTensors = 65536u;
inline constexpr uint32_t kWeightsMaxConfig = 1024u;
inline constexpr uint32_t kWeightsMaxRank = 4u;
inline constexpr uint32_t kWeightsNameBytes = 96u;    // with the NUL
inline constexpr uint32_t kWeightsKeyBytes = 48u;     // with the NUL
inline constexpr uint32_t kWeightsStrBytes = 48u;     // with the NUL
inline constexpr uint32_t kWeightsModelBytes = 64u;   // with the NUL
inline constexpr uint64_t kWeightsMaxFileBytes = 1ull << 38;
inline constexpr uint32_t kWeightsMaxPathBytes = 4096u;

// ---- torch zip -------------------------------------------------------------
// The classic end record counts entries in 16 bits; 0xFFFF means zip64.
inline constexpr uint32_t kTorchZipMaxEntries = 65534u;
inline constexpr uint32_t kTorchZipMaxNameBytes = 256u;
// 32-bit zip offsets: archives of 4 GiB and more need zip64 and are refused.
inline constexpr uint64_t kTorchZipMaxBytes = 0xFFFFFFFEull;

// ---- restricted pickle -----------------------------------------------------
// Working memory is about 44 bytes per pickle byte (one node, cell, stack and
// memo slot each), so this caps it near 180 MiB. htdemucs' pickle is 73 KiB.
inline constexpr uint64_t kPickleMaxBytes = 4ull << 20;
inline constexpr uint32_t kPickleMaxStack = 1u << 16;
inline constexpr uint32_t kPickleMaxMarks = 64u;
inline constexpr uint32_t kPickleMaxMemo = 1u << 20;
inline constexpr uint32_t kPickleMaxGlobalBytes = 128u;  // module or name
inline constexpr uint32_t kPickleMaxTensors = 65536u;

inline constexpr uint32_t kTorchErrorBytes = 256u;

static_assert(kWeightsPageBytes % kWeightsTensorAlign == 0u, "tensors align inside a page");

}  // namespace io
}  // namespace bolt
