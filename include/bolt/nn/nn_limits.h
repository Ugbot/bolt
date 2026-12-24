// bolt/nn/nn_limits.h — hard upper bounds and tile sizes for the bolt::nn CPU
// kernels (MAXX-104, MAXX-105).
//
// Tiger Style: every shape, slot count and tile is bounded here. The kernels
// never allocate: callers size workspaces once (the *_workspace_floats()
// helpers) from these limits and reuse them for every call.

#pragma once

#include <cstdint>

namespace bolt {
namespace nn {

// ---- GEMM register / cache tiles (gemm.h) -----------------------------------
//
// Micro-tile MR x NR = 8 x 12: 24 NEON accumulators + 2 A + 3 B registers
// (29 of 32). The scalar path uses the same packed layout and tile. SME2 has
// its own (gemm_ukernel_sme2.h). KC is the same for all, so the reduction
// order of every C element is identical on every path (only FMA contraction
// differs between paths).
inline constexpr uint32_t kGemmMr = 8u;
inline constexpr uint32_t kGemmNr = 12u;
// Cache block: KC deep slices of an MC x NC C tile. MC x KC of packed A
// (128 KiB) sits in L1/L2, one KC x NR panel of B (12 KiB) in L1.
inline constexpr uint32_t kGemmKc = 256u;
inline constexpr uint32_t kGemmMc = 128u;  // multiple of kGemmMr
inline constexpr uint32_t kGemmNc = 192u;  // multiple of kGemmNr
static_assert(kGemmMc % kGemmMr == 0u, "MC must hold whole A panels");
static_assert(kGemmNc % kGemmNr == 0u, "NC must hold whole B panels");

// Largest extent of any one GEMM / conv / attention dimension, and the
// largest batch (or group) count of one call.
inline constexpr uint32_t kNnMaxDim = 1u << 26;
inline constexpr uint32_t kNnMaxBatch = 1u << 16;

// Parallel slots one kernel call fans out to (nn_parallel.h).
inline constexpr uint32_t kNnMaxSlots = 256u;

// ---- conv.h ----------------------------------------------------------------
inline constexpr uint32_t kConvMaxKernel = 1024u;  // taps per spatial dim
inline constexpr uint32_t kConvMaxStride = 1024u;
inline constexpr uint32_t kConvMaxGroups = 4096u;

// ---- norm.h ----------------------------------------------------------------
inline constexpr uint32_t kNormMaxGroups = 4096u;
// A group's channel rows are summed in this many parts, whether one thread
// does them or several; up to kNormSplitGroups groups are split that way.
inline constexpr uint32_t kNormParts = 32u;
inline constexpr uint32_t kNormSplitGroups = 8u;

// ---- attention.h -----------------------------------------------------------
inline constexpr uint32_t kAttnMaxHeads = 256u;
// Query rows per attention task: one task scores QB rows against every key.
// The widest GEMM panel, so its scores need no repacking there; the narrower
// kernels take whole panels out of it.
inline constexpr uint32_t kAttnQBlock = 32u;
static_assert(kAttnQBlock % kGemmMr == 0u, "QB must hold whole A panels");

// ---- posenc.h --------------------------------------------------------------
inline constexpr uint32_t kPosEncMaxDim = 1u << 16;

}  // namespace nn
}  // namespace bolt
