// bolt/models/separation/htdemucs_limits.h — caps of the HTDemucs model
// (MAXX-107). A weight file outside them is refused at load.

#pragma once

#include <cstdint>

namespace bolt {
namespace models {

inline constexpr uint32_t kHtdemucsMaxDepth = 6;         // encoder / decoder layers per branch
inline constexpr uint32_t kHtdemucsMaxDconvDepth = 4;    // residual blocks per DConv
inline constexpr uint32_t kHtdemucsMaxTransformer = 16;  // transformer layers per branch
inline constexpr uint32_t kHtdemucsMaxSources = 8;
inline constexpr uint32_t kHtdemucsMaxAudioChannels = 2;
inline constexpr uint32_t kHtdemucsMaxChannels = 4096;   // any layer's channel count
inline constexpr uint32_t kHtdemucsMaxNfft = 16384;
inline constexpr uint32_t kHtdemucsMaxSegment = 1u << 21;  // samples per chunk (47 s at 44.1 kHz)
inline constexpr uint32_t kHtdemucsSourceNameBytes = 48;

// Live blocks in the activation arena; the graph holds about 2 * depth skips
// plus a handful of temporaries.
inline constexpr uint32_t kHtdemucsMaxBlocks = 64;

// Kind B: chunks in flight at once; each lane has its own part of the arena.
inline constexpr uint32_t kHtdemucsMaxLanes = 2;

// Threads that run the host-side STFTs of one chunk.
inline constexpr uint32_t kHtdemucsMaxStftSlots = kHtdemucsMaxSources * kHtdemucsMaxAudioChannels;

}  // namespace models
}  // namespace bolt
