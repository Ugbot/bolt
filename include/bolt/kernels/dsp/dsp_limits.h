// bolt/kernels/dsp/dsp_limits.h — hard upper bounds for the DSP kernels (MAXX-5).
//
// Tiger Style: every plan, table and channel count has a constexpr cap. Plans
// and states are sized once, from an Arena, at graph/engine build time; the
// execute/process calls never allocate and never exceed these bounds.

#pragma once

#include <cstdint>

namespace bolt {
namespace dsp {

// Complex FFT sizes: 2^kFftMinLog2 .. 2^kFftMaxLog2 points (8 .. 65536).
// The lower bound keeps every plan at >= 2 Stockham passes, which is what
// makes in-place calls (in == out) safe: pass 0 never writes the caller's
// output buffer.
inline constexpr uint32_t kFftMinLog2 = 3u;
inline constexpr uint32_t kFftMaxLog2 = 16u;

// Real-input FFT sizes: 16 .. 65536 real samples (an N/2 complex FFT inside).
inline constexpr uint32_t kRealFftMinLog2 = kFftMinLog2 + 1u;
inline constexpr uint32_t kRealFftMaxLog2 = kFftMaxLog2;

// Stockham passes per plan: floor(log2n / 2) radix-4 passes + at most one
// radix-2 pass. 16 / 2 = 8, plus one spare slot.
inline constexpr uint32_t kFftMaxStages = kFftMaxLog2 / 2u + 1u;

// Channels per biquad / SVF state object.
inline constexpr uint32_t kMaxFilterChannels = 64u;

// Window lengths accepted by make_window (one sample .. 1 Mi samples).
inline constexpr uint32_t kMaxWindowLength = 1u << 20;

// Filter state magnitudes below this are flushed to zero at the end of every
// process() block, so a decaying tail never sits in subnormal range (where
// x86 cores take a ~100-cycle microcode assist per op). 1e-30 is ~-600 dBFS:
// inaudible and far above FLT_MIN (1.2e-38).
inline constexpr float kDenormalFlushThreshold = 1e-30f;

}  // namespace dsp
}  // namespace bolt
