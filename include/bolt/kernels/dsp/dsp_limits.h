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

// ---- time-stretch / pitch-shift (stretch.h, MAXX-39) -----------------------

// Channels per stretcher. Stereo shares one phase rotation per bin, so the
// inter-channel phase of the input is kept exactly.
inline constexpr uint32_t kStretchMaxChannels = 2u;

// STFT frame sizes: 2^9 .. 2^13 (512 .. 8192). Auto picks ~43 ms (2048 at
// 44.1/48 kHz, 4096 at 88.2/96 kHz). Synthesis hop is always frame / 4.
inline constexpr uint32_t kStretchMinFrameLog2 = 9u;
inline constexpr uint32_t kStretchMaxFrameLog2 = 13u;

// Output frames per stretch_input_needed() request (a process() call may ask
// for more output; it is produced incrementally, the input ring is sized for
// this block at the lowest time ratio).
inline constexpr uint32_t kStretchMaxBlock = 4096u;

// time ratio = output duration / input duration (1.25 = 25% slower).
inline constexpr float kStretchMinTimeRatio = 0.5f;
inline constexpr float kStretchMaxTimeRatio = 2.0f;
// pitch ratio = output frequency / input frequency (+-12 semitones).
inline constexpr float kStretchMinPitchRatio = 0.5f;
inline constexpr float kStretchMaxPitchRatio = 2.0f;

// Transient detector: high-frequency energy in fixed 64-sample blocks,
// absolute-position aligned (so detection never depends on call sizes).
inline constexpr uint32_t kStretchOnsetBlock = 64u;
inline constexpr uint32_t kStretchOnsetHistory = 8u;
// Pending onsets. With a refractory gap of frame/4 this covers the whole
// input ring (asserted at make time), so the queue never drops an onset.
inline constexpr uint32_t kStretchMaxOnsets = 256u;
// A transient lock (local ratio 1, phase reset) spans at most this many
// synthesis hops.
inline constexpr uint32_t kStretchMaxLockFrames = 16u;

// Pitch resampler: windowed sinc, +-12 zero crossings, table of 512 steps per
// crossing. Tap count per output sample <= kStretchMaxTaps.
inline constexpr uint32_t kStretchResampleZeros = 12u;
inline constexpr uint32_t kStretchResampleRes = 512u;
inline constexpr uint32_t kStretchMaxTaps = 64u;

// ---- STFT (stft.h, MAXX-103) -------------------------------------------------

// Largest n_fft (the real-FFT range), signal length and frame count of one
// stft_forward / stft_inverse call.
inline constexpr uint32_t kStftMaxNfft = 1u << kRealFftMaxLog2;
inline constexpr uint32_t kStftMaxLength = 1u << 30;
inline constexpr uint32_t kStftMaxFrames = 1u << 24;

// ---- pYIN (pyin.h, MAXX-63) --------------------------------------------------

// Analysis frame: a real-FFT size, 256 .. 16384 samples.
inline constexpr uint32_t kPyinMinFrame = 256u;
inline constexpr uint32_t kPyinMaxFrame = 16384u;
// Thresholds of the beta prior. Every candidate uses up at least one, so this
// is also the candidate cap per frame.
inline constexpr uint32_t kPyinThresholds = 100u;
// Candidates kept per frame to refine the decoded pitch (most probable first).
inline constexpr uint32_t kPyinKept = 8u;
// Pitch grid: 10 cents per bin; 1024 bins is 8.5 octaves.
inline constexpr float kPyinCentsPerBin = 10.0f;
inline constexpr uint32_t kPyinMaxBins = 1024u;
// Largest pitch move between frames, in bins (2.5 semitones), each way.
inline constexpr uint32_t kPyinReach = 25u;
inline constexpr uint32_t kPyinMaxFrames = 1u << 22;

// ---- TD-PSOLA (psola.h, MAXX-63) ---------------------------------------------

inline constexpr float kPsolaMinRatio = 0.25f;   // pitch, time and formant ratios
inline constexpr float kPsolaMaxRatio = 4.0f;
inline constexpr float kPsolaMinPeriod = 8.0f;   // samples between marks
inline constexpr float kPsolaMaxPeriod = 8192.0f;
inline constexpr uint32_t kPsolaMaxSamples = (1u << 30) - 1u;  // times kPsolaMaxRatio fits uint32_t

// ---- cepstral envelope (cepstral_envelope.h, MAXX-63) --------------------------

// True-envelope refinements (two real FFTs each) before giving up on the
// tolerance.
inline constexpr uint32_t kCepstralMaxIterations = 64u;

// ---- delay lines (delay_line.h, MAXX-35) ----------------------------------------

// Longest line, frames: 2^26 is 23 minutes at 48 kHz.
inline constexpr uint32_t kDelayMaxFrames = 1u << 26;

// ---- fingerprinting (peaks2d.h, pair_hash.h, quad_hash.h; MAXX-81) ------------

// Neighbourhood of a spectral peak: frames each side, bins each side.
inline constexpr uint32_t kPeaksMaxTimeRadius = 64u;
inline constexpr uint32_t kPeaksMaxFreqRadius = 256u;
inline constexpr uint32_t kPeaksMaxBands = 32u;
// Peaks one frame may report; the strongest are kept.
inline constexpr uint32_t kPeaksMaxPerFrame = 64u;
// Pair hash fields: 10 bits per frequency, 12 bits of time difference.
inline constexpr uint32_t kPairFreqBits = 10u;
inline constexpr uint32_t kPairTimeBits = 12u;
inline constexpr uint32_t kPairMaxFanOut = 64u;
// Peaks considered per quad root (the earliest in its region).
inline constexpr uint32_t kQuadMaxCandidates = 64u;
inline constexpr uint32_t kQuadMaxPerRoot = 2048u;

// ---- convolution (convolver.h, MAXX-65) ---------------------------------------

// Partition length: half of a real FFT size.
inline constexpr uint32_t kConvMinBlock = 1u << (kRealFftMinLog2 - 1u);
inline constexpr uint32_t kConvMaxBlock = 1u << (kRealFftMaxLog2 - 1u);
// Longest response: 2^24 taps is 5.8 minutes at 48 kHz.
inline constexpr uint32_t kConvMaxTaps = 1u << 24;
inline constexpr uint32_t kConvMaxFadeBlocks = 1u << 16;

// ---- NMF (nmf.h, MAXX-65) --------------------------------------------------------

inline constexpr uint32_t kNmfMaxBands = 8192u;
inline constexpr uint32_t kNmfMaxParts = 256u;
inline constexpr uint32_t kNmfMaxFrames = 1u << 20;

}  // namespace dsp
}  // namespace bolt
