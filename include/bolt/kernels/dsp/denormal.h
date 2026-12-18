// bolt/kernels/dsp/denormal.h — subnormal-float handling for DSP state (MAXX-5).
//
// Two layers, both documented here once:
//
// 1. Kernel-level guard (always on, portable). Recursive filters (biquad,
//    SVF) flush any state word with |z| < kDenormalFlushThreshold (1e-30,
//    about -600 dBFS) to exactly 0 at the END of every process() block. One
//    branchless select per state word per block; the decaying tail of a
//    silent input therefore never lives in subnormal range across blocks.
//    Within a block a tail can still pass through subnormals for a few
//    samples; that costs nothing on AArch64 (Apple cores handle subnormals
//    at full speed) and is bounded by the block length on x86.
//
// 2. Thread-level FTZ/DAZ (opt-in). An audio thread can enable
//    flush-to-zero (and denormals-are-zero on x86) for its whole lifetime:
//        uint64_t saved = dsp_ftz_enter();   // once, at thread start
//        ... realtime loop ...
//        dsp_ftz_exit(saved);
//    x86/x64: MXCSR FTZ|DAZ. AArch64 (clang/gcc): FPCR.FZ. MSVC on ARM64:
//    a no-op (returns 0), so the kernel-level guard is the only layer there.
//    Note: FTZ changes results for inputs that are genuinely subnormal, so
//    offline renders that must be bit-identical to live must run with the
//    same FTZ state.
//
// No RAII wrapper on purpose (Bolt allows ArenaGuard only).

#pragma once

#include "bolt/bolt_port.h"
#include "bolt/kernels/dsp/dsp_limits.h"

#include <cstdint>

#if BOLT_ARCH_X86
#include <xmmintrin.h>
#endif

namespace bolt {
namespace dsp {

// Branchless flush of one state word.
BOLT_FORCE_INLINE float flush_denormal(float z) noexcept {
    const float a = z < 0.0f ? -z : z;
    return a < kDenormalFlushThreshold ? 0.0f : z;
}

inline uint64_t dsp_ftz_enter() noexcept {
#if BOLT_ARCH_X86
    const unsigned int prev = _mm_getcsr();
    _mm_setcsr(prev | 0x8040u);  // FTZ (bit 15) | DAZ (bit 6)
    return static_cast<uint64_t>(prev);
#elif BOLT_ARCH_ARM && (defined(__clang__) || defined(__GNUC__)) && defined(__aarch64__)
    uint64_t prev = 0;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(prev));
    const uint64_t next = prev | (uint64_t{1} << 24);  // FPCR.FZ
    __asm__ __volatile__("msr fpcr, %0" : : "r"(next));
    return prev;
#else
    return 0u;
#endif
}

inline void dsp_ftz_exit(uint64_t saved) noexcept {
#if BOLT_ARCH_X86
    _mm_setcsr(static_cast<unsigned int>(saved));
#elif BOLT_ARCH_ARM && (defined(__clang__) || defined(__GNUC__)) && defined(__aarch64__)
    __asm__ __volatile__("msr fpcr, %0" : : "r"(saved));
#else
    (void)saved;
#endif
}

}  // namespace dsp
}  // namespace bolt
