// bolt/kernels/dsp/dsp_isa.h — compile-time ISA tags for the DSP kernels.
//
// Kernels are templates over an ISA tag. The public entry points
// (fft_forward, rfft_forward, ...) instantiate `DefaultIsa`, picked here at
// compile time from bolt_port.h's BOLT_SIMD_* macros: no runtime dispatch.
// Tests and benches name a tag explicitly (fft_forward_isa<IsaScalar>) to
// compare paths inside one binary.
//
//   IsaScalar  portable C++; always available; the reference path.
//   IsaNeon    AArch64 NEON (128-bit, FMA). Only when BOLT_SIMD_NEON.
//   IsaAvx2    reserved slot. No AVX2 stage kernels yet; x86 builds use
//              IsaScalar (which clang/MSVC auto-vectorise in part). Adding
//              AVX2 = a FftStageOps<IsaAvx2> specialisation in
//              fft_stages_avx2.h plus the DefaultIsa line below.

#pragma once

#include "bolt/bolt_port.h"

namespace bolt {
namespace dsp {

struct IsaScalar {
    static constexpr const char* kName = "scalar";
};
struct IsaNeon {
    static constexpr const char* kName = "neon";
};
struct IsaAvx2 {
    static constexpr const char* kName = "avx2";
};

#if BOLT_SIMD_NEON
#define BOLT_DSP_HAS_NEON 1
using DefaultIsa = IsaNeon;
#else
#define BOLT_DSP_HAS_NEON 0
using DefaultIsa = IsaScalar;
#endif

}  // namespace dsp
}  // namespace bolt
