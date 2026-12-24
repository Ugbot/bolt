// bolt/nn/gemm_kernel.h — which GEMM kernel runs, and its panel widths
// (MAXX-104, MAXX-107).
//
// A GemmKernel multiplies one block of packed panels: kc steps of k, m rows
// of A in panels of mr, n columns of B in panels of nr (both k-major,
// zero-padded). Scalar and NEON are picked at compile time; SME2 at run time,
// by gemm_default_kernel(). Operands must be packed with the widths of the
// kernel that reads them.
//
// Every kernel sums each element of a KC slice from zero in ascending k. NEON
// and SME2 both fuse the multiply-add and give the same bits; scalar rounds
// twice unless the compiler contracts it.

#pragma once

#include "bolt/nn/gemm_ukernel.h"
#include "bolt/nn/gemm_ukernel_sme2.h"

#include <cassert>
#include <cstdint>

namespace bolt {
namespace nn {

struct GemmBlock {
    const float* pa;    // first A panel, at this KC slice
    uint64_t pa_step;   // floats from one A panel to the next
    const float* pb;
    uint64_t pb_step;
    uint32_t kc, m, n;
    float* c;
    uint64_t ldc;
    bool load_c;        // C += instead of C =
};

struct GemmKernel {
    const char* name;
    uint32_t mr, nr;
    void (*block)(const GemmBlock& b) noexcept;
};

struct IsaSme2 {
    static constexpr const char* kName = "sme2";
};

namespace gemm_detail {

template <class Isa>
inline void tiled_block(const GemmBlock& b) noexcept {
    assert(b.pa != nullptr && b.pb != nullptr && b.c != nullptr);
    assert(b.kc >= 1u && b.kc <= kGemmKc && b.m >= 1u && b.n >= 1u);
    for (uint32_t j = 0; j < b.n; j += kGemmNr) {
        const uint32_t nv = b.n - j < kGemmNr ? b.n - j : kGemmNr;
        const float* bp = b.pb + (j / kGemmNr) * b.pb_step;
        for (uint32_t i = 0; i < b.m; i += kGemmMr) {
            const uint32_t mv = b.m - i < kGemmMr ? b.m - i : kGemmMr;
            GemmUkernel<Isa>::run(b.kc, b.pa + (i / kGemmMr) * b.pa_step, bp, b.c + i * b.ldc + j, b.ldc, mv, nv, b.load_c);
        }
    }
}

#if BOLT_NN_HAS_SME2
inline void sme2_block_entry(const GemmBlock& b) noexcept {
    assert(b.pa != nullptr && b.pb != nullptr && b.c != nullptr);
    assert(b.kc >= 1u && b.kc <= kGemmKc && b.m >= 1u && b.n >= 1u);
    sme2_block(b.pa, b.pa_step, b.pb, b.pb_step, b.kc, b.m, b.n, b.c, b.ldc, b.load_c);
}
#endif

}  // namespace gemm_detail

template <class Isa>
struct GemmKernelOf {
    static constexpr GemmKernel kernel{Isa::kName, kGemmMr, kGemmNr, &gemm_detail::tiled_block<Isa>};
};
#if BOLT_NN_HAS_SME2
// Only where gemm_sme2_available().
template <>
struct GemmKernelOf<IsaSme2> {
    static constexpr GemmKernel kernel{IsaSme2::kName, kGemmSme2Mr, kGemmSme2Nr, &gemm_detail::sme2_block_entry};
};
#endif

inline const GemmKernel& gemm_default_kernel() noexcept {
#if BOLT_NN_HAS_SME2
    if (gemm_sme2_available()) return GemmKernelOf<IsaSme2>::kernel;
#endif
    return GemmKernelOf<DefaultIsa>::kernel;
}

static_assert(kGemmMc % kGemmSme2Mr == 0u && kGemmNc % kGemmSme2Nr == 0u, "tiles must hold whole SME2 panels");

}  // namespace nn
}  // namespace bolt
