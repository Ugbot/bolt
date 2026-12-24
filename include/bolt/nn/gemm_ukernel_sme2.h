// bolt/nn/gemm_ukernel_sme2.h — the GEMM block on Arm's matrix unit, SME2
// (MAXX-107).
//
// Panels are 32 wide on both sides (two 512-bit vectors); the four 32-bit ZA
// tiles hold a 32 x 32 block of C. FMOPA is a fused multiply-add per element,
// starting from zero in ascending k like the NEON micro-kernel, so with the
// same KC slices both give the same bits.
//
// Compiled in where the compiler knows SME (Apple clang on arm64), whatever
// -march says; used only where gemm_sme2_available() finds SME2 with 512-bit
// vectors at run time (M4 and later).

#pragma once

#include "bolt/bolt_port.h"

// -DBOLT_NN_HAS_SME2=0 leaves it out (the tests of the other kernels do).
#ifndef BOLT_NN_HAS_SME2
#if defined(__APPLE__) && defined(__aarch64__) && defined(__clang__) && defined(__has_include)
#if __has_include(<arm_sme.h>) && __clang_major__ >= 17
#define BOLT_NN_HAS_SME2 1
#endif
#endif
#endif
#ifndef BOLT_NN_HAS_SME2
#define BOLT_NN_HAS_SME2 0
#endif

#include <cassert>
#include <cstddef>
#include <cstdint>

#if BOLT_NN_HAS_SME2
#include <arm_sme.h>
#include <sys/sysctl.h>
#endif

namespace bolt {
namespace nn {

inline constexpr uint32_t kGemmSme2Mr = 32u;
inline constexpr uint32_t kGemmSme2Nr = 32u;

#if BOLT_NN_HAS_SME2

namespace gemm_detail {

__attribute__((target("sme"))) inline uint64_t sme_vector_floats() noexcept { return svcntsw(); }

inline bool sme2_probe() noexcept {
    int has = 0;
    size_t n = sizeof(has);
    if (::sysctlbyname("hw.optional.arm.FEAT_SME2", &has, &n, nullptr, 0) != 0 || has == 0) return false;
    return sme_vector_floats() == 16u;
}

// One tile of ZA to (or added to) `rows` rows of up to 16 floats of C.
template <uint32_t kTile>
__attribute__((target("sme2"))) BOLT_FORCE_INLINE void sme2_store(float* c, uint64_t ldc, uint32_t rows, svbool_t cols, bool load_c)
    __arm_streaming __arm_in("za") {
    for (uint32_t i = 0; i < rows; ++i) {
        svfloat32_t v = svread_hor_za32_f32_m(svdup_f32(0.0f), svptrue_b32(), kTile, i);
        if (load_c) v = svadd_f32_x(cols, svld1_f32(cols, c + i * ldc), v);
        svst1_f32(cols, c + i * ldc, v);
    }
}

// Up to 32 x 32 of C from one A panel and one B panel.
__attribute__((target("sme2"))) BOLT_FORCE_INLINE void sme2_square(const float* pa, const float* pb, uint32_t kc, float* c, uint64_t ldc,
                                                                    uint32_t mv, uint32_t nv, bool load_c)
    __arm_streaming __arm_out("za") {
    svzero_za();
    const svbool_t all = svptrue_b32();
    const svcount_t two = svptrue_c32();
    for (uint32_t k = 0; k < kc; ++k) {
        const svfloat32x2_t a = svld1_f32_x2(two, pa + uint64_t{k} * kGemmSme2Mr), b = svld1_f32_x2(two, pb + uint64_t{k} * kGemmSme2Nr);
        svmopa_za32_f32_m(0, all, all, svget2_f32(a, 0), svget2_f32(b, 0));
        svmopa_za32_f32_m(1, all, all, svget2_f32(a, 0), svget2_f32(b, 1));
        svmopa_za32_f32_m(2, all, all, svget2_f32(a, 1), svget2_f32(b, 0));
        svmopa_za32_f32_m(3, all, all, svget2_f32(a, 1), svget2_f32(b, 1));
    }
    const svbool_t left = svwhilelt_b32_u32(0u, nv), right = svwhilelt_b32_u32(16u, nv);
    const uint32_t top = mv < 16u ? mv : 16u;
    sme2_store<0>(c, ldc, top, left, load_c);
    if (nv > 16u) sme2_store<1>(c + 16, ldc, top, right, load_c);
    if (mv <= 16u) return;
    sme2_store<2>(c + 16u * ldc, ldc, mv - 16u, left, load_c);
    if (nv > 16u) sme2_store<3>(c + 16u * ldc + 16, ldc, mv - 16u, right, load_c);
}

// Up to 16 x 64 of C, for blocks of at most 16 rows: one A panel, two B
// panels, so all four tiles still work.
__attribute__((target("sme2"))) BOLT_FORCE_INLINE void sme2_wide(const float* pa, const float* pb0, const float* pb1, uint32_t kc, float* c,
                                                                  uint64_t ldc, uint32_t mv, uint32_t nv, bool load_c)
    __arm_streaming __arm_out("za") {
    svzero_za();
    const svbool_t all = svptrue_b32();
    const svcount_t two = svptrue_c32();
    for (uint32_t k = 0; k < kc; ++k) {
        const svfloat32_t a = svld1_f32(all, pa + uint64_t{k} * kGemmSme2Mr);
        const svfloat32x2_t l = svld1_f32_x2(two, pb0 + uint64_t{k} * kGemmSme2Nr), r = svld1_f32_x2(two, pb1 + uint64_t{k} * kGemmSme2Nr);
        svmopa_za32_f32_m(0, all, all, a, svget2_f32(l, 0));
        svmopa_za32_f32_m(1, all, all, a, svget2_f32(l, 1));
        svmopa_za32_f32_m(2, all, all, a, svget2_f32(r, 0));
        svmopa_za32_f32_m(3, all, all, a, svget2_f32(r, 1));
    }
    sme2_store<0>(c, ldc, mv, all, load_c);
    sme2_store<1>(c + 16, ldc, mv, all, load_c);
    sme2_store<2>(c + 32, ldc, mv, svwhilelt_b32_u32(32u, nv), load_c);
    if (nv > 48u) sme2_store<3>(c + 48, ldc, mv, svwhilelt_b32_u32(48u, nv), load_c);
}

// The whole block in one stay in streaming mode: entering it costs far more
// than a tile. No assert in here (abort is not streaming code).
__arm_locally_streaming __arm_new("za") __attribute__((target("sme2"))) inline void sme2_block(
    const float* pa, uint64_t pa_step, const float* pb, uint64_t pb_step, uint32_t kc, uint32_t m, uint32_t n, float* c, uint64_t ldc,
    bool load_c) noexcept {
    const uint32_t square_rows = m % kGemmSme2Mr != 0u && m % kGemmSme2Mr <= 16u ? m - m % kGemmSme2Mr : m;
    for (uint32_t j = 0; j < n; j += kGemmSme2Nr) {
        const uint32_t nv = n - j < kGemmSme2Nr ? n - j : kGemmSme2Nr;
        const float* bp = pb + (j / kGemmSme2Nr) * pb_step;
        for (uint32_t i = 0; i < square_rows; i += kGemmSme2Mr) {
            const uint32_t mv = m - i < kGemmSme2Mr ? m - i : kGemmSme2Mr;
            sme2_square(pa + (i / kGemmSme2Mr) * pa_step, bp, kc, c + i * ldc + j, ldc, mv, nv, load_c);
        }
    }
    if (square_rows == m) return;
    const float* ap = pa + (square_rows / kGemmSme2Mr) * pa_step;
    for (uint32_t j = 0; j < n; j += 2u * kGemmSme2Nr) {
        const uint32_t nv = n - j < 2u * kGemmSme2Nr ? n - j : 2u * kGemmSme2Nr;
        const float* bp = pb + (j / kGemmSme2Nr) * pb_step;
        float* cp = c + square_rows * ldc + j;
        if (nv <= kGemmSme2Nr) sme2_square(ap, bp, kc, cp, ldc, m - square_rows, nv, load_c);
        else sme2_wide(ap, bp, bp + pb_step, kc, cp, ldc, m - square_rows, nv, load_c);
    }
}

}  // namespace gemm_detail

// Probed once per process.
inline bool gemm_sme2_available() noexcept {
    static const bool available = gemm_detail::sme2_probe();
    return available;
}

#else

inline bool gemm_sme2_available() noexcept { return false; }

#endif  // BOLT_NN_HAS_SME2

}  // namespace nn
}  // namespace bolt
