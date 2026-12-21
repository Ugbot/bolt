// bolt/nn/gemm_ukernel.h — GEMM micro-kernels over packed panels (MAXX-104).
//
// One call computes an MR x NR (8 x 12) block of C from KC steps of packed A
// (kc x MR floats, k-major) and packed B (kc x NR floats, k-major):
//
//     acc[i][j] = sum_{kk < kc} pa[kk*MR + i] * pb[kk*NR + j]   (kk ascending)
//     C[i][j]   = load_c ? C[i][j] + acc[i][j] : acc[i][j]       (i < mv, j < nv)
//
// Every ISA path sums each element in the same order, starting from zero, so
// the paths differ only in FMA contraction. Paths are picked at compile time
// with the DSP ISA tags (dsp_isa.h): IsaNeon on AArch64, IsaScalar elsewhere
// (clang and MSVC auto-vectorise its j loop).

#pragma once

#include "bolt/bolt_port.h"
#include "bolt/kernels/dsp/dsp_isa.h"
#include "bolt/nn/nn_limits.h"

#if BOLT_DSP_HAS_NEON
#include <arm_neon.h>
#endif

#include <cassert>
#include <cstdint>

namespace bolt {
namespace nn {

using IsaScalar = ::bolt::dsp::IsaScalar;
using IsaNeon = ::bolt::dsp::IsaNeon;
using DefaultIsa = ::bolt::dsp::DefaultIsa;

namespace gemm_detail {

// Write (or add) the first mv x nv entries of a dense MR x NR tile into C.
inline void store_tile(const float* BOLT_RESTRICT acc, float* BOLT_RESTRICT c, uint64_t ldc,
                       uint32_t mv, uint32_t nv, bool load_c) noexcept {
    assert(mv <= kGemmMr && nv <= kGemmNr);
    assert(c != nullptr);
    for (uint32_t i = 0; i < mv; ++i) {
        float* cr = c + i * ldc;
        const float* ar = acc + i * kGemmNr;
        if (load_c) {
            for (uint32_t j = 0; j < nv; ++j) cr[j] += ar[j];
        } else {
            for (uint32_t j = 0; j < nv; ++j) cr[j] = ar[j];
        }
    }
}

}  // namespace gemm_detail

template <class Isa>
struct GemmUkernel;

template <>
struct GemmUkernel<IsaScalar> {
    static void run(uint32_t kc, const float* BOLT_RESTRICT pa, const float* BOLT_RESTRICT pb,
                    float* BOLT_RESTRICT c, uint64_t ldc, uint32_t mv, uint32_t nv,
                    bool load_c) noexcept {
        assert(pa != nullptr && pb != nullptr && c != nullptr);
        assert(mv >= 1u && mv <= kGemmMr && nv >= 1u && nv <= kGemmNr);
        float acc[kGemmMr * kGemmNr];
        for (uint32_t i = 0; i < kGemmMr * kGemmNr; ++i) acc[i] = 0.0f;
        for (uint32_t kk = 0; kk < kc; ++kk) {
            const float* a = pa + static_cast<uint64_t>(kk) * kGemmMr;
            const float* b = pb + static_cast<uint64_t>(kk) * kGemmNr;
            for (uint32_t i = 0; i < kGemmMr; ++i) {
                const float ai = a[i];
                float* ar = acc + i * kGemmNr;
                for (uint32_t j = 0; j < kGemmNr; ++j) ar[j] += ai * b[j];
            }
        }
        gemm_detail::store_tile(acc, c, ldc, mv, nv, load_c);
    }
};

#if BOLT_DSP_HAS_NEON

// 8 x 12 tile in 24 q-registers. A row i is lane (i & 3) of a0 (i < 4) or a1.
#define BOLT_NN_UK_ROW(r, av, lane)                     \
    c##r##0 = vfmaq_laneq_f32(c##r##0, b0, av, lane);   \
    c##r##1 = vfmaq_laneq_f32(c##r##1, b1, av, lane);   \
    c##r##2 = vfmaq_laneq_f32(c##r##2, b2, av, lane)

#define BOLT_NN_UK_DECL(r) \
    float32x4_t c##r##0 = vdupq_n_f32(0.0f), c##r##1 = c##r##0, c##r##2 = c##r##0

#define BOLT_NN_UK_SPILL(r)                   \
    vst1q_f32(t + (r) * kGemmNr + 0, c##r##0); \
    vst1q_f32(t + (r) * kGemmNr + 4, c##r##1); \
    vst1q_f32(t + (r) * kGemmNr + 8, c##r##2)

#define BOLT_NN_UK_STORE(r)                                                     \
    do {                                                                        \
        float* cr = c + static_cast<uint64_t>(r) * ldc;                         \
        if (load_c) {                                                           \
            vst1q_f32(cr + 0, vaddq_f32(vld1q_f32(cr + 0), c##r##0));           \
            vst1q_f32(cr + 4, vaddq_f32(vld1q_f32(cr + 4), c##r##1));           \
            vst1q_f32(cr + 8, vaddq_f32(vld1q_f32(cr + 8), c##r##2));           \
        } else {                                                                \
            vst1q_f32(cr + 0, c##r##0);                                         \
            vst1q_f32(cr + 4, c##r##1);                                         \
            vst1q_f32(cr + 8, c##r##2);                                         \
        }                                                                       \
    } while (0)

template <>
struct GemmUkernel<IsaNeon> {
    static void run(uint32_t kc, const float* BOLT_RESTRICT pa, const float* BOLT_RESTRICT pb,
                    float* BOLT_RESTRICT c, uint64_t ldc, uint32_t mv, uint32_t nv,
                    bool load_c) noexcept {
        assert(pa != nullptr && pb != nullptr && c != nullptr);
        assert(mv >= 1u && mv <= kGemmMr && nv >= 1u && nv <= kGemmNr);
        BOLT_NN_UK_DECL(0); BOLT_NN_UK_DECL(1); BOLT_NN_UK_DECL(2); BOLT_NN_UK_DECL(3);
        BOLT_NN_UK_DECL(4); BOLT_NN_UK_DECL(5); BOLT_NN_UK_DECL(6); BOLT_NN_UK_DECL(7);
        for (uint32_t kk = 0; kk < kc; ++kk) {
            const float32x4_t a0 = vld1q_f32(pa);
            const float32x4_t a1 = vld1q_f32(pa + 4);
            const float32x4_t b0 = vld1q_f32(pb);
            const float32x4_t b1 = vld1q_f32(pb + 4);
            const float32x4_t b2 = vld1q_f32(pb + 8);
            BOLT_NN_UK_ROW(0, a0, 0); BOLT_NN_UK_ROW(1, a0, 1);
            BOLT_NN_UK_ROW(2, a0, 2); BOLT_NN_UK_ROW(3, a0, 3);
            BOLT_NN_UK_ROW(4, a1, 0); BOLT_NN_UK_ROW(5, a1, 1);
            BOLT_NN_UK_ROW(6, a1, 2); BOLT_NN_UK_ROW(7, a1, 3);
            pa += kGemmMr;
            pb += kGemmNr;
        }
        if (mv == kGemmMr && nv == kGemmNr) {
            BOLT_NN_UK_STORE(0); BOLT_NN_UK_STORE(1); BOLT_NN_UK_STORE(2); BOLT_NN_UK_STORE(3);
            BOLT_NN_UK_STORE(4); BOLT_NN_UK_STORE(5); BOLT_NN_UK_STORE(6); BOLT_NN_UK_STORE(7);
            return;
        }
        float t[kGemmMr * kGemmNr];
        BOLT_NN_UK_SPILL(0); BOLT_NN_UK_SPILL(1); BOLT_NN_UK_SPILL(2); BOLT_NN_UK_SPILL(3);
        BOLT_NN_UK_SPILL(4); BOLT_NN_UK_SPILL(5); BOLT_NN_UK_SPILL(6); BOLT_NN_UK_SPILL(7);
        gemm_detail::store_tile(t, c, ldc, mv, nv, load_c);
    }
};

#undef BOLT_NN_UK_ROW
#undef BOLT_NN_UK_DECL
#undef BOLT_NN_UK_SPILL
#undef BOLT_NN_UK_STORE

#endif  // BOLT_DSP_HAS_NEON

}  // namespace nn
}  // namespace bolt
