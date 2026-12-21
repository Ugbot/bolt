// bolt/nn/gemm_ref.h — the naive GEMM (MAXX-104): triple loop, float
// accumulation in ascending k, no packing, one thread. It is the readable
// statement of what gemm() computes, a fallback for tiny shapes, and the
// baseline the bench compares against. Tests compare both against a double
// reference computed inside the test.

#pragma once

#include "bolt/nn/gemm.h"

#include <cassert>
#include <cstdint>

namespace bolt {
namespace nn {

namespace gemm_detail {

inline float load_any(const MatView& v, uint64_t r, uint64_t c) noexcept {
    if (v.dtype == DType::F32) return v.trans ? load<DType::F32, true>(v.data, v.ld, r, c)
                                              : load<DType::F32, false>(v.data, v.ld, r, c);
    return v.trans ? load<DType::F16, true>(v.data, v.ld, r, c)
                   : load<DType::F16, false>(v.data, v.ld, r, c);
}

}  // namespace gemm_detail

// Ignores packed_a / packed_b: reads the MatViews only.
inline bool gemm_ref(const GemmArgs& g) noexcept {
    assert(g.c != nullptr);
    if (!gemm_args_valid(g) || g.packed_a != nullptr || g.packed_b != nullptr) return false;
    for (uint32_t b = 0; b < g.batch; ++b) {
        MatView a = g.a;
        MatView bv = g.b;
        a.data = gemm_detail::offset_view(g.a, b * g.stride_a);
        bv.data = gemm_detail::offset_view(g.b, b * g.stride_b);
        float* c = g.c + b * g.stride_c;
        const float* bias = g.bias != nullptr ? g.bias + b * g.stride_bias : nullptr;
        for (uint32_t i = 0; i < g.m; ++i) {
            for (uint32_t j = 0; j < g.n; ++j) {
                float acc = 0.0f;
                for (uint32_t kk = 0; kk < g.k; ++kk) {
                    acc += gemm_detail::load_any(a, i, kk) * gemm_detail::load_any(bv, kk, j);
                }
                float out = g.accumulate ? c[i * g.ldc + j] + acc : acc;
                if (g.bias_mode == BiasMode::PerRow) out += bias[i];
                if (g.bias_mode == BiasMode::PerCol) out += bias[j];
                c[i * g.ldc + j] = out;
            }
        }
    }
    assert(g.batch >= 1u);
    return true;
}

}  // namespace nn
}  // namespace bolt
