// bolt/nn/posenc.h — the sinusoidal positional embeddings of HTDemucs'
// cross-transformer (demucs/transformer.py), MAXX-105.
//
// sin_embedding     = create_sin_embedding(length, dim, shift, max_period):
//                     out[t][i]          = cos(phase(t, i)),
//                     out[t][dim/2 + i]  = sin(phase(t, i)),  i < dim/2,
//                     phase = (shift + t) / max_period ** (i / (dim/2 - 1)).
// sin_embedding_2d  = create_2d_sin_embedding(d_model, height, width,
//                     max_period)[0]: [d_model][height][width]; the first
//                     d_model/2 channels encode the column (sin, cos
//                     interleaved), the rest the row.
//
// torch evaluates these in float32. To land on torch's values, every
// intermediate that torch rounds to float (the exponent ratio, the power,
// the div term, the phase) is rounded to float here too, and only the final
// sin / cos / exp / pow are evaluated in double (Bolt's fdlibm, so the bits
// are the same on every platform) and rounded once. The residual difference
// is torch's own float sin/cos/exp/pow ulp error.

#pragma once

#include "bolt/kernels/bolt_fdlibm_explog.h"
#include "bolt/kernels/bolt_fdlibm_trig.h"
#include "bolt/nn/nn_limits.h"

#include <cassert>
#include <cmath>
#include <cstdint>

namespace bolt {
namespace nn {

namespace posenc_detail {
namespace fd = ::bolt::kernels::fdlibm;
inline float sin_d(float x) noexcept { return static_cast<float>(fd::Sin::compute(double{x})); }
inline float cos_d(float x) noexcept { return static_cast<float>(fd::Cos::compute(double{x})); }
}  // namespace posenc_detail

// out: length x dim floats, row-major. dim even, >= 4.
inline bool sin_embedding(float* out, uint32_t length, uint32_t dim, uint32_t shift,
                          float max_period) noexcept {
    assert(out != nullptr);
    if (dim < 4u || dim % 2u != 0u || dim > kPosEncMaxDim || length > kNnMaxDim) return false;
    const uint32_t half = dim / 2u;
    for (uint32_t i = 0; i < half; ++i) {
        const float ratio = static_cast<float>(i) / static_cast<float>(half - 1u);
        const double lp = posenc_detail::fd::Log::compute(static_cast<double>(max_period));
        const float denom = static_cast<float>(posenc_detail::fd::Exp::compute(double{ratio} * lp));
        for (uint32_t t = 0; t < length; ++t) {
            const float pos = static_cast<float>(shift + t);
            const float phase = pos / denom;
            out[static_cast<uint64_t>(t) * dim + i] = posenc_detail::cos_d(phase);
            out[static_cast<uint64_t>(t) * dim + half + i] = posenc_detail::sin_d(phase);
        }
    }
    assert(half >= 2u);
    return true;
}

// out: d_model x height x width floats. d_model a multiple of 4.
inline bool sin_embedding_2d(float* out, uint32_t d_model, uint32_t height, uint32_t width,
                             float max_period) noexcept {
    assert(out != nullptr);
    if (d_model < 4u || d_model % 4u != 0u || d_model > kPosEncMaxDim) return false;
    if (height == 0u || width == 0u || height > kNnMaxDim || width > kNnMaxDim) return false;
    const uint32_t half = d_model / 2u;
    const uint64_t plane = static_cast<uint64_t>(height) * width;
    // div_term = exp(arange(0, half, 2) * -(log(max_period) / half)), float.
    const float coef = static_cast<float>(-(posenc_detail::fd::Log::compute(double{max_period}) / static_cast<double>(half)));
    for (uint32_t k = 0; k < half / 2u; ++k) {
        const float arg = static_cast<float>(2u * k) * coef;
        const float div = static_cast<float>(posenc_detail::fd::Exp::compute(double{arg}));
        float* sw = out + static_cast<uint64_t>(2u * k) * plane;
        float* cw = out + static_cast<uint64_t>(2u * k + 1u) * plane;
        float* sh = out + static_cast<uint64_t>(half + 2u * k) * plane;
        float* ch = out + static_cast<uint64_t>(half + 2u * k + 1u) * plane;
        for (uint32_t h = 0; h < height; ++h) {
            const float ph = static_cast<float>(h) * div;
            for (uint32_t w = 0; w < width; ++w) {
                const float pw = static_cast<float>(w) * div;
                const uint64_t at = static_cast<uint64_t>(h) * width + w;
                sw[at] = posenc_detail::sin_d(pw);
                cw[at] = posenc_detail::cos_d(pw);
                sh[at] = posenc_detail::sin_d(ph);
                ch[at] = posenc_detail::cos_d(ph);
            }
        }
    }
    assert(half % 2u == 0u);
    return true;
}

}  // namespace nn
}  // namespace bolt
