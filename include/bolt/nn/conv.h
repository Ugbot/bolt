// bolt/nn/conv.h — 1-D / 2-D convolution and transposed convolution for
// bolt::nn (MAXX-105), as im2col / col2im around gemm().
//
// Layouts are torch's, channels-first, one batch item per call (batch is a
// loop or a GEMM batch at the caller; Demucs runs one item per chunk):
//
//   conv1d            x [Cin][L]       w [Cout][Cin/g][K]        y [Cout][Lo]
//   conv2d            x [Cin][H][W]    w [Cout][Cin/g][Kh][Kw]   y [Cout][Ho][Wo]
//   conv_transpose1d  x [Cin][L]       w [Cin][Cout/g][K]        y [Cout][Lo]
//   conv_transpose2d  x [Cin][H][W]    w [Cin][Cout/g][Kh][Kw]   y [Cout][Ho][Wo]
//
// conv1d is conv2d with H = 1. Forward conv: cols = im2col(x) is
// (Cin/g * Kh*Kw) x (Ho*Wo); y_g = W_g * cols_g (+ bias), one GEMM batch item
// per group. A 1x1, stride-1, unpadded conv skips im2col (B = x).
// Transposed conv: cols = W_g^T * x_g is (Cout/g * Kh*Kw) x (H*W); col2im
// scatters it into y (bias first). col2im runs one output channel per task,
// taps in a fixed order, so it is deterministic for any slot count.
//
// Weights: f32 or f16 (MatView dtype), or prepacked once with
// conv*_prepack_weights() and passed as `packed_w` (then `w` may be null).
// No allocation: the caller passes conv*_workspace_floats() floats.

#pragma once

#include "bolt/nn/gemm.h"
#include "bolt/nn/nn_limits.h"
#include "bolt/nn/nn_parallel.h"

#include <cassert>
#include <cstdint>

namespace bolt {
namespace nn {

struct ConvShape {
    uint32_t cin, cout;
    uint32_t h, w;            // input extent (h = 1 for 1-D)
    uint32_t kh, kw;          // kernel (kh = 1 for 1-D)
    uint32_t sh, sw;          // stride
    uint32_t ph, pw;          // zero padding (both sides)
    uint32_t dh, dw;          // dilation
    uint32_t oph, opw;        // output_padding (transposed only)
    uint32_t groups;
};

inline ConvShape conv1d_shape(uint32_t cin, uint32_t cout, uint32_t length, uint32_t k,
                              uint32_t stride, uint32_t pad, uint32_t dilation,
                              uint32_t groups) noexcept {
    return ConvShape{cin, cout, 1u, length, 1u, k, 1u, stride, 0u, pad, 1u, dilation, 0u, 0u, groups};
}

namespace conv_detail {

inline bool shape_ok(const ConvShape& s) noexcept {
    if (s.cin == 0u || s.cout == 0u || s.h == 0u || s.w == 0u || s.groups == 0u) return false;
    if (s.groups > kConvMaxGroups || s.cin % s.groups != 0u || s.cout % s.groups != 0u) return false;
    if (s.kh == 0u || s.kw == 0u || s.kh > kConvMaxKernel || s.kw > kConvMaxKernel) return false;
    if (s.sh == 0u || s.sw == 0u || s.sh > kConvMaxStride || s.sw > kConvMaxStride) return false;
    if (s.dh == 0u || s.dw == 0u || s.cin > kNnMaxDim || s.cout > kNnMaxDim) return false;
    return s.h <= kNnMaxDim && s.w <= kNnMaxDim;
}

inline uint32_t out_extent(uint32_t in, uint32_t k, uint32_t s, uint32_t p, uint32_t d) noexcept {
    const int64_t span = static_cast<int64_t>(d) * (k - 1u) + 1;
    const int64_t num = static_cast<int64_t>(in) + 2 * static_cast<int64_t>(p) - span;
    return num < 0 ? 0u : static_cast<uint32_t>(num / s + 1);
}

inline uint32_t out_extent_t(uint32_t in, uint32_t k, uint32_t s, uint32_t p, uint32_t d,
                             uint32_t op) noexcept {
    const int64_t v = (static_cast<int64_t>(in) - 1) * s - 2 * static_cast<int64_t>(p) +
                      static_cast<int64_t>(d) * (k - 1u) + op + 1;
    return v <= 0 ? 0u : static_cast<uint32_t>(v);
}

}  // namespace conv_detail

inline uint32_t conv_out_h(const ConvShape& s) noexcept {
    return conv_detail::out_extent(s.h, s.kh, s.sh, s.ph, s.dh);
}
inline uint32_t conv_out_w(const ConvShape& s) noexcept {
    return conv_detail::out_extent(s.w, s.kw, s.sw, s.pw, s.dw);
}
inline uint32_t conv_transpose_out_h(const ConvShape& s) noexcept {
    return conv_detail::out_extent_t(s.h, s.kh, s.sh, s.ph, s.dh, s.oph);
}
inline uint32_t conv_transpose_out_w(const ConvShape& s) noexcept {
    return conv_detail::out_extent_t(s.w, s.kw, s.sw, s.pw, s.dw, s.opw);
}

namespace conv_detail {

inline bool is_pointwise(const ConvShape& s) noexcept {
    return s.kh == 1u && s.kw == 1u && s.sh == 1u && s.sw == 1u && s.ph == 0u && s.pw == 0u;
}

// GEMM of one forward conv: per group, A = W_g (cout/g x K), B = cols_g.
inline GemmArgs forward_gemm(const ConvShape& s, MatView w, const float* packed_w, const float* b_src,
                             uint64_t ldb, float* y, const float* bias) noexcept {
    const uint32_t cog = s.cout / s.groups, cig = s.cin / s.groups;
    const uint32_t kk = cig * s.kh * s.kw;
    const uint32_t n = conv_out_h(s) * conv_out_w(s);
    GemmArgs g = gemm_args(cog, n, kk, w, mat_f32(b_src, ldb), y, n);
    g.batch = s.groups;
    g.stride_a = static_cast<uint64_t>(cog) * kk;
    g.stride_b = static_cast<uint64_t>(kk) * ldb;
    g.stride_c = static_cast<uint64_t>(cog) * n;
    g.packed_a = packed_w;
    g.packed_a_stride = packed_w != nullptr ? gemm_packed_a_floats(cog, kk) : 0u;
    g.bias = bias;
    g.bias_mode = bias != nullptr ? BiasMode::PerRow : BiasMode::None;
    g.stride_bias = cog;
    return g;
}

struct Im2colJob {
    const ConvShape* s;
    const float* x;
    float* cols;
    uint32_t ho, wo;
};

// One cols row: input channel ci, tap (ki, kj).
inline void im2col_row(const Im2colJob* j, uint32_t row) noexcept {
    const ConvShape& s = *j->s;
    const uint32_t taps = s.kh * s.kw;
    const uint32_t ci = row / taps, ki = (row % taps) / s.kw, kj = row % s.kw;
    const float* xc = j->x + static_cast<uint64_t>(ci) * s.h * s.w;
    float* out = j->cols + static_cast<uint64_t>(row) * j->ho * j->wo;
    for (uint32_t oh = 0; oh < j->ho; ++oh) {
        const int64_t ih = static_cast<int64_t>(oh) * s.sh + static_cast<int64_t>(ki) * s.dh - s.ph;
        const bool hin = ih >= 0 && ih < static_cast<int64_t>(s.h);
        for (uint32_t ow = 0; ow < j->wo; ++ow) {
            const int64_t iw = static_cast<int64_t>(ow) * s.sw + static_cast<int64_t>(kj) * s.dw - s.pw;
            const bool in = hin && iw >= 0 && iw < static_cast<int64_t>(s.w);
            out[static_cast<uint64_t>(oh) * j->wo + ow] = in ? xc[ih * s.w + iw] : 0.0f;
        }
    }
    assert(ci < s.cin);
}

inline void im2col_task(const void* job, uint64_t row, uint32_t) noexcept {
    im2col_row(static_cast<const Im2colJob*>(job), static_cast<uint32_t>(row));
}

}  // namespace conv_detail

// Floats of workspace conv2d / conv1d needs (im2col + GEMM packing).
inline uint64_t conv_workspace_floats(const ConvShape& s, bool weights_prepacked) noexcept {
    if (!conv_detail::shape_ok(s)) return 0u;
    const uint64_t n = static_cast<uint64_t>(conv_out_h(s)) * conv_out_w(s);
    const uint64_t kk = static_cast<uint64_t>(s.cin / s.groups) * s.kh * s.kw;
    const uint64_t cols = conv_detail::is_pointwise(s) ? 0u : static_cast<uint64_t>(s.cin) * s.kh * s.kw * n;
    uint64_t pack = static_cast<uint64_t>(s.groups) * gemm_packed_b_floats(static_cast<uint32_t>(kk), static_cast<uint32_t>(n));
    if (!weights_prepacked) pack += s.groups * gemm_packed_a_floats(s.cout / s.groups, static_cast<uint32_t>(kk));
    return cols + pack;
}

// Floats conv_prepack_weights writes.
inline uint64_t conv_packed_weight_floats(const ConvShape& s) noexcept {
    const uint32_t kk = (s.cin / s.groups) * s.kh * s.kw;
    return static_cast<uint64_t>(s.groups) * gemm_packed_a_floats(s.cout / s.groups, kk);
}

// Pack forward-conv weights (w [Cout][Cin/g][Kh][Kw], row-major) once.
inline bool conv_prepack_weights(const ConvShape& s, MatView w, float* out,
                                 const NnParallel* par) noexcept {
    assert(out != nullptr && w.data != nullptr);
    if (!conv_detail::shape_ok(s) || w.trans) return false;
    const uint32_t cog = s.cout / s.groups, kk = (s.cin / s.groups) * s.kh * s.kw;
    for (uint32_t g = 0; g < s.groups; ++g) {
        MatView wg = w;
        wg.ld = kk;
        wg.data = gemm_detail::offset_view(w, static_cast<uint64_t>(g) * cog * kk);
        gemm_pack_a(wg, cog, kk, out + g * gemm_packed_a_floats(cog, kk), par);
    }
    return true;
}

// y [Cout][Ho][Wo] = conv(x) (+ bias[Cout] when bias != null).
inline bool conv2d(const ConvShape& s, const float* x, MatView w, const float* packed_w,
                   const float* bias, float* y, float* workspace, uint64_t workspace_floats,
                   const NnParallel* par) noexcept {
    assert(x != nullptr && y != nullptr);
    assert(packed_w != nullptr || w.data != nullptr);
    if (!conv_detail::shape_ok(s) || conv_out_h(s) == 0u || conv_out_w(s) == 0u) return false;
    if (workspace_floats < conv_workspace_floats(s, packed_w != nullptr)) return false;
    const uint32_t ho = conv_out_h(s), wo = conv_out_w(s);
    const uint64_t n = static_cast<uint64_t>(ho) * wo;
    w.ld = static_cast<uint64_t>(s.cin / s.groups) * s.kh * s.kw;
    w.trans = false;
    const float* b_src = x;
    float* ws = workspace;
    if (!conv_detail::is_pointwise(s)) {
        conv_detail::Im2colJob j{&s, x, workspace, ho, wo};
        const uint32_t rows = s.cin * s.kh * s.kw;
        nn_for(par, rows, &conv_detail::im2col_task, &j);
        b_src = workspace;
        ws += static_cast<uint64_t>(rows) * n;
    }
    const GemmArgs g = conv_detail::forward_gemm(s, w, packed_w, b_src, n, y, bias);
    const uint64_t used = static_cast<uint64_t>(ws - workspace);
    return gemm(g, ws, workspace_floats - used, par);
}

inline bool conv1d(const ConvShape& s, const float* x, MatView w, const float* packed_w,
                   const float* bias, float* y, float* workspace, uint64_t workspace_floats,
                   const NnParallel* par) noexcept {
    assert(s.h == 1u && s.kh == 1u);
    assert(x != nullptr && y != nullptr);
    return conv2d(s, x, w, packed_w, bias, y, workspace, workspace_floats, par);
}

// ---- transposed --------------------------------------------------------------

namespace conv_detail {

struct Col2imJob {
    const ConvShape* s;
    const float* cols;   // [g][Cout/g * Kh*Kw][H*W]
    const float* bias;
    float* y;
    uint32_t ho, wo;
};

// dst[first + i * step] += src[i] for every i < n that lands in [0, extent).
inline void scatter_add(const float* BOLT_RESTRICT src, uint32_t n, int64_t first, int64_t step, int64_t extent,
                        float* BOLT_RESTRICT dst) noexcept {
    assert(src != nullptr && dst != nullptr && step >= 1);
    const int64_t lo = first < 0 ? (step - 1 - first) / step : 0;
    int64_t hi = first < extent ? (extent - 1 - first) / step + 1 : 0;
    if (hi > static_cast<int64_t>(n)) hi = n;
    if (step == 1) {
        for (int64_t i = lo; i < hi; ++i) dst[first + i] += src[i];
    } else {
        for (int64_t i = lo; i < hi; ++i) dst[first + i * step] += src[i];
    }
}

// Output channel co: bias, then every tap's contribution in (ih, ki, kj, iw)
// order: an output row gets its taps from ascending input rows.
inline void col2im_task(const void* job, uint64_t co, uint32_t) noexcept {
    const Col2imJob* j = static_cast<const Col2imJob*>(job);
    const ConvShape& s = *j->s;
    assert(co < s.cout);
    const uint64_t plane = static_cast<uint64_t>(j->ho) * j->wo, in_plane = static_cast<uint64_t>(s.h) * s.w;
    float* yc = j->y + co * plane;
    const float b = j->bias != nullptr ? j->bias[co] : 0.0f;
    for (uint64_t i = 0; i < plane; ++i) yc[i] = b;
    for (uint32_t ih = 0; ih < s.h; ++ih) {
        for (uint32_t ki = 0; ki < s.kh; ++ki) {
            const int64_t oh = static_cast<int64_t>(ih) * s.sh + static_cast<int64_t>(ki) * s.dh - s.ph;
            if (oh < 0 || oh >= static_cast<int64_t>(j->ho)) continue;
            for (uint32_t kj = 0; kj < s.kw; ++kj) {
                const float* src = j->cols + ((co * s.kh + ki) * s.kw + kj) * in_plane + static_cast<uint64_t>(ih) * s.w;
                scatter_add(src, s.w, static_cast<int64_t>(kj) * s.dw - s.pw, s.sw, j->wo, yc + oh * j->wo);
            }
        }
    }
}

}  // namespace conv_detail

inline uint64_t conv_transpose_workspace_floats(const ConvShape& s, bool weights_prepacked) noexcept {
    if (!conv_detail::shape_ok(s)) return 0u;
    const uint32_t m = (s.cout / s.groups) * s.kh * s.kw, cig = s.cin / s.groups;
    const uint32_t n = s.h * s.w;
    const uint64_t cols = static_cast<uint64_t>(s.cout) * s.kh * s.kw * n;
    uint64_t pack = static_cast<uint64_t>(s.groups) * gemm_packed_b_floats(cig, n);
    if (!weights_prepacked) pack += s.groups * gemm_packed_a_floats(m, cig);
    return cols + pack;
}

inline uint64_t conv_transpose_packed_weight_floats(const ConvShape& s) noexcept {
    const uint32_t m = (s.cout / s.groups) * s.kh * s.kw;
    return static_cast<uint64_t>(s.groups) * gemm_packed_a_floats(m, s.cin / s.groups);
}

// Pack transposed-conv weights (w [Cin][Cout/g][Kh][Kw]) once, as W_g^T.
inline bool conv_transpose_prepack_weights(const ConvShape& s, MatView w, float* out,
                                           const NnParallel* par) noexcept {
    assert(out != nullptr && w.data != nullptr);
    if (!conv_detail::shape_ok(s) || w.trans) return false;
    const uint32_t m = (s.cout / s.groups) * s.kh * s.kw, cig = s.cin / s.groups;
    for (uint32_t g = 0; g < s.groups; ++g) {
        MatView wg = w;
        wg.ld = m;
        wg.trans = true;  // stored [cig][m]; A = W^T is m x cig
        wg.data = gemm_detail::offset_view(w, static_cast<uint64_t>(g) * cig * m);
        gemm_pack_a(wg, m, cig, out + g * gemm_packed_a_floats(m, cig), par);
    }
    return true;
}

// y [Cout][Ho][Wo] = conv_transpose(x) (+ bias).
inline bool conv_transpose2d(const ConvShape& s, const float* x, MatView w, const float* packed_w,
                             const float* bias, float* y, float* workspace, uint64_t workspace_floats,
                             const NnParallel* par) noexcept {
    assert(x != nullptr && y != nullptr && workspace != nullptr);
    assert(packed_w != nullptr || w.data != nullptr);
    const uint32_t ho = conv_transpose_out_h(s), wo = conv_transpose_out_w(s);
    if (!conv_detail::shape_ok(s) || ho == 0u || wo == 0u) return false;
    if (workspace_floats < conv_transpose_workspace_floats(s, packed_w != nullptr)) return false;
    const uint32_t m = (s.cout / s.groups) * s.kh * s.kw, cig = s.cin / s.groups, n = s.h * s.w;
    w.ld = m;
    w.trans = true;
    GemmArgs g = gemm_args(m, n, cig, w, mat_f32(x, n), workspace, n);
    g.batch = s.groups;
    g.stride_a = static_cast<uint64_t>(cig) * m;
    g.stride_b = static_cast<uint64_t>(cig) * n;
    g.stride_c = static_cast<uint64_t>(m) * n;
    g.packed_a = packed_w;
    g.packed_a_stride = packed_w != nullptr ? gemm_packed_a_floats(m, cig) : 0u;
    const uint64_t cols = static_cast<uint64_t>(s.groups) * m * n;
    if (!gemm(g, workspace + cols, workspace_floats - cols, par)) return false;
    conv_detail::Col2imJob j{&s, workspace, bias, y, ho, wo};
    nn_for(par, s.cout, &conv_detail::col2im_task, &j);
    return true;
}

inline bool conv_transpose1d(const ConvShape& s, const float* x, MatView w, const float* packed_w,
                             const float* bias, float* y, float* workspace, uint64_t workspace_floats,
                             const NnParallel* par) noexcept {
    assert(s.h == 1u && s.kh == 1u);
    assert(x != nullptr && y != nullptr);
    return conv_transpose2d(s, x, w, packed_w, bias, y, workspace, workspace_floats, par);
}

}  // namespace nn
}  // namespace bolt
