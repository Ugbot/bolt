// bolt/nn/conv_blocked.h — forward conv without the im2col matrix (MAXX-107).
//
// conv2d (conv.h) writes every column of im2col(x), packs them, then
// multiplies: two extra trips through memory for a matrix kernel-taps times
// the image. Here a task owns NC output positions of one group and, per KC
// slice of taps, gathers just those columns straight into B panels in its
// slot's scratch and multiplies them by the prepacked weights while they are
// in cache. The sums are those of conv2d, in the same order: the same bits.

#pragma once

#include "bolt/nn/conv.h"

#include <cassert>
#include <cstdint>
#include <cstring>

namespace bolt {
namespace nn {

namespace conv_detail {

// One slot's packed columns: a KC x NC slice.
inline constexpr uint64_t kBlockedSlotFloats = uint64_t{kGemmKc} * kGemmNc;

struct BlockedJob {
    const ConvShape* s;
    const GemmKernel* kern;
    const float* x;
    const float* packed_w;
    const float* bias;
    float* y;
    float* scratch;
    uint32_t cog, taps;    // GEMM m and k of one group
    uint32_t wo;
    uint64_t positions;    // GEMM n: output positions of the image
    uint64_t blocks;       // tasks per group
};

// out[i] = line[first + i * step], zero outside [0, w).
inline void gather(const float* line, int64_t w, int64_t first, int64_t step, uint32_t n, float* BOLT_RESTRICT out) noexcept {
    assert(line != nullptr && step >= 1 && n >= 1u);
    int64_t lo = first < 0 ? (step - 1 - first) / step : 0;
    int64_t hi = first < w ? (w - 1 - first) / step + 1 : 0;
    if (lo > n) lo = n;
    if (hi > n) hi = n;
    if (hi < lo) hi = lo;
    for (int64_t i = 0; i < lo; ++i) out[i] = 0.0f;
    if (step == 1) {
        if (hi > lo) std::memcpy(out + lo, line + first + lo, static_cast<size_t>(hi - lo) * sizeof(float));
    } else {
        for (int64_t i = lo; i < hi; ++i) out[i] = line[first + i * step];
    }
    for (int64_t i = hi; i < n; ++i) out[i] = 0.0f;
}

// Tap `k` of group input `xg` at output positions [p0, p0 + n).
inline void tap_values(const BlockedJob& j, const float* xg, uint32_t k, uint64_t p0, uint32_t n, float* out) noexcept {
    const ConvShape& s = *j.s;
    const uint32_t ci = k / (s.kh * s.kw), ki = k / s.kw % s.kh, kj = k % s.kw;
    const float* xc = xg + static_cast<uint64_t>(ci) * s.h * s.w;
    for (uint32_t done = 0; done < n;) {
        const uint64_t oh = (p0 + done) / j.wo;
        const uint32_t ow = static_cast<uint32_t>((p0 + done) % j.wo);
        const uint32_t run = j.wo - ow < n - done ? j.wo - ow : n - done;
        const int64_t ih = static_cast<int64_t>(oh) * s.sh + static_cast<int64_t>(ki) * s.dh - s.ph;
        const int64_t first = static_cast<int64_t>(ow) * s.sw + static_cast<int64_t>(kj) * s.dw - s.pw;
        if (ih >= 0 && ih < static_cast<int64_t>(s.h)) gather(xc + ih * s.w, s.w, first, s.sw, run, out + done);
        else std::memset(out + done, 0, run * sizeof(float));
        done += run;
    }
}

// Taps [k0, k0 + kc) at positions [p0, p0 + n) as B panels.
inline void pack_taps(const BlockedJob& j, const float* xg, uint32_t k0, uint32_t kc, uint64_t p0, uint32_t n, float* out) noexcept {
    assert(n >= 1u && n <= kGemmNc && kc >= 1u && kc <= kGemmKc);
    const uint32_t nr = j.kern->nr;
    const bool pointwise = is_pointwise(*j.s);
    float line[kGemmNc];
    for (uint32_t kk = 0; kk < kc; ++kk) {
        const float* src = xg + (k0 + kk) * j.positions + p0;  // 1 x 1: the row itself
        if (!pointwise) {
            tap_values(j, xg, k0 + kk, p0, n, line);
            src = line;
        }
        for (uint32_t c = 0; c < n; c += nr) {
            float* o = out + static_cast<uint64_t>(c) * kc + static_cast<uint64_t>(kk) * nr;
            const uint32_t live = n - c < nr ? n - c : nr;
            gemm_detail::copy_row(src + c, o, live);
            for (uint32_t l = live; l < nr; ++l) o[l] = 0.0f;
        }
    }
}

inline void blocked_task(const void* job, uint64_t t, uint32_t slot) noexcept {
    const BlockedJob& j = *static_cast<const BlockedJob*>(job);
    const ConvShape& s = *j.s;
    const uint64_t g = t / j.blocks, p0 = t % j.blocks * kGemmNc;
    assert(g < s.groups && p0 < j.positions);
    const uint32_t n = j.positions - p0 < kGemmNc ? static_cast<uint32_t>(j.positions - p0) : kGemmNc;
    const float* xg = j.x + g * (s.cin / s.groups) * s.h * s.w;
    const float* pw = j.packed_w + g * gemm_packed_a_floats(j.cog, j.taps);
    float* scratch = j.scratch + slot * kBlockedSlotFloats;
    GemmBlock b{};
    b.pa_step = static_cast<uint64_t>(j.kern->mr) * j.taps;
    b.pb = scratch;
    b.m = j.cog;
    b.n = n;
    b.c = j.y + g * j.cog * j.positions + p0;
    b.ldc = j.positions;
    for (uint32_t k0 = 0; k0 < j.taps; k0 += kGemmKc) {
        b.kc = j.taps - k0 < kGemmKc ? j.taps - k0 : kGemmKc;
        b.pa = pw + static_cast<uint64_t>(k0) * j.kern->mr;
        b.pb_step = static_cast<uint64_t>(j.kern->nr) * b.kc;
        b.load_c = k0 > 0u;
        pack_taps(j, xg, k0, b.kc, p0, n, scratch);
        j.kern->block(b);
    }
    if (j.bias != nullptr) gemm_detail::add_bias(b.c, b.ldc, 0u, b.m, 0u, n, j.bias + g * j.cog, BiasMode::PerRow);
}

}  // namespace conv_detail

// Floats of workspace conv2d_blocked needs on at most `max_slots` slots.
inline uint64_t conv_blocked_workspace_floats(const ConvShape& s, uint32_t max_slots) noexcept {
    if (!conv_detail::shape_ok(s) || max_slots == 0u) return 0u;
    return conv_packed_weight_floats(s) + max_slots * conv_detail::kBlockedSlotFloats;
}

// y [Cout][Ho][Wo] = conv(x) (+ bias), as conv2d. `w` is packed into the
// workspace first. False on a bad shape or a short workspace.
inline bool conv2d_blocked(const ConvShape& s, const float* x, MatView w, const float* bias, float* y, float* workspace,
                           uint64_t workspace_floats, const NnParallel* par) noexcept {
    assert(x != nullptr && y != nullptr && workspace != nullptr && w.data != nullptr);
    if (!conv_detail::shape_ok(s) || conv_out_h(s) == 0u || conv_out_w(s) == 0u) return false;
    const uint32_t slots = nn_max_slots(par);
    if (workspace_floats < conv_blocked_workspace_floats(s, slots) || !conv_prepack_weights(s, w, workspace, par)) return false;
    conv_detail::BlockedJob j{};
    j.s = &s;
    j.kern = &gemm_default_kernel();
    j.x = x;
    j.packed_w = workspace;
    j.bias = bias;
    j.y = y;
    j.scratch = workspace + conv_packed_weight_floats(s);
    j.cog = s.cout / s.groups;
    j.taps = (s.cin / s.groups) * s.kh * s.kw;
    j.wo = conv_out_w(s);
    j.positions = static_cast<uint64_t>(conv_out_h(s)) * j.wo;
    j.blocks = (j.positions + kGemmNc - 1u) / kGemmNc;
    nn_for(par, s.groups * j.blocks, &conv_detail::blocked_task, &j, slots);
    return true;
}

}  // namespace nn
}  // namespace bolt
