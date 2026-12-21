// bolt/nn/gemm.h — packed, tiled, threaded GEMM for the bolt::nn kernels
// (MAXX-104).
//
//     C[b] = A[b] * B[b] (+ C[b] when accumulate) (+ bias)     b < batch
//
// A is m x k, B is k x n, C is m x n, all row-major float32 in C. A and B are
// MatViews: f32 or f16 storage, optionally transposed, so x * W^T (a Linear
// layer) is just b = {W, trans = true}.
//
// Shape of a call:
//   1. pack:    A into MR-row panels and B into NR-column panels (k-major,
//               zero-padded to whole panels, f16 widened to f32). Weights can
//               be packed once at load time (gemm_pack_a / gemm_pack_b) and
//               passed as packed_a / packed_b; nothing is packed per call then.
//   2. compute: the C grid is cut into MC x NC tiles; each tile is one task
//               and walks K in KC slices, calling the 8 x 12 micro-kernel
//               (gemm_ukernel.h) over its panels.
//
// Determinism: the task list depends only on the shapes; each task writes its
// C tile alone with a fixed k order. Results are bit-identical for any slot
// count (nn_parallel.h). Paths differ only in FMA contraction.
//
// No allocation: the caller passes a workspace of gemm_workspace_floats()
// floats (zero when both operands are prepacked).

#pragma once

#include "bolt/bolt_port.h"
#include "bolt/nn/gemm_ukernel.h"
#include "bolt/nn/nn_half.h"
#include "bolt/nn/nn_limits.h"
#include "bolt/nn/nn_parallel.h"

#include <cassert>
#include <cstdint>

namespace bolt {
namespace nn {

enum class DType : uint8_t { F32 = 0, F16 = 1 };

// A logical rows x cols matrix. Element (r, c) is data[r * ld + c], or
// data[c * ld + r] when trans. F16 data is IEEE binary16 bits (uint16_t).
struct MatView {
    const void* data;
    uint64_t ld;
    DType dtype;
    bool trans;
};

inline MatView mat_f32(const float* p, uint64_t ld, bool trans = false) noexcept {
    return MatView{p, ld, DType::F32, trans};
}
inline MatView mat_f16(const uint16_t* p, uint64_t ld, bool trans = false) noexcept {
    return MatView{p, ld, DType::F16, trans};
}

enum class BiasMode : uint8_t { None = 0, PerRow = 1, PerCol = 2 };

struct GemmArgs {
    uint32_t m, n, k;
    uint32_t batch;                  // >= 1
    MatView a;
    uint64_t stride_a;               // elements between batch items (0 = shared)
    MatView b;
    uint64_t stride_b;
    const float* packed_a;           // optional prepacked A (gemm_pack_a)
    uint64_t packed_a_stride;        // floats between batch items (0 = shared)
    const float* packed_b;           // optional prepacked B (gemm_pack_b)
    uint64_t packed_b_stride;
    float* c;
    uint64_t ldc;
    uint64_t stride_c;               // floats between batch items
    const float* bias;               // m floats (PerRow) or n floats (PerCol)
    BiasMode bias_mode;
    uint64_t stride_bias;            // floats between batch items (0 = shared)
    bool accumulate;                 // C += A*B instead of C = A*B
};

// A single (batch 1) C = A * B with everything else defaulted.
inline GemmArgs gemm_args(uint32_t m, uint32_t n, uint32_t k, MatView a, MatView b, float* c,
                          uint64_t ldc) noexcept {
    GemmArgs g{};
    g.m = m;
    g.n = n;
    g.k = k;
    g.batch = 1u;
    g.a = a;
    g.b = b;
    g.c = c;
    g.ldc = ldc;
    g.bias_mode = BiasMode::None;
    return g;
}

inline uint64_t gemm_packed_a_floats(uint32_t m, uint32_t k) noexcept {
    return static_cast<uint64_t>((m + kGemmMr - 1u) / kGemmMr) * kGemmMr * k;
}
inline uint64_t gemm_packed_b_floats(uint32_t k, uint32_t n) noexcept {
    return static_cast<uint64_t>((n + kGemmNr - 1u) / kGemmNr) * kGemmNr * k;
}

namespace gemm_detail {

template <DType D, bool T>
BOLT_FORCE_INLINE float load(const void* data, uint64_t ld, uint64_t r, uint64_t c) noexcept {
    const uint64_t at = T ? c * ld + r : r * ld + c;
    if constexpr (D == DType::F32) {
        return static_cast<const float*>(data)[at];
    } else {
        return half_to_float(static_cast<const uint16_t*>(data)[at]);
    }
}

// One panel of `width` (MR or NR) along the "wide" axis, k deep, k-major:
// out[kk * width + w] = M(w0 + w, kk) for an A panel (rows), or
// M(kk, w0 + w) for a B panel (columns). Lanes past `extent` are zero.
template <DType D, bool T, bool kIsA>
inline void pack_panel(const MatView& v, uint32_t extent, uint32_t k, uint32_t w0,
                       uint32_t width, float* BOLT_RESTRICT out) noexcept {
    assert(out != nullptr && v.data != nullptr);
    assert(w0 < extent);
    const uint32_t live = extent - w0 < width ? extent - w0 : width;
    for (uint32_t w = 0; w < live; ++w) {
        for (uint32_t kk = 0; kk < k; ++kk) {
            out[static_cast<uint64_t>(kk) * width + w] =
                kIsA ? load<D, T>(v.data, v.ld, w0 + w, kk) : load<D, T>(v.data, v.ld, kk, w0 + w);
        }
    }
    for (uint32_t w = live; w < width; ++w) {
        for (uint32_t kk = 0; kk < k; ++kk) out[static_cast<uint64_t>(kk) * width + w] = 0.0f;
    }
}

template <bool kIsA>
inline void pack_panel_any(const MatView& v, uint32_t extent, uint32_t k, uint32_t w0,
                           uint32_t width, float* out) noexcept {
    if (v.dtype == DType::F32) {
        if (v.trans) pack_panel<DType::F32, true, kIsA>(v, extent, k, w0, width, out);
        else pack_panel<DType::F32, false, kIsA>(v, extent, k, w0, width, out);
    } else {
        if (v.trans) pack_panel<DType::F16, true, kIsA>(v, extent, k, w0, width, out);
        else pack_panel<DType::F16, false, kIsA>(v, extent, k, w0, width, out);
    }
}

inline const void* offset_view(const MatView& v, uint64_t elems) noexcept {
    if (v.dtype == DType::F32) return static_cast<const float*>(v.data) + elems;
    return static_cast<const uint16_t*>(v.data) + elems;
}

// One operand's packing work: `items` batch items of `panels` panels each.
struct PackSide {
    MatView view;
    uint64_t stride;       // source elements between items
    float* out;
    uint64_t out_stride;   // floats between packed items
    uint32_t extent;       // m (A) or n (B)
    uint32_t panels;
    uint32_t items;
};

struct PackJob {
    PackSide side[2];  // [0] = A, [1] = B
    uint32_t k;
    uint64_t tasks_a;
    uint64_t tasks;
};

inline void pack_task(const PackJob* j, uint64_t t) noexcept {
    assert(t < j->tasks);
    const bool is_a = t < j->tasks_a;
    const PackSide& s = j->side[is_a ? 0 : 1];
    const uint64_t local = is_a ? t : t - j->tasks_a;
    const uint64_t item = local / s.panels;
    const uint32_t panel = static_cast<uint32_t>(local % s.panels);
    MatView v = s.view;
    v.data = offset_view(s.view, item * s.stride);
    const uint32_t width = is_a ? kGemmMr : kGemmNr;
    float* out = s.out + item * s.out_stride + static_cast<uint64_t>(panel) * width * j->k;
    if (is_a) pack_panel_any<true>(v, s.extent, j->k, panel * width, width, out);
    else pack_panel_any<false>(v, s.extent, j->k, panel * width, width, out);
}

inline void pack_slot(void* ctx, uint32_t slot, uint32_t num_slots) noexcept {
    const PackJob* j = static_cast<const PackJob*>(ctx);
    assert(j != nullptr && slot < num_slots);
    for (uint64_t t = slot; t < j->tasks; t += num_slots) pack_task(j, t);
}

inline void run_pack(PackJob* j, const NnParallel* par) noexcept {
    assert(j != nullptr);
    j->tasks_a = static_cast<uint64_t>(j->side[0].items) * j->side[0].panels;
    j->tasks = j->tasks_a + static_cast<uint64_t>(j->side[1].items) * j->side[1].panels;
    if (j->tasks == 0u || j->k == 0u) return;
    nn_run(par, &pack_slot, j, nn_slots_for(par, j->tasks));
}

// One MC x NC tile of C (rows [m0, m1), cols [n0, n1)) from packed panels.
template <class Isa>
inline void tile(const float* pa, const float* pb, uint32_t k, float* c, uint64_t ldc,
                 uint32_t m0, uint32_t m1, uint32_t n0, uint32_t n1, bool accumulate) noexcept {
    assert(c != nullptr && (k == 0u || (pa != nullptr && pb != nullptr)));
    assert(m0 % kGemmMr == 0u && n0 % kGemmNr == 0u && m1 > m0 && n1 > n0);
    for (uint32_t k0 = 0; k0 < k; k0 += kGemmKc) {
        const uint32_t kc = k - k0 < kGemmKc ? k - k0 : kGemmKc;
        const bool load_c = accumulate || k0 > 0u;
        for (uint32_t j0 = n0; j0 < n1; j0 += kGemmNr) {
            const float* bp = pb + static_cast<uint64_t>(j0) * k + static_cast<uint64_t>(k0) * kGemmNr;
            const uint32_t nv = n1 - j0 < kGemmNr ? n1 - j0 : kGemmNr;
            for (uint32_t i0 = m0; i0 < m1; i0 += kGemmMr) {
                const float* ap = pa + static_cast<uint64_t>(i0) * k + static_cast<uint64_t>(k0) * kGemmMr;
                const uint32_t mv = m1 - i0 < kGemmMr ? m1 - i0 : kGemmMr;
                GemmUkernel<Isa>::run(kc, ap, bp, c + i0 * ldc + j0, ldc, mv, nv, load_c);
            }
        }
    }
    if (k == 0u && !accumulate) {
        for (uint32_t i = m0; i < m1; ++i) {
            for (uint32_t jj = n0; jj < n1; ++jj) c[i * ldc + jj] = 0.0f;
        }
    }
}

inline void add_bias(float* c, uint64_t ldc, uint32_t m0, uint32_t m1, uint32_t n0, uint32_t n1,
                     const float* bias, BiasMode mode) noexcept {
    assert(c != nullptr);
    assert(mode == BiasMode::None || bias != nullptr);
    if (mode == BiasMode::PerRow) {
        for (uint32_t i = m0; i < m1; ++i) {
            const float bi = bias[i];
            for (uint32_t j = n0; j < n1; ++j) c[i * ldc + j] += bi;
        }
    } else if (mode == BiasMode::PerCol) {
        for (uint32_t i = m0; i < m1; ++i) {
            for (uint32_t j = n0; j < n1; ++j) c[i * ldc + j] += bias[j];
        }
    }
}

struct ComputeJob {
    const GemmArgs* g;
    const float* pa;
    uint64_t pa_stride;
    const float* pb;
    uint64_t pb_stride;
    uint32_t mb, nb;
    uint64_t tasks;
};

template <class Isa>
inline void compute_task(const ComputeJob* j, uint64_t t) noexcept {
    const GemmArgs& g = *j->g;
    assert(t < j->tasks);
    const uint64_t per = static_cast<uint64_t>(j->mb) * j->nb;
    const uint64_t b = t / per;
    const uint32_t ib = static_cast<uint32_t>((t % per) / j->nb);
    const uint32_t jb = static_cast<uint32_t>((t % per) % j->nb);
    const uint32_t m0 = ib * kGemmMc, n0 = jb * kGemmNc;
    const uint32_t m1 = g.m - m0 < kGemmMc ? g.m : m0 + kGemmMc;
    const uint32_t n1 = g.n - n0 < kGemmNc ? g.n : n0 + kGemmNc;
    float* c = g.c + b * g.stride_c;
    tile<Isa>(j->pa + b * j->pa_stride, j->pb + b * j->pb_stride, g.k, c, g.ldc, m0, m1, n0, n1,
              g.accumulate);
    if (g.bias_mode != BiasMode::None) {
        add_bias(c, g.ldc, m0, m1, n0, n1, g.bias + b * g.stride_bias, g.bias_mode);
    }
}

template <class Isa>
inline void compute_slot(void* ctx, uint32_t slot, uint32_t num_slots) noexcept {
    const ComputeJob* j = static_cast<const ComputeJob*>(ctx);
    assert(j != nullptr && slot < num_slots);
    for (uint64_t t = slot; t < j->tasks; t += num_slots) compute_task<Isa>(j, t);
}

inline bool view_ok(const MatView& v, uint32_t rows, uint32_t cols) noexcept {
    if (v.data == nullptr) return false;
    const uint32_t stored_cols = v.trans ? rows : cols;
    return v.ld >= stored_cols;
}

}  // namespace gemm_detail

// Shape and pointer checks. A false here is a caller bug; gemm() refuses it.
inline bool gemm_args_valid(const GemmArgs& g) noexcept {
    if (g.m == 0u || g.n == 0u || g.m > kNnMaxDim || g.n > kNnMaxDim || g.k > kNnMaxDim) return false;
    if (g.batch == 0u || g.batch > kNnMaxBatch || g.c == nullptr || g.ldc < g.n) return false;
    if (g.batch > 1u && g.stride_c < static_cast<uint64_t>(g.m) * g.ldc) return false;
    if (g.bias_mode != BiasMode::None && g.bias == nullptr) return false;
    if (g.k > 0u && g.packed_a == nullptr && !gemm_detail::view_ok(g.a, g.m, g.k)) return false;
    if (g.k > 0u && g.packed_b == nullptr && !gemm_detail::view_ok(g.b, g.k, g.n)) return false;
    return true;
}

// Floats of packing space gemm() needs for the operands that are not
// prepacked. An operand with batch stride 0 is packed once and shared.
inline uint64_t gemm_workspace_floats(const GemmArgs& g) noexcept {
    uint64_t ws = 0;
    const uint64_t items_a = (g.stride_a == 0u) ? 1u : g.batch;
    const uint64_t items_b = (g.stride_b == 0u) ? 1u : g.batch;
    if (g.packed_a == nullptr) ws += items_a * gemm_packed_a_floats(g.m, g.k);
    if (g.packed_b == nullptr) ws += items_b * gemm_packed_b_floats(g.k, g.n);
    return ws;
}

// Pack A (m x k) into `out` (gemm_packed_a_floats(m, k) floats), for reuse as
// GemmArgs::packed_a. Call at load time for weights.
inline void gemm_pack_a(MatView a, uint32_t m, uint32_t k, float* out,
                        const NnParallel* par) noexcept {
    assert(out != nullptr && a.data != nullptr);
    gemm_detail::PackJob j{};
    j.side[0] = gemm_detail::PackSide{a, 0u, out, 0u, m, (m + kGemmMr - 1u) / kGemmMr, 1u};
    j.k = k;
    gemm_detail::run_pack(&j, par);
}

inline void gemm_pack_b(MatView b, uint32_t k, uint32_t n, float* out,
                        const NnParallel* par) noexcept {
    assert(out != nullptr && b.data != nullptr);
    gemm_detail::PackJob j{};
    j.side[1] = gemm_detail::PackSide{b, 0u, out, 0u, n, (n + kGemmNr - 1u) / kGemmNr, 1u};
    j.k = k;
    gemm_detail::run_pack(&j, par);
}

// Serial C = A * B (+ C) over already-packed panels, for callers that are
// themselves one task of a parallel kernel (attention.h). No bias.
template <class Isa = DefaultIsa>
inline void gemm_packed_serial(const float* pa, const float* pb, uint32_t m, uint32_t n,
                               uint32_t k, float* c, uint64_t ldc, bool accumulate) noexcept {
    assert(pa != nullptr && pb != nullptr && c != nullptr);
    assert(m > 0u && n > 0u && ldc >= n);
    gemm_detail::tile<Isa>(pa, pb, k, c, ldc, 0u, m, 0u, n, accumulate);
}

template <class Isa>
inline bool gemm_isa(const GemmArgs& g, float* workspace, uint64_t workspace_floats,
                     const NnParallel* par) noexcept {
    assert(gemm_args_valid(g));
    if (!gemm_args_valid(g) || workspace_floats < gemm_workspace_floats(g)) return false;
    if (gemm_workspace_floats(g) > 0u && workspace == nullptr) return false;
    gemm_detail::PackJob pj{};
    pj.k = g.k;
    float* ws = workspace;
    gemm_detail::ComputeJob cj{&g, g.packed_a, g.packed_a_stride, g.packed_b, g.packed_b_stride,
                               (g.m + kGemmMc - 1u) / kGemmMc, (g.n + kGemmNc - 1u) / kGemmNc, 0u};
    if (g.packed_a == nullptr) {
        const uint64_t per = gemm_packed_a_floats(g.m, g.k);
        const uint32_t items = g.stride_a == 0u ? 1u : g.batch;
        pj.side[0] = gemm_detail::PackSide{g.a, g.stride_a, ws, per, g.m, (g.m + kGemmMr - 1u) / kGemmMr, items};
        cj.pa = ws;
        cj.pa_stride = g.stride_a == 0u ? 0u : per;
        ws += items * per;
    }
    if (g.packed_b == nullptr) {
        const uint64_t per = gemm_packed_b_floats(g.k, g.n);
        const uint32_t items = g.stride_b == 0u ? 1u : g.batch;
        pj.side[1] = gemm_detail::PackSide{g.b, g.stride_b, ws, per, g.n, (g.n + kGemmNr - 1u) / kGemmNr, items};
        cj.pb = ws;
        cj.pb_stride = g.stride_b == 0u ? 0u : per;
    }
    gemm_detail::run_pack(&pj, par);
    cj.tasks = static_cast<uint64_t>(g.batch) * cj.mb * cj.nb;
    nn_run(par, &gemm_detail::compute_slot<Isa>, &cj, nn_slots_for(par, cj.tasks));
    return true;
}

// The default-ISA entry point. Returns false (and writes nothing) on invalid
// arguments or a short workspace.
inline bool gemm(const GemmArgs& g, float* workspace, uint64_t workspace_floats,
                 const NnParallel* par) noexcept {
    return gemm_isa<DefaultIsa>(g, workspace, workspace_floats, par);
}

}  // namespace nn
}  // namespace bolt
