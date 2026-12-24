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
//   1. pack:    A and B into panels as wide as the kernel wants (k-major,
//               zero-padded to whole panels, f16 widened to f32). Weights can
//               be packed once at load time (gemm_pack_a / gemm_pack_b) and
//               passed as packed_a / packed_b; nothing is packed per call then.
//   2. compute: the C grid is cut into MC x NC tiles; each tile is one task
//               and walks K in KC slices, calling the kernel (gemm_kernel.h:
//               scalar, NEON, or SME2 when the machine has it) on its panels.
//
// Determinism: the task list depends only on the shapes; each task writes its
// C tile alone with a fixed k order. Results are bit-identical for any slot
// count (nn_parallel.h) and between NEON and SME2; the scalar path differs
// only in FMA contraction.
//
// No allocation: the caller passes a workspace of gemm_workspace_floats()
// floats (zero when both operands are prepacked).

#pragma once

#include "bolt/bolt_port.h"
#include "bolt/nn/gemm_kernel.h"
#include "bolt/nn/gemm_pack.h"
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

// Room for a packed operand with any kernel's panel width.
inline uint64_t gemm_packed_a_floats(uint32_t m, uint32_t k) noexcept {
    static_assert(kGemmSme2Mr % kGemmMr == 0u, "the widest panel must round up past the others");
    return static_cast<uint64_t>((m + kGemmSme2Mr - 1u) / kGemmSme2Mr) * kGemmSme2Mr * k;
}
inline uint64_t gemm_packed_b_floats(uint32_t k, uint32_t n) noexcept {
    const uint64_t narrow = static_cast<uint64_t>((n + kGemmNr - 1u) / kGemmNr) * kGemmNr;
    const uint64_t wide = static_cast<uint64_t>((n + kGemmSme2Nr - 1u) / kGemmSme2Nr) * kGemmSme2Nr;
    return (narrow > wide ? narrow : wide) * k;
}

namespace gemm_detail {

// One panel: `width` rows of A (or columns of B) from w0 on, k deep.
template <class T>
inline void pack_panel(const MatView& v, bool is_a, uint32_t extent, uint32_t k, uint32_t w0, uint32_t width, float* out) noexcept {
    assert(out != nullptr && v.data != nullptr);
    assert(w0 < extent);
    const uint32_t live = extent - w0 < width ? extent - w0 : width;
    const T* data = static_cast<const T*>(v.data);
    if (v.trans == is_a) pack_copy(data + w0, v.ld, k, live, width, out);
    else pack_transpose(data + w0 * v.ld, v.ld, k, live, width, out);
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
    uint32_t width;        // lanes per panel (the kernel's mr or nr)
    uint32_t items;
    uint32_t panels() const noexcept { return width == 0u ? 0u : (extent + width - 1u) / width; }
};

struct PackJob {
    PackSide side[2];  // [0] = A, [1] = B
    uint32_t k;
    uint64_t tasks_a;
    uint64_t tasks;
};

inline void pack_task(const void* job, uint64_t t, uint32_t) noexcept {
    const PackJob* j = static_cast<const PackJob*>(job);
    assert(t < j->tasks);
    const bool is_a = t < j->tasks_a;
    const PackSide& s = j->side[is_a ? 0 : 1];
    const uint64_t local = is_a ? t : t - j->tasks_a;
    const uint64_t item = local / s.panels();
    const uint32_t panel = static_cast<uint32_t>(local % s.panels());
    MatView v = s.view;
    v.data = offset_view(s.view, item * s.stride);
    float* out = s.out + item * s.out_stride + static_cast<uint64_t>(panel) * s.width * j->k;
    if (v.dtype == DType::F32) pack_panel<float>(v, is_a, s.extent, j->k, panel * s.width, s.width, out);
    else pack_panel<uint16_t>(v, is_a, s.extent, j->k, panel * s.width, s.width, out);
}

inline void run_pack(PackJob* j, const NnParallel* par) noexcept {
    assert(j != nullptr);
    j->tasks_a = static_cast<uint64_t>(j->side[0].items) * j->side[0].panels();
    j->tasks = j->tasks_a + static_cast<uint64_t>(j->side[1].items) * j->side[1].panels();
    if (j->tasks == 0u || j->k == 0u) return;
    nn_for(par, j->tasks, &pack_task, j);
}

// One MC x NC tile of C (rows [m0, m1), cols [n0, n1)) from packed panels.
inline void tile(const GemmKernel& kern, const float* pa, const float* pb, uint32_t k, float* c, uint64_t ldc,
                 uint32_t m0, uint32_t m1, uint32_t n0, uint32_t n1, bool accumulate) noexcept {
    assert(c != nullptr && (k == 0u || (pa != nullptr && pb != nullptr)));
    assert(m0 % kern.mr == 0u && n0 % kern.nr == 0u && m1 > m0 && n1 > n0);
    for (uint32_t k0 = 0; k0 < k; k0 += kGemmKc) {
        GemmBlock b{};
        b.kc = k - k0 < kGemmKc ? k - k0 : kGemmKc;
        b.pa = pa + static_cast<uint64_t>(m0) * k + static_cast<uint64_t>(k0) * kern.mr;
        b.pa_step = static_cast<uint64_t>(kern.mr) * k;
        b.pb = pb + static_cast<uint64_t>(n0) * k + static_cast<uint64_t>(k0) * kern.nr;
        b.pb_step = static_cast<uint64_t>(kern.nr) * k;
        b.m = m1 - m0;
        b.n = n1 - n0;
        b.c = c + m0 * ldc + n0;
        b.ldc = ldc;
        b.load_c = accumulate || k0 > 0u;
        kern.block(b);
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
    const GemmKernel* kern;
    const float* pa;
    uint64_t pa_stride;
    const float* pb;
    uint64_t pb_stride;
    uint32_t mb, nb;
    uint64_t tasks;
};

inline void compute_task(const void* job, uint64_t t, uint32_t) noexcept {
    const ComputeJob* j = static_cast<const ComputeJob*>(job);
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
    tile(*j->kern, j->pa + b * j->pa_stride, j->pb + b * j->pb_stride, g.k, c, g.ldc, m0, m1, n0, n1, g.accumulate);
    if (g.bias_mode != BiasMode::None) {
        add_bias(c, g.ldc, m0, m1, n0, n1, g.bias + b * g.stride_bias, g.bias_mode);
    }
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
// GemmArgs::packed_a with gemm() in this process. Call at load time for weights.
inline void gemm_pack_a(MatView a, uint32_t m, uint32_t k, float* out,
                        const NnParallel* par) noexcept {
    assert(out != nullptr && a.data != nullptr);
    gemm_detail::PackJob j{};
    j.side[0] = gemm_detail::PackSide{a, 0u, out, 0u, m, gemm_default_kernel().mr, 1u};
    j.k = k;
    gemm_detail::run_pack(&j, par);
}

inline void gemm_pack_b(MatView b, uint32_t k, uint32_t n, float* out,
                        const NnParallel* par) noexcept {
    assert(out != nullptr && b.data != nullptr);
    gemm_detail::PackJob j{};
    j.side[1] = gemm_detail::PackSide{b, 0u, out, 0u, n, gemm_default_kernel().nr, 1u};
    j.k = k;
    gemm_detail::run_pack(&j, par);
}

// Serial C = A * B (+ C) over panels of gemm_pack_a / gemm_pack_b, for callers
// that are themselves one task of a parallel kernel (attention.h). No bias.
inline void gemm_packed_serial(const float* pa, const float* pb, uint32_t m, uint32_t n,
                               uint32_t k, float* c, uint64_t ldc, bool accumulate) noexcept {
    assert(pa != nullptr && pb != nullptr && c != nullptr);
    assert(m > 0u && n > 0u && ldc >= n);
    gemm_detail::tile(gemm_default_kernel(), pa, pb, k, c, ldc, 0u, m, 0u, n, accumulate);
}

// With a given kernel; prepacked operands must have its panel widths.
inline bool gemm_with(const GemmKernel& kern, const GemmArgs& g, float* workspace, uint64_t workspace_floats,
                      const NnParallel* par) noexcept {
    assert(gemm_args_valid(g));
    if (!gemm_args_valid(g) || workspace_floats < gemm_workspace_floats(g)) return false;
    if (gemm_workspace_floats(g) > 0u && workspace == nullptr) return false;
    gemm_detail::PackJob pj{};
    pj.k = g.k;
    float* ws = workspace;
    gemm_detail::ComputeJob cj{&g, &kern, g.packed_a, g.packed_a_stride, g.packed_b, g.packed_b_stride,
                               (g.m + kGemmMc - 1u) / kGemmMc, (g.n + kGemmNc - 1u) / kGemmNc, 0u};
    if (g.packed_a == nullptr) {
        const uint64_t per = gemm_packed_a_floats(g.m, g.k);
        const uint32_t items = g.stride_a == 0u ? 1u : g.batch;
        pj.side[0] = gemm_detail::PackSide{g.a, g.stride_a, ws, per, g.m, kern.mr, items};
        cj.pa = ws;
        cj.pa_stride = g.stride_a == 0u ? 0u : per;
        ws += items * per;
    }
    if (g.packed_b == nullptr) {
        const uint64_t per = gemm_packed_b_floats(g.k, g.n);
        const uint32_t items = g.stride_b == 0u ? 1u : g.batch;
        pj.side[1] = gemm_detail::PackSide{g.b, g.stride_b, ws, per, g.n, kern.nr, items};
        cj.pb = ws;
        cj.pb_stride = g.stride_b == 0u ? 0u : per;
    }
    gemm_detail::run_pack(&pj, par);
    cj.tasks = static_cast<uint64_t>(g.batch) * cj.mb * cj.nb;
    nn_for(par, cj.tasks, &gemm_detail::compute_task, &cj);
    return true;
}

template <class Isa>
inline bool gemm_isa(const GemmArgs& g, float* workspace, uint64_t workspace_floats, const NnParallel* par) noexcept {
    return gemm_with(GemmKernelOf<Isa>::kernel, g, workspace, workspace_floats, par);
}

// The entry point: the best kernel of this machine. Returns false (and writes
// nothing) on invalid arguments or a short workspace.
inline bool gemm(const GemmArgs& g, float* workspace, uint64_t workspace_floats,
                 const NnParallel* par) noexcept {
    return gemm_with(gemm_default_kernel(), g, workspace, workspace_floats, par);
}

}  // namespace nn
}  // namespace bolt
