// bolt/nn/attention.h — non-causal multi-head scaled dot-product attention
// for bolt::nn (MAXX-105): the core of torch.nn.MultiheadAttention once the
// in-projection is done (self- or cross-attention; projections are gemm()).
//
//     for each head h (columns [h*dh, (h+1)*dh) of q, k, v and out):
//         out_h = softmax(scale * q_h k_h^T) v_h        scale = 1/sqrt(dh)
//
// q is tq x dim, k and v are tk x dim, out is tq x dim, all row-major with
// row strides (so q/k/v can be column slices of one fused QKV projection).
//
// Shape of a call:
//   1. pack every head's K as GEMM A panels and V as B panels (one task per
//      panel).
//   2. tasks = heads x ceil(tq / QB): each scores every key against QB query
//      rows, S^T = K_h q^T, softmaxes S^T over the keys, and multiplies the
//      transpose by the packed V straight into out.
// S^T is [tk][QB], which is how the kernel wants the left operand of the
// second product, so with a kernel of that width nothing is transposed or
// packed again, and max and sum over the keys run on whole vectors of
// queries. 1 / sum is applied to the output row, not to every weight.
// The scores never exist for more than QB rows per slot, so the workspace is
// O(slots * QB * tk), not O(tq * tk). Every output row is produced by one
// task alone, so results are bit-identical for any slot count.

#pragma once

#include "bolt/nn/activation.h"
#include "bolt/nn/gemm.h"
#include "bolt/nn/nn_limits.h"
#include "bolt/nn/nn_parallel.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace bolt {
namespace nn {

struct AttnArgs {
    uint32_t tq, tk, dim, heads;
    const float* q;
    uint64_t ldq;
    const float* k;
    uint64_t ldk;
    const float* v;
    uint64_t ldv;
    float* out;
    uint64_t ldo;
    float scale;  // 0 = 1/sqrt(dim / heads)
};

namespace attn_detail {

inline uint32_t head_dim(const AttnArgs& a) noexcept { return a.dim / a.heads; }
inline uint32_t qblocks(const AttnArgs& a) noexcept { return (a.tq + kAttnQBlock - 1u) / kAttnQBlock; }

inline uint64_t packed_k_floats(const AttnArgs& a) noexcept { return gemm_packed_a_floats(a.tk, head_dim(a)); }
inline uint64_t packed_v_floats(const AttnArgs& a) noexcept { return gemm_packed_b_floats(a.tk, head_dim(a)); }

// Per slot: packed queries, scores (tk x QB), and room to repack the scores.
inline uint64_t slot_floats(const AttnArgs& a) noexcept {
    return gemm_packed_b_floats(head_dim(a), kAttnQBlock) + 2u * static_cast<uint64_t>(kAttnQBlock) * a.tk;
}

}  // namespace attn_detail

inline bool attention_args_valid(const AttnArgs& a) noexcept {
    if (a.tq == 0u || a.tk == 0u || a.dim == 0u || a.heads == 0u || a.heads > kAttnMaxHeads) return false;
    if (a.dim % a.heads != 0u || a.tq > kNnMaxDim || a.tk > kNnMaxDim || a.dim > kNnMaxDim) return false;
    if (a.q == nullptr || a.k == nullptr || a.v == nullptr || a.out == nullptr) return false;
    return a.ldq >= a.dim && a.ldk >= a.dim && a.ldv >= a.dim && a.ldo >= a.dim;
}

// Workspace floats for a call that will use at most `max_slots` slots
// (nn_max_slots(par)).
inline uint64_t attention_workspace_floats(const AttnArgs& a, uint32_t max_slots) noexcept {
    if (!attention_args_valid(a) || max_slots == 0u) return 0u;
    const uint64_t packs = static_cast<uint64_t>(a.heads) *
                           (attn_detail::packed_k_floats(a) + attn_detail::packed_v_floats(a));
    return packs + static_cast<uint64_t>(max_slots) * attn_detail::slot_floats(a);
}

namespace attn_detail {

struct Job {
    const AttnArgs* a;
    const GemmKernel* kern;
    float* pk;      // heads x packed K
    float* pv;      // heads x packed V
    float* slots;   // per-slot scratch
    float scale;
    uint32_t dh;
    uint64_t tasks;
};

// One panel of K_h or of V_h.
inline void pack_task(const void* job, uint64_t t, uint32_t) noexcept {
    const Job* j = static_cast<const Job*>(job);
    const AttnArgs& a = *j->a;
    const uint32_t mr = j->kern->mr, nr = j->kern->nr;
    const uint32_t k_panels = (a.tk + mr - 1u) / mr, v_panels = (j->dh + nr - 1u) / nr;
    assert(t < static_cast<uint64_t>(a.heads) * (k_panels + v_panels));
    const uint32_t h = static_cast<uint32_t>(t / (k_panels + v_panels)), p = static_cast<uint32_t>(t % (k_panels + v_panels));
    const uint64_t col = static_cast<uint64_t>(h) * j->dh;
    if (p < k_panels) {  // A = K_h: tk x dh
        float* out = j->pk + h * packed_k_floats(a) + static_cast<uint64_t>(p) * mr * j->dh;
        gemm_detail::pack_panel<float>(mat_f32(a.k + col, a.ldk), true, a.tk, j->dh, p * mr, mr, out);
    } else {  // B = V_h: tk x dh
        float* out = j->pv + h * packed_v_floats(a) + static_cast<uint64_t>(p - k_panels) * nr * a.tk;
        gemm_detail::pack_panel<float>(mat_f32(a.v + col, a.ldv), false, j->dh, a.tk, (p - k_panels) * nr, nr, out);
    }
}

// x[k][lane] = exp(s * x[k][lane] - max_k) and inv[lane] = 1 / sum_k, for
// kAttnQBlock lanes, as powers of two. Sums are taken over kAttnQBlock keys,
// then over those.
inline void softmax_lanes(float* BOLT_RESTRICT x, uint32_t tk, float s, float* BOLT_RESTRICT inv) noexcept {
    assert(x != nullptr && inv != nullptr && tk > 0u);
    const float s2 = s * 1.44269504088896341f;  // log2(e)
    float mx[kAttnQBlock], total[kAttnQBlock];
    for (uint32_t l = 0; l < kAttnQBlock; ++l) mx[l] = -INFINITY, total[l] = 0.0f;
    for (uint32_t k = 0; k < tk; ++k) {
        const float* r = x + static_cast<uint64_t>(k) * kAttnQBlock;
        for (uint32_t l = 0; l < kAttnQBlock; ++l) {
            const float v = r[l] * s2;
            mx[l] = mx[l] > v ? mx[l] : v;
        }
    }
    for (uint32_t k0 = 0; k0 < tk; k0 += kAttnQBlock) {
        const uint32_t k1 = tk - k0 < kAttnQBlock ? tk : k0 + kAttnQBlock;
        float sum[kAttnQBlock] = {};
        for (uint32_t k = k0; k < k1; ++k) {
            float* r = x + static_cast<uint64_t>(k) * kAttnQBlock;
            for (uint32_t l = 0; l < kAttnQBlock; ++l) {
                r[l] = exp2_f32(r[l] * s2 - mx[l]);
                sum[l] += r[l];
            }
        }
        for (uint32_t l = 0; l < kAttnQBlock; ++l) total[l] += sum[l];
    }
    for (uint32_t l = 0; l < kAttnQBlock; ++l) inv[l] = 1.0f / total[l];
}

// Query rows [q0, q0 + n) of head h. Lanes past n are zero queries: their
// weights are computed and not used.
inline void block(const Job* j, float* scratch, uint32_t h, uint32_t q0, uint32_t n) noexcept {
    const AttnArgs& a = *j->a;
    assert(n >= 1u && n <= kAttnQBlock);
    const uint32_t mr = j->kern->mr, nr = j->kern->nr;
    const uint64_t col = static_cast<uint64_t>(h) * j->dh;
    float* s = scratch + gemm_packed_b_floats(j->dh, kAttnQBlock);
    const MatView qv = mat_f32(a.q + static_cast<uint64_t>(q0) * a.ldq + col, a.ldq, true);  // B = q^T: dh x n
    for (uint32_t p = 0; p < kAttnQBlock; p += nr) {
        float* out = scratch + static_cast<uint64_t>(p) * j->dh;
        if (p < n) gemm_detail::pack_panel<float>(qv, false, n, j->dh, p, nr, out);
        else std::memset(out, 0, sizeof(float) * nr * j->dh);
    }
    gemm_detail::tile(*j->kern, j->pk + h * packed_k_floats(a), scratch, j->dh, s, kAttnQBlock, 0u, a.tk, 0u, kAttnQBlock, false);
    float inv[kAttnQBlock];
    softmax_lanes(s, a.tk, j->scale, inv);
    const float* pp = s;
    if (mr != kAttnQBlock) {
        float* out = s + static_cast<uint64_t>(kAttnQBlock) * a.tk;
        const MatView sv = mat_f32(s, kAttnQBlock, true);  // A = S: QB x tk
        for (uint32_t p = 0; p < n; p += mr) gemm_detail::pack_panel<float>(sv, true, kAttnQBlock, a.tk, p, mr, out + static_cast<uint64_t>(p) * a.tk);
        pp = out;
    }
    float* o = a.out + static_cast<uint64_t>(q0) * a.ldo + col;
    gemm_detail::tile(*j->kern, pp, j->pv + h * packed_v_floats(a), a.tk, o, a.ldo, 0u, n, 0u, j->dh, false);
    for (uint32_t r = 0; r < n; ++r) {
        for (uint32_t c = 0; c < j->dh; ++c) o[r * a.ldo + c] *= inv[r];
    }
}

inline void compute_task(const void* job, uint64_t t, uint32_t slot) noexcept {
    const Job* j = static_cast<const Job*>(job);
    const AttnArgs& a = *j->a;
    assert(t < j->tasks);
    const uint32_t qb = qblocks(a);
    const uint32_t h = static_cast<uint32_t>(t / qb);
    const uint32_t q0 = static_cast<uint32_t>(t % qb) * kAttnQBlock;
    const uint32_t n = a.tq - q0 < kAttnQBlock ? a.tq - q0 : kAttnQBlock;
    block(j, j->slots + static_cast<uint64_t>(slot) * slot_floats(a), h, q0, n);
}

}  // namespace attn_detail

// Returns false on invalid args or a short workspace (sized with
// attention_workspace_floats(a, nn_max_slots(par))).
inline bool attention(const AttnArgs& a, float* workspace, uint64_t workspace_floats,
                      const NnParallel* par) noexcept {
    assert(workspace != nullptr);
    if (!attention_args_valid(a)) return false;
    const uint64_t tasks = static_cast<uint64_t>(a.heads) * attn_detail::qblocks(a);
    const uint32_t slots = nn_slots_for(par, tasks);
    if (workspace_floats < attention_workspace_floats(a, slots)) return false;
    attn_detail::Job j{};
    j.a = &a;
    j.kern = &gemm_default_kernel();
    j.dh = attn_detail::head_dim(a);
    j.scale = a.scale != 0.0f ? a.scale : static_cast<float>(1.0 / std::sqrt(static_cast<double>(j.dh)));
    j.pk = workspace;
    j.pv = j.pk + static_cast<uint64_t>(a.heads) * attn_detail::packed_k_floats(a);
    j.slots = j.pv + static_cast<uint64_t>(a.heads) * attn_detail::packed_v_floats(a);
    j.tasks = tasks;
    const uint64_t panels = (a.tk + j.kern->mr - 1u) / j.kern->mr + (j.dh + j.kern->nr - 1u) / j.kern->nr;
    nn_for(par, a.heads * panels, &attn_detail::pack_task, &j);
    nn_for(par, tasks, &attn_detail::compute_task, &j, slots);
    return true;
}

}  // namespace nn
}  // namespace bolt
