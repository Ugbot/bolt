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
//   1. pack every head's K^T and V as GEMM B panels (one task per head).
//   2. tasks = heads x ceil(tq / QB): each scores QB query rows against all
//      keys into its slot's scratch (QB x tk), softmaxes the rows, and
//      multiplies by the packed V straight into out.
// The scores never exist for more than QB rows per slot, so the workspace is
// O(slots * QB * tk), not O(tq * tk). Every output row is produced by one
// task alone, so results are bit-identical for any slot count.

#pragma once

#include "bolt/nn/gemm.h"
#include "bolt/nn/nn_limits.h"
#include "bolt/nn/nn_parallel.h"
#include "bolt/nn/softmax.h"

#include <cassert>
#include <cmath>
#include <cstdint>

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

inline uint64_t packed_k_floats(const AttnArgs& a) noexcept { return gemm_packed_b_floats(head_dim(a), a.tk); }
inline uint64_t packed_v_floats(const AttnArgs& a) noexcept { return gemm_packed_b_floats(a.tk, head_dim(a)); }

// Per slot: packed Q block, scores (QB x tk), packed P (QB x tk).
inline uint64_t slot_floats(const AttnArgs& a) noexcept {
    return gemm_packed_a_floats(kAttnQBlock, head_dim(a)) + static_cast<uint64_t>(kAttnQBlock) * a.tk +
           gemm_packed_a_floats(kAttnQBlock, a.tk);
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
    float* pk;      // heads x packed K^T
    float* pv;      // heads x packed V
    float* slots;   // per-slot scratch
    float scale;
    uint32_t dh;
    uint64_t tasks;
};

inline void pack_slot(void* ctx, uint32_t slot, uint32_t num_slots) noexcept {
    const Job* j = static_cast<const Job*>(ctx);
    assert(j != nullptr && slot < num_slots);
    const AttnArgs& a = *j->a;
    for (uint32_t t = slot; t < 2u * a.heads; t += num_slots) {
        const uint32_t h = t / 2u;
        if (t % 2u == 0u) {  // B = K_h^T: dh x tk, stored as K rows
            const MatView kv = mat_f32(a.k + static_cast<uint64_t>(h) * j->dh, a.ldk, true);
            gemm_pack_b(kv, j->dh, a.tk, j->pk + h * packed_k_floats(a), nullptr);
        } else {  // B = V_h: tk x dh
            const MatView vv = mat_f32(a.v + static_cast<uint64_t>(h) * j->dh, a.ldv, false);
            gemm_pack_b(vv, a.tk, j->dh, j->pv + h * packed_v_floats(a), nullptr);
        }
    }
}

// Query rows [q0, q0 + n) of head h.
inline void block(const Job* j, float* scratch, uint32_t h, uint32_t q0, uint32_t n) noexcept {
    const AttnArgs& a = *j->a;
    assert(n >= 1u && n <= kAttnQBlock);
    float* pq = scratch;
    float* s = pq + gemm_packed_a_floats(kAttnQBlock, j->dh);
    float* pp = s + static_cast<uint64_t>(kAttnQBlock) * a.tk;
    const MatView qv = mat_f32(a.q + static_cast<uint64_t>(q0) * a.ldq + static_cast<uint64_t>(h) * j->dh, a.ldq);
    gemm_pack_a(qv, n, j->dh, pq, nullptr);
    gemm_packed_serial(pq, j->pk + h * packed_k_floats(a), n, a.tk, j->dh, s, a.tk, false);
    softmax_rows(s, a.tk, s, a.tk, n, a.tk, j->scale);
    gemm_pack_a(mat_f32(s, a.tk), n, a.tk, pp, nullptr);
    float* o = a.out + static_cast<uint64_t>(q0) * a.ldo + static_cast<uint64_t>(h) * j->dh;
    gemm_packed_serial(pp, j->pv + h * packed_v_floats(a), n, j->dh, a.tk, o, a.ldo, false);
}

inline void compute_slot(void* ctx, uint32_t slot, uint32_t num_slots) noexcept {
    const Job* j = static_cast<const Job*>(ctx);
    assert(j != nullptr && slot < num_slots);
    const AttnArgs& a = *j->a;
    const uint32_t qb = qblocks(a);
    float* scratch = j->slots + static_cast<uint64_t>(slot) * slot_floats(a);
    for (uint64_t t = slot; t < j->tasks; t += num_slots) {
        const uint32_t h = static_cast<uint32_t>(t / qb);
        const uint32_t q0 = static_cast<uint32_t>(t % qb) * kAttnQBlock;
        const uint32_t n = a.tq - q0 < kAttnQBlock ? a.tq - q0 : kAttnQBlock;
        block(j, scratch, h, q0, n);
    }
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
    j.dh = attn_detail::head_dim(a);
    j.scale = a.scale != 0.0f ? a.scale : static_cast<float>(1.0 / std::sqrt(static_cast<double>(j.dh)));
    j.pk = workspace;
    j.pv = j.pk + static_cast<uint64_t>(a.heads) * attn_detail::packed_k_floats(a);
    j.slots = j.pv + static_cast<uint64_t>(a.heads) * attn_detail::packed_v_floats(a);
    j.tasks = tasks;
    nn_run(par, &attn_detail::pack_slot, &j, nn_slots_for(par, 2u * a.heads));
    nn_run(par, &attn_detail::compute_slot, &j, slots);
    return true;
}

}  // namespace nn
}  // namespace bolt
