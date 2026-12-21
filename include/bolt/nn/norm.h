// bolt/nn/norm.h — GroupNorm and LayerNorm for bolt::nn (MAXX-105).
//
// group_norm  = torch.nn.GroupNorm(groups, C, eps, affine) on a
//               channels-first [C][L] item (L = all spatial positions; a
//               [C][H][W] tensor is L = H*W). Demucs' MyGroupNorm and the
//               GroupNorm(1, C) "norm" of its encoders are groups = 1.
// layer_norm  = torch.nn.LayerNorm(d, eps) over the last axis of rows x d.
//
// Statistics: two passes (mean, then the biased variance of x - mean),
// accumulated in double in a fixed 4-lane pattern, so the result is
// deterministic and accurate for large groups. The normalised value is
// formed in float: y = (x - mean) * rstd * gamma + beta.
//
// Parallel versions split groups / row blocks over slots; each group or row
// is computed by one task alone, so they are bit-identical to the serial
// ones for any slot count. In place (y == x) is allowed.

#pragma once

#include "bolt/nn/nn_limits.h"
#include "bolt/nn/nn_parallel.h"

#include <cassert>
#include <cmath>
#include <cstdint>

namespace bolt {
namespace nn {

namespace norm_detail {

struct Stats {
    float mean;
    float rstd;
};

// Mean and 1/sqrt(var + eps) of the n values at x (contiguous).
inline Stats stats(const float* x, uint64_t n, float eps) noexcept {
    assert(x != nullptr && n > 0u);
    double s[4] = {0.0, 0.0, 0.0, 0.0};
    uint64_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        for (uint32_t l = 0; l < 4u; ++l) s[l] += x[i + l];
    }
    for (; i < n; ++i) s[0] += x[i];
    const double mean = ((s[0] + s[1]) + (s[2] + s[3])) / static_cast<double>(n);
    double v[4] = {0.0, 0.0, 0.0, 0.0};
    for (i = 0; i + 4u <= n; i += 4u) {
        for (uint32_t l = 0; l < 4u; ++l) {
            const double d = x[i + l] - mean;
            v[l] += d * d;
        }
    }
    for (; i < n; ++i) v[0] += (x[i] - mean) * (x[i] - mean);
    const double var = ((v[0] + v[1]) + (v[2] + v[3])) / static_cast<double>(n);
    assert(var >= 0.0);
    return Stats{static_cast<float>(mean), static_cast<float>(1.0 / std::sqrt(var + eps))};
}

}  // namespace norm_detail

// One [C][L] item. gamma / beta are C floats, or null for affine = False.
inline void group_norm(const float* x, float* y, uint32_t channels, uint64_t length, uint32_t groups,
                       const float* gamma, const float* beta, float eps) noexcept {
    assert(x != nullptr && y != nullptr);
    assert(groups > 0u && groups <= kNormMaxGroups && channels % groups == 0u);
    const uint32_t cpg = channels / groups;
    for (uint32_t g = 0; g < groups; ++g) {
        const uint64_t off = static_cast<uint64_t>(g) * cpg * length;
        const norm_detail::Stats st = norm_detail::stats(x + off, cpg * length, eps);
        for (uint32_t c = g * cpg; c < (g + 1u) * cpg; ++c) {
            const float ga = gamma != nullptr ? gamma[c] : 1.0f;
            const float be = beta != nullptr ? beta[c] : 0.0f;
            const float* xr = x + static_cast<uint64_t>(c) * length;
            float* yr = y + static_cast<uint64_t>(c) * length;
            for (uint64_t i = 0; i < length; ++i) yr[i] = (xr[i] - st.mean) * st.rstd * ga + be;
        }
    }
}

// rows x d with row stride ld; gamma / beta are d floats or null.
inline void layer_norm(const float* x, uint64_t ldx, float* y, uint64_t ldy, uint32_t rows,
                       uint32_t d, const float* gamma, const float* beta, float eps) noexcept {
    assert(x != nullptr && y != nullptr);
    assert(d > 0u && ldx >= d && ldy >= d);
    for (uint32_t r = 0; r < rows; ++r) {
        const float* xr = x + r * ldx;
        float* yr = y + r * ldy;
        const norm_detail::Stats st = norm_detail::stats(xr, d, eps);
        for (uint32_t i = 0; i < d; ++i) {
            const float ga = gamma != nullptr ? gamma[i] : 1.0f;
            const float be = beta != nullptr ? beta[i] : 0.0f;
            yr[i] = (xr[i] - st.mean) * st.rstd * ga + be;
        }
    }
}

namespace norm_detail {

struct GroupJob {
    const float* x;
    float* y;
    uint32_t channels, groups, batch;
    uint64_t length;
    const float* gamma;
    const float* beta;
    float eps;
};

inline void group_slot(void* ctx, uint32_t slot, uint32_t num_slots) noexcept {
    const GroupJob* j = static_cast<const GroupJob*>(ctx);
    assert(j != nullptr && slot < num_slots);
    const uint32_t cpg = j->channels / j->groups;
    const uint64_t tasks = static_cast<uint64_t>(j->batch) * j->groups;
    for (uint64_t t = slot; t < tasks; t += num_slots) {
        const uint64_t b = t / j->groups;
        const uint32_t g = static_cast<uint32_t>(t % j->groups);
        const uint64_t off = (b * j->channels + static_cast<uint64_t>(g) * cpg) * j->length;
        // A group is a GroupNorm(1, cpg) of its own channels.
        group_norm(j->x + off, j->y + off, cpg, j->length, 1u,
                   j->gamma != nullptr ? j->gamma + g * cpg : nullptr,
                   j->beta != nullptr ? j->beta + g * cpg : nullptr, j->eps);
    }
}

struct LayerJob {
    const float* x;
    uint64_t ldx;
    float* y;
    uint64_t ldy;
    uint32_t rows, d;
    const float* gamma;
    const float* beta;
    float eps;
    uint32_t block, tasks;
};

inline void layer_slot(void* ctx, uint32_t slot, uint32_t num_slots) noexcept {
    const LayerJob* j = static_cast<const LayerJob*>(ctx);
    assert(j != nullptr && slot < num_slots);
    for (uint32_t t = slot; t < j->tasks; t += num_slots) {
        const uint32_t r0 = t * j->block;
        const uint32_t n = j->rows - r0 < j->block ? j->rows - r0 : j->block;
        layer_norm(j->x + r0 * j->ldx, j->ldx, j->y + r0 * j->ldy, j->ldy, n, j->d, j->gamma, j->beta,
                   j->eps);
    }
}

}  // namespace norm_detail

// `batch` consecutive [C][L] items, parallel over (item, group).
inline void group_norm_parallel(const float* x, float* y, uint32_t batch, uint32_t channels,
                                uint64_t length, uint32_t groups, const float* gamma,
                                const float* beta, float eps, const NnParallel* par) noexcept {
    assert(x != nullptr && y != nullptr);
    assert(groups > 0u && groups <= kNormMaxGroups && channels % groups == 0u);
    norm_detail::GroupJob j{x, y, channels, groups, batch, length, gamma, beta, eps};
    const uint64_t tasks = static_cast<uint64_t>(batch) * groups;
    if (tasks == 0u) return;
    nn_run(par, &norm_detail::group_slot, &j, nn_slots_for(par, tasks));
}

inline void layer_norm_parallel(const float* x, uint64_t ldx, float* y, uint64_t ldy, uint32_t rows,
                                uint32_t d, const float* gamma, const float* beta, float eps,
                                const NnParallel* par) noexcept {
    assert(x != nullptr && y != nullptr);
    assert(d > 0u && ldx >= d && ldy >= d);
    if (rows == 0u) return;
    norm_detail::LayerJob j{x, ldx, y, ldy, rows, d, gamma, beta, eps, 16u, 0u};
    j.tasks = (rows + j.block - 1u) / j.block;
    nn_run(par, &norm_detail::layer_slot, &j, nn_slots_for(par, j.tasks));
}

}  // namespace nn
}  // namespace bolt
