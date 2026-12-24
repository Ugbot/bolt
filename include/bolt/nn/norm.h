// bolt/nn/norm.h — GroupNorm and LayerNorm for bolt::nn (MAXX-105).
//
// group_norm  = torch.nn.GroupNorm(groups, C, eps, affine) on a
//               channels-first [C][L] item (L = all spatial positions; a
//               [C][H][W] tensor is L = H*W). Demucs' MyGroupNorm and the
//               GroupNorm(1, C) "norm" of its encoders are groups = 1.
// layer_norm  = torch.nn.LayerNorm(d, eps) over the last axis of rows x d.
//
// Statistics: one pass summing x and x^2 in double (the biased variance is
// E[x^2] - mean^2), in a fixed pattern of lanes and channel parts, so the
// result is deterministic and accurate for large groups. The normalised value
// is formed in float: y = (x - mean) * rstd * gamma + beta.
//
// Parallel versions split groups, parts of a group or row blocks into tasks
// and add the sums in the same order as the serial ones, so they are
// bit-identical to them for any slot count. In place (y == x) is allowed.

#pragma once

#include "bolt/bolt_port.h"
#include "bolt/nn/nn_limits.h"
#include "bolt/nn/nn_parallel.h"

#include <cassert>
#include <cmath>
#include <cstdint>

namespace bolt {
namespace nn {

namespace norm_detail {

// Sums of x and x^2, in double: exact products, and enough bits that the
// variance needs no second pass around the mean.
struct Sums {
    double x, xx;
};

inline Sums sum_run(const float* x, uint64_t n) noexcept {
    assert(x != nullptr);
    double s[8] = {}, q[8] = {};
    uint64_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        for (uint32_t l = 0; l < 8u; ++l) {
            const double v = x[i + l];
            s[l] += v;
            q[l] += v * v;
        }
    }
    for (; i < n; ++i) {
        const double v = x[i];
        s[0] += v;
        q[0] += v * v;
    }
    return Sums{((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7])),
                ((q[0] + q[1]) + (q[2] + q[3])) + ((q[4] + q[5]) + (q[6] + q[7]))};
}

struct Stats {
    float mean;
    float rstd;
};

// Mean and 1/sqrt(var + eps) (biased variance) of n values.
inline Stats stats_of(const Sums& t, double n, float eps) noexcept {
    assert(n > 0.0);
    const double mean = t.x / n, var = t.xx / n - mean * mean;
    return Stats{static_cast<float>(mean), static_cast<float>(1.0 / std::sqrt((var > 0.0 || var != var ? var : 0.0) + eps))};
}

// The channel rows of one group: `stride` apart, `length` long.
struct Rows {
    const float* x;
    float* y;
    uint64_t stride, length;
    const float* gamma;  // per row, or null
    const float* beta;
};

// First row of part `part` of kNormParts. Sums are added up part by part, so
// that splitting a group over threads does not change them.
inline uint32_t part_begin(uint32_t rows, uint32_t part) noexcept {
    assert(part <= kNormParts);
    return static_cast<uint32_t>(uint64_t{rows} * part / kNormParts);
}

inline Sums part_sums(const Rows& r, uint32_t rows, uint32_t part) noexcept {
    Sums t{0.0, 0.0};
    for (uint32_t c = part_begin(rows, part); c < part_begin(rows, part + 1u); ++c) {
        const Sums u = sum_run(r.x + c * r.stride, r.length);
        t.x += u.x;
        t.xx += u.xx;
    }
    return t;
}

inline Stats reduce(const Sums* parts, uint32_t rows, uint64_t length, float eps) noexcept {
    Sums t{0.0, 0.0};
    for (uint32_t p = 0; p < kNormParts; ++p) {
        t.x += parts[p].x;
        t.xx += parts[p].xx;
    }
    return stats_of(t, static_cast<double>(rows) * static_cast<double>(length), eps);
}

inline void apply_rows(const Rows& r, uint32_t begin, uint32_t end, const Stats& st) noexcept {
    assert(begin <= end);
    for (uint32_t c = begin; c < end; ++c) {
        const float ga = r.gamma != nullptr ? r.gamma[c] : 1.0f;
        const float be = r.beta != nullptr ? r.beta[c] : 0.0f;
        const float* xr = r.x + c * r.stride;
        float* yr = r.y + c * r.stride;
        BOLT_LOOP_IN_PLACE
        for (uint64_t i = 0; i < r.length; ++i) yr[i] = (xr[i] - st.mean) * st.rstd * ga + be;
    }
}

inline void norm_rows(const Rows& r, uint32_t rows, float eps) noexcept {
    assert(rows > 0u && r.length > 0u);
    Sums parts[kNormParts];
    for (uint32_t p = 0; p < kNormParts; ++p) parts[p] = part_sums(r, rows, p);
    apply_rows(r, 0u, rows, reduce(parts, rows, r.length, eps));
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
        const norm_detail::Rows r{x + off, y + off, length, length, gamma != nullptr ? gamma + g * cpg : nullptr,
                                  beta != nullptr ? beta + g * cpg : nullptr};
        norm_detail::norm_rows(r, cpg, eps);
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
        const norm_detail::Stats st = norm_detail::stats_of(norm_detail::sum_run(xr, d), d, eps);
        BOLT_LOOP_IN_PLACE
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
    uint32_t cpg;
    uint64_t length;
    const float* gamma;
    const float* beta;
    uint32_t groups;
    float eps;
    // Only when the groups are too few to share out (group_norm_parallel).
    Sums* sums;
    Stats* stats;
};

// Group i of the batch.
inline Rows group_rows(const GroupJob& j, uint64_t i) noexcept {
    const uint64_t off = i * j.cpg * j.length, ch = i % j.groups * j.cpg;
    return Rows{j.x + off, j.y + off, j.length, j.length, j.gamma != nullptr ? j.gamma + ch : nullptr,
                j.beta != nullptr ? j.beta + ch : nullptr};
}

inline void group_task(const void* job, uint64_t t, uint32_t) noexcept {
    const GroupJob& j = *static_cast<const GroupJob*>(job);
    norm_rows(group_rows(j, t), j.cpg, j.eps);
}

inline void sums_task(const void* job, uint64_t t, uint32_t) noexcept {
    const GroupJob& j = *static_cast<const GroupJob*>(job);
    j.sums[t] = part_sums(group_rows(j, t / kNormParts), j.cpg, static_cast<uint32_t>(t % kNormParts));
}

inline void apply_task(const void* job, uint64_t t, uint32_t) noexcept {
    const GroupJob& j = *static_cast<const GroupJob*>(job);
    const uint32_t part = static_cast<uint32_t>(t % kNormParts);
    apply_rows(group_rows(j, t / kNormParts), part_begin(j.cpg, part), part_begin(j.cpg, part + 1u), j.stats[t / kNormParts]);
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

inline void layer_task(const void* job, uint64_t t, uint32_t) noexcept {
    const LayerJob* j = static_cast<const LayerJob*>(job);
    assert(j != nullptr && t < j->tasks);
    const uint32_t r0 = static_cast<uint32_t>(t) * j->block;
    const uint32_t n = j->rows - r0 < j->block ? j->rows - r0 : j->block;
    layer_norm(j->x + r0 * j->ldx, j->ldx, j->y + r0 * j->ldy, j->ldy, n, j->d, j->gamma, j->beta,
               j->eps);
}

}  // namespace norm_detail

// `batch` consecutive [C][L] items, parallel over (item, group), and over
// the channels of a group when there are only a few groups.
inline void group_norm_parallel(const float* x, float* y, uint32_t batch, uint32_t channels,
                                uint64_t length, uint32_t groups, const float* gamma,
                                const float* beta, float eps, const NnParallel* par) noexcept {
    assert(x != nullptr && y != nullptr);
    assert(groups > 0u && groups <= kNormMaxGroups && channels % groups == 0u);
    norm_detail::GroupJob j{x, y, channels / groups, length, gamma, beta, groups, eps, nullptr, nullptr};
    const uint64_t total = static_cast<uint64_t>(batch) * groups;
    if (total > kNormSplitGroups || nn_max_slots(par) == 1u) {
        nn_for(par, total, &norm_detail::group_task, &j);
        return;
    }
    norm_detail::Sums sums[kNormSplitGroups * kNormParts];
    norm_detail::Stats stats[kNormSplitGroups];
    j.sums = sums;
    j.stats = stats;
    nn_for(par, total * kNormParts, &norm_detail::sums_task, &j);
    for (uint64_t g = 0; g < total; ++g) stats[g] = norm_detail::reduce(sums + g * kNormParts, j.cpg, length, eps);
    nn_for(par, total * kNormParts, &norm_detail::apply_task, &j);
}

inline void layer_norm_parallel(const float* x, uint64_t ldx, float* y, uint64_t ldy, uint32_t rows,
                                uint32_t d, const float* gamma, const float* beta, float eps,
                                const NnParallel* par) noexcept {
    assert(x != nullptr && y != nullptr);
    assert(d > 0u && ldx >= d && ldy >= d);
    if (rows == 0u) return;
    norm_detail::LayerJob j{x, ldx, y, ldy, rows, d, gamma, beta, eps, 16u, 0u};
    j.tasks = (rows + j.block - 1u) / j.block;
    nn_for(par, j.tasks, &norm_detail::layer_task, &j);
}

}  // namespace nn
}  // namespace bolt
