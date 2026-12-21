// bolt/nn/softmax.h — row softmax for bolt::nn (MAXX-105).
//
//     y[r][j] = exp(s*x[r][j] - max_j s*x[r][j]) / sum_j exp(...)
//
// `s` is an optional pre-scale (1/sqrt(d) in attention). Max and sum use a
// fixed 8-lane partial pattern combined in a fixed order: vectorisable and
// deterministic, independent of the slot count. exp is exp_f32
// (activation.h). In place (y == x) is allowed.

#pragma once

#include "bolt/nn/activation.h"
#include "bolt/nn/nn_limits.h"
#include "bolt/nn/nn_parallel.h"

#include <cassert>
#include <cstdint>

namespace bolt {
namespace nn {

namespace softmax_detail {

inline constexpr uint32_t kLanes = 8u;

inline float row_max(const float* x, uint32_t n, float s) noexcept {
    float m[kLanes];
    for (uint32_t l = 0; l < kLanes; ++l) m[l] = -INFINITY;
    uint32_t j = 0;
    for (; j + kLanes <= n; j += kLanes) {
        for (uint32_t l = 0; l < kLanes; ++l) m[l] = m[l] > x[j + l] * s ? m[l] : x[j + l] * s;
    }
    for (; j < n; ++j) m[0] = m[0] > x[j] * s ? m[0] : x[j] * s;
    float r = m[0];
    for (uint32_t l = 1; l < kLanes; ++l) r = r > m[l] ? r : m[l];
    return r;
}

// y[j] = exp(s*x[j] - mx); returns sum_j y[j] (fixed lane pattern).
inline float exp_sum(const float* x, float* y, uint32_t n, float s, float mx) noexcept {
    float acc[kLanes];
    for (uint32_t l = 0; l < kLanes; ++l) acc[l] = 0.0f;
    uint32_t j = 0;
    for (; j + kLanes <= n; j += kLanes) {
        for (uint32_t l = 0; l < kLanes; ++l) {
            const float e = exp_f32(x[j + l] * s - mx);
            y[j + l] = e;
            acc[l] += e;
        }
    }
    for (; j < n; ++j) {
        y[j] = exp_f32(x[j] * s - mx);
        acc[0] += y[j];
    }
    float r = 0.0f;
    for (uint32_t l = 0; l < kLanes; ++l) r += acc[l];
    return r;
}

}  // namespace softmax_detail

// One row of n. A row that is all -inf comes out all NaN, as in torch.
inline void softmax_row(const float* x, float* y, uint32_t n, float s) noexcept {
    assert(x != nullptr && y != nullptr);
    assert(n > 0u);
    const float mx = softmax_detail::row_max(x, n, s);
    const float sum = softmax_detail::exp_sum(x, y, n, s, mx);
    const float inv = 1.0f / sum;
    for (uint32_t j = 0; j < n; ++j) y[j] *= inv;
}

// rows x n, row strides ldx / ldy, serial.
inline void softmax_rows(const float* x, uint64_t ldx, float* y, uint64_t ldy, uint32_t rows,
                         uint32_t n, float s) noexcept {
    assert(x != nullptr && y != nullptr);
    assert(ldx >= n && ldy >= n);
    for (uint32_t r = 0; r < rows; ++r) softmax_row(x + r * ldx, y + r * ldy, n, s);
}

namespace softmax_detail {

struct RowsJob {
    const float* x;
    uint64_t ldx;
    float* y;
    uint64_t ldy;
    uint32_t rows, n;
    float s;
    uint32_t block;
    uint32_t tasks;
};

inline void rows_slot(void* ctx, uint32_t slot, uint32_t num_slots) noexcept {
    const RowsJob* j = static_cast<const RowsJob*>(ctx);
    assert(j != nullptr && slot < num_slots);
    for (uint32_t t = slot; t < j->tasks; t += num_slots) {
        const uint32_t r0 = t * j->block;
        const uint32_t r1 = j->rows - r0 < j->block ? j->rows : r0 + j->block;
        softmax_rows(j->x + r0 * j->ldx, j->ldx, j->y + r0 * j->ldy, j->ldy, r1 - r0, j->n, j->s);
    }
}

}  // namespace softmax_detail

// Parallel over blocks of rows; bit-identical to softmax_rows.
inline void softmax_rows_parallel(const float* x, uint64_t ldx, float* y, uint64_t ldy,
                                  uint32_t rows, uint32_t n, float s, const NnParallel* par) noexcept {
    assert(x != nullptr && y != nullptr);
    assert(ldx >= n && ldy >= n);
    if (rows == 0u) return;
    softmax_detail::RowsJob j{x, ldx, y, ldy, rows, n, s, 16u, 0u};
    j.tasks = (rows + j.block - 1u) / j.block;
    nn_run(par, &softmax_detail::rows_slot, &j, nn_slots_for(par, j.tasks));
}

}  // namespace nn
}  // namespace bolt
