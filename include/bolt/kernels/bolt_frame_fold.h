// bolt/kernels/bolt_frame_fold.h: folds, n-th row picks and distinct counts over frame index columns.
//
// Frames are [lo[i], hi[i]) of the arrays handed in, i in [0, m), both ends non-decreasing (bolt_frame_bounds.h).
// `valid` is a byte mask (1 = non-null) or nullptr. Companion of bolt_frame_agg.h.
//
// Tiger Style: noexcept, no allocation (caller scratch), loops bounded by the rows the frames cover.

#pragma once

#include "bolt/bolt_port.h"
#include "bolt/kernels/bolt_frame_agg.h"
#include "bolt/kernels/window_agg.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace bolt {
namespace kernels {
namespace frame {

// A fold over rows [a, b) of a column, carried from one call to the next so a frame that only grows costs one
// pass however its rows are cut into calls. The answer depends on the frame alone: rows are always added from
// the frame's fixed end outwards, and a frame whose fixed end moved starts afresh.
struct FrameFold {
    std::uint32_t a = 0, b = 0;
    std::uint8_t  open = 0;       // a state is held
    std::int64_t  n = 0;
    double        sum = 0.0, mean = 0.0, m2 = 0.0;
};

namespace detail {

template <bool kMoments>
BOLT_FORCE_INLINE void fold_add(FrameFold& s, double v) noexcept {
    ++s.n;
    if constexpr (kMoments) {
        const double d = v - s.mean;
        s.mean += d / static_cast<double>(s.n);
        s.m2 += d * (v - s.mean);
    } else {
        s.sum += v;
    }
}

inline double fold_get(const FrameFold& s, window_agg::WinAgg kind) noexcept {
    using K = window_agg::WinAgg;
    if (s.n == 0) return 0.0;
    const double n = static_cast<double>(s.n);
    if (kind == K::Sum) return s.sum;
    if (kind == K::Mean) return s.sum / n;
    const bool samp = kind == K::VarSamp || kind == K::StdSamp;
    if (samp && s.n < 2) return 0.0;
    const double var = s.m2 / (samp ? n - 1.0 : n);
    return kind == K::StdSamp || kind == K::StdPop ? std::sqrt(var) : var;
}

template <bool kMoments>
inline void fold_forward(window_agg::WinAgg kind, const double* BOLT_RESTRICT vals, const std::uint8_t* BOLT_RESTRICT valid,
                         const std::uint32_t* BOLT_RESTRICT lo, const std::uint32_t* BOLT_RESTRICT hi, std::uint32_t i0,
                         std::uint32_t i1, FrameFold* st, double* BOLT_RESTRICT out) noexcept {
    FrameFold s = *st;
    for (std::uint32_t i = i0; i < i1; ++i) {
        if (s.open == 0 || lo[i] != s.a || hi[i] < s.b) { s = FrameFold{}; s.open = 1; s.a = s.b = lo[i]; }
        for (; s.b < hi[i]; ++s.b) {
            if (valid == nullptr || valid[s.b] != 0) fold_add<kMoments>(s, vals[s.b]);
        }
        out[i] = fold_get(s, kind);
    }
    *st = s;
}

template <bool kMoments>
inline void fold_backward(window_agg::WinAgg kind, const double* BOLT_RESTRICT vals, const std::uint8_t* BOLT_RESTRICT valid,
                          const std::uint32_t* BOLT_RESTRICT lo, const std::uint32_t* BOLT_RESTRICT hi, std::uint32_t i0,
                          std::uint32_t i1, FrameFold* st, double* BOLT_RESTRICT out) noexcept {
    FrameFold s = *st;
    for (std::uint32_t i = i1; i > i0; --i) {
        const std::uint32_t r = i - 1u;
        if (s.open == 0 || hi[r] != s.b || lo[r] > s.a) { s = FrameFold{}; s.open = 1; s.a = s.b = hi[r]; }
        while (s.a > lo[r]) {
            --s.a;
            if (valid == nullptr || valid[s.a] != 0) fold_add<kMoments>(s, vals[s.a]);
        }
        out[r] = fold_get(s, kind);
    }
    *st = s;
}

}  // namespace detail

// out[i] = SUM / AVG / VAR / STDDEV of the non-null values of frame i, i in [i0, i1); 0 where there are none (or
// one, for the sample forms): the caller marks those NULL. from_end: the frames share their end and grow at the
// front (.. UNBOUNDED FOLLOWING); calls then go from the last rows to the first.
inline void frame_fold_f64(window_agg::WinAgg kind, const double* vals, const std::uint8_t* valid, const std::uint32_t* lo,
                           const std::uint32_t* hi, std::uint32_t i0, std::uint32_t i1, bool from_end, FrameFold* st,
                           double* out) noexcept {
    using K = window_agg::WinAgg;
    assert(kind != K::Min && kind != K::Max && kind != K::Count);
    assert(st != nullptr && i0 <= i1);
    const bool moments = kind != K::Sum && kind != K::Mean;
    if (from_end) {
        if (moments) detail::fold_backward<true>(kind, vals, valid, lo, hi, i0, i1, st, out);
        else detail::fold_backward<false>(kind, vals, valid, lo, hi, i0, i1, st, out);
    } else {
        if (moments) detail::fold_forward<true>(kind, vals, valid, lo, hi, i0, i1, st, out);
        else detail::fold_forward<false>(kind, vals, valid, lo, hi, i0, i1, st, out);
    }
}

// pick[i] = the nth row (from 1) of frame i, counted from its last row when from_last; present[i] = there is one and
// it is not null. FIRST_VALUE is nth 1, LAST_VALUE nth 1 from_last.
inline void frame_nth(const std::uint8_t* BOLT_RESTRICT valid, const std::uint32_t* BOLT_RESTRICT lo,
                      const std::uint32_t* BOLT_RESTRICT hi, std::uint32_t m, std::uint32_t nth, bool from_last,
                      std::uint32_t* BOLT_RESTRICT pick, std::uint8_t* BOLT_RESTRICT present) noexcept {
    assert(nth >= 1);
    assert((pick != nullptr && present != nullptr) || m == 0);
    for (std::uint32_t i = 0; i < m; ++i) {
        const bool any = hi[i] - lo[i] >= nth;
        const std::uint32_t at = any ? (from_last ? hi[i] - nth : lo[i] + nth - 1u) : 0u;
        pick[i] = at;
        present[i] = any && (valid == nullptr || valid[at] != 0) ? 1u : 0u;
    }
}

// The rows with valid != 0, ascending; returns how many. `rows` holds n entries.
inline std::uint32_t valid_rows(const std::uint8_t* BOLT_RESTRICT valid, std::uint32_t n, std::uint32_t* BOLT_RESTRICT rows) noexcept {
    assert((valid != nullptr && rows != nullptr) || n == 0);
    std::uint32_t k = 0;
    for (std::uint32_t i = 0; i < n; ++i) { rows[k] = i; k += valid[i] != 0 ? 1u : 0u; }
    return k;
}

// frame_nth counting only the non-null rows (IGNORE NULLS): `pc` from valid_prefix_count, `rows` from valid_rows.
inline void frame_nth_valid(const std::uint32_t* BOLT_RESTRICT pc, const std::uint32_t* BOLT_RESTRICT rows,
                            const std::uint32_t* BOLT_RESTRICT lo, const std::uint32_t* BOLT_RESTRICT hi, std::uint32_t m,
                            std::uint32_t nth, bool from_last, std::uint32_t* BOLT_RESTRICT pick,
                            std::uint8_t* BOLT_RESTRICT present) noexcept {
    assert(nth >= 1 && ((pc != nullptr && rows != nullptr) || m == 0));
    assert((pick != nullptr && present != nullptr) || m == 0);
    for (std::uint32_t i = 0; i < m; ++i) {
        const std::uint32_t c0 = pc[lo[i]], c1 = pc[hi[i]];
        const bool any = c1 - c0 >= nth;
        pick[i] = any ? rows[from_last ? c1 - nth : c0 + nth - 1u] : 0u;
        present[i] = any ? 1u : 0u;
    }
}

// out[i] = the number of distinct ids among the non-null rows of frame i. Ids are dense, in [0, ids); `seen` holds
// `ids` entries and is cleared here. One pass: every row enters and leaves once.
inline void frame_count_distinct(const std::uint32_t* BOLT_RESTRICT id, const std::uint8_t* BOLT_RESTRICT valid,
                                 const std::uint32_t* BOLT_RESTRICT lo, const std::uint32_t* BOLT_RESTRICT hi, std::uint32_t m,
                                 std::uint32_t ids, std::uint32_t* BOLT_RESTRICT seen, std::int64_t* BOLT_RESTRICT out) noexcept {
    assert((id != nullptr && out != nullptr) || m == 0);
    assert(seen != nullptr || ids == 0);
    if (ids != 0) std::memset(seen, 0, static_cast<std::size_t>(ids) * sizeof(std::uint32_t));
    std::uint32_t a = 0, b = 0;
    std::int64_t distinct = 0;
    for (std::uint32_t i = 0; i < m; ++i) {
        for (; b < hi[i]; ++b) {
            if (valid != nullptr && valid[b] == 0) continue;
            assert(id[b] < ids);
            distinct += seen[id[b]]++ == 0 ? 1 : 0;
        }
        for (; a < lo[i]; ++a) {
            if (valid != nullptr && valid[a] == 0) continue;
            distinct -= --seen[id[a]] == 0 ? 1 : 0;
        }
        out[i] = distinct;
    }
}

}  // namespace frame
}  // namespace kernels
}  // namespace bolt
