// bolt/kernels/bolt_frame_slide.h: SUM, AVG, VARIANCE and STDDEV over frames whose two ends move.
//
// Nothing is subtracted when a row leaves a frame: that would let one large value spoil every later answer. A narrow
// frame is folded afresh in eight lanes; a wide one is the fold of its two ragged ends and of the tree nodes between
// them (fan-out 16), so its cost stops growing with its width. Which way a frame goes, and its answer to the bit,
// depend on the frame alone, never on how its rows are cut into calls.
//
// The moments are sums of (x - k) and (x - k)^2 with k a value of the frame. (k - mean)^2 is then at most the sum of
// squared deviations, which bounds the error, and a frame of equal values gives exactly 0.
//
// Frames are as in bolt_frame_agg.h: [lo[i], hi[i]), both ends non-decreasing; `valid` a byte mask or nullptr.
//
// Tiger Style: noexcept, no allocation (caller memory), loops bounded by rows, nodes and a fixed number of levels.

#pragma once

#include "bolt/bolt_port.h"
#include "bolt/kernels/window_agg.h"

#include <cassert>
#include <cmath>
#include <cstdint>

namespace bolt {
namespace kernels {
namespace frame {

inline constexpr std::uint32_t kSlideFan    = 16;    // children of a node
inline constexpr std::uint32_t kSlideDirect = 128;   // a frame of at least this many rows goes through the tree
inline constexpr std::uint32_t kSlideLevels = 8;     // 16^8 rows

// Nodes over the full groups of 16 below them. A SUM / AVG node is its sum. A moments node is four columns:
// k (its first non-null value), the sums of (x - k) and (x - k)^2, and its non-null rows.
struct SlideTree {
    std::uint32_t levels = 0;
    std::uint32_t count[kSlideLevels] = {};
    const double* at[kSlideLevels] = {};
};

inline bool slide_moments(window_agg::WinAgg kind) noexcept {
    using K = window_agg::WinAgg;
    assert(kind != K::Min && kind != K::Max && kind != K::Count);
    return kind != K::Sum && kind != K::Mean;
}

// Doubles of memory slide_tree_build needs for n rows; always below n.
inline std::uint32_t slide_tree_doubles(window_agg::WinAgg kind, std::uint32_t n) noexcept {
    std::uint32_t nodes = 0;
    for (std::uint32_t c = n / kSlideFan, l = 0; c != 0 && l < kSlideLevels; ++l, c = c < 2u * kSlideFan ? 0u : c / kSlideFan) {
        nodes += c;
    }
    return slide_moments(kind) ? nodes * 4u : nodes;
}

// The widest frame: below kSlideDirect no tree is needed.
inline std::uint32_t frame_widest(const std::uint32_t* BOLT_RESTRICT lo, const std::uint32_t* BOLT_RESTRICT hi, std::uint32_t m) noexcept {
    assert((lo != nullptr && hi != nullptr) || m == 0);
    std::uint32_t w = 0;
    for (std::uint32_t i = 0; i < m; ++i) w = hi[i] - lo[i] > w ? hi[i] - lo[i] : w;
    return w;
}

namespace detail {

inline constexpr std::uint32_t kLanes = 8;

BOLT_FORCE_INLINE double lanes_total(const double* s) noexcept {
    return ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
}

template <bool kValid>
BOLT_FORCE_INLINE double slide_value(const double* v, const std::uint8_t* ok, std::uint32_t i, double k) noexcept {
    if constexpr (kValid) return ok[i] != 0 ? v[i] - k : 0.0;
    else return v[i] - k;
}

// Adds rows [a, b) to *s1 and *s2 as deviations from k (SUM passes k = 0).
template <bool kMoments, bool kValid>
BOLT_FORCE_INLINE void slide_rows(const double* BOLT_RESTRICT v, const std::uint8_t* BOLT_RESTRICT ok, std::uint32_t a,
                                  std::uint32_t b, double k, double* BOLT_RESTRICT s1, double* BOLT_RESTRICT s2) noexcept {
    double x[kLanes] = {}, y[kLanes] = {};
    std::uint32_t i = a;
    for (; b - i >= kLanes; i += kLanes) {
        for (std::uint32_t l = 0; l < kLanes; ++l) {
            const double d = slide_value<kValid>(v, ok, i + l, k);
            x[l] += d;
            if constexpr (kMoments) y[l] += d * d;
        }
    }
    for (std::uint32_t l = 0; i < b; ++i, ++l) {
        const double d = slide_value<kValid>(v, ok, i, k);
        x[l] += d;
        if constexpr (kMoments) y[l] += d * d;
    }
    *s1 += lanes_total(x);
    if constexpr (kMoments) *s2 += lanes_total(y);
}

// Adds nodes [a, b) of one level, moved from their own k to this one.
template <bool kMoments>
BOLT_FORCE_INLINE void slide_nodes(const SlideTree& t, std::uint32_t level, std::uint32_t a, std::uint32_t b, double k,
                                   double* BOLT_RESTRICT s1, double* BOLT_RESTRICT s2) noexcept {
    const double* at = t.at[level];
    const std::uint32_t c = t.count[level];
    assert(a <= b && b <= c);
    if constexpr (!kMoments) {
        double none = 0.0;
        slide_rows<false, false>(at, nullptr, a, b, 0.0, s1, &none);
    } else {
        const double* BOLT_RESTRICT nk = at;               // a node without values: k, x, y and n are 0
        const double* BOLT_RESTRICT nx = at + c;
        const double* BOLT_RESTRICT ny = nx + c;
        const double* BOLT_RESTRICT nn = ny + c;
        double x[kLanes] = {}, y[kLanes] = {};
        const auto add = [&](std::uint32_t j, std::uint32_t l) noexcept {
            const double d = nk[j] - k, nd = nn[j] * d;
            x[l] += nx[j] + nd;
            y[l] += ny[j] + d * (nx[j] + nx[j] + nd);
        };
        std::uint32_t j = a;
        for (; b - j >= kLanes; j += kLanes) {
            for (std::uint32_t l = 0; l < kLanes; ++l) add(j + l, l);
        }
        for (std::uint32_t l = 0; j < b; ++j, ++l) add(j, l);
        *s1 += lanes_total(x);
        *s2 += lanes_total(y);
    }
}

template <bool kMoments, bool kValid>
inline void slide_wide(const SlideTree& t, const double* BOLT_RESTRICT v, const std::uint8_t* BOLT_RESTRICT ok, std::uint32_t a,
                       std::uint32_t b, double k, double* BOLT_RESTRICT s1, double* BOLT_RESTRICT s2) noexcept {
    assert(b - a >= kSlideDirect && t.levels != 0);
    std::uint32_t p = (a + kSlideFan - 1u) / kSlideFan, q = b / kSlideFan;
    slide_rows<kMoments, kValid>(v, ok, a, p * kSlideFan, k, s1, s2);
    slide_rows<kMoments, kValid>(v, ok, q * kSlideFan, b, k, s1, s2);
    for (std::uint32_t l = 0; l < t.levels; ++l) {
        a = p;
        b = q;
        if (b - a < 2u * kSlideFan) { slide_nodes<kMoments>(t, l, a, b, k, s1, s2); return; }
        p = (a + kSlideFan - 1u) / kSlideFan;
        q = b / kSlideFan;
        slide_nodes<kMoments>(t, l, a, p * kSlideFan, k, s1, s2);
        slide_nodes<kMoments>(t, l, q * kSlideFan, b, k, s1, s2);
    }
    assert(false && "slide_wide: the tree has a level for every width");
}

inline double slide_result(window_agg::WinAgg kind, double n, double s1, double s2) noexcept {
    using K = window_agg::WinAgg;
    if (kind == K::Sum) return s1;
    if (kind == K::Mean) return s1 / n;
    const bool samp = kind == K::VarSamp || kind == K::StdSamp;
    if (samp && n < 2.0) return 0.0;
    double m2 = s2 - s1 * s1 / n;
    if (m2 < 0.0) m2 = 0.0;
    const double var = m2 / (samp ? n - 1.0 : n);
    return kind == K::StdSamp || kind == K::StdPop ? std::sqrt(var) : var;
}

template <bool kMoments, bool kValid>
inline void slide_frames(window_agg::WinAgg kind, const double* BOLT_RESTRICT v, const std::uint8_t* BOLT_RESTRICT ok,
                         const double* BOLT_RESTRICT nn, const std::uint32_t* BOLT_RESTRICT lo, const std::uint32_t* BOLT_RESTRICT hi,
                         std::uint32_t i0, std::uint32_t i1, const SlideTree* t, double* BOLT_RESTRICT out) noexcept {
    std::uint32_t first = i0 < i1 ? lo[i0] : 0u;   // the frame's first non-null row
    for (std::uint32_t i = i0; i < i1; ++i) {
        if (nn[i] == 0.0) { out[i] = 0.0; continue; }
        const std::uint32_t a = lo[i], b = hi[i];
        double k = 0.0, s1 = 0.0, s2 = 0.0;
        if constexpr (kMoments) {
            if (first < a) first = a;
            if constexpr (kValid) { while (ok[first] == 0) ++first; }
            assert(first < b);
            k = v[first];
        }
        if (b - a < kSlideDirect) slide_rows<kMoments, kValid>(v, ok, a, b, k, &s1, &s2);
        else slide_wide<kMoments, kValid>(*t, v, ok, a, b, k, &s1, &s2);
        out[i] = slide_result(kind, nn[i], s1, s2);
    }
}

template <bool kMoments, bool kValid>
inline void slide_build(const double* BOLT_RESTRICT v, const std::uint8_t* BOLT_RESTRICT ok, std::uint32_t n, double* mem,
                        SlideTree* t) noexcept {
    std::uint32_t c = n / kSlideFan;
    for (std::uint32_t l = 0; c != 0 && l < kSlideLevels; ++l, c = c < 2u * kSlideFan ? 0u : c / kSlideFan) {
        double* at = mem;
        mem += static_cast<std::size_t>(c) * (kMoments ? 4u : 1u);
        for (std::uint32_t j = 0; j < c; ++j) {
            const std::uint32_t a = j * kSlideFan, b = a + kSlideFan;
            double k = 0.0, s1 = 0.0, s2 = 0.0, cnt = 0.0;
            if constexpr (kMoments) {
                const double* in_k = l == 0 ? v : t->at[l - 1];
                const double* in_n = l == 0 ? nullptr : t->at[l - 1] + 3u * static_cast<std::size_t>(t->count[l - 1]);
                for (std::uint32_t r = b; r > a; --r) {
                    const double rows = in_n != nullptr ? in_n[r - 1u] : (kValid && ok[r - 1u] == 0 ? 0.0 : 1.0);
                    if (rows != 0.0) k = in_k[r - 1u];
                    cnt += rows;
                }
            }
            if (l == 0) slide_rows<kMoments, kValid>(v, ok, a, b, k, &s1, &s2);
            else slide_nodes<kMoments>(*t, l - 1, a, b, k, &s1, &s2);
            if constexpr (kMoments) { at[j] = k; at[c + j] = s1; at[2u * c + j] = s2; at[3u * c + j] = cnt; }
            else at[j] = s1;
        }
        t->at[l] = at;
        t->count[l] = c;
        t->levels = l + 1u;
    }
}

}  // namespace detail

// The tree over vals[0, n), in `mem` (slide_tree_doubles). One tree serves every call over the partition.
inline void slide_tree_build(window_agg::WinAgg kind, const double* vals, const std::uint8_t* valid, std::uint32_t n, double* mem,
                             SlideTree* t) noexcept {
    assert(vals != nullptr && mem != nullptr && t != nullptr);
    *t = SlideTree{};
    if (slide_moments(kind)) {
        if (valid != nullptr) detail::slide_build<true, true>(vals, valid, n, mem, t);
        else detail::slide_build<true, false>(vals, valid, n, mem, t);
    } else {
        if (valid != nullptr) detail::slide_build<false, true>(vals, valid, n, mem, t);
        else detail::slide_build<false, false>(vals, valid, n, mem, t);
    }
    assert(t->levels == 0 || t->count[t->levels - 1u] < 2u * kSlideFan || t->levels == kSlideLevels);
}

// out[i] for frames i in [i0, i1); nn[i] = the non-null rows of frame i. 0 where there are none (or one, for the
// sample forms): the caller marks those NULL. `tree` may be nullptr when no frame reaches kSlideDirect rows.
inline void frame_slide_f64(window_agg::WinAgg kind, const double* vals, const std::uint8_t* valid, const double* nn,
                            const std::uint32_t* lo, const std::uint32_t* hi, std::uint32_t i0, std::uint32_t i1,
                            const SlideTree* tree, double* out) noexcept {
    assert(i0 <= i1);
    assert((vals != nullptr && nn != nullptr && lo != nullptr && hi != nullptr && out != nullptr) || i0 == i1);
    if (slide_moments(kind)) {
        if (valid != nullptr) detail::slide_frames<true, true>(kind, vals, valid, nn, lo, hi, i0, i1, tree, out);
        else detail::slide_frames<true, false>(kind, vals, valid, nn, lo, hi, i0, i1, tree, out);
    } else {
        if (valid != nullptr) detail::slide_frames<false, true>(kind, vals, valid, nn, lo, hi, i0, i1, tree, out);
        else detail::slide_frames<false, false>(kind, vals, valid, nn, lo, hi, i0, i1, tree, out);
    }
}

}  // namespace frame
}  // namespace kernels
}  // namespace bolt
