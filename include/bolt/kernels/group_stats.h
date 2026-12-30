// bolt/kernels/group_stats.h — holistic + two-input streaming statistics
// kernels for SQL group-by aggregates the engine was missing:
//   * exact MEDIAN / QUANTILE over a per-group value slice (sort-based),
//   * Pearson CORRELATION + COVARIANCE over two parallel value slices
//     (single-pass moments).
//
// These back chukonu's PhysicalHashAggregate holistic + 2-arg aggregate
// path. The operator collects each group's values into an arena-backed
// growable buffer (median) or folds a running moment struct (corr/covar);
// this header owns the math (Decision 19 — all compute lives in Bolt).
//
// Shape rules (Tiger Style): noexcept, >=2 asserts, bounded loops, no heap
// (caller supplies scratch), no exceptions/RTTI, explicit int sizes,
// BOLT_RESTRICT on data pointers.
//
// MEDIAN/QUANTILE are EXACT (full sort). An approximate t-digest path for
// very large groups is a tracked follow-up; the result of this kernel is
// the exact type-7 (linear-interpolation) quantile.

#pragma once

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "bolt/bolt_port.h"
#include "bolt/kernels/bolt_argsort.h"  // sort_indirect_i64_scratch
#include "bolt/kernels/numeric_key.h"

namespace bolt {
namespace kernels {
namespace group_stats {

// IEEE-754 double -> monotonic-ordered int64 key. Ascending SIGNED int64 order
// of the transformed keys equals ascending order of the doubles (NaN excluded).
// Lets us reuse the tested integer argsort instead of a separate float sort.
//
// THE KEY MUST BE COMPARABLE AS **SIGNED**, because that is what the argsort
// does: `argsort_insertion_i64` / `argsort_mergesort_i64` compare
// `const int64_t ki = keys[...]` with `kp > ki`.
//
// This transform previously produced the UNSIGNED-comparable key instead --
// sign bit SET for non-negatives, all bits flipped for negatives -- so under
// the signed compare every non-negative double's key was NEGATIVE and every
// negative double's key was POSITIVE, and the two blocks sorted in the wrong
// order wholesale. Order WITHIN each block was right, which is why it stayed
// hidden: `median({-3,-1,-2})` is correct, and so is any all-positive set.
// Only a MIXED-SIGN input can see it, and it is a silent wrong answer --
// `median({-10,-5,1,2,3})` returned 3 where the median is 1.
//
//   negative      (top bit 1): flip every bit EXCEPT the sign bit. The key
//                              stays signed-negative, and a larger magnitude
//                              (larger low bits) becomes a smaller key, so
//                              more-negative doubles sort first.
//   non-negative  (top bit 0): leave it alone. The bit pattern of a
//                              non-negative double is already monotonic and
//                              signed-positive, so it sorts after every
//                              negative and ascends with the value.
//
// Verified over mixed signs, +/-0, subnormals and +/-1e308.
// Canonicalises first (bolt/kernels/numeric_key.h): -0.0 == 0.0, NaN last.
BOLT_FORCE_INLINE int64_t f64_sortable_key(double v) noexcept {
    return numeric_key::f64_sortable_key(v);
}

// Exact quantile (type-7 / linear interpolation — the NumPy/pandas/R-7
// default) over `vals[0..n)`. `q` is clamped to [0,1]. Sort-based: reuses
// bolt::kernels::sort_indirect_i64_scratch over the sortable-key transform.
// Caller supplies scratch (no heap allocation here):
//   key_scratch  : int64[>=n]  sortable-key transform of vals
//   perm         : int32[>=n]  output permutation (ascending)
//   sort_scratch : int32[>=n]  mergesort sibling buffer
// Returns 0.0 for n<=0; vals[0] for n==1.
inline double quantile_f64(const double* BOLT_RESTRICT vals, std::int64_t n,
                           double q,
                           std::int64_t* BOLT_RESTRICT key_scratch,
                           std::int32_t* BOLT_RESTRICT perm,
                           std::int32_t* BOLT_RESTRICT sort_scratch) noexcept {
    assert(vals != nullptr || n == 0);
    assert(n <= 0x7FFFFFFF && "quantile group too large for int32 argsort perm");
    if (n <= 0) return 0.0;
    if (q < 0.0) q = 0.0;
    if (q > 1.0) q = 1.0;
    if (n == 1) return vals[0];
    assert(key_scratch != nullptr && perm != nullptr && sort_scratch != nullptr);
    for (std::int64_t i = 0; i < n; ++i) key_scratch[i] = f64_sortable_key(vals[i]);
    sort_indirect_i64_scratch(perm, key_scratch, sort_scratch, n, /*ascending=*/true, StopsWithQuery{});
    const double h  = q * static_cast<double>(n - 1);
    const double hf = std::floor(h);
    std::int64_t lo = static_cast<std::int64_t>(hf);
    if (lo < 0)     lo = 0;
    if (lo > n - 1) lo = n - 1;
    const std::int64_t hi = (lo < n - 1) ? (lo + 1) : lo;
    const double frac = h - hf;
    const double vlo = vals[perm[lo]];
    const double vhi = vals[perm[hi]];
    return vlo + (vhi - vlo) * frac;
}

// Prometheus quantile(phi, v) over `vals[0..n)`: the values sort ascending with NaN first (Go's sort.Float64s),
// rank = phi * (n - 1), result = values[lower] * (1 - w) + values[upper] * w with lower = floor(rank),
// upper = min(n - 1, lower + 1), w = rank - lower; so an infinite neighbour times a zero weight is NaN, as
// upstream. phi NaN is NaN, phi < 0 is -Inf, phi > 1 is +Inf, n <= 0 is NaN. Scratch as quantile_f64.
// Numerics (bolt::promql::PromqlNumerics): `zero_weight_exact` (a release after Prometheus 3.5) answers the lower
// value itself when the rank is whole, so an infinite upper neighbour is not turned into NaN; `fused` computes
// vhi * w + lower * (1 - w) as one fma, as an arm64 Go build does.
inline double quantile_prom_f64(const double* BOLT_RESTRICT vals, std::int64_t n, double phi,
                                std::int64_t* BOLT_RESTRICT key_scratch,
                                std::int32_t* BOLT_RESTRICT perm,
                                std::int32_t* BOLT_RESTRICT sort_scratch,
                                bool zero_weight_exact = false, bool fused = false) noexcept {
    assert(vals != nullptr || n <= 0);
    assert(n <= 0x7FFFFFFF && "quantile group too large for int32 argsort perm");
    constexpr double k_nan = std::numeric_limits<double>::quiet_NaN();
    if (n <= 0 || std::isnan(phi)) return k_nan;
    if (phi < 0.0) return -std::numeric_limits<double>::infinity();
    if (phi > 1.0) return std::numeric_limits<double>::infinity();
    assert(key_scratch != nullptr && perm != nullptr && sort_scratch != nullptr);
    std::int64_t nan_count = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        key_scratch[i] = f64_sortable_key(vals[i]);   // NaN keys sort last
        nan_count += std::isnan(vals[i]) ? 1 : 0;
    }
    sort_indirect_i64_scratch(perm, key_scratch, sort_scratch, n, /*ascending=*/true, StopsWithQuery{});
    const double rank = phi * static_cast<double>(n - 1);
    const double fl = std::floor(rank);
    const std::int64_t lo = fl > 0.0 ? static_cast<std::int64_t>(fl) : 0;
    const std::int64_t hi = lo + 1 < n - 1 ? lo + 1 : n - 1;
    const double w = rank - fl;
    // position p of the NaN-first order: the first nan_count are NaN, then the sorted rest
    const double vlo = lo < nan_count ? k_nan : vals[perm[lo - nan_count]];
    const double vhi = hi < nan_count ? k_nan : vals[perm[hi - nan_count]];
    if (w == 0.0 && zero_weight_exact) return vlo;
    const double low_part = vlo * (1.0 - w);
    if (fused) return std::fma(vhi, w, low_part);
    const double hi_part = vhi * w;
    return hi_part + low_part;   // separate statements: no contraction unless asked for
}

// MEDIAN == quantile 0.5.
inline double median_f64(const double* BOLT_RESTRICT vals, std::int64_t n,
                         std::int64_t* BOLT_RESTRICT key_scratch,
                         std::int32_t* BOLT_RESTRICT perm,
                         std::int32_t* BOLT_RESTRICT sort_scratch) noexcept {
    assert(vals != nullptr || n == 0);
    assert(n >= 0);
    return quantile_f64(vals, n, 0.5, key_scratch, perm, sort_scratch);
}

// ---------------------------------------------------------------------------
// Two-input streaming moments for Pearson correlation + covariance.
// Single pass over (x, y) pairs: n, Sx, Sy, Sxy, Sxx, Syy.
// ---------------------------------------------------------------------------
struct CorrMoments {
    double n;     // count of (x,y) pairs
    double sx;    // sum x
    double sy;    // sum y
    double sxy;   // sum x*y
    double sxx;   // sum x*x
    double syy;   // sum y*y
};

BOLT_FORCE_INLINE void corr_moments_init(CorrMoments* BOLT_RESTRICT m) noexcept {
    assert(m != nullptr);
    m->n = 0.0; m->sx = 0.0; m->sy = 0.0;
    m->sxy = 0.0; m->sxx = 0.0; m->syy = 0.0;
}

BOLT_FORCE_INLINE void corr_moments_update(CorrMoments* BOLT_RESTRICT m,
                                           double x, double y) noexcept {
    assert(m != nullptr);
    assert(m->n >= 0.0);
    m->n  += 1.0;
    m->sx += x;
    m->sy += y;
    m->sxy += x * y;
    m->sxx += x * x;
    m->syy += y * y;
}

// fold(&cells[gid[i]], i) for i in [0, n), in row order. Rows land on groups at random, so each cell is asked for a few
// rows ahead: past the caches a grouped fold is otherwise one miss a row.
template <typename Cell, typename Fold>
BOLT_FORCE_INLINE void grouped_fold(Cell* BOLT_RESTRICT cells, const int32_t* BOLT_RESTRICT gid, int64_t n,
                                    Fold&& fold) noexcept {
    assert(n >= 0);
    assert(n == 0 || (cells != nullptr && gid != nullptr));
    constexpr int64_t k_ahead = 16;
    int64_t i = 0;
    for (; i + k_ahead < n; ++i) {
        const Cell* next = cells + gid[i + k_ahead];
        BOLT_PREFETCH_WRITE(next);
        if constexpr (sizeof(Cell) > 16) BOLT_PREFETCH_WRITE(reinterpret_cast<const char*>(next) + sizeof(Cell) - 1);
        fold(cells + gid[i], i);
    }
    for (; i < n; ++i) fold(cells + gid[i], i);
}

// COVAR_POP = (Sxy - Sx*Sy/n) / n. Returns 0.0 for n<1.
inline double covar_pop_finalize(const CorrMoments* BOLT_RESTRICT m) noexcept {
    assert(m != nullptr);
    assert(m->n >= 0.0);
    if (m->n < 1.0) return 0.0;
    return (m->sxy - m->sx * m->sy / m->n) / m->n;
}

// COVAR_SAMP = (Sxy - Sx*Sy/n) / (n-1). Returns 0.0 for n<2.
inline double covar_samp_finalize(const CorrMoments* BOLT_RESTRICT m) noexcept {
    assert(m != nullptr);
    if (m->n < 2.0) return 0.0;
    return (m->sxy - m->sx * m->sy / m->n) / (m->n - 1.0);
}

// Single-input POPULATION variance/stddev via Welford's online algorithm.
// Reuses a CorrMoments' (n, sx, sxx) fields as Welford's (n, running mean,
// running M2) so VarPop/StddevPop need NO separate per-group state from
// Corr/Covar — a fresh corr_moments_init zeroes them (n=0, mean=0, M2=0). This
// is IDENTICAL to Prometheus's stdvar/stddev recurrence and, crucially,
// numerically stable: a zero-variance group (all inputs equal) yields M2
// EXACTLY 0. The raw-moment form (Sxx - Sx^2/n) does NOT — it leaves a ~1e-13
// residue that sqrt amplifies to ~1e-6, so it cannot be used for stddev. A NaN
// sample propagates (mean/M2 become NaN -> variance NaN).
BOLT_FORCE_INLINE void var_moments_update(CorrMoments* BOLT_RESTRICT m,
                                          double x) noexcept {
    assert(m != nullptr);
    assert(m->n >= 0.0);
    m->n += 1.0;
    const double delta = x - m->sx;      // sx := running mean
    m->sx += delta / m->n;
    m->sxx += delta * (x - m->sx);       // sxx := running M2 (>= 0)
}

// VAR_POP = M2 / n. Returns 0.0 for n<1 (moot: a live group always has n>=1;
// a single value yields exactly 0). A single value's M2 is exactly 0.
inline double var_pop_welford_finalize(const CorrMoments* BOLT_RESTRICT m) noexcept {
    assert(m != nullptr);
    assert(m->n >= 0.0);
    if (m->n < 1.0) return 0.0;
    return m->sxx / m->n;
}

// STDDEV_POP = sqrt(VAR_POP). M2 >= 0 by construction (Welford), so sqrt is
// always defined; a zero-variance group yields exactly 0.
inline double stddev_pop_welford_finalize(const CorrMoments* BOLT_RESTRICT m) noexcept {
    assert(m != nullptr);
    return std::sqrt(var_pop_welford_finalize(m));
}

// ---------------------------------------------------------------------------
// Neumaier/Kahan COMPENSATED sum + Prometheus-faithful mean. Reuses a
// CorrMoments' (n, sx, sy) as (count, sum, sum-compensation) and (sxy, sxx) as
// (incremental mean, mean-compensation) — so a compensated SUM/AVG needs no new
// per-group state alongside Corr/Covar (corr_moments_init zeroes them). Matches
// Prometheus's sum/avg including large-magnitude cancellation (sum over
// {2, 8, 1e100, -1e100} == 10, not the naive 0) and the ±Inf-overflow avg guard
// (avg over ±9.988e307 == 0). This is a SEPARATE aggregate from the naive
// SQL SUM/AVG — only a caller that asks for compensation folds through here.
// ---------------------------------------------------------------------------

// /fp:fast-immune tests (MSVC /fp:fast can fold std::isinf/isfinite on an
// inlined value to a constant, assuming finiteness — these inspect the IEEE-754
// exponent bits instead, so they survive aggressive optimisation).
inline bool gs_is_inf(double x) noexcept {
    std::uint64_t u; std::memcpy(&u, &x, sizeof(u));
    return (u & 0x7FFFFFFFFFFFFFFFULL) == 0x7FF0000000000000ULL;  // exp all-1, mant 0
}
inline bool gs_is_finite(double x) noexcept {
    std::uint64_t u; std::memcpy(&u, &x, sizeof(u));
    return (u & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;  // exp not all-1
}
inline bool gs_is_nan(double x) noexcept {
    std::uint64_t u; std::memcpy(&u, &x, sizeof(u));
    return (u & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL &&
           (u & 0x000FFFFFFFFFFFFFULL) != 0;
}
inline bool gs_signbit(double x) noexcept {
    std::uint64_t u; std::memcpy(&u, &x, sizeof(u));
    return (u >> 63) != 0;
}

BOLT_FORCE_INLINE void neumaier_add(double* BOLT_RESTRICT sum,
                                    double* BOLT_RESTRICT c, double v) noexcept {
    assert(sum != nullptr && c != nullptr);
    const double t = *sum + v;
    if (std::fabs(*sum) >= std::fabs(v)) *c += (*sum - t) + v;
    else                                 *c += (v - t) + *sum;
    *sum = t;
}

inline double neumaier_result(double sum, double c) noexcept {
    return gs_is_inf(sum) ? sum : sum + c;   // overflow -> Inf, don't add NaN
}

// Prometheus incremental (Kahan-compensated) mean; `*c` is the running
// compensation. Once the mean is ±Inf a finite / same-sign-Inf sample keeps it.
BOLT_FORCE_INLINE double promql_mean_update(double mean, double* BOLT_RESTRICT c,
                                            double count, double v) noexcept {
    assert(c != nullptr && count > 0.0);
    if (gs_is_inf(mean)) {
        if (gs_is_inf(v) && gs_signbit(v) == gs_signbit(mean)) return mean;
        if (!gs_is_inf(v) && !gs_is_nan(v)) return mean;
    }
    const double q = (count - 1.0) / count;
    const double base = q * mean, inc = v / count;
    double bc = q * (*c);
    const double t = base + inc;
    if (!gs_is_finite(t)) { *c = 0.0; return t; }
    bc += (std::fabs(base) >= std::fabs(inc)) ? (base - t) + inc : (inc - t) + base;
    *c = bc;
    return t;
}

// Compensated SUM fold: CorrMoments used as (n, sx=sum, sy=comp).
BOLT_FORCE_INLINE void kahan_sum_update(CorrMoments* BOLT_RESTRICT m, double x) noexcept {
    assert(m != nullptr);
    m->n += 1.0;
    neumaier_add(&m->sx, &m->sy, x);
}
inline double kahan_sum_finalize(const CorrMoments* BOLT_RESTRICT m) noexcept {
    assert(m != nullptr);
    return neumaier_result(m->sx, m->sy);
}

// Compensated AVG fold: CorrMoments used as (n, sx=sum, sy=sum-comp,
// sxy=mean, sxx=mean-comp). Finalize = Neumaier sum / count while finite, else
// the ±Inf-guarded incremental mean (matches Prometheus avg exactly).
BOLT_FORCE_INLINE void avg_kahan_update(CorrMoments* BOLT_RESTRICT m, double x) noexcept {
    assert(m != nullptr);
    m->n += 1.0;
    neumaier_add(&m->sx, &m->sy, x);
    m->sxy = promql_mean_update(m->sxy, &m->sxx, m->n, x);
}
inline double avg_kahan_finalize(const CorrMoments* BOLT_RESTRICT m) noexcept {
    assert(m != nullptr);
    if (m->n < 1.0) return std::nan("");
    const double s = neumaier_result(m->sx, m->sy);
    // Finite sum: exact mean. Overflow (±Inf) -> the ±Inf-guarded incremental
    // mean (recovers e.g. avg over ±9.988e307 == 0). gs_is_finite is
    // /fp:fast-immune (std::isfinite folds to true on an inlined ±Inf here).
    return gs_is_finite(s) ? s / m->n : m->sxy + m->sxx;
}

// Pearson r = (n*Sxy - Sx*Sy) / sqrt((n*Sxx - Sx^2)(n*Syy - Sy^2)).
// Returns 0.0 for n<2 or a degenerate (zero-variance) input.
inline double corr_finalize(const CorrMoments* BOLT_RESTRICT m) noexcept {
    assert(m != nullptr);
    assert(m->n >= 0.0);
    if (m->n < 2.0) return 0.0;
    const double cov = m->n * m->sxy - m->sx * m->sy;
    const double vx  = m->n * m->sxx - m->sx * m->sx;
    const double vy  = m->n * m->syy - m->sy * m->sy;
    const double denom = std::sqrt(vx * vy);
    return (denom > 0.0) ? (cov / denom) : 0.0;
}

}  // namespace group_stats
}  // namespace kernels
}  // namespace bolt
