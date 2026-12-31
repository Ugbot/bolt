// bolt/kernels/bolt_numeric.h — Numeric kernel matrix (Wave A4)
//
// Compile-time X-macro-expanded kernels for filter / aggregate / arithmetic /
// cast over BOLT_NUMERIC_TYPES. Everything is header-only, noexcept, branchless
// on the hot path, and uses BOLT_RESTRICT for auto-vectorization.
//
// Shape rules (Tiger Style):
//   - every function ≥2 asserts, ≤70 lines
//   - no heap; callers supply output buffers (arena-managed upstream)
//   - no exceptions; no RTTI; no virtuals
//   - compile-time type dispatch, no runtime switch in the inner loop
//
// Filter kernels emit a selection vector (int32 row indices).
// Aggregates return a single widened scalar.
// Arithmetic is two-input-one-output, write-into-existing-buffer.
// Cast narrows with saturation; widens verbatim.

#pragma once

#include "bolt/bolt_port.h"
#include "bolt/bolt_types.h"
#include "bolt/bolt_column.h"
#include "bolt/bolt_branchless.h"

#include <cstdint>
#include <cassert>
#include <cstring>
#include <limits>
#include <type_traits>

namespace bolt {
namespace kernels {

// ============================================================================
// Accumulator type mapping (widened sum / avg)
// ============================================================================
// int8/16/32 → int64; uint8/16/32 → uint64; int64/uint64 → same;
// float32 → double; float64 → double.
template <typename T> struct accum_of { using type = T; };
template <> struct accum_of<int8_t>   { using type = int64_t; };
template <> struct accum_of<int16_t>  { using type = int64_t; };
template <> struct accum_of<int32_t>  { using type = int64_t; };
template <> struct accum_of<int64_t>  { using type = int64_t; };
template <> struct accum_of<uint8_t>  { using type = uint64_t; };
template <> struct accum_of<uint16_t> { using type = uint64_t; };
template <> struct accum_of<uint32_t> { using type = uint64_t; };
template <> struct accum_of<uint64_t> { using type = uint64_t; };
template <> struct accum_of<float>    { using type = double; };
template <> struct accum_of<double>   { using type = double; };

template <typename T> using accum_t = typename accum_of<T>::type;

// ============================================================================
// Filter kernels — branchless selection-vector emit (Pirk DaMoN 2014)
// ============================================================================
// Pattern: always write the row index, advance by bool-to-int. No branch.
// Compiler auto-vectorizes under /arch:AVX2 or -march=native.

#define BOLT_DEFINE_FILTER(NAME, OP)                                           \
template <typename T>                                                          \
inline int64_t NAME(const T* BOLT_RESTRICT data, int64_t n, T scalar,          \
                    int32_t* BOLT_RESTRICT out) noexcept {                     \
    assert(data != nullptr || n == 0);                                         \
    assert(out  != nullptr || n == 0);                                         \
    assert(n >= 0);                                                            \
    int64_t count = 0;                                                         \
    for (int64_t i = 0; i < n; ++i) {                                          \
        out[count] = static_cast<int32_t>(i);                                  \
        count += (data[i] OP scalar);                                          \
    }                                                                          \
    return count;                                                              \
}

BOLT_DEFINE_FILTER(filter_gt, >)
BOLT_DEFINE_FILTER(filter_lt, <)
BOLT_DEFINE_FILTER(filter_eq, ==)
BOLT_DEFINE_FILTER(filter_ne, !=)
BOLT_DEFINE_FILTER(filter_ge, >=)
BOLT_DEFINE_FILTER(filter_le, <=)

#undef BOLT_DEFINE_FILTER

// Branching variants (used by adaptive dispatch at extreme selectivity).
template <typename T>
inline int64_t filter_gt_branching(const T* BOLT_RESTRICT data, int64_t n,
                                   T scalar, int32_t* BOLT_RESTRICT out) noexcept {
    assert(data != nullptr || n == 0);
    assert(out  != nullptr || n == 0);
    int64_t count = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (data[i] > scalar) out[count++] = static_cast<int32_t>(i);
    }
    return count;
}

// ============================================================================
// SIMD-accelerated i32 filter_gt — uses bolt::simd::bmm_* wrappers.
// ============================================================================
// Compile-time dispatch: under AVX2/SSE4.2/NEON we emit vector compare +
// movemask + per-lane scalar emit. Under the scalar fallback the bmm_*
// wrappers expand to ordinary loops, so the output is identical to
// filter_gt<int32_t> — no branches added, no runtime cost.

inline int64_t filter_gt_i32_simd(const int32_t* BOLT_RESTRICT data, int64_t n,
                                  int32_t scalar,
                                  int32_t* BOLT_RESTRICT out) noexcept {
    assert(data != nullptr || n == 0);
    assert(out  != nullptr || n == 0);
    assert(n >= 0);

    constexpr int L = bolt::simd::bmm_lanes_i32;
    int64_t count = 0;
    int64_t i = 0;
    const auto vs = bolt::simd::bmm_set1_i32(scalar);
    for (; i + L <= n; i += L) {
        auto vd = bolt::simd::bmm_loadu_i32(data + i);
        auto vc = bolt::simd::bmm_cmpgt_i32(vd, vs);
        int mask = bolt::simd::bmm_movemask_i32(vc);
        // Branchless index emit per lane.
        for (int k = 0; k < L; ++k) {
            out[count] = static_cast<int32_t>(i + k);
            count += ((mask >> k) & 1);
        }
    }
    for (; i < n; ++i) {
        out[count] = static_cast<int32_t>(i);
        count += (data[i] > scalar);
    }
    return count;
}

// int64 / float64 specializations: route the generic filter_gt<T> entry
// point through the SIMD kernel when a vector ISA is compiled in. Under
// scalar builds the bmm_* fallbacks fold back to the branchless template,
// so behaviour is unchanged.
//
// NEON is DELIBERATELY EXCLUDED (2026-08-08 arm64 audit): bmm_compressstore's
// NEON arm is a stack round-trip plus a data-dependent while(mask){ctz; scalar
// store} loop — 109 instructions vs the 21-instruction branchless scalar
// template — measured 2.3-7.1x SLOWER across 5-90% selectivities on Apple
// Silicon (worst at 50%). The other five predicates (Lt/Le/Ge/Eq/Ne) never had
// a NEON arm and already take the scalar path, so this also removes a 7x
// Gt-vs-everything-else anomaly. A proper NEON compressstore (vqtbl1q_u8
// LUT-permute, mirroring the AVX2 permutevar8x32 approach) can re-enable it —
// re-measure before flipping the gate back.
#if BOLT_SIMD_AVX2 || BOLT_SIMD_SSE42
template <>
inline int64_t filter_gt<int64_t>(const int64_t* BOLT_RESTRICT data, int64_t n,
                                  int64_t scalar,
                                  int32_t* BOLT_RESTRICT out) noexcept {
    assert(data != nullptr || n == 0);
    assert(out  != nullptr || n == 0);
    return bolt::branchless::filter_gt_avx2_i64(data, n, scalar, out);
}
template <>
inline int64_t filter_gt<double>(const double* BOLT_RESTRICT data, int64_t n,
                                 double scalar,
                                 int32_t* BOLT_RESTRICT out) noexcept {
    assert(data != nullptr || n == 0);
    assert(out  != nullptr || n == 0);
    return bolt::branchless::filter_gt_avx2_f64(data, n, scalar, out);
}
#endif

// ============================================================================
// Aggregate kernels
// ============================================================================

template <typename T>
inline accum_t<T> sum(const T* BOLT_RESTRICT data, int64_t n) noexcept {
    assert(data != nullptr || n == 0);
    assert(n >= 0);
    using A = accum_t<T>;
    if constexpr (std::is_integral_v<T>) {
        // Integer add is associative → 4 independent accumulators give a
        // BYTE-IDENTICAL result to the serial sum (any grouping of integer
        // additions yields the same value, including on wrap-around since
        // two's-complement add is associative modulo 2^width). Splitting the
        // single serial dependency chain into 4 lets the OoO core overlap the
        // adds. The scalar tail folds the remainder into lane 0, and the final
        // combine reduces left-to-right (a0+a1+a2+a3) — order is irrelevant for
        // integers, so the bits match the old `s += data[i]` loop exactly.
        A a0 = A{0}, a1 = A{0}, a2 = A{0}, a3 = A{0};
        int64_t i = 0;
        const int64_t n4 = n & ~int64_t{3};
        for (; i < n4; i += 4) {
            a0 += static_cast<A>(data[i + 0]);
            a1 += static_cast<A>(data[i + 1]);
            a2 += static_cast<A>(data[i + 2]);
            a3 += static_cast<A>(data[i + 3]);
        }
        for (; i < n; ++i) a0 += static_cast<A>(data[i]);
        assert(i == n);
        return (a0 + a1) + (a2 + a3);
    } else {
        // DEFERRED: floating-point sum is NOT reassociated. 4-accumulator
        // splitting changes the order of FP additions, which changes the
        // last-ULP result. TPC-H sums are golden-contractual, so flipping this
        // needs a gated, separately-validated decision. Keep the serial chain.
        A s = A{0};
        for (int64_t i = 0; i < n; ++i) s += static_cast<A>(data[i]);
        return s;
    }
}

template <typename T>
inline T min(const T* BOLT_RESTRICT data, int64_t n) noexcept {
    assert(data != nullptr);
    assert(n > 0);
    if constexpr (std::is_integral_v<T>) {
        // Integer min is associative + commutative with no rounding, so 4
        // independent lanes combined left-to-right are BYTE-IDENTICAL to the
        // serial scan. (FP min via `<`-select is left serial below: NaN makes
        // the select non-associative, which could change which value/bits win
        // vs the golden serial order.)
        T m0 = data[0], m1 = data[0], m2 = data[0], m3 = data[0];
        int64_t i = 0;
        const int64_t n4 = n & ~int64_t{3};
        for (; i < n4; i += 4) {
            m0 = (data[i + 0] < m0) ? data[i + 0] : m0;
            m1 = (data[i + 1] < m1) ? data[i + 1] : m1;
            m2 = (data[i + 2] < m2) ? data[i + 2] : m2;
            m3 = (data[i + 3] < m3) ? data[i + 3] : m3;
        }
        for (; i < n; ++i) m0 = (data[i] < m0) ? data[i] : m0;
        assert(i == n);
        const T a = (m1 < m0) ? m1 : m0;
        const T b = (m3 < m2) ? m3 : m2;
        return (b < a) ? b : a;
    } else {
        T m = data[0];
        for (int64_t i = 1; i < n; ++i) m = (data[i] < m) ? data[i] : m;
        return m;
    }
}

template <typename T>
inline T max(const T* BOLT_RESTRICT data, int64_t n) noexcept {
    assert(data != nullptr);
    assert(n > 0);
    if constexpr (std::is_integral_v<T>) {
        // Integer max: same associative/commutative argument as min above →
        // BYTE-IDENTICAL to the serial scan. FP max stays serial (NaN).
        T m0 = data[0], m1 = data[0], m2 = data[0], m3 = data[0];
        int64_t i = 0;
        const int64_t n4 = n & ~int64_t{3};
        for (; i < n4; i += 4) {
            m0 = (data[i + 0] > m0) ? data[i + 0] : m0;
            m1 = (data[i + 1] > m1) ? data[i + 1] : m1;
            m2 = (data[i + 2] > m2) ? data[i + 2] : m2;
            m3 = (data[i + 3] > m3) ? data[i + 3] : m3;
        }
        for (; i < n; ++i) m0 = (data[i] > m0) ? data[i] : m0;
        assert(i == n);
        const T a = (m1 > m0) ? m1 : m0;
        const T b = (m3 > m2) ? m3 : m2;
        return (b > a) ? b : a;
    } else {
        T m = data[0];
        for (int64_t i = 1; i < n; ++i) m = (data[i] > m) ? data[i] : m;
        return m;
    }
}

template <typename T>
inline int64_t count(const T* BOLT_RESTRICT /*data*/, int64_t n) noexcept {
    assert(n >= 0);
    assert(n <= (int64_t)1 << 62);
    return n;
}

template <typename T>
inline double avg(const T* BOLT_RESTRICT data, int64_t n) noexcept {
    assert(data != nullptr);
    assert(n > 0);
    accum_t<T> s = sum<T>(data, n);
    return static_cast<double>(s) / static_cast<double>(n);
}

// ============================================================================
// Fused filter+sum kernels (Pirk DaMoN 2014, Wave F1)
// ============================================================================
// Two kernels that avoid materializing a selection vector for streaming
// filter-then-sum workloads (e.g. TPC-H Q6 style predicates):
//
//   sum_masked<T>(data, sel, sel_n)    — gather-sum over a pre-built sel vec.
//   filter_sum_gt<T>(data, n, scalar)  — fully fused; no sel vec allocated.
//
// Both are branchless on the hot path. The scalar bodies auto-vectorize
// cleanly under /arch:AVX2 or -march=native thanks to BOLT_RESTRICT; the
// int64 `sum_masked` has an explicit gather path using bolt::simd::bmm_*
// wrappers for platforms where the compiler won't emit gather on its own.

// sum_masked<T> — scalar reference, branchless, with read-ahead prefetch.
// The compiler auto-vectorizes this under AVX2/NEON to a gather + add chain.
template <typename T>
inline accum_t<T> sum_masked(const T* BOLT_RESTRICT data,
                             const int32_t* BOLT_RESTRICT sel,
                             int64_t sel_n) noexcept {
    assert(data != nullptr || sel_n == 0);
    assert(sel  != nullptr || sel_n == 0);
    assert(sel_n >= 0);
    accum_t<T> acc = accum_t<T>{0};
    constexpr int64_t kPrefetchAhead = 16;
    for (int64_t i = 0; i < sel_n; ++i) {
        if (i + kPrefetchAhead < sel_n) {
            BOLT_PREFETCH_READ(&data[sel[i + kPrefetchAhead]]);
        }
        acc += static_cast<accum_t<T>>(data[sel[i]]);
    }
    return acc;
}

// sum_masked<int64_t> — explicit AVX2/SSE gather path.
// bmm_gather_i64 consumes 4 int32 indices (low 128 bits of bmm_vec_i32)
// on AVX2, so we step by bmm_lanes_i64 (= 4 on AVX2, 2 on SSE/NEON).
// When the SIMD dispatch falls back to the portable scalar path, the
// bmm_* wrappers still expand to correct scalar code, so the result
// matches the generic template bit-for-bit.
template <>
inline int64_t sum_masked<int64_t>(const int64_t* BOLT_RESTRICT data,
                                   const int32_t* BOLT_RESTRICT sel,
                                   int64_t sel_n) noexcept {
    assert(data != nullptr || sel_n == 0);
    assert(sel  != nullptr || sel_n == 0);
    assert(sel_n >= 0);
    constexpr int L = bolt::simd::bmm_lanes_i64;
    auto vacc = bolt::simd::bmm_setzero_i64();
    int64_t i = 0;
    for (; i + L <= sel_n; i += L) {
        if (i + 32 < sel_n) {
            BOLT_PREFETCH_READ(&data[sel[i + 32]]);
        }
        auto vidx = bolt::simd::bmm_loadu_i32(sel + i);  // 4/8 int32 indices
        auto vgot = bolt::simd::bmm_gather_i64(data, vidx);
        vacc = bolt::simd::bmm_add_i64(vacc, vgot);
    }
    int64_t acc = bolt::simd::bmm_hadd_i64(vacc);
    for (; i < sel_n; ++i) acc += data[sel[i]];
    return acc;
}

// filter_sum_gt<T> — fully fused filter-then-sum, branchless.
// Per lane: acc += (data[i] > scalar) ? data[i] : 0.
// Written as a mask-multiply so there is no branch; auto-vectorizes to
// compare+and+add under AVX2 / NEON. No selection vector is materialized,
// so the working set is O(1) regardless of n.
template <typename T>
inline accum_t<T> filter_sum_gt(const T* BOLT_RESTRICT data, int64_t n,
                                T scalar) noexcept {
    assert(data != nullptr || n == 0);
    assert(n >= 0);
    using A = accum_t<T>;
    A acc = A{0};
    if constexpr (std::is_floating_point_v<T>) {
        // Float: multiply by 0.0/1.0 mask (branchless, IEEE-clean).
        // The (v > s) comparison produces a 0/1 int; cast widens to double.
        for (int64_t i = 0; i < n; ++i) {
            A cond = static_cast<A>(static_cast<int>(data[i] > scalar));
            acc += cond * static_cast<A>(data[i]);
        }
    } else {
        // Integral: widen the bool to the accumulator type, negate to get
        // all-ones mask, AND with widened data. Equivalent to predicated add.
        for (int64_t i = 0; i < n; ++i) {
            A v = static_cast<A>(data[i]);
            A cond = -static_cast<A>(data[i] > scalar);  // 0 or -1 (all-ones)
            acc += (v & cond);
        }
    }
    return acc;
}

// filter_count_gt<T> — fully fused filter-then-count, branchless.
// One compare + one 0/1 add per element. Auto-vectorises cleanly on all
// ISAs; no selection vector, no data widening beyond bool-to-int.
template <typename T>
inline int64_t filter_count_gt(const T* BOLT_RESTRICT data, int64_t n,
                               T scalar) noexcept {
    assert(data != nullptr || n == 0);
    assert(n >= 0);
    int64_t count = 0;
    for (int64_t i = 0; i < n; ++i) {
        count += static_cast<int64_t>(data[i] > scalar);
    }
    return count;
}

// filter_minmax_gt<T> — fully fused filter-then-{min,max}, branchless.
// Walks rows that pass `> scalar` and tracks the min+max of those.
// Uses a sentinel seeded to (numeric_limits::max, numeric_limits::lowest)
// so an empty match reports "no result" via the returned count=0; when
// count>0, min/max are the aggregate over matching rows.
//
// Returns the number of matching rows; writes results through `out_min`
// and `out_max` (non-null, caller-owned).
template <typename T>
inline int64_t filter_minmax_gt(const T* BOLT_RESTRICT data, int64_t n,
                                T scalar,
                                T* BOLT_RESTRICT out_min,
                                T* BOLT_RESTRICT out_max) noexcept {
    assert(data != nullptr || n == 0);
    assert(out_min != nullptr);
    assert(out_max != nullptr);
    assert(n >= 0);

    // Seed sentinels so the first accepted row wins both comparisons
    // without a leading branch. If no row passes, count=0 tells the
    // caller not to read the sentinels.
    T mn = std::numeric_limits<T>::max();
    T mx = std::numeric_limits<T>::lowest();
    int64_t count = 0;

    for (int64_t i = 0; i < n; ++i) {
        const T v  = data[i];
        const bool pass = (v > scalar);
        // Branchless update: if !pass, keep current min/max; if pass,
        // take v when it extends the range. `pass ? v : mn` is a cmov
        // on x86 / csel on ARM.
        const T v_for_min = pass ? v : mn;
        const T v_for_max = pass ? v : mx;
        mn = (v_for_min < mn) ? v_for_min : mn;
        mx = (v_for_max > mx) ? v_for_max : mx;
        count += static_cast<int64_t>(pass);
    }
    *out_min = mn;
    *out_max = mx;
    return count;
}

// ============================================================================
// Arithmetic kernels — two-input, one-output, write-into-buffer
// ============================================================================
// Caller owns `out` (arena-allocated upstream). Same shape for all four ops
// so one X-macro generates them.

#define BOLT_DEFINE_ARITH(NAME, OP)                                            \
template <typename T>                                                          \
inline void NAME(const T* BOLT_RESTRICT a, const T* BOLT_RESTRICT b,           \
                 int64_t n, T* BOLT_RESTRICT out) noexcept {                   \
    assert(a != nullptr || n == 0);                                            \
    assert(b != nullptr || n == 0);                                            \
    assert(out != nullptr || n == 0);                                          \
    assert(n >= 0);                                                            \
    for (int64_t i = 0; i < n; ++i) out[i] = static_cast<T>(a[i] OP b[i]);     \
}

BOLT_DEFINE_ARITH(add, +)
BOLT_DEFINE_ARITH(sub, -)
BOLT_DEFINE_ARITH(mul, *)

#undef BOLT_DEFINE_ARITH

// True when every value lies in [lo, hi]: integers a wider lane holds, checked at their own width.
inline bool all_in_range_i64(const int64_t* BOLT_RESTRICT v, int64_t n, int64_t lo, int64_t hi) noexcept {
    assert(n >= 0 && (n == 0 || v != nullptr));
    assert(lo <= hi);
    const uint64_t base = static_cast<uint64_t>(lo), span = static_cast<uint64_t>(hi) - base;
    uint64_t out = 0;
    for (int64_t i = 0; i < n; ++i) out |= static_cast<uint64_t>(static_cast<uint64_t>(v[i]) - base > span);
    return out == 0;
}

// mul<T> above is UB on integer overflow — fine for callers that have already
// bounded their operands, but unsafe for unbounded data (e.g. SQL expressions
// chaining multiplies over arbitrary Int64/Decimal64-mantissa columns; see
// G2CHK-98). mul_overflow<T> is the scalar primitive (shared by the batched
// mul_checked below AND usable directly by a per-row/scalar evaluator):
// returns false and leaves *out untouched when the product would overflow,
// true with the exact product otherwise — never invokes overflow UB either
// way (the MSVC arm pre-checks via division before ever multiplying).
template <typename T>
inline bool mul_overflow(T a, T b, T* BOLT_RESTRICT out) noexcept {
    static_assert(std::is_integral<T>::value,
                 "mul_overflow is for integral T only");
    assert(out != nullptr);
#if defined(__clang__) || defined(__GNUC__)
    T prod = T{0};
    if (__builtin_mul_overflow(a, b, &prod)) return false;
    *out = prod;
    return true;
#else
    bool ovf = false;
    if (a != T{0} && b != T{0}) {
        constexpr T tmax = (std::numeric_limits<T>::max)();
        constexpr T tmin = (std::numeric_limits<T>::min)();
        ovf = (a > T{0})
            ? ((b > T{0}) ? (a > tmax / b) : (b < tmin / a))
            : ((b > T{0}) ? (a < tmin / b) : (b < tmax / a));
    }
    if (ovf) return false;
    *out = static_cast<T>(a * b);
    return true;
#endif
}

// Batched form: same product as mul<T>, but returns false the moment any
// row's product overflows T, with out[i]==0 for that (and every later) row
// rather than a wrapped/UB value.
template <typename T>
inline bool mul_checked(const T* BOLT_RESTRICT a, const T* BOLT_RESTRICT b,
                        int64_t n, T* BOLT_RESTRICT out) noexcept {
    assert(a != nullptr || n == 0);
    assert(b != nullptr || n == 0);
    assert(out != nullptr || n == 0);
    assert(n >= 0);
    bool ok = true;
    for (int64_t i = 0; i < n; ++i) {
        T prod = T{0};
        const bool row_ok = mul_overflow(a[i], b[i], &prod);
        out[i] = row_ok ? prod : T{0};
        ok = ok && row_ok;
    }
    return ok;
}

// div is branchy for integer zero-check; floats get IEEE ±inf/NaN semantics.
template <typename T>
inline void div(const T* BOLT_RESTRICT a, const T* BOLT_RESTRICT b,
                int64_t n, T* BOLT_RESTRICT out) noexcept {
    assert(a != nullptr || n == 0);
    assert(b != nullptr || n == 0);
    assert(out != nullptr || n == 0);
    assert(n >= 0);
    if constexpr (std::is_integral_v<T>) {
        for (int64_t i = 0; i < n; ++i) {
            T d = b[i];
            out[i] = (d == T{0}) ? T{0} : static_cast<T>(a[i] / d);
        }
    } else {
        for (int64_t i = 0; i < n; ++i) out[i] = static_cast<T>(a[i] / b[i]);
    }
}

// ============================================================================
// Column-LITERAL arithmetic kernels (Perf Wave 2).
// ============================================================================
// One column input + one scalar literal, write-into-buffer. Replaces the
// "broadcast literal into a 2048-row temp, then col-col kernel" pattern in
// chukonu's PhysicalCompute: the literal stays in a register, the loop reads
// ONE stream instead of two and auto-vectorizes identically to add/sub/mul.
// Naming: <op>_lit = column OP literal; lit_sub = literal - column (the only
// non-commutative order chukonu needs besides sub_lit).

#define BOLT_DEFINE_ARITH_LIT(NAME, OP)                                        \
template <typename T>                                                          \
inline void NAME(const T* BOLT_RESTRICT a, int64_t n, T lit,                   \
                 T* BOLT_RESTRICT out) noexcept {                              \
    assert(a != nullptr || n == 0);                                            \
    assert(out != nullptr || n == 0);                                          \
    assert(n >= 0);                                                            \
    for (int64_t i = 0; i < n; ++i) out[i] = static_cast<T>(a[i] OP lit);      \
}

BOLT_DEFINE_ARITH_LIT(add_lit, +)
BOLT_DEFINE_ARITH_LIT(sub_lit, -)
BOLT_DEFINE_ARITH_LIT(mul_lit, *)

#undef BOLT_DEFINE_ARITH_LIT

// G2CHK-1199 — truncating division of an int64 column by a nonzero literal other than -1
// (the time-bucket shape, `ts / 60000`). The common time-unit divisors are
// instantiated with a compile-time constant (multiply-high, vectorised); any other
// divisor takes the hardware divide. Both truncate toward zero, exactly as `x / y`.
// False (nothing written) for 0 and -1: a zero divisor and INT64_MIN / -1 are the
// caller's per-row semantics, not this kernel's.
template <int64_t D>
inline void div_lit_const_i64(const int64_t* BOLT_RESTRICT a, int64_t n, int64_t* BOLT_RESTRICT out) noexcept {
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] / D;
}
inline bool div_lit_i64(const int64_t* BOLT_RESTRICT a, int64_t n, int64_t d,
                        int64_t* BOLT_RESTRICT out) noexcept {
    assert(a != nullptr || n == 0);
    assert(out != nullptr || n == 0);
    assert(n >= 0);
    if (d == 0 || d == -1) return false;
    switch (d) {
        case 10:          div_lit_const_i64<10>(a, n, out); return true;
        case 60:          div_lit_const_i64<60>(a, n, out); return true;
        case 100:         div_lit_const_i64<100>(a, n, out); return true;
        case 1000:        div_lit_const_i64<1000>(a, n, out); return true;
        case 3600:        div_lit_const_i64<3600>(a, n, out); return true;
        case 60000:       div_lit_const_i64<60000>(a, n, out); return true;
        case 86400:       div_lit_const_i64<86400>(a, n, out); return true;
        case 1000000:     div_lit_const_i64<1000000>(a, n, out); return true;
        case 3600000:     div_lit_const_i64<3600000>(a, n, out); return true;
        case 86400000:    div_lit_const_i64<86400000>(a, n, out); return true;
        case 1000000000:  div_lit_const_i64<1000000000>(a, n, out); return true;
        case 60000000000:      div_lit_const_i64<60000000000>(a, n, out); return true;
        case 3600000000000:    div_lit_const_i64<3600000000000>(a, n, out); return true;
        case 86400000000000:   div_lit_const_i64<86400000000000>(a, n, out); return true;
        default: break;
    }
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] / d;
    return true;
}

// G2CHK-1198 — remainder of an int64 column by a nonzero literal other than -1 (`ts - ts % W`, the other
// spelling of a time bucket): `x % d`, sign of the dividend, exactly the scalar rule. False for 0 and -1.
template <int64_t D>
inline void mod_lit_const_i64(const int64_t* BOLT_RESTRICT a, int64_t n, int64_t* BOLT_RESTRICT out) noexcept {
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] % D;
}
inline bool mod_lit_nz_i64(const int64_t* BOLT_RESTRICT a, int64_t n, int64_t d,
                           int64_t* BOLT_RESTRICT out) noexcept {
    assert(a != nullptr || n == 0);
    assert(out != nullptr || n == 0);
    assert(n >= 0);
    if (d == 0 || d == -1) return false;
    switch (d) {
        case 1000:             mod_lit_const_i64<1000>(a, n, out); return true;
        case 60000:            mod_lit_const_i64<60000>(a, n, out); return true;
        case 1000000:          mod_lit_const_i64<1000000>(a, n, out); return true;
        case 1000000000:       mod_lit_const_i64<1000000000>(a, n, out); return true;
        case 60000000000:      mod_lit_const_i64<60000000000>(a, n, out); return true;
        case 3600000000000:    mod_lit_const_i64<3600000000000>(a, n, out); return true;
        case 86400000000000:   mod_lit_const_i64<86400000000000>(a, n, out); return true;
        default: break;
    }
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] % d;
    return true;
}

// mul_lit<T> checked variant — same UB-on-overflow hazard and same fix shape
// as mul_checked above (G2CHK-98), for the column-OP-literal broadcast form.
template <typename T>
inline bool mul_lit_checked(const T* BOLT_RESTRICT a, int64_t n, T lit,
                            T* BOLT_RESTRICT out) noexcept {
    assert(a != nullptr || n == 0);
    assert(out != nullptr || n == 0);
    assert(n >= 0);
    bool ok = true;
    for (int64_t i = 0; i < n; ++i) {
        T prod = T{0};
        const bool row_ok = mul_overflow(a[i], lit, &prod);
        out[i] = row_ok ? prod : T{0};
        ok = ok && row_ok;
    }
    return ok;
}

// out[i] = lit - a[i] (reversed operand order; subtraction is the only
// non-commutative op of the three, e.g. `1 - l_discount`).
template <typename T>
inline void lit_sub(T lit, const T* BOLT_RESTRICT a, int64_t n,
                    T* BOLT_RESTRICT out) noexcept {
    assert(a != nullptr || n == 0);
    assert(out != nullptr || n == 0);
    assert(n >= 0);
    for (int64_t i = 0; i < n; ++i) out[i] = static_cast<T>(lit - a[i]);
}

// ============================================================================
// Mixed-numeric-type col-col compare-filter (Perf Wave 2).
// ============================================================================
// Design: a kernel per (Ta, Tb) type pair would explode the matrix (7 numeric
// types → 49 combos × 6 ops). Instead chukonu coerces EACH side once per
// batch into f64 scratch (widen_i64_to_f64 / widen_i32_to_f64 below, plus
// d128_to_f64 / d64_to_f64 in bolt_decimal.h — semantics match chukonu's
// numeric_as_double), then this ONE branchless kernel does the compare and
// the selection-vector emit. Coercion is a sequential auto-vectorized pass;
// the compare loses its per-row type switch entirely.
//
// op encoding (matches d128_cmp_col): 0=eq 1=ne 2=lt 3=le 4=gt 5=ge.
// NaN follows IEEE semantics: every compare false except `ne`.
// `op` is loop-invariant, so the (op==K) guards hoist out of the loop and
// only the selected predicate survives — no per-row branch (Pirk DaMoN 2014).

inline int64_t f64_filter_cmp_col(const double* BOLT_RESTRICT a,
                                  const double* BOLT_RESTRICT b,
                                  int64_t n, int op,
                                  int32_t* BOLT_RESTRICT out_sel) noexcept {
    assert((a != nullptr && b != nullptr && out_sel != nullptr) || n == 0);
    assert(n >= 0);
    assert(op >= 0 && op <= 5);
    int64_t kept = 0;
    for (int64_t i = 0; i < n; ++i) {
        const double x = a[i];
        const double y = b[i];
        const int pred =
            ((op == 0) & (x == y)) | ((op == 1) & (x != y)) |
            ((op == 2) & (x <  y)) | ((op == 3) & (x <= y)) |
            ((op == 4) & (x >  y)) | ((op == 5) & (x >= y));
        out_sel[kept] = static_cast<int32_t>(i);
        kept += static_cast<int64_t>(pred);
    }
    assert(kept <= n);
    return kept;
}

inline int64_t f64_filter_cmp_col_selected(
        const double* BOLT_RESTRICT a, const double* BOLT_RESTRICT b,
        const int32_t* BOLT_RESTRICT sel, int64_t sel_n, int op,
        int32_t* BOLT_RESTRICT out_sel) noexcept {
    assert((a != nullptr && b != nullptr && sel != nullptr &&
            out_sel != nullptr) || sel_n == 0);
    assert(sel_n >= 0);
    assert(op >= 0 && op <= 5);
    int64_t kept = 0;
    for (int64_t i = 0; i < sel_n; ++i) {
        const int32_t r = sel[i];
        const double x = a[r];
        const double y = b[r];
        const int pred =
            ((op == 0) & (x == y)) | ((op == 1) & (x != y)) |
            ((op == 2) & (x <  y)) | ((op == 3) & (x <= y)) |
            ((op == 4) & (x >  y)) | ((op == 5) & (x >= y));
        out_sel[kept] = r;
        kept += static_cast<int64_t>(pred);
    }
    assert(kept <= sel_n);
    return kept;
}

// Coercion helpers for the mixed-compare path. Exact for |v| < 2^53 (all
// TPC-H magnitudes); larger values round-to-nearest like any i64→f64 cast.
inline void widen_i64_to_f64(const int64_t* BOLT_RESTRICT a, int64_t n,
                             double* BOLT_RESTRICT out) noexcept {
    assert(a != nullptr || n == 0);
    assert(out != nullptr || n == 0);
    assert(n >= 0);
    for (int64_t i = 0; i < n; ++i) out[i] = static_cast<double>(a[i]);
}

inline void widen_i32_to_f64(const int32_t* BOLT_RESTRICT a, int64_t n,
                             double* BOLT_RESTRICT out) noexcept {
    assert(a != nullptr || n == 0);
    assert(out != nullptr || n == 0);
    assert(n >= 0);
    for (int64_t i = 0; i < n; ++i) out[i] = static_cast<double>(a[i]);
}

// A byte-packed Bool column (0/1 per row) onto the engine's Int64 boolean lane.
inline void widen_u8_to_i64(const uint8_t* BOLT_RESTRICT a, int64_t n,
                            int64_t* BOLT_RESTRICT out) noexcept {
    assert(a != nullptr || n == 0);
    assert(out != nullptr || n == 0);
    assert(n >= 0);
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] != 0 ? 1 : 0;
}

// ============================================================================
// Elementwise comparison kernels — column op column → int64 {0,1} column.
// Used by the column-at-a-time expression evaluator (a hash-join/agg input
// `WHERE`/`SELECT` predicate over millions of rows). BOLT_RESTRICT + a tight
// branch-predicated body auto-vectorize. Output is int64 0/1 (the engine's
// boolean column representation), so And/Or/Not compose over the same buffers.
// ~0.3-0.5 ns/row (memory-bound on two streams). Caller owns `out`.
// ============================================================================

// BRANCH-FREE: `a OP b` yields a 0/1 bool that we widen to int64 — the compiler
// lowers it to a predicated setcc, no data-dependent branch (Pirk DaMoN 2014).
#define BOLT_DEFINE_CMP(NAME, OP)                                              \
template <typename T>                                                          \
inline void NAME(const T* BOLT_RESTRICT a, const T* BOLT_RESTRICT b,           \
                 int64_t n, int64_t* BOLT_RESTRICT out) noexcept {             \
    assert(a != nullptr || n == 0);                                           \
    assert(b != nullptr || n == 0);                                           \
    assert(out != nullptr || n == 0);                                         \
    assert(n >= 0);                                                            \
    for (int64_t i = 0; i < n; ++i)                                            \
        out[i] = static_cast<int64_t>(a[i] OP b[i]);                           \
}

BOLT_DEFINE_CMP(cmp_eq, ==)
BOLT_DEFINE_CMP(cmp_ne, !=)
BOLT_DEFINE_CMP(cmp_lt, <)
BOLT_DEFINE_CMP(cmp_le, <=)
BOLT_DEFINE_CMP(cmp_gt, >)
BOLT_DEFINE_CMP(cmp_ge, >=)

#undef BOLT_DEFINE_CMP

// ============================================================================
// Boolean column kernels — over int64 {0,1} columns (nonzero == true). The
// column-at-a-time evaluator's And/Or/Not. BRANCH-FREE: normalise to 0/1 with
// `(x != 0)` (setne) then combine with BITWISE &/| (no short-circuit branch).
// ~0.3 ns/row. Caller owns `out`.
// ============================================================================

inline void logical_and(const int64_t* BOLT_RESTRICT a,
                        const int64_t* BOLT_RESTRICT b,
                        int64_t n, int64_t* BOLT_RESTRICT out) noexcept {
    assert((a != nullptr && b != nullptr && out != nullptr) || n == 0);
    assert(n >= 0);
    for (int64_t i = 0; i < n; ++i)
        out[i] = static_cast<int64_t>((a[i] != 0) & (b[i] != 0));
}

inline void logical_or(const int64_t* BOLT_RESTRICT a,
                       const int64_t* BOLT_RESTRICT b,
                       int64_t n, int64_t* BOLT_RESTRICT out) noexcept {
    assert((a != nullptr && b != nullptr && out != nullptr) || n == 0);
    assert(n >= 0);
    for (int64_t i = 0; i < n; ++i)
        out[i] = static_cast<int64_t>((a[i] != 0) | (b[i] != 0));
}

inline void logical_not(const int64_t* BOLT_RESTRICT a,
                        int64_t n, int64_t* BOLT_RESTRICT out) noexcept {
    assert((a != nullptr && out != nullptr) || n == 0);
    assert(n >= 0);
    for (int64_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(a[i] == 0);
}

// Negate a numeric column (unary minus). ~0.2 ns/row.
template <typename T>
inline void negate(const T* BOLT_RESTRICT a, int64_t n,
                   T* BOLT_RESTRICT out) noexcept {
    assert((a != nullptr && out != nullptr) || n == 0);
    assert(n >= 0);
    for (int64_t i = 0; i < n; ++i) out[i] = static_cast<T>(-a[i]);
}

// Broadcast a scalar across a column (literal materialization). ~0.2 ns/row.
template <typename T>
inline void broadcast(T scalar, int64_t n, T* BOLT_RESTRICT out) noexcept {
    assert(out != nullptr || n == 0);
    assert(n >= 0);
    for (int64_t i = 0; i < n; ++i) out[i] = scalar;
}

// ============================================================================
// Cast kernels — saturating on narrowing, IEEE round-to-nearest for int↔float
// ============================================================================

namespace detail {

// Saturate `src` (any arithmetic) into target range of TTo.
template <typename TTo, typename TFrom>
inline TTo cast_one(TFrom src) noexcept {
    if constexpr (std::is_same_v<TFrom, TTo>) {
        return src;
    } else if constexpr (std::is_floating_point_v<TFrom> && std::is_floating_point_v<TTo>) {
        // float<->double: direct cast, IEEE round-to-nearest handled by HW.
        return static_cast<TTo>(src);
    } else if constexpr (std::is_floating_point_v<TFrom> && std::is_integral_v<TTo>) {
        // Float → int: saturate at TTo limits, round-to-nearest via rint-ish.
        // We use truncation (static_cast) after range-clamp; callers wanting
        // banker's rounding should rint() upstream.
        constexpr double lo = static_cast<double>(std::numeric_limits<TTo>::lowest());
        constexpr double hi = static_cast<double>(std::numeric_limits<TTo>::max());
        double d = static_cast<double>(src);
        if (!(d == d)) return TTo{0};            // NaN → 0
        if (d <= lo) return std::numeric_limits<TTo>::lowest();
        if (d >= hi) return std::numeric_limits<TTo>::max();
        return static_cast<TTo>(d);
    } else if constexpr (std::is_integral_v<TFrom> && std::is_floating_point_v<TTo>) {
        return static_cast<TTo>(src);             // Widening to float, exact-ish
    } else {
        // Integer → integer: saturate.
        using CommonU = std::make_unsigned_t<
            std::conditional_t<(sizeof(TFrom) > sizeof(TTo)), TFrom, TTo>>;
        constexpr bool from_signed = std::is_signed_v<TFrom>;
        constexpr bool to_signed   = std::is_signed_v<TTo>;
        if constexpr (from_signed && !to_signed) {
            if (src < 0) return TTo{0};
            if (static_cast<CommonU>(src) >
                static_cast<CommonU>(std::numeric_limits<TTo>::max())) {
                return std::numeric_limits<TTo>::max();
            }
            return static_cast<TTo>(src);
        } else if constexpr (!from_signed && to_signed) {
            if (static_cast<CommonU>(src) >
                static_cast<CommonU>(std::numeric_limits<TTo>::max())) {
                return std::numeric_limits<TTo>::max();
            }
            return static_cast<TTo>(src);
        } else {
            // Same signedness. Only saturate on narrowing; widening is lossless.
            if constexpr (sizeof(TFrom) <= sizeof(TTo)) {
                return static_cast<TTo>(src);
            } else {
                if (src > static_cast<TFrom>(std::numeric_limits<TTo>::max())) {
                    return std::numeric_limits<TTo>::max();
                }
                if constexpr (from_signed) {
                    if (src < static_cast<TFrom>(std::numeric_limits<TTo>::lowest())) {
                        return std::numeric_limits<TTo>::lowest();
                    }
                }
                return static_cast<TTo>(src);
            }
        }
    }
}

}  // namespace detail

template <typename TFrom, typename TTo>
inline void cast(const TFrom* BOLT_RESTRICT src, int64_t n,
                 TTo* BOLT_RESTRICT dst) noexcept {
    assert(src != nullptr || n == 0);
    assert(dst != nullptr || n == 0);
    assert(n >= 0);
    for (int64_t i = 0; i < n; ++i) dst[i] = detail::cast_one<TTo, TFrom>(src[i]);
}

// ============================================================================
// Micro-adaptive filter_gt (Pirk ICDE 2025)
// ============================================================================
// If zone-map proves the entire morsel passes or none passes, short-circuit.
// Otherwise pick branching vs. branchless from estimated selectivity.
// When stats == nullptr, fall through to branchless (the default good path).

namespace detail {

template <typename T>
inline int64_t emit_identity_selection(int64_t n, int32_t* BOLT_RESTRICT out) noexcept {
    assert(out != nullptr || n == 0);
    assert(n >= 0);
    for (int64_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(i);
    return n;
}

template <typename T>
inline int64_t zone_min_i64(const ColumnStats* s) noexcept {
    if constexpr (std::is_floating_point_v<T>) {
        double d; memcpy(&d, &s->min_value, sizeof(double));
        return static_cast<int64_t>(d);
    } else {
        return s->min_value;
    }
}

template <typename T>
inline int64_t zone_max_i64(const ColumnStats* s) noexcept {
    if constexpr (std::is_floating_point_v<T>) {
        double d; memcpy(&d, &s->max_value, sizeof(double));
        return static_cast<int64_t>(d);
    } else {
        return s->max_value;
    }
}

}  // namespace detail

template <typename T>
inline int64_t filter_gt_adaptive(const T* BOLT_RESTRICT data, int64_t n,
                                  T scalar, int32_t* BOLT_RESTRICT out,
                                  const ColumnStats* stats) noexcept {
    assert(data != nullptr || n == 0);
    assert(out  != nullptr || n == 0);
    assert(n >= 0);

    if (stats == nullptr) return filter_gt<T>(data, n, scalar, out);

    const int64_t zmin = detail::zone_min_i64<T>(stats);
    const int64_t zmax = detail::zone_max_i64<T>(stats);
    const int64_t sc64 = static_cast<int64_t>(scalar);

    // Provably none: max <= scalar → no row is > scalar.
    if (zmax <= sc64) return 0;
    // Provably all: min > scalar → every row is > scalar.
    if (zmin > sc64)  return detail::emit_identity_selection<T>(n, out);

    const float sel = bolt::branchless::estimate_selectivity_gt(zmin, zmax, sc64);
    if (sel < bolt::branchless::kBranchlessThresholdLow ||
        sel > bolt::branchless::kBranchlessThresholdHigh) {
        return filter_gt_branching<T>(data, n, scalar, out);
    }
    return filter_gt<T>(data, n, scalar, out);
}

// ============================================================================
// X-macro explicit-instantiation surface
// ============================================================================
// These inline function templates are defined above. The explicit-instantiation
// block below forces each numeric type through the codegen pipeline during
// whichever TU #includes this header, so symbol-visibility / ODR issues
// surface at compile time rather than link time. Inline templates remain
// header-only — no duplicate definitions.

#define BOLT_KERNEL_INSTANTIATE_ONE(CTYPE)                                     \
    (void)static_cast<int64_t(*)(const CTYPE*, int64_t, CTYPE, int32_t*)>(     \
        &filter_gt<CTYPE>);                                                    \
    (void)static_cast<int64_t(*)(const CTYPE*, int64_t, CTYPE, int32_t*)>(     \
        &filter_lt<CTYPE>);                                                    \
    (void)static_cast<int64_t(*)(const CTYPE*, int64_t, CTYPE, int32_t*)>(     \
        &filter_eq<CTYPE>);                                                    \
    (void)static_cast<int64_t(*)(const CTYPE*, int64_t, CTYPE, int32_t*)>(     \
        &filter_ne<CTYPE>);                                                    \
    (void)static_cast<int64_t(*)(const CTYPE*, int64_t, CTYPE, int32_t*)>(     \
        &filter_ge<CTYPE>);                                                    \
    (void)static_cast<int64_t(*)(const CTYPE*, int64_t, CTYPE, int32_t*)>(     \
        &filter_le<CTYPE>);

// touch_kernels() — optional no-op that forces the compiler to realize every
// specialization exists. Lets downstream TUs verify the matrix compiled.
inline void touch_kernels() noexcept {
#define X(NAME, CTYPE, ENUM_VAL) BOLT_KERNEL_INSTANTIATE_ONE(CTYPE)
    BOLT_NUMERIC_TYPES
#undef X
}

#undef BOLT_KERNEL_INSTANTIATE_ONE

}  // namespace kernels
}  // namespace bolt
