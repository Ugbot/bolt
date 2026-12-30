// bolt_null_mask.h: the NULLs of a column chunk as one byte a row (1 = NULL), and the kernels expression evaluation
// needs on them. A stored column marks its NULLs in a validity bitmap (one bit a row, 1 = valid); the first two kernels
// turn that into a mask, clear_validity writes a mask back. Booleans are the int64 0/1 lane of cmp_* and logical_*.
//
// A mask argument named `an` / `bn` may be nullptr: that operand has no NULL. Outputs may alias inputs of the same
// element width; nothing else may overlap.
#pragma once

#include <cassert>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "bolt/bolt_port.h"
#include "bolt/kernels/bolt_bitmap.h"

namespace bolt::kernels {

namespace nmask {

constexpr uint64_t kOnes = 0x0101010101010101ull;

// Bit i of `b` as byte i (0 or 1).
BOLT_FORCE_INLINE uint64_t spread8(uint8_t b) noexcept {
    const uint64_t x = (static_cast<uint64_t>(b) * kOnes) & 0x8040201008040201ull;
    return ((x + 0x7F7F7F7F7F7F7F7Full) >> 7) & kOnes;
}

// Byte i (0 or 1) as bit i.
BOLT_FORCE_INLINE uint8_t pack8(uint64_t x) noexcept {
    assert((x & ~kOnes) == 0);
    return static_cast<uint8_t>((x * 0x0102040810204080ull) >> 56);
}

BOLT_FORCE_INLINE uint8_t bit_at(const uint8_t* bm, int64_t i) noexcept {
    return static_cast<uint8_t>((bm[i >> 3] >> (i & 7)) & 1u);
}

}  // namespace nmask

// out[i] = row bit_off + i is NULL. Returns how many are; at 0 `out` is not written.
inline int64_t nulls_from_validity(const uint8_t* BOLT_RESTRICT validity, int64_t bit_off, int64_t n,
                                   uint8_t* BOLT_RESTRICT out) noexcept {
    assert(validity != nullptr && out != nullptr);
    assert(bit_off >= 0 && n >= 0);
    const int64_t nulls = n - static_cast<int64_t>(bitmap_popcount(validity, static_cast<size_t>(bit_off),
                                                                   static_cast<size_t>(bit_off + n)));
    if (nulls == 0) return 0;
    const unsigned sh = static_cast<unsigned>(bit_off & 7);
    const uint8_t* p = validity + (bit_off >> 3);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8, ++p) {
        // The second byte is read only when some of these eight rows live in it.
        const unsigned w = sh == 0 ? p[0] : (static_cast<unsigned>(p[0]) | (static_cast<unsigned>(p[1]) << 8)) >> sh;
        const uint64_t m = nmask::spread8(static_cast<uint8_t>(w)) ^ nmask::kOnes;
        std::memcpy(out + i, &m, 8);
    }
    for (; i < n; ++i) out[i] = nmask::bit_at(validity, bit_off + i) ^ 1u;
    return nulls;
}

// The same for the rows sel[0, n).
inline int64_t nulls_from_validity_at(const uint8_t* BOLT_RESTRICT validity, int64_t bit_off,
                                      const int32_t* BOLT_RESTRICT sel, int64_t n, uint8_t* BOLT_RESTRICT out) noexcept {
    assert(validity != nullptr && out != nullptr && (sel != nullptr || n == 0));
    assert(bit_off >= 0 && n >= 0);
    int64_t nulls = 0;
    for (int64_t i = 0; i < n; ++i) {
        out[i] = nmask::bit_at(validity, bit_off + sel[i]) ^ 1u;
        nulls += out[i];
    }
    return nulls;
}

// Clears the valid bit of every NULL row; the other bits stay.
inline void clear_validity(uint8_t* BOLT_RESTRICT validity, int64_t bit_off, const uint8_t* BOLT_RESTRICT nulls,
                           int64_t n) noexcept {
    assert(validity != nullptr && (nulls != nullptr || n == 0));
    assert(bit_off >= 0 && n >= 0);
    int64_t i = 0;
    for (; i < n && ((bit_off + i) & 7) != 0; ++i)
        validity[(bit_off + i) >> 3] &= static_cast<uint8_t>(~(nulls[i] << ((bit_off + i) & 7)));
    uint8_t* p = validity + ((bit_off + i) >> 3);
    for (; i + 8 <= n; i += 8, ++p) {
        uint64_t m;
        std::memcpy(&m, nulls + i, 8);
        *p &= static_cast<uint8_t>(~nmask::pack8(m));
    }
    for (; i < n; ++i) validity[(bit_off + i) >> 3] &= static_cast<uint8_t>(~(nulls[i] << ((bit_off + i) & 7)));
}

inline bool nulls_any(const uint8_t* nulls, int64_t n) noexcept {
    assert((nulls != nullptr || n == 0) && n >= 0);
    uint8_t any = 0;
    for (int64_t i = 0; i < n; ++i) any |= nulls[i];
    return any != 0;
}

inline void nulls_or(const uint8_t* a, const uint8_t* b, int64_t n, uint8_t* out) noexcept {
    assert((a != nullptr && b != nullptr && out != nullptr) || n == 0);
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] | b[i];
}

// out[i] = v[i], or a zero T at a NULL.
template <class T>
inline void zero_nulls(const T* v, const uint8_t* BOLT_RESTRICT nulls, int64_t n, T* out) noexcept {
    static_assert(std::is_trivially_copyable_v<T>);
    assert((v != nullptr && nulls != nullptr && out != nullptr) || n == 0);
    for (int64_t i = 0; i < n; ++i) out[i] = nulls[i] != 0 ? T{} : v[i];
}

// out[i] = the mask as a boolean lane: 1 at a NULL (`is_null`) or 1 elsewhere.
inline void nulls_to_lane(const uint8_t* BOLT_RESTRICT nulls, int64_t n, bool is_null, int64_t* BOLT_RESTRICT out) noexcept {
    assert((nulls != nullptr && out != nullptr) || n == 0);
    const uint8_t flip = is_null ? 0u : 1u;
    for (int64_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(nulls[i] ^ flip);
}

// out[i] = a[i] is true: neither false nor NULL.
inline void true_lane(const int64_t* a, const uint8_t* BOLT_RESTRICT an, int64_t n, int64_t* out) noexcept {
    assert((a != nullptr && an != nullptr && out != nullptr) || n == 0);
    for (int64_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(a[i] != 0) & static_cast<int64_t>(an[i] ^ 1u);
}

namespace nmask {
template <bool kAnd, bool kAn, bool kBn>
inline void logical3(const int64_t* BOLT_RESTRICT a, const uint8_t* BOLT_RESTRICT an, const int64_t* BOLT_RESTRICT b,
                     const uint8_t* BOLT_RESTRICT bn, int64_t n, int64_t* BOLT_RESTRICT out,
                     uint8_t* BOLT_RESTRICT out_nulls) noexcept {
    for (int64_t i = 0; i < n; ++i) {
        uint8_t xn = 0, yn = 0;
        if constexpr (kAn) xn = an[i];
        if constexpr (kBn) yn = bn[i];
        // `decides`: the operand alone settles the answer (a false for AND, a true for OR).
        const uint8_t xd = static_cast<uint8_t>((a[i] != 0) != kAnd) & static_cast<uint8_t>(xn ^ 1u);
        const uint8_t yd = static_cast<uint8_t>((b[i] != 0) != kAnd) & static_cast<uint8_t>(yn ^ 1u);
        const uint8_t decided = xd | yd;
        const uint8_t null = static_cast<uint8_t>((xn | yn) & (decided ^ 1u));
        out_nulls[i] = null;
        out[i] = static_cast<int64_t>(kAnd ? ((decided | null) ^ 1u) : decided);
    }
}
template <bool kAnd>
inline void logical3_pick(const int64_t* a, const uint8_t* an, const int64_t* b, const uint8_t* bn, int64_t n,
                          int64_t* out, uint8_t* out_nulls) noexcept {
    assert((a != nullptr && b != nullptr && out != nullptr && out_nulls != nullptr) || n == 0);
    assert(an != nullptr || bn != nullptr);
    if (bn == nullptr) return logical3<kAnd, true, false>(a, an, b, bn, n, out, out_nulls);
    if (an == nullptr) return logical3<kAnd, false, true>(a, an, b, bn, n, out, out_nulls);
    logical3<kAnd, true, true>(a, an, b, bn, n, out, out_nulls);
}
}  // namespace nmask

// SQL AND / OR of two boolean lanes, at least one of them with NULLs. out is 0 at a NULL.
inline void logical_and_nulls(const int64_t* a, const uint8_t* an, const int64_t* b, const uint8_t* bn, int64_t n,
                              int64_t* out, uint8_t* out_nulls) noexcept {
    nmask::logical3_pick<true>(a, an, b, bn, n, out, out_nulls);
}
inline void logical_or_nulls(const int64_t* a, const uint8_t* an, const int64_t* b, const uint8_t* bn, int64_t n,
                             int64_t* out, uint8_t* out_nulls) noexcept {
    nmask::logical3_pick<false>(a, an, b, bn, n, out, out_nulls);
}

// The mask of `take[i] ? a[i] : b[i]`.
inline void nulls_select(const int64_t* BOLT_RESTRICT take, const uint8_t* BOLT_RESTRICT an,
                         const uint8_t* BOLT_RESTRICT bn, int64_t n, uint8_t* BOLT_RESTRICT out) noexcept {
    assert((take != nullptr && out != nullptr) || n == 0);
    assert(an != nullptr || bn != nullptr);
    if (bn == nullptr) {
        for (int64_t i = 0; i < n; ++i) out[i] = static_cast<uint8_t>(take[i] != 0) & an[i];
    } else if (an == nullptr) {
        for (int64_t i = 0; i < n; ++i) out[i] = static_cast<uint8_t>(take[i] == 0) & bn[i];
    } else {
        for (int64_t i = 0; i < n; ++i) out[i] = take[i] != 0 ? an[i] : bn[i];
    }
}

// The mask of the rows where `lane` holds and neither side was NULL, added to `an` (NULLIF: `a` or, where a = b, NULL).
inline void nulls_or_true(const int64_t* BOLT_RESTRICT lane, const uint8_t* BOLT_RESTRICT an,
                          const uint8_t* BOLT_RESTRICT bn, int64_t n, uint8_t* BOLT_RESTRICT out) noexcept {
    assert((lane != nullptr && out != nullptr) || n == 0);
    for (int64_t i = 0; i < n; ++i) out[i] = static_cast<uint8_t>(lane[i] != 0);
    if (bn != nullptr) for (int64_t i = 0; i < n; ++i) out[i] &= static_cast<uint8_t>(bn[i] ^ 1u);
    if (an != nullptr) for (int64_t i = 0; i < n; ++i) out[i] |= an[i];
}

// out[i] = v[i] is zero (a double's -0.0 too). Returns whether any is outside `skip`.
template <class T>
inline bool nulls_where_zero(const T* BOLT_RESTRICT v, const uint8_t* BOLT_RESTRICT skip, int64_t n,
                             uint8_t* BOLT_RESTRICT out) noexcept {
    assert((v != nullptr && out != nullptr) || n == 0);
    uint8_t any = 0;
    for (int64_t i = 0; i < n; ++i) out[i] = static_cast<uint8_t>(v[i] == T{0});
    if (skip == nullptr) for (int64_t i = 0; i < n; ++i) any |= out[i];
    else for (int64_t i = 0; i < n; ++i) any |= out[i] & static_cast<uint8_t>(skip[i] ^ 1u);
    return any != 0;
}

// a / b and a % b truncating, 0 where b is 0. div: false when a row is INT64_MIN / -1, which has no int64 answer.
inline bool div_or_zero_i64(const int64_t* BOLT_RESTRICT a, const int64_t* BOLT_RESTRICT b, int64_t n,
                            int64_t* BOLT_RESTRICT out) noexcept {
    assert((a != nullptr && b != nullptr && out != nullptr) || n == 0);
    uint8_t bad = 0;
    for (int64_t i = 0; i < n; ++i) bad |= static_cast<uint8_t>(a[i] == INT64_MIN) & static_cast<uint8_t>(b[i] == -1);
    if (bad != 0) return false;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t z = static_cast<int64_t>(b[i] == 0);
        out[i] = (a[i] / (b[i] | z)) & (z - 1);
    }
    return true;
}
inline void mod_or_zero_i64(const int64_t* BOLT_RESTRICT a, const int64_t* BOLT_RESTRICT b, int64_t n,
                            int64_t* BOLT_RESTRICT out) noexcept {
    assert((a != nullptr && b != nullptr && out != nullptr) || n == 0);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t by = (b[i] == 0) | (b[i] == -1) ? 1 : b[i];   // x % 1 is 0, as x % -1 is
        out[i] = a[i] % by;
    }
}

// The rows [0, n), or sel[0, n), of a one-byte boolean column as a boolean lane: any non-zero byte is true.
inline void bool_rows(const uint8_t* BOLT_RESTRICT v, const int32_t* BOLT_RESTRICT sel, int64_t n,
                      int64_t* BOLT_RESTRICT out) noexcept {
    assert((v != nullptr && out != nullptr) || n == 0);
    if (sel == nullptr) for (int64_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(v[i] != 0);
    else for (int64_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(v[sel[i]] != 0);
}

// The rows [0, n), or sel[0, n), of a narrow column in a wider lane.
template <class D, class S>
inline void widen_rows(const S* BOLT_RESTRICT v, const int32_t* BOLT_RESTRICT sel, int64_t n, D* BOLT_RESTRICT out) noexcept {
    static_assert(sizeof(S) < sizeof(D));
    assert((v != nullptr && out != nullptr) || n == 0);
    if (sel == nullptr) for (int64_t i = 0; i < n; ++i) out[i] = static_cast<D>(v[i]);
    else for (int64_t i = 0; i < n; ++i) out[i] = static_cast<D>(v[sel[i]]);
}

}  // namespace bolt::kernels
