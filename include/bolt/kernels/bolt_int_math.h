// bolt_int_math.h — BIGINT gcd / lcm / factorial / shifts that report a result past 64 bits instead of wrapping.
#pragma once

#include <cassert>
#include <cstdint>

#include "bolt/bolt_port.h"

namespace bolt::kernels::intmath {

constexpr uint64_t magnitude(int64_t v) noexcept {
    return v < 0 ? 0u - static_cast<uint64_t>(v) : static_cast<uint64_t>(v);
}

// Binary gcd of two magnitudes; gcd(x, 0) = x.
inline uint64_t gcd_u64(uint64_t a, uint64_t b) noexcept {
    if (a == 0 || b == 0) return a | b;
    const uint32_t twos = static_cast<uint32_t>(bolt_ctz64(a | b));
    a >>= bolt_ctz64(a);
    while (b != 0) {                         // bounded: b loses at least one bit a round
        b >>= bolt_ctz64(b);
        if (a > b) { const uint64_t t = a; a = b; b = t; }
        b -= a;
    }
    assert((a & 1u) != 0);
    return a << twos;
}

// False: the answer is past int64 (gcd of INT64_MIN and 0 or itself).
inline bool gcd_i64(int64_t a, int64_t b, int64_t* out) noexcept {
    assert(out != nullptr);
    const uint64_t g = gcd_u64(magnitude(a), magnitude(b));
    if (g > static_cast<uint64_t>(INT64_MAX)) return false;
    *out = static_cast<int64_t>(g);
    return true;
}

inline bool lcm_i64(int64_t a, int64_t b, int64_t* out) noexcept {
    assert(out != nullptr);
    if (a == 0 || b == 0) { *out = 0; return true; }
    const uint64_t x = magnitude(a), y = magnitude(b);
    uint64_t r = 0;
    if (__builtin_mul_overflow(x / gcd_u64(x, y), y, &r) || r > static_cast<uint64_t>(INT64_MAX)) return false;
    *out = static_cast<int64_t>(r);
    return true;
}

// x * 2^n. False: a negative operand or a result past int64.
inline bool shl_i64(int64_t x, int64_t n, int64_t* out) noexcept {
    assert(out != nullptr);
    if (x < 0 || n < 0) return false;
    if (x == 0) { *out = 0; return true; }
    if (n > 62 || x > (INT64_MAX >> n)) return false;
    *out = x << n;
    return true;
}

// Arithmetic shift; a distance outside 0..63 leaves nothing.
constexpr int64_t shr_i64(int64_t x, int64_t n) noexcept { return n < 0 || n > 63 ? 0 : x >> n; }

}  // namespace bolt::kernels::intmath
