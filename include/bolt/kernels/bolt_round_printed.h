// Rounding a DOUBLE as the decimal it prints as (its shortest digits), not as the binary value: 1.255 to two places is 1.26, though the double
// lies just below 1.255. Java's BigDecimal(Double.toString(x)) and PostgreSQL's float8 to numeric round this way.
//
// x * 10^d in binary rounds the same unless it lies next to a tie, so only those values go through their digits.
#pragma once

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "bolt/bolt_port.h"
#include "bolt/kernels/bolt_decimal.h"
#include "bolt/kernels/bolt_ryu.h"

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace bolt::kernels::printed {

enum class Tie : uint8_t { Away, Even };

namespace detail {

inline constexpr double kPow10[39] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19,
                                      1e20, 1e21, 1e22, 1e23, 1e24, 1e25, 1e26, 1e27, 1e28, 1e29, 1e30, 1e31, 1e32, 1e33, 1e34, 1e35, 1e36, 1e37, 1e38};
inline constexpr int32_t kExactPow10 = 22;   // the last power of ten a double holds

// m is x * 10^d after two or three roundings, so within |m| * 2^-51: does it round as the exact product does? False for |m| >= 2^51, NaN and infinity.
BOLT_FORCE_INLINE bool clear_of_tie(double m) noexcept { return std::fabs(std::fabs(m - std::trunc(m)) - 0.5) > std::fabs(m) * 0x1p-51; }

// digits / 10^drop, rounded.
inline uint64_t drop_digits(uint64_t digits, uint32_t drop, Tie tie) noexcept {
    assert(digits < 100000000000000000ull && drop > 0);
    if (drop > 18) return 0;   // 17 digits at most: below a half
    uint64_t p = 1;
    for (uint32_t i = 0; i < drop; ++i) p *= 10;
    const uint64_t q = digits / p, r = digits % p;
    return q + (r > p / 2 || (r == p / 2 && (tie == Tie::Away || (q & 1) != 0)) ? 1u : 0u);
}

inline double by_digits(double x, int32_t places, Tie tie) noexcept {
    if (!std::isfinite(x)) return x;
    if (x == 0.0) return 0.0;
    const ryu::Decimal64 d = ryu::d2d(std::fabs(x));
    const int64_t e = static_cast<int64_t>(d.exponent) + places;
    if (e >= 0) return x;
    const uint64_t q = drop_digits(d.mantissa, static_cast<uint32_t>(-e), tie);
    if (q == 0) return 0.0;
    double r = 0.0;
    if (q < (uint64_t{1} << 53) && places >= -kExactPow10 && places <= kExactPow10) {
        r = places < 0 ? static_cast<double>(q) * kPow10[-places] : static_cast<double>(q) / kPow10[places];
    } else {
        char text[48];
        const int n = std::snprintf(text, sizeof text, "%llue%d", static_cast<unsigned long long>(q), -places);
        assert(n > 0 && n < static_cast<int>(sizeof text));
        (void)n;
        r = std::strtod(text, nullptr);
    }
    return x < 0.0 ? -r : r;
}

}  // namespace detail

// x to `places` decimal places (negative: tens, hundreds, ...). NaN and the infinities are themselves; a zero has no sign.
inline double round_f64(double x, int32_t places, Tie tie) noexcept {
    if (places >= -detail::kExactPow10 && places <= detail::kExactPow10) {
        const double p = detail::kPow10[places < 0 ? -places : places];
        const double m = places < 0 ? x / p : x * p;
        if (detail::clear_of_tie(m)) return (places < 0 ? std::nearbyint(m) * p : std::nearbyint(m) / p) + 0.0;
    }
    return detail::by_digits(x, places, tie);
}

inline void round_f64_col(const double* BOLT_RESTRICT in, int64_t n, int32_t places, Tie tie, double* BOLT_RESTRICT out) noexcept {
    assert(n >= 0 && (n == 0 || (in != nullptr && out != nullptr)));
    if (places < 0 || places > detail::kExactPow10) {
        for (int64_t i = 0; i < n; ++i) out[i] = round_f64(in[i], places, tie);
        return;
    }
    const double p = detail::kPow10[places];
    int64_t near = 0;
    for (int64_t i = 0; i < n; ++i) {
        const double m = in[i] * p;
        out[i] = std::nearbyint(m) / p + 0.0;
        near += detail::clear_of_tie(m) ? 0 : 1;
    }
    for (int64_t i = 0; near != 0 && i < n; ++i) {
        if (detail::clear_of_tie(in[i] * p)) continue;
        out[i] = detail::by_digits(in[i], places, tie);
        --near;
    }
}

// x * 10^scale as an integer, half away from zero: the unscaled value of a DECIMAL(38, scale). False when it takes more than 38 digits or x is no number.
inline bool unscaled_f64(double x, int32_t scale, decimal::Decimal128* out) noexcept {
    assert(scale >= 0 && scale <= 38 && out != nullptr);
    const double m = x * detail::kPow10[scale];
    if (detail::clear_of_tie(m)) {
        *out = decimal::d128_from_i64(static_cast<int64_t>(std::nearbyint(m)));
        return true;
    }
    if (!std::isfinite(x)) return false;
    if (x == 0.0) { *out = decimal::d128_from_i64(0); return true; }
    const ryu::Decimal64 d = ryu::d2d(std::fabs(x));
    const int64_t e = static_cast<int64_t>(d.exponent) + scale;
    decimal::Decimal128 v = decimal::d128_from_i64(static_cast<int64_t>(d.mantissa));
    if (e < 0) v = decimal::d128_from_i64(static_cast<int64_t>(detail::drop_digits(d.mantissa, static_cast<uint32_t>(-e), Tie::Away)));
    else if (static_cast<int64_t>(ryu::detail::decimal_length17(d.mantissa)) + e > 38) return false;
    else v = decimal::d128_mul(v, decimal::d128_pow10(static_cast<int>(e)));
    *out = x < 0.0 ? decimal::d128_neg(v) : v;
    return true;
}

}  // namespace bolt::kernels::printed
