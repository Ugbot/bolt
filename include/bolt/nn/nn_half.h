// bolt/nn/nn_half.h — IEEE 754 binary16 <-> binary32, bit-exact and portable
// (MAXX-104). No __fp16 / _Float16: MSVC has neither, and the conversion is
// only run when packing weights, never in a GEMM inner loop.

#pragma once

#include <cassert>
#include <cstdint>
#include <cstring>

namespace bolt {
namespace nn {

// Exact widening: every binary16 value (normal, subnormal, inf, NaN) maps to
// the binary32 value it denotes. NaN payloads keep their top bits.
inline float half_to_float(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else if (exp != 0u) {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    } else if (mant == 0u) {
        bits = sign;
    } else {
        uint32_t e = 113u;  // subnormal: renormalise
        while ((mant & 0x400u) == 0u) {
            mant <<= 1;
            --e;
        }
        bits = sign | (e << 23) | ((mant & 0x3FFu) << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Narrowing with round-to-nearest-even; overflow goes to inf, NaN stays NaN.
inline uint16_t float_to_half(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs = x & 0x7FFFFFFFu;
    if (abs >= 0x7F800000u) {
        return static_cast<uint16_t>(sign | 0x7C00u | (abs > 0x7F800000u ? 0x200u : 0u));
    }
    if (abs >= 0x477FF000u) return static_cast<uint16_t>(sign | 0x7C00u);  // rounds past max
    if (abs < 0x38800000u) {  // result is subnormal or zero
        if (abs < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t e = abs >> 23;
        const uint32_t m = (abs & 0x7FFFFFu) | 0x800000u;
        const uint32_t shift = 126u - e;  // 14 .. 24
        const uint32_t half = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t mid = 1u << (shift - 1u);
        const uint32_t up = (rem > mid || (rem == mid && (half & 1u) != 0u)) ? 1u : 0u;
        return static_cast<uint16_t>(sign | (half + up));
    }
    const uint32_t rebased = abs - 0x38000000u;  // exponent 127 -> 15
    const uint32_t half = rebased >> 13;
    const uint32_t rem = rebased & 0x1FFFu;
    const uint32_t up = (rem > 0x1000u || (rem == 0x1000u && (half & 1u) != 0u)) ? 1u : 0u;
    assert(half + up <= 0x7C00u);
    return static_cast<uint16_t>(sign | (half + up));
}

}  // namespace nn
}  // namespace bolt
