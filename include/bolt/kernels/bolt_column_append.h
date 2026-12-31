// Joining column pieces that were filled apart: the null bitmap and the spilled text of one piece placed after
// another's. The fixed-width cells themselves are a memcpy.
#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "bolt/bolt_port.h"
#include "bolt/bolt_types.h"

namespace bolt {

// Bits [0, n) of `src` become bits [at, at + n) of `dst` (LSB first). The bits of `dst` from `at` on must be clear;
// it holds (at + n + 7) / 8 bytes, `src` (n + 7) / 8. Bits of `src` past n are not read into `dst`.
inline void bitmap_append(uint8_t* BOLT_RESTRICT dst, size_t at, const uint8_t* BOLT_RESTRICT src, size_t n) noexcept {
    assert(dst != nullptr || n == 0);
    assert(src != nullptr || n == 0);
    uint8_t* d = dst + (at >> 3);
    const unsigned shift = static_cast<unsigned>(at & 7u);
    size_t i = 0;
    if (shift == 0) {
        std::memcpy(d, src, n >> 3);
        i = n & ~static_cast<size_t>(7u);
    } else {
        for (; i + 64 <= n; i += 64) {                  // bounded: n / 64
            uint64_t w, lo;
            std::memcpy(&w, src + (i >> 3), 8);
            std::memcpy(&lo, d + (i >> 3), 8);
            lo |= w << shift;
            std::memcpy(d + (i >> 3), &lo, 8);
            d[(i >> 3) + 8] |= static_cast<uint8_t>(w >> (64u - shift));
        }
    }
    for (; i < n; ++i) {                                // bounded: 63
        const size_t to = shift + i;
        d[to >> 3] |= static_cast<uint8_t>(((src[i >> 3] >> (i & 7u)) & 1u) << (to & 7u));
    }
}

// The spilled (> 12 byte) views among v[0, n) move `by` bytes further into their overflow buffer; inline ones stay.
// The caller has checked that the moved offsets fit 32 bits. A null row's view may hold anything and stays unread.
inline void sv_shift_spilled(StringView* BOLT_RESTRICT v, int64_t n, uint32_t by) noexcept {
    static_assert(sizeof(StringView) == 16);
    assert(n >= 0);
    assert(v != nullptr || n == 0);
    for (int64_t i = 0; i < n; ++i) {                   // branchless: 0 or `by`
        v[i].ref.offset += by & (0u - static_cast<uint32_t>(v[i].length > 12u));
    }
}

}  // namespace bolt
