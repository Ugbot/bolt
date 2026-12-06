// bolt_unicode_utf8.h — UTF-8 decode / encode / validation for bolt::unicode
// (G2CHK-1350; contract §5).
//
// Decode policy: Unicode 16.0 ch. 3 §3.9 "U+FFFD Substitution of Maximal
// Subparts" (the WHATWG behaviour). An ill-formed sequence decodes as one
// U+FFFD per maximal subpart: the longest prefix of a well-formed sequence, or
// 1 byte for a byte that cannot start one. Overlongs (C0, C1, E0 80..9F,
// F0 80..8F), surrogates (ED A0..BF), values above U+10FFFF (F4 90.., F5..FF),
// lone continuation bytes and truncation all fall here.
//
// Context semantics (normative for every bolt::unicode algorithm): an invalid
// maximal subpart IS U+FFFD with all its properties (gc So, GCB/WB/SB Other,
// ccc 0, not Cased, not Case_Ignorable, no decomposition), whatever the output
// policy. InvalidUtf8 only chooses what a transforming API writes for it.
//
// This header has its own utf8_is_ascii: the core never includes bolt/kernels
// (layering rule, contract §0). kernels::utf8 keeps its own unit decoder.
//
// RULES: No exceptions, no heap, all fns noexcept, bounded loops.

#pragma once

#include <cassert>
#include <cstdint>
#include <cstring>

#include "bolt/bolt_port.h"
#include "bolt/unicode/bolt_unicode_data.h"

namespace bolt::unicode {

struct Decoded {
    uint32_t cp;     // scalar value, or 0xFFFD when !ok
    uint8_t  len;    // bytes consumed, 1..4
    uint8_t  ok;     // 1 = well-formed scalar value
    uint16_t _pad;
};

// Output policy for transforming APIs.
enum class InvalidUtf8 : uint8_t {
    kReplace,   // default: EF BF BD per maximal subpart
    kCopy,      // copy the subpart bytes unchanged
    kReject,    // return kUnicodeInvalid
};

inline constexpr int64_t kUnicodeOverflow = -1;  // dst capacity too small; nothing written past cap
inline constexpr int64_t kUnicodeInvalid  = -2;  // invalid UTF-8 under kReject, or NfOverlong::kReject

// Decodes the sequence at s[pos]. Precondition: pos < len.
BOLT_FORCE_INLINE Decoded utf8_decode(const char* BOLT_RESTRICT s, uint32_t len, uint32_t pos) noexcept {
    assert(s != nullptr);
    assert(pos < len);
    const uint8_t* p = reinterpret_cast<const uint8_t*>(s) + pos;
    const uint32_t avail = len - pos;
    const uint32_t b0 = p[0];
    if (b0 < 0x80u) return Decoded{b0, 1, 1, 0};
    uint32_t need, cp;
    uint32_t lo = 0x80u, hi = 0xBFu;      // allowed range of the second byte
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        need = 1; cp = b0 & 0x1Fu;
    } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
        need = 2; cp = b0 & 0x0Fu;
        if (b0 == 0xE0u) lo = 0xA0u;          // overlong
        else if (b0 == 0xEDu) hi = 0x9Fu;     // surrogates
    } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
        need = 3; cp = b0 & 0x07u;
        if (b0 == 0xF0u) lo = 0x90u;          // overlong
        else if (b0 == 0xF4u) hi = 0x8Fu;     // > U+10FFFF
    } else {
        return Decoded{kReplacementChar, 1, 0, 0};   // C0, C1, F5..FF, continuation byte
    }
    for (uint32_t i = 1; i <= need; ++i) {   // bounded: need <= 3
        if (i >= avail) return Decoded{kReplacementChar, static_cast<uint8_t>(i), 0, 0};
        const uint32_t b = p[i];
        if (b < lo || b > hi) return Decoded{kReplacementChar, static_cast<uint8_t>(i), 0, 0};
        cp = (cp << 6) | (b & 0x3Fu);
        lo = 0x80u;
        hi = 0xBFu;
    }
    assert(cp <= kLastCodePoint);
    return Decoded{cp, static_cast<uint8_t>(need + 1), 1, 0};
}

// Encodes the scalar value cp into out (room for 4 bytes); returns 1..4.
BOLT_FORCE_INLINE uint32_t utf8_encode(uint32_t cp, char* BOLT_RESTRICT out) noexcept {
    assert(out != nullptr);
    assert(cp <= kLastCodePoint && (cp < 0xD800u || cp > 0xDFFFu));
    if (cp < 0x80u) {
        out[0] = static_cast<char>(cp);
        return 1;
    }
    if (cp < 0x800u) {
        out[0] = static_cast<char>(0xC0u | (cp >> 6));
        out[1] = static_cast<char>(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp < 0x10000u) {
        out[0] = static_cast<char>(0xE0u | (cp >> 12));
        out[1] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = static_cast<char>(0x80u | (cp & 0x3Fu));
        return 3;
    }
    out[0] = static_cast<char>(0xF0u | (cp >> 18));
    out[1] = static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu));
    out[2] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
    out[3] = static_cast<char>(0x80u | (cp & 0x3Fu));
    return 4;
}

// True iff s[0..len) is 7-bit ASCII. Word-at-a-time OR reduction.
BOLT_FORCE_INLINE bool utf8_is_ascii(const char* BOLT_RESTRICT s, uint32_t len) noexcept {
    assert(s != nullptr || len == 0);
    uint64_t acc = 0;
    uint32_t i = 0;
    for (; i + 16u <= len; i += 16u) {   // bounded: len / 16 iterations
        uint64_t a, b;
        memcpy(&a, s + i, 8);
        memcpy(&b, s + i + 8, 8);
        acc |= a | b;
    }
    for (; i < len; ++i) acc |= static_cast<uint8_t>(s[i]);   // bounded: < 16 iterations
    const bool ascii = (acc & 0x8080808080808080ull) == 0;
    assert(ascii || len > 0);
    return ascii;
}

// True iff s[0..len) is well-formed UTF-8. All-ASCII 16-byte blocks are
// skipped with the utf8_is_ascii OR reduction; only a block holding a byte
// >= 0x80 drops to utf8_decode.
BOLT_FORCE_INLINE bool utf8_valid(const char* BOLT_RESTRICT s, uint32_t len) noexcept {
    assert(s != nullptr || len == 0);
    uint32_t pos = 0;
    uint32_t scalar_until = 0;   // after a mixed block, step it byte-wise before probing again
    for (uint32_t guard = 0; guard < len && pos < len; ++guard) {   // bounded: each step consumes >= 1 byte
        if (pos >= scalar_until && pos + 16u <= len) {
            uint64_t a, b;
            memcpy(&a, s + pos, 8);
            memcpy(&b, s + pos + 8, 8);
            if (((a | b) & 0x8080808080808080ull) == 0) {
                pos += 16u;
                continue;
            }
            scalar_until = pos + 16u;
        }
        if (static_cast<uint8_t>(s[pos]) < 0x80u) {
            ++pos;
            continue;
        }
        const Decoded d = utf8_decode(s, len, pos);
        if (!d.ok) return false;
        pos += d.len;
    }
    assert(pos == len);
    return true;
}

}  // namespace bolt::unicode
