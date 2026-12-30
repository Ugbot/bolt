// bolt_utf8_cp.h — UTF-8 code-point primitives shared by every string kernel
// that counts, slices, matches or case-maps characters (substring, LIKE '_',
// GLOB '?', regex '.', upper/lower).
//
// A "unit" is one byte plus every continuation byte (10xxxxxx) that follows
// it. On valid UTF-8 a unit is exactly one code point; on invalid input the
// definition still partitions the bytes (no read past `len`, no split inside
// a well-formed sequence), and it is the same rule utf8_count_codepoints
// uses, so LENGTH and SUBSTRING agree on every input.
//
// Case mapping is the Unicode simple (1:1 code point) mapping, UnicodeData
// fields 12/13, from the bolt::unicode core (UCD 16.0.0, all planes;
// G2CHK-1362). Mapping can change a unit's byte length (Ⱥ -> ⱥ grows
// 2 -> 3, İ -> i shrinks 2 -> 1); tools/gen_unicode.py proves that no simple
// mapping grows a code point except 2 -> 3, so the output never exceeds
// utf8_case_map_bound(len). A unit that is not well-formed UTF-8 is copied
// through unchanged.
//
// RULES: No exceptions, no heap, all fns noexcept, bounded loops.

#pragma once

#include <cassert>
#include <cstdint>
#include <cstring>

#include "bolt/bolt_port.h"
#include "bolt/unicode/bolt_unicode_props.h"

namespace bolt {
namespace kernels {
namespace utf8 {

constexpr uint32_t kUtf8Invalid = 0xFFFFFFFFu;

BOLT_FORCE_INLINE bool utf8_is_cont(uint8_t b) noexcept {
    return (b & 0xC0u) == 0x80u;
}

// True iff p[0..len) is 7-bit ASCII: one OR-reduction over 16-byte blocks
// (vectorised by the compiler) and a single high-bit test.
BOLT_FORCE_INLINE bool utf8_is_ascii(const char* BOLT_RESTRICT p,
                                     uint32_t len) noexcept {
    assert(p != nullptr || len == 0);
    uint64_t acc = 0;
    uint32_t i = 0;
    for (; i + 16u <= len; i += 16u) {
        uint64_t a, b;
        memcpy(&a, p + i, 8);
        memcpy(&b, p + i + 8, 8);
        acc |= a | b;
    }
    for (; i < len; ++i) acc |= static_cast<uint8_t>(p[i]);
    return (acc & 0x8080808080808080ull) == 0;
}

// Byte length of the unit starting at p[pos]; pos < len.
BOLT_FORCE_INLINE uint32_t utf8_unit_len(const char* BOLT_RESTRICT p,
                                         uint32_t len, uint32_t pos) noexcept {
    assert(p != nullptr);
    assert(pos < len);
    if (static_cast<uint8_t>(p[pos]) < 0x80u) return 1u;
    uint32_t k = pos + 1u;
    while (k < len && utf8_is_cont(static_cast<uint8_t>(p[k]))) ++k;
    return k - pos;
}

// Byte offset of the unit start before `pos` (pos > floor). Mirrors
// utf8_unit_len so forward and backward stepping visit the same boundaries,
// except that continuation bytes after an ASCII byte merge back into it here;
// utf8_unit_start_before is the exact inverse.
BOLT_FORCE_INLINE uint32_t utf8_unit_back(const char* BOLT_RESTRICT p,
                                          uint32_t floor, uint32_t pos) noexcept {
    assert(p != nullptr);
    assert(pos > floor);
    uint32_t k = pos - 1u;
    while (k > floor && utf8_is_cont(static_cast<uint8_t>(p[k]))) --k;
    return k;
}

// Exact inverse of forward stepping: the start of the unit that ends at `pos`,
// where `floor` and `pos` (pos > floor) are both boundaries of the forward
// partition. Unlike utf8_unit_back it honours the ASCII rule of
// utf8_unit_len: an ASCII byte is a one-byte unit, so continuation bytes after
// it form their own (invalid) unit instead of merging back into it
// ("A\x80" is the units "A" and "\x80"). Bounded by pos - floor.
BOLT_FORCE_INLINE uint32_t utf8_unit_start_before(const char* BOLT_RESTRICT p,
                                                  uint32_t floor, uint32_t pos) noexcept {
    assert(p != nullptr);
    assert(pos > floor);
    const uint32_t k = utf8_unit_back(p, floor, pos);
    const uint32_t start = (static_cast<uint8_t>(p[k]) < 0x80u && k + 1u < pos) ? k + 1u : k;
    assert(start >= floor && start < pos);
    return start;
}

// Byte offset reached by advancing `n` units from byte offset `pos`,
// clamped to `len`. ASCII runs advance 8 bytes per step.
BOLT_FORCE_INLINE uint32_t utf8_cp_advance(const char* BOLT_RESTRICT p,
                                           uint32_t len, uint32_t pos,
                                           uint32_t n) noexcept {
    assert(p != nullptr || len == 0);
    assert(pos <= len);
    while (n > 0 && pos < len) {
        if (n >= 8u && pos + 8u <= len) {
            uint64_t w;
            memcpy(&w, p + pos, 8);
            if ((w & 0x8080808080808080ull) == 0) { pos += 8u; n -= 8u; continue; }
        }
        pos += utf8_unit_len(p, len, pos);
        --n;
    }
    assert(pos <= len);
    return pos;
}

// Strict decode of the unit at p[pos]. Returns the unit's byte length and
// sets *cp to the code point, or to kUtf8Invalid when the unit is not one
// well-formed scalar value (bad lead, wrong length, overlong, surrogate,
// > U+10FFFF).
BOLT_FORCE_INLINE uint32_t utf8_cp_decode(const char* BOLT_RESTRICT p,
                                          uint32_t len, uint32_t pos,
                                          uint32_t* cp) noexcept {
    assert(cp != nullptr);
    const uint32_t u = utf8_unit_len(p, len, pos);
    const uint8_t b0 = static_cast<uint8_t>(p[pos]);
    *cp = kUtf8Invalid;
    if (u == 1u) { if (b0 < 0x80u) *cp = b0; return 1u; }
    uint32_t need, v, min;
    if ((b0 & 0xE0u) == 0xC0u)      { need = 2; v = b0 & 0x1Fu; min = 0x80u; }
    else if ((b0 & 0xF0u) == 0xE0u) { need = 3; v = b0 & 0x0Fu; min = 0x800u; }
    else if ((b0 & 0xF8u) == 0xF0u) { need = 4; v = b0 & 0x07u; min = 0x10000u; }
    else return u;
    if (u != need) return u;
    for (uint32_t k = 1; k < need; ++k) {
        v = (v << 6) | (static_cast<uint8_t>(p[pos + k]) & 0x3Fu);
    }
    if (v < min || v > 0x10FFFFu || (v >= 0xD800u && v <= 0xDFFFu)) return u;
    *cp = v;
    return u;
}

// s[0..n) without the bytes that make no character, in place: a message that quotes text cut to a buffer. Returns the
// new length.
inline uint32_t utf8_drop_broken(char* s, uint32_t n) noexcept {
    assert(s != nullptr || n == 0);
    uint32_t out = 0;
    for (uint32_t i = 0; i < n;) {
        uint32_t cp = 0;
        const uint32_t len = utf8_cp_decode(s, n, i, &cp);
        assert(len >= 1u && len <= n - i);
        if (cp != kUtf8Invalid) {
            std::memmove(s + out, s + i, len);
            out += len;
        }
        i += len;
    }
    assert(out <= n);
    return out;
}

// Encode a scalar value; returns bytes written (1..4) to out[0..4).
BOLT_FORCE_INLINE uint32_t utf8_cp_encode(uint32_t cp, char* out) noexcept {
    assert(out != nullptr);
    assert(cp <= 0x10FFFFu && !(cp >= 0xD800u && cp <= 0xDFFFu));
    if (cp < 0x80u) { out[0] = static_cast<char>(cp); return 1; }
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

// Simple upper/lower mapping of a scalar value (core simple_upper/simple_lower).
// A value above U+10FFFF maps to itself.
// Encoded UTF-8 length of a scalar value (1..4); used only by the case-map
// growth asserts below.
BOLT_FORCE_INLINE uint32_t utf8_cp_encoded_len(uint32_t cp) noexcept {
    assert(cp <= ::bolt::unicode::kLastCodePoint);
    return cp < 0x80u ? 1u : cp < 0x800u ? 2u : cp < 0x10000u ? 3u : 4u;
}

// The growth invariant utf8_case_map_bound relies on (proved for all of UCD
// 16.0.0 by gen_unicode.py): a mapping never lengthens the encoding, except a
// 2-byte unit may become 3 bytes.
BOLT_FORCE_INLINE bool utf8_cp_case_growth_ok(uint32_t cp, uint32_t m) noexcept {
    const uint32_t a = utf8_cp_encoded_len(cp);
    const uint32_t b = utf8_cp_encoded_len(m);
    return b <= a || (a == 2u && b == 3u);
}

BOLT_FORCE_INLINE uint32_t utf8_cp_upper(uint32_t cp) noexcept {
    if (cp > ::bolt::unicode::kLastCodePoint) return cp;
    const uint32_t m = ::bolt::unicode::simple_upper(cp);
    assert(m <= ::bolt::unicode::kLastCodePoint);
    assert(utf8_cp_case_growth_ok(cp, m));
    return m;
}

BOLT_FORCE_INLINE uint32_t utf8_cp_lower(uint32_t cp) noexcept {
    if (cp > ::bolt::unicode::kLastCodePoint) return cp;
    const uint32_t m = ::bolt::unicode::simple_lower(cp);
    assert(m <= ::bolt::unicode::kLastCodePoint);
    assert(utf8_cp_case_growth_ok(cp, m));
    return m;
}

// True when the code point's full Unicode case mapping (SpecialCasing: ß ->
// SS, İ -> i̇, ligatures, Greek iota subscripts, ...) differs from the simple
// mapping utf8_case_map applies, or it is U+03A3 (final sigma). Callers whose
// reference semantics are the full mapping (XPath fn:lower-case) refuse such
// input. Forwards to the core's has_special_casing.
BOLT_FORCE_INLINE bool utf8_cp_has_special_casing(uint32_t cp) noexcept {
    if (cp > ::bolt::unicode::kLastCodePoint) return false;
    return ::bolt::unicode::has_special_casing(cp);
}

BOLT_FORCE_INLINE bool utf8_has_special_casing(const char* BOLT_RESTRICT p,
                                               uint32_t len) noexcept {
    assert(p != nullptr || len == 0);
    for (uint32_t i = 0; i < len;) {
        if (static_cast<uint8_t>(p[i]) < 0x80u) { ++i; continue; }
        uint32_t cp;
        i += utf8_cp_decode(p, len, i, &cp);
        if (cp != kUtf8Invalid && utf8_cp_has_special_casing(cp)) return true;
    }
    return false;
}

// Upper bound on case-mapped output bytes: only 2-byte units grow (to 3).
BOLT_FORCE_INLINE uint32_t utf8_case_map_bound(uint32_t len) noexcept {
    return len + (len >> 1);
}

// Case-map src[0..len) into dst (capacity >= utf8_case_map_bound(len), or
// >= len when src is ASCII). Returns bytes written. dst == nullptr only
// measures. src and dst must not overlap.
BOLT_FORCE_INLINE uint32_t utf8_case_map(const char* BOLT_RESTRICT src,
                                         uint32_t len, bool upper,
                                         char* BOLT_RESTRICT dst) noexcept {
    assert(src != nullptr || len == 0);
    uint32_t w = 0;
    uint32_t i = 0;
    while (i < len) {
        const uint8_t c = static_cast<uint8_t>(src[i]);
        if (c < 0x80u) {
            const bool hit = upper ? (c >= 'a' && c <= 'z') : (c >= 'A' && c <= 'Z');
            if (dst != nullptr) dst[w] = static_cast<char>(hit ? (c ^ 0x20u) : c);
            ++w; ++i;
            continue;
        }
        uint32_t cp;
        const uint32_t u = utf8_cp_decode(src, len, i, &cp);
        if (cp == kUtf8Invalid) {
            if (dst != nullptr) memcpy(dst + w, src + i, u);
            w += u;
        } else {
            char enc[4];
            const uint32_t m = utf8_cp_encode(upper ? utf8_cp_upper(cp)
                                                    : utf8_cp_lower(cp), enc);
            if (dst != nullptr) memcpy(dst + w, enc, m);
            w += m;
        }
        i += u;
    }
    assert(w <= utf8_case_map_bound(len));
    return w;
}

// GLOB match: `*` any run, `?` exactly one unit, `escape` (a byte, or -1)
// makes the next pattern unit literal. Iterative with single-star
// backtracking (O(slen * plen), no recursion). A trailing lone escape
// matches nothing.
BOLT_FORCE_INLINE bool utf8_glob_match(const char* BOLT_RESTRICT s, uint32_t slen,
                                       const char* BOLT_RESTRICT p, uint32_t plen,
                                       int32_t escape = -1) noexcept {
    assert(s != nullptr || slen == 0);
    assert(p != nullptr || plen == 0);
    assert(escape >= -1 && escape <= 127);
    uint32_t si = 0, pi = 0;
    uint32_t star_p = 0xFFFFFFFFu, star_s = 0;
    while (si < slen) {
        if (pi < plen && p[pi] == '*') {
            star_p = pi++;
            star_s = si;
            continue;
        }
        if (pi < plen && p[pi] == '?') {
            si += utf8_unit_len(s, slen, si);
            ++pi;
            continue;
        }
        if (pi < plen) {
            const bool esc = static_cast<int32_t>(static_cast<uint8_t>(p[pi])) == escape;
            const uint32_t lit = esc ? pi + 1u : pi;
            if (lit < plen) {
                const uint32_t n = utf8_unit_len(p, plen, lit);
                if (si + n <= slen && memcmp(s + si, p + lit, n) == 0) {
                    si += n;
                    pi = lit + n;
                    continue;
                }
            }
        }
        if (star_p == 0xFFFFFFFFu) return false;
        pi = star_p + 1u;
        star_s += utf8_unit_len(s, slen, star_s);
        si = star_s;
    }
    while (pi < plen && p[pi] == '*') ++pi;
    assert(pi <= plen);
    return pi == plen;
}

}  // namespace utf8
}  // namespace kernels
}  // namespace bolt
