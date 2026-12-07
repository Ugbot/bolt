// Python-exact case mapping (str.lower / str.upper) over UTF-8 (G2LAUNCH-152,
// G2CHK-1370).
//
// Python's rules, the pinned UCD's data: CPython's str.lower / str.upper apply
// the full case mappings (unconditional SpecialCasing entries: "ß".upper() ==
// "SS", "İ".lower() == "i̇", "ﬁ".upper() == "FI"; otherwise the simple mapping)
// and, in lower() only, the Final_Sigma context for U+03A3 as CPython's
// handle_capital_sigma evaluates it; upper() has no context. The data is the
// bolt::unicode core (tools/gen_unicode.py): full_upper / full_lower and the
// Cased / Case_Ignorable properties. Answers follow UCD 16.0.0
// (bolt::unicode::kUnicodeVersion); against an interpreter whose
// unicodedata.unidata_version is 15.1.0 they differ only at code points new in
// Unicode 16.0, so a caller that must match its interpreter exactly compares
// that version with kUnicodeVersion. Invalid UTF-8 units are copied unchanged,
// as utf8_case_map does.
#pragma once

#include <cassert>
#include <cstdint>
#include <cstring>

#include "bolt/bolt_port.h"
#include "bolt/kernels/bolt_utf8_cp.h"
#include "bolt/unicode/bolt_unicode_props.h"

namespace bolt::kernels::utf8 {

// A full mapping is at most kCaseFullCp (3) code points of at most 4 bytes;
// any non-ASCII input unit is at least 2 bytes, so 6x bounds the output.
static_assert(bolt::unicode::kCaseFullCp <= 3, "utf8_pycase_bound: at most 3 code points per mapping");
BOLT_FORCE_INLINE uint32_t utf8_pycase_bound(uint32_t len) noexcept { return len * 6u; }

namespace pycase {

BOLT_FORCE_INLINE bool case_ignorable(uint32_t cp) noexcept {
    return bolt::unicode::has(cp, bolt::unicode::BinProp::Case_Ignorable);
}
BOLT_FORCE_INLINE bool cased(uint32_t cp) noexcept {
    return bolt::unicode::has(cp, bolt::unicode::BinProp::Cased);
}

// Start of the unit before `pos` (pos > 0).
BOLT_FORCE_INLINE uint32_t prev_unit(const char* p, uint32_t pos) noexcept {
    assert(pos > 0);
    uint32_t q = pos - 1u;
    uint32_t steps = 0;
    while (q > 0 && steps < 3u && (static_cast<uint8_t>(p[q]) & 0xC0u) == 0x80u) { --q; ++steps; }
    return q;
}

// CPython's handle_capital_sigma: final when, skipping case-ignorable code
// points, the nearest code point before is cased and the nearest after is not
// (or there is none). An invalid unit is neither ignorable nor cased.
BOLT_FORCE_INLINE bool final_sigma(const char* p, uint32_t len, uint32_t at, uint32_t after) noexcept {
    uint32_t cp = kUtf8Invalid;
    uint32_t pos = at;
    bool found = false;
    while (pos > 0) {   // bounded by `at` units
        pos = prev_unit(p, pos);
        (void)utf8_cp_decode(p, len, pos, &cp);
        if (cp == kUtf8Invalid || !case_ignorable(cp)) { found = true; break; }
    }
    if (!found || cp == kUtf8Invalid || !cased(cp)) return false;
    pos = after;
    while (pos < len) {   // bounded by len - after units
        const uint32_t u = utf8_cp_decode(p, len, pos, &cp);
        if (cp == kUtf8Invalid || !case_ignorable(cp)) {
            return cp == kUtf8Invalid || !cased(cp);
        }
        pos += u;
    }
    return true;
}

}  // namespace pycase

// Map src[0..len) into dst (capacity >= utf8_pycase_bound(len)); returns the
// bytes written. dst == nullptr only measures.
BOLT_FORCE_INLINE uint32_t utf8_case_map_python(const char* BOLT_RESTRICT src, uint32_t len,
                                                bool upper, char* BOLT_RESTRICT dst) noexcept {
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
            if (dst != nullptr) std::memcpy(dst + w, src + i, u);
            w += u;
            i += u;
            continue;
        }
        uint32_t out[bolt::unicode::kCaseFullCp];
        uint32_t n = 1;
        if (!upper && cp == 0x03A3u) {
            out[0] = pycase::final_sigma(src, len, i, i + u) ? 0x03C2u : 0x03C3u;
        } else {
            n = upper ? bolt::unicode::full_upper(cp, out) : bolt::unicode::full_lower(cp, out);
        }
        assert(n >= 1 && n <= bolt::unicode::kCaseFullCp);
        for (uint32_t k = 0; k < n; ++k) {   // bounded: n <= kCaseFullCp
            char enc[4];
            const uint32_t e = utf8_cp_encode(out[k], enc);
            if (dst != nullptr) std::memcpy(dst + w, enc, e);
            w += e;
        }
        i += u;
    }
    assert(w <= utf8_pycase_bound(len) || len == 0);
    return w;
}

}  // namespace bolt::kernels::utf8
