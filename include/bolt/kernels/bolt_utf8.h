// bolt_utf8.h — UTF-8 native operator kernels for SQL VARCHAR / TEXT.
//
// Companion to bolt_string.h (which holds the prefix-equality / starts-with
// kernels). This header ships the operator family Chukonu needs to drive
// VARCHAR/TEXT through the executor without falling back to Arrow compute:
//
//   utf8_compare, utf8_filter_eq, utf8_filter_ne, utf8_hash,
//   utf8_like_compile + utf8_filter_like / utf8_filter_not_like,
//   utf8_substring, utf8_trim / utf8_ltrim / utf8_rtrim,
//   utf8_upper / utf8_lower (Unicode simple case mapping, ASCII fast path),
//   utf8_byte_length, utf8_char_length, utf8_position,
//   utf8_concat, utf8_replace.
//
// RULES: No exceptions. No RTTI. No heap outside Arena. All fns noexcept.
// BOLT_RESTRICT on array params; >=2 asserts per fn; <=70 LOC per fn.
//
// Byte-resolution model:
//   StringView carries (length, prefix[4], { inline_data[8] | ref }) in 16
//   bytes.  For inline views (length <= 12) the bytes live contiguously at
//   &sv.prefix[0].  For spilled views (length > 12) the kernel must be told
//   where the underlying byte buffer lives.  Every kernel that needs the
//   tail accepts a `const char* spilled_base` parameter; spilled view i's
//   bytes are at `spilled_base + sv.ref.offset`.  Pass nullptr when all
//   inputs are inline.  Output-producing kernels write inline StringViews
//   when the result fits (<= 12 bytes) and otherwise emit spilled views
//   pointing into the caller-supplied Arena (ref.buf_idx=0, ref.offset =
//   byte offset within the arena-tracked output buffer).  Callers wire the
//   arena's contiguous bytes back to the column-side spilled buffer.

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "bolt/bolt_arena.h"
#include "bolt/bolt_hash.h"
#include "bolt/bolt_port.h"
#include "bolt/bolt_types.h"
#include "bolt/kernels/bolt_utf8_cp.h"

namespace bolt {
namespace kernels {
namespace utf8 {

// ---------------------------------------------------------------------------
// Internal helpers — byte resolution + StringView build.
// ---------------------------------------------------------------------------

BOLT_FORCE_INLINE const char* sv_bytes(
        const StringView& s, const char* spilled_base) noexcept {
    // Inline: prefix[4] + inline_data[8] are contiguous in the union layout,
    // so &s.prefix[0] is the canonical byte pointer for inline views.
    if (s.length <= 12u) return s.prefix;
    assert(spilled_base != nullptr);
    return spilled_base + s.ref.offset;
}

BOLT_FORCE_INLINE StringView sv_make_inline(
        const char* BOLT_RESTRICT bytes, uint32_t len) noexcept {
    assert(len <= 12u);
    StringView r;
    memset(&r, 0, sizeof(r));
    r.length = len;
    const uint32_t p = (len < 4u) ? len : 4u;
    if (p > 0) memcpy(r.prefix, bytes, p);
    if (len > 4u) memcpy(r.inline_data, bytes + 4, len - 4u);
    return r;
}

// Allocate `len` bytes from `arena`, copy from `bytes`, and produce a
// spilled StringView with `ref.offset = byte_offset_from_arena_anchor`.
// `arena_anchor` is the base pointer the caller will resolve against;
// typically the first allocation pointer of this batch's output buffer.
BOLT_FORCE_INLINE StringView sv_make_spilled(
        const char* BOLT_RESTRICT bytes, uint32_t len,
        Arena* arena, const char* arena_anchor) noexcept {
    assert(arena != nullptr);
    assert(arena_anchor != nullptr);
    assert(len > 12u);
    char* dst = static_cast<char*>(arena->allocate(len, 1));
    assert(dst != nullptr);
    memcpy(dst, bytes, len);
    StringView r;
    memset(&r, 0, sizeof(r));
    r.length = len;
    memcpy(r.prefix, bytes, 4);
    r.ref.buf_idx = 0;
    r.ref.offset  = static_cast<uint32_t>(dst - arena_anchor);
    return r;
}

// Build a view from freshly-arena'd bytes, dispatching inline vs spilled.
BOLT_FORCE_INLINE StringView sv_make(
        const char* BOLT_RESTRICT bytes, uint32_t len,
        Arena* arena, const char* arena_anchor) noexcept {
    return (len <= 12u) ? sv_make_inline(bytes, len)
                        : sv_make_spilled(bytes, len, arena, arena_anchor);
}

// SIMD-accelerated bytewise memcmp(==) over `n` bytes.  Returns true iff
// every byte matches.  Used by utf8_compare / utf8_filter_eq fast path.
BOLT_FORCE_INLINE bool bytes_equal_simd(
        const char* BOLT_RESTRICT a, const char* BOLT_RESTRICT b,
        uint32_t n) noexcept {
#if BOLT_SIMD_AVX2 || BOLT_SIMD_SSE42 || BOLT_SIMD_NEON
    using namespace bolt::simd;
    uint32_t i = 0;
    constexpr int LANES = bmm_lanes_i8;
    while (i + static_cast<uint32_t>(LANES) <= n) {
        bmm_vec_i8 va = bmm_loadu_i8(reinterpret_cast<const int8_t*>(a + i));
        bmm_vec_i8 vb = bmm_loadu_i8(reinterpret_cast<const int8_t*>(b + i));
        bmm_vec_i8 vc = bmm_cmpeq_i8(va, vb);
        const unsigned mask = static_cast<unsigned>(bmm_movemask_i8(vc));
        constexpr unsigned all = (LANES == 32) ? 0xFFFFFFFFu : 0xFFFFu;
        if (mask != all) return false;
        i += static_cast<uint32_t>(LANES);
    }
#if BOLT_SIMD_AVX2
    // Clear the upper 128 bits of all YMM regs before the SSE/scalar
    // memcmp tail to dodge the AVX→non-AVX transition penalty.
    _mm256_zeroupper();
#endif
    if (i < n) return memcmp(a + i, b + i, n - i) == 0;
    return true;
#else
    return memcmp(a, b, n) == 0;
#endif
}

// Bytewise memcmp returning -1/0/+1.
BOLT_FORCE_INLINE int32_t bytes_compare(
        const char* BOLT_RESTRICT a, uint32_t alen,
        const char* BOLT_RESTRICT b, uint32_t blen) noexcept {
    const uint32_t n = (alen < blen) ? alen : blen;
    if (n > 0) {
        const int c = memcmp(a, b, n);
        if (c < 0) return -1;
        if (c > 0) return  1;
    }
    if (alen < blen) return -1;
    if (alen > blen) return  1;
    return 0;
}

// Scalar lexicographic compare of two StringViews. Returns <0 / 0 / >0.
// `a_base` / `b_base` resolve spilled (>12-byte) views; pass nullptr when the
// views are known inline. Reuses sv_bytes + bytes_compare so the byte math
// stays in one place.
BOLT_FORCE_INLINE int32_t sv_compare(
        const StringView& a, const char* a_base,
        const StringView& b, const char* b_base) noexcept {
    return bytes_compare(sv_bytes(a, a_base), a.length,
                         sv_bytes(b, b_base), b.length);
}

// SQL LIKE match over UTF-8. `%` matches any (possibly empty) run of
// characters, `_` matches exactly one character (utf8_unit_len), every other
// pattern byte is literal.
// `escape` (a byte value, or -1 for none) makes the byte after it literal,
// '%'/'_'/the escape itself included; a pattern ending in a lone escape
// matches nothing. Iterative two-pointer with single-star backtracking —
// O(slen * plen) worst case, no recursion (Tiger Style: bounded, no stack
// growth). Returns true on a full match.
BOLT_FORCE_INLINE bool bytes_like(
        const char* BOLT_RESTRICT s, uint32_t slen,
        const char* BOLT_RESTRICT p, uint32_t plen,
        int32_t escape = -1) noexcept {
    assert(s != nullptr || slen == 0);
    assert(p != nullptr || plen == 0);
    assert(escape >= -1 && escape <= 255);
    uint32_t si = 0, pi = 0;
    uint32_t star_p = 0xFFFFFFFFu;   // last '%' position in pattern (+1)
    uint32_t star_s = 0;             // string position when '%' was taken
    while (si < slen) {
        // '%' MUST be tested before the literal/`_` branch. `p[pi] == s[si]`
        // is also true when the haystack byte is itself a literal '%', and
        // taking that branch consumes the pattern's WILDCARD as a literal:
        // the star is never recorded, so the matcher cannot backtrack past
        // this point and scans to the end reporting no match. Only haystacks
        // containing a literal '%' are affected -- which is why URL-encoded
        // data (`%2F`, `%20`) exposed it and TPC-H/TAQ never did. Found on
        // ClickBench: `URL LIKE '%.ru%'` missed every row of the form
        // `...bonprix.ru%2F...` because the byte after `.ru` is '%'
        // (G2FEAT-146; `%.r%` and `%.ru%2F%` both matched the same row).
        if (pi < plen && static_cast<uint8_t>(p[pi]) == escape) {
            if (pi + 1 < plen && p[pi + 1] == s[si]) {
                ++si; pi += 2;
                continue;
            }
            // fall through to backtracking below
        } else if (pi < plen && p[pi] == '%') {
            star_p = pi;             // remember star; it matches empty for now
            star_s = si;
            ++pi;
            continue;
        } else if (pi < plen && p[pi] == '_') {
            si += utf8_unit_len(s, slen, si); ++pi;
            continue;
        } else if (pi < plen && p[pi] == s[si]) {
            ++si; ++pi;
            continue;
        }
        if (star_p != 0xFFFFFFFFu) {
            pi = star_p + 1;         // backtrack: let the star eat one more char
            star_s += utf8_unit_len(s, slen, star_s);
            si = star_s;
        } else {
            return false;
        }
    }
    // trailing stars match empty
    while (pi < plen && p[pi] == '%' && static_cast<uint8_t>(p[pi]) != escape) ++pi;
    return pi == plen;
}

// SQL LIKE over two StringViews. `s_base`/`p_base` resolve spilled views;
// pass nullptr when known inline.
BOLT_FORCE_INLINE bool sv_like(
        const StringView& s, const char* s_base,
        const StringView& p, const char* p_base,
        int32_t escape = -1) noexcept {
    return bytes_like(sv_bytes(s, s_base), s.length,
                      sv_bytes(p, p_base), p.length, escape);
}

// memmem byte search, scalar reference. First-byte memchr scan + memcmp on a
// hit. Kept as its own function because it is (a) the tail/fallback of the
// vector kernel below and (b) the ORACLE the differential test compares
// against, so a vector bug cannot hide behind a shared implementation.
// Returns 0-based byte index or -1.
BOLT_FORCE_INLINE int32_t bytes_find_scalar(
        const char* BOLT_RESTRICT hay, uint32_t hlen,
        const char* BOLT_RESTRICT ndl, uint32_t nlen) noexcept {
    if (nlen == 0) return 0;
    if (nlen > hlen) return -1;
    const uint32_t last = hlen - nlen;
    const char first = ndl[0];
    // memchr for the first-byte scan, not a byte loop: every libc ships it
    // SIMD-vectorized, and the scan is the whole cost of a `%needle%` search
    // over long values (ClickBench's `url` averages 88 bytes over 100M rows).
    // memcmp only runs on an actual first-byte hit.
    uint32_t k = 0;
    while (k <= last) {
        const void* hit = memchr(hay + k, static_cast<unsigned char>(first),
                                 static_cast<size_t>(last - k) + 1u);
        if (hit == nullptr) return -1;
        k = static_cast<uint32_t>(static_cast<const char*>(hit) - hay);
        if (memcmp(hay + k, ndl, nlen) == 0) return static_cast<int32_t>(k);
        ++k;
    }
    return -1;
}

// Interior equality for a candidate whose first AND last bytes already match.
// A short run is an inline byte loop (no libc call); long needles keep memcmp.
// Every byte read is inside the candidate window, so no caller needs slack.
BOLT_FORCE_INLINE bool bytes_eq_mid(
        const char* BOLT_RESTRICT a, const char* BOLT_RESTRICT b,
        uint32_t n) noexcept {
    if (n <= 16u) {
        for (uint32_t t = 0; t < n; ++t) {
            if (a[t] != b[t]) return false;
        }
        return true;
    }
    return memcmp(a, b, n) == 0;
}

// memmem byte search. Returns 0-based byte index or -1.
//
// WHY THIS IS VECTORISED (measured, 2026-09-03, ClickBench Q21
// `SELECT COUNT(*) FROM hits WHERE url LIKE '%google%'`, real 99,997,497-row
// athena/hits.parquet, macOS arm64, serial): a `sample` leaf profile puts
// `_platform_memchr` at 25.7% of the whole query and `_platform_memcmp` at
// 1.9%, with another 1.4% in their dyld PLT stubs — ~29% of Q21 inside this
// one function. The scalar loop above RESTARTS memchr after every first-byte
// hit, so a haystack containing the needle's first byte k times pays k+1
// libc calls; ClickBench's `url` averages 88 bytes and 'g' is a common URL
// byte, so the per-call setup, not the scanning, is the cost.
//
// The fix is the standard first+last-byte filter (Muła): compare 16 haystack
// bytes against a broadcast of the needle's FIRST byte and the 16 bytes
// `nlen-1` further on against a broadcast of its LAST byte, AND the two
// masks, and run the interior compare only on surviving lanes. Two anchors
// instead of one cuts candidates by roughly the product of the two byte
// frequencies, and the whole 88-byte haystack is ~6 branch-free iterations
// with zero calls.
//
// BOUNDS: the loop only runs while both 16-byte loads lie fully inside
// [hay, hay+hlen) — `i + 16 <= span` where `span = hlen - nlen + 1` bounds
// the second load at `i + nlen - 1 + 16 <= hlen`. The final partial region is
// covered by ONE overlapping block at `i = span - 16`; re-testing already
// scanned positions is harmless because blocks are visited in increasing
// order, so any earlier match has already been returned. No read ever goes
// past `hay + hlen`, so callers need no slack bytes.
//
// NOT force-inlined: the vector body is ~10x the object code of the old
// memchr loop, and `bytes_find` inlines into `utf8_like_match_one` into the
// filter lambda into `scalar_filter_dense_t` at ~19 sites. Force-inlining it
// MEASURED as a 7% REGRESSION on ClickBench Q23 (two LIKE predicates feeding
// a GROUP BY + COUNT(DISTINCT), i.e. an already I-cache-hungry pipeline)
// while Q21 gained — reproducible across 3 interleaved passes, not noise.
// One direct call per row is far cheaper than the k+1 PLT-thunked libc calls
// it replaces, so the call is bought back many times over.
#if BOLT_SIMD_NEON || BOLT_SIMD_AVX2 || BOLT_SIMD_SSE42
inline int32_t bytes_find_simd(
        const char* BOLT_RESTRICT hay, uint32_t hlen,
        const char* BOLT_RESTRICT ndl, uint32_t nlen) noexcept {
    assert(nlen >= 2u);
    assert(hlen >= nlen);
    {
        const uint32_t span = hlen - nlen + 1u;   // count of candidate starts
        assert(span >= 16u);
        const unsigned char nf = static_cast<unsigned char>(ndl[0]);
        const unsigned char nl = static_cast<unsigned char>(ndl[nlen - 1u]);
        const uint32_t      mid = nlen - 2u;   // interior length (may be 0)
        const char* BOLT_RESTRICT tail = hay + (nlen - 1u);
#if BOLT_SIMD_NEON
        const uint8x16_t vf = vdupq_n_u8(nf);
        const uint8x16_t vl = vdupq_n_u8(nl);
#else
        const __m128i vf = _mm_set1_epi8(static_cast<char>(nf));
        const __m128i vl = _mm_set1_epi8(static_cast<char>(nl));
#endif
        uint32_t i = 0;
        for (;;) {
            assert(i + 16u <= span);
            assert(i + nlen - 1u + 16u <= hlen);
#if BOLT_SIMD_NEON
            const uint8x16_t eq = vandq_u8(
                vceqq_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(hay + i)),
                         vf),
                vceqq_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(tail + i)),
                         vl));
            // 4 bits per byte lane -> one 64-bit word (no NEON movemask).
            uint64_t m = vget_lane_u64(
                vreinterpret_u64_u8(
                    vshrn_n_u16(vreinterpretq_u16_u8(eq), 4)),
                0);
            while (m != 0u) {
                const uint32_t j =
                    static_cast<uint32_t>(bolt_ctz64(m)) >> 2;
                if (mid == 0u ||
                    bytes_eq_mid(hay + i + j + 1u, ndl + 1, mid)) {
                    return static_cast<int32_t>(i + j);
                }
                m &= ~(static_cast<uint64_t>(0xFu) << (j << 2));
            }
#else
            const __m128i eq = _mm_and_si128(
                _mm_cmpeq_epi8(
                    _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(hay + i)), vf),
                _mm_cmpeq_epi8(
                    _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(tail + i)), vl));
            uint32_t m = static_cast<uint32_t>(_mm_movemask_epi8(eq));
            while (m != 0u) {
                const uint32_t j = static_cast<uint32_t>(bolt_ctz32(m));
                if (mid == 0u ||
                    bytes_eq_mid(hay + i + j + 1u, ndl + 1, mid)) {
                    return static_cast<int32_t>(i + j);
                }
                m &= m - 1u;
            }
#endif
            if (i + 16u >= span) break;
            i += 16u;
            if (i + 16u > span) i = span - 16u;   // one overlapping tail block
        }
        return -1;
    }
}
#endif  // BOLT_SIMD_NEON || AVX2 || SSE42

// memmem byte search. Returns 0-based byte index or -1.
//
// SHAPE, and why it is a HYBRID rather than "SIMD replaces memchr" (measured
// 2026-09-03, ClickBench 100M, macOS arm64, 6 workers, interleaved min-of-3):
// the two lanes win on opposite inputs, and each LOSES on the other's.
//
//   * needle's first byte is COMMON in the data. The pure-memchr loop
//     restarts memchr after every first-byte hit, so it pays k+1 libc calls
//     per value. `url NOT LIKE '%.google.%'` ('.' occurs several times in
//     every URL): 3.096 s -> 1.521 s = 2.04x for the vector loop.
//   * needle's first byte is RARE. memchr then answers the whole value in
//     ONE call, and libc's memchr is a wider, better-tuned sweep than a
//     16-byte-per-iteration portable loop. `title LIKE '%Google%'` ('G' is
//     rare in this mostly-Cyrillic column): the pure vector loop MEASURED
//     1.018 s -> 1.209 s, i.e. 0.84x — a real 18% REGRESSION.
//
// So: use memchr for the FIRST anchor — one tuned sweep that answers "does
// this value contain the needle's first byte at a legal start position at
// all?", which is the whole query for the rare-byte case — and hand only the
// REMAINDER after that first hit to the vector loop, which is where the
// restart cost lived. The rare case costs exactly what it cost before; the
// common case keeps the vector win. Searching the suffix from `k+1` is exact:
// position `k` is tested here and every position before it was proven to have
// the wrong first byte by memchr.
//
// A SHORT value (up to kFindShortSpan start positions) goes straight to the vector loop: a common first byte ends the
// memchr at once and only its call is left. TPC-H o_comment '%special%' 22 -> 14 ns, p_name '%green%' 10.6 -> 4.7; a
// rare first byte loses about 1 ns, and longer values keep the memchr (G2PERF-102).
constexpr uint32_t kFindShortSpan = 64;

BOLT_FORCE_INLINE int32_t bytes_find(
        const char* BOLT_RESTRICT hay, uint32_t hlen,
        const char* BOLT_RESTRICT ndl, uint32_t nlen) noexcept {
    if (nlen == 0) return 0;
    if (nlen > hlen) return -1;
    const uint32_t span = hlen - nlen + 1u;   // count of legal start positions
    if (nlen == 1) {   // libc memchr is already the best single-byte scan
        const void* h1 = memchr(hay, static_cast<unsigned char>(ndl[0]),
                                static_cast<size_t>(span));
        return h1 == nullptr
                   ? -1
                   : static_cast<int32_t>(static_cast<const char*>(h1) - hay);
    }
#if BOLT_SIMD_NEON || BOLT_SIMD_AVX2 || BOLT_SIMD_SSE42
    if (span >= 16u && span <= kFindShortSpan) return bytes_find_simd(hay, hlen, ndl, nlen);
    const void* hit = memchr(hay, static_cast<unsigned char>(ndl[0]),
                             static_cast<size_t>(span));
    if (hit == nullptr) return -1;
    const uint32_t k =
        static_cast<uint32_t>(static_cast<const char*>(hit) - hay);
    assert(k < span);
    if (hay[k + nlen - 1u] == ndl[nlen - 1u] &&
        (nlen <= 2u || bytes_eq_mid(hay + k + 1u, ndl + 1, nlen - 2u))) {
        return static_cast<int32_t>(k);
    }
    const uint32_t rest = hlen - (k + 1u);          // bytes left after `k`
    if (rest < nlen) return -1;
    const int32_t sub = (rest - nlen + 1u >= 16u)
                            ? bytes_find_simd(hay + k + 1u, rest, ndl, nlen)
                            : bytes_find_scalar(hay + k + 1u, rest, ndl, nlen);
    return (sub < 0) ? -1 : static_cast<int32_t>(k + 1u) + sub;
#else
    return bytes_find_scalar(hay, hlen, ndl, nlen);
#endif
}

// ===========================================================================
// 1. utf8_compare — pairwise sign(memcmp).
// ===========================================================================
BOLT_FORCE_INLINE void utf8_compare(
        const StringView* BOLT_RESTRICT a,
        const StringView* BOLT_RESTRICT b,
        int32_t*          BOLT_RESTRICT out,
        int64_t           n,
        const char*       spilled_base_a = nullptr,
        const char*       spilled_base_b = nullptr) noexcept {
    assert(a != nullptr || n == 0);
    assert(b != nullptr || n == 0);
    assert(out != nullptr || n == 0);
    assert(n >= 0);
    for (int64_t i = 0; i < n; ++i) {
        const char* pa = sv_bytes(a[i], spilled_base_a);
        const char* pb = sv_bytes(b[i], spilled_base_b);
        out[i] = bytes_compare(pa, a[i].length, pb, b[i].length);
    }
}

// ===========================================================================
// 2. utf8_filter_eq / utf8_filter_ne — equality selection vector.
//
// Inline-scalar fast lane (InlineEqPattern): an INLINE (<= 12-byte)
// equality literal — ticker symbols, exchange codes, country/status enums —
// compares against a row view with THREE branchless data-independent ops:
// length equal, 4-byte prefix equal under a length mask, 8-byte inline tail
// equal under a length mask. Masks depend only on the scalar, so they are
// computed ONCE per filter call; no per-row memcmp call, no per-row branch
// on match. Masking (rather than whole-struct compare) keeps this exact
// even for producers that do NOT zero-pad an inline view's unused bytes.
// A spilled row view (length > 12) fails the length check and is never
// dereferenced.
// ===========================================================================
struct InlineEqPattern {
    uint32_t len;
    uint32_t pfx;         // scalar prefix bytes, masked
    uint32_t pfx_mask;    // low min(len,4) bytes
    uint64_t tail;        // scalar inline_data bytes, masked
    uint64_t tail_mask;   // low max(len-4,0) bytes (<= 8)
};

BOLT_FORCE_INLINE InlineEqPattern inline_eq_prepare(
        const StringView& scalar) noexcept {
    assert(scalar.length <= 12u);
    InlineEqPattern p;
    p.len = scalar.length;
    const uint32_t plen = (p.len < 4u) ? p.len : 4u;
    p.pfx_mask = (plen == 4u) ? 0xFFFFFFFFu
                              : ((plen == 0u) ? 0u : ((1u << (8u * plen)) - 1u));
    uint32_t pfx = 0;
    memcpy(&pfx, scalar.prefix, 4);
    p.pfx = pfx & p.pfx_mask;
    const uint32_t tlen = (p.len > 4u) ? p.len - 4u : 0u;
    assert(tlen <= 8u);
    p.tail_mask = (tlen == 8u) ? ~0ull : ((1ull << (8u * tlen)) - 1ull);
    uint64_t tail = 0;
    memcpy(&tail, scalar.inline_data, 8);
    p.tail = tail & p.tail_mask;
    return p;
}

BOLT_FORCE_INLINE bool inline_eq_match(
        const StringView& s, const InlineEqPattern& p) noexcept {
    uint32_t pfx = 0;
    memcpy(&pfx, s.prefix, 4);
    uint64_t tail = 0;
    memcpy(&tail, s.inline_data, 8);
    // All three legs evaluate unconditionally — no per-row branch.
    return (s.length == p.len) &
           ((pfx & p.pfx_mask) == p.pfx) &
           ((tail & p.tail_mask) == p.tail);
}

BOLT_FORCE_INLINE int64_t utf8_filter_eq(
        const StringView* BOLT_RESTRICT data, int64_t n,
        StringView scalar,
        int32_t*   BOLT_RESTRICT sel_out,
        const char* spilled_base_data = nullptr,
        const char* spilled_base_scalar = nullptr) noexcept {
    assert(data    != nullptr || n == 0);
    assert(sel_out != nullptr || n == 0);
    assert(n >= 0);
    int64_t count = 0;
    if (scalar.length <= 12u) {
        // Inline literal: branchless masked compare (see InlineEqPattern).
        const InlineEqPattern pat = inline_eq_prepare(scalar);
        for (int64_t i = 0; i < n; ++i) {
            sel_out[count] = static_cast<int32_t>(i);
            count += inline_eq_match(data[i], pat) ? 1 : 0;
        }
        return count;
    }
    const char* sb = sv_bytes(scalar, spilled_base_scalar);
    const uint32_t slen = scalar.length;
    for (int64_t i = 0; i < n; ++i) {
        const StringView& s = data[i];
        bool match = (s.length == slen);
        if (match && slen > 0) {
            // 4-byte prefix screen first (cheap, branch-predicted).
            match = (memcmp(s.prefix, scalar.prefix, (slen < 4u) ? slen : 4u) == 0);
            if (match && slen > 4u) {
                const char* p = sv_bytes(s, spilled_base_data);
                match = bytes_equal_simd(p + 4, sb + 4, slen - 4u);
            }
        }
        sel_out[count] = static_cast<int32_t>(i);
        count += match ? 1 : 0;
    }
    return count;
}

BOLT_FORCE_INLINE int64_t utf8_filter_ne(
        const StringView* BOLT_RESTRICT data, int64_t n,
        StringView scalar,
        int32_t*   BOLT_RESTRICT sel_out,
        const char* spilled_base_data = nullptr,
        const char* spilled_base_scalar = nullptr) noexcept {
    assert(data    != nullptr || n == 0);
    assert(sel_out != nullptr || n == 0);
    assert(n >= 0);
    int64_t count = 0;
    if (scalar.length <= 12u) {
        // Inline literal: branchless masked compare (see InlineEqPattern).
        const InlineEqPattern pat = inline_eq_prepare(scalar);
        for (int64_t i = 0; i < n; ++i) {
            sel_out[count] = static_cast<int32_t>(i);
            count += inline_eq_match(data[i], pat) ? 0 : 1;
        }
        return count;
    }
    const char* sb = sv_bytes(scalar, spilled_base_scalar);
    const uint32_t slen = scalar.length;
    for (int64_t i = 0; i < n; ++i) {
        const StringView& s = data[i];
        bool eq = (s.length == slen);
        if (eq && slen > 0) {
            eq = (memcmp(s.prefix, scalar.prefix, (slen < 4u) ? slen : 4u) == 0);
            if (eq && slen > 4u) {
                const char* p = sv_bytes(s, spilled_base_data);
                eq = bytes_equal_simd(p + 4, sb + 4, slen - 4u);
            }
        }
        sel_out[count] = static_cast<int32_t>(i);
        count += eq ? 0 : 1;
    }
    return count;
}

// ===========================================================================
// 2b. _selected filter variants — sparse-morsel siblings of
// utf8_filter_eq/ne (same relationship as decimal128_filter_*_selected):
// chunked sources emit identity-sel windows, so the sparse lane — not the
// dense one — is what real scans hit (2026-07-10 TAQ ETW: the scalar
// fallback lane was the top real leaf on every sym=/ex= predicate).
// ===========================================================================
BOLT_FORCE_INLINE int64_t utf8_filter_eq_selected(
        const StringView* BOLT_RESTRICT data,
        const int32_t*    BOLT_RESTRICT sel, int64_t in_n,
        StringView scalar,
        int32_t*   BOLT_RESTRICT sel_out,
        const char* spilled_base_data = nullptr,
        const char* spilled_base_scalar = nullptr) noexcept {
    assert(data    != nullptr || in_n == 0);
    assert(sel     != nullptr || in_n == 0);
    assert(sel_out != nullptr || in_n == 0);
    assert(in_n >= 0);
    int64_t count = 0;
    if (scalar.length <= 12u) {
        const InlineEqPattern pat = inline_eq_prepare(scalar);
        for (int64_t i = 0; i < in_n; ++i) {
            const int32_t r = sel[i];
            sel_out[count] = r;
            count += inline_eq_match(data[r], pat) ? 1 : 0;
        }
        return count;
    }
    const char* sb = sv_bytes(scalar, spilled_base_scalar);
    const uint32_t slen = scalar.length;
    for (int64_t i = 0; i < in_n; ++i) {
        const int32_t r = sel[i];
        const StringView& s = data[r];
        bool match = (s.length == slen) &&
                     (memcmp(s.prefix, scalar.prefix, 4) == 0);
        if (match) {
            const char* pd = sv_bytes(s, spilled_base_data);
            match = bytes_equal_simd(pd + 4, sb + 4, slen - 4u);
        }
        sel_out[count] = r;
        count += match ? 1 : 0;
    }
    return count;
}

// ---------------------------------------------------------------------------
// IN-list over ALL-INLINE (<=12 byte) values — the branchless masked compare
// of inline_eq_match, applied k times per row.
//
// Why: the generic IN path resolves bytes per row (sv_bytes) and then calls
// memcmp once PER LIST VALUE with a runtime length. On the shapes that matter
// (TPC-H Q12's `l_shipmode IN ('MAIL','SHIP')` over 60M rows, every value 4-7
// bytes) that is a function call per value per row for a comparison that fits
// in two registers. An inline StringView is zero-padded at construction, so a
// masked word compare answers it with no call, no branch, and no byte
// resolution — the same technique utf8_filter_eq already uses for a scalar.
// ---------------------------------------------------------------------------
constexpr uint32_t kInlineInMaxVals = 16;   // past this the per-row scan wins

struct InlineInPattern {
    InlineEqPattern p[kInlineInMaxVals];
    uint32_t        n;
};

// Build the pattern set from the caller's concatenated value buffer.
// Returns false (caller keeps its generic path) when the list is too long or
// ANY value exceeds the 12-byte inline budget — a spilled value cannot be
// answered by a word compare.
BOLT_FORCE_INLINE bool inline_in_prepare(
        const char* BOLT_RESTRICT buf, const uint32_t* BOLT_RESTRICT off,
        const uint32_t* BOLT_RESTRICT len, uint32_t k,
        InlineInPattern* out) noexcept {
    assert(out != nullptr);
    assert(buf != nullptr || k == 0);
    if (k == 0 || k > kInlineInMaxVals) return false;
    for (uint32_t v = 0; v < k; ++v) {
        if (len[v] > 12u) return false;
        out->p[v] = inline_eq_prepare(sv_make_inline(buf + off[v], len[v]));
    }
    out->n = k;
    assert(out->n <= kInlineInMaxVals);
    return true;
}

BOLT_FORCE_INLINE int64_t utf8_filter_in_selected(
        const StringView* BOLT_RESTRICT data,
        const int32_t*    BOLT_RESTRICT sel, int64_t in_n,
        const InlineInPattern* BOLT_RESTRICT pat,
        int32_t*          BOLT_RESTRICT sel_out) noexcept {
    assert(data != nullptr || in_n == 0);
    assert(sel  != nullptr || in_n == 0);
    assert(pat  != nullptr && pat->n > 0 && pat->n <= kInlineInMaxVals);
    assert(in_n >= 0);
    int64_t count = 0;
    const uint32_t k = pat->n;
    for (int64_t i = 0; i < in_n; ++i) {
        const int32_t r = sel[i];
        const StringView& s = data[r];
        int hit = 0;
        for (uint32_t v = 0; v < k; ++v) {          // bounded, branchless
            hit |= static_cast<int>(inline_eq_match(s, pat->p[v]));
        }
        sel_out[count] = r;
        count += hit;
    }
    return count;
}

BOLT_FORCE_INLINE int64_t utf8_filter_in_dense(
        const StringView* BOLT_RESTRICT data, int64_t n,
        const InlineInPattern* BOLT_RESTRICT pat,
        int32_t* BOLT_RESTRICT sel_out) noexcept {
    assert(data != nullptr || n == 0);
    assert(pat  != nullptr && pat->n > 0 && pat->n <= kInlineInMaxVals);
    assert(n >= 0);
    int64_t count = 0;
    const uint32_t k = pat->n;
    for (int64_t i = 0; i < n; ++i) {
        const StringView& s = data[i];
        int hit = 0;
        for (uint32_t v = 0; v < k; ++v) {
            hit |= static_cast<int>(inline_eq_match(s, pat->p[v]));
        }
        sel_out[count] = static_cast<int32_t>(i);
        count += hit;
    }
    return count;
}

BOLT_FORCE_INLINE int64_t utf8_filter_ne_selected(
        const StringView* BOLT_RESTRICT data,
        const int32_t*    BOLT_RESTRICT sel, int64_t in_n,
        StringView scalar,
        int32_t*   BOLT_RESTRICT sel_out,
        const char* spilled_base_data = nullptr,
        const char* spilled_base_scalar = nullptr) noexcept {
    assert(data    != nullptr || in_n == 0);
    assert(sel     != nullptr || in_n == 0);
    assert(sel_out != nullptr || in_n == 0);
    assert(in_n >= 0);
    int64_t count = 0;
    if (scalar.length <= 12u) {
        const InlineEqPattern pat = inline_eq_prepare(scalar);
        for (int64_t i = 0; i < in_n; ++i) {
            const int32_t r = sel[i];
            sel_out[count] = r;
            count += inline_eq_match(data[r], pat) ? 0 : 1;
        }
        return count;
    }
    const char* sb = sv_bytes(scalar, spilled_base_scalar);
    const uint32_t slen = scalar.length;
    for (int64_t i = 0; i < in_n; ++i) {
        const int32_t r = sel[i];
        const StringView& s = data[r];
        bool eq = (s.length == slen) &&
                  (memcmp(s.prefix, scalar.prefix, 4) == 0);
        if (eq) {
            const char* pd = sv_bytes(s, spilled_base_data);
            eq = bytes_equal_simd(pd + 4, sb + 4, slen - 4u);
        }
        sel_out[count] = r;
        count += eq ? 0 : 1;
    }
    return count;
}

// ===========================================================================
// 3. utf8_hash — 8-byte-stride wyhash3-family mixer.  Result is suitable for
//    SwissTable seeding (same finalizer family as `swiss_mix_wyhash3`).
// ===========================================================================
BOLT_FORCE_INLINE uint64_t utf8_hash_one(
        const char* BOLT_RESTRICT bytes, uint32_t len) noexcept {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(len);
    uint32_t i = 0;
    while (i + 8u <= len) {
        uint64_t w;
        memcpy(&w, bytes + i, 8);
        h ^= w;
        h = swiss_mix_wyhash3(h);
        i += 8u;
    }
    if (i < len) {
        uint64_t tail = 0;
        memcpy(&tail, bytes + i, len - i);
        h ^= tail;
        h = swiss_mix_wyhash3(h);
    }
    return h;
}

BOLT_FORCE_INLINE void utf8_hash(
        const StringView* BOLT_RESTRICT data, int64_t n,
        uint64_t*         BOLT_RESTRICT out,
        const char* spilled_base = nullptr) noexcept {
    assert(data != nullptr || n == 0);
    assert(out  != nullptr || n == 0);
    assert(n >= 0);
    for (int64_t i = 0; i < n; ++i) {
        const char* p = sv_bytes(data[i], spilled_base);
        out[i] = utf8_hash_one(p, data[i].length);
    }
}

// ===========================================================================
// 4. LIKE pattern — compile once, match many.
// ===========================================================================

enum class LikeKind : uint8_t {
    Exact    = 0,
    Prefix   = 1,
    Suffix   = 2,
    Contains = 3,
    General  = 4,
};

// Small POD; passes by pointer.  dfa_buf holds the literalized pattern for
// the General case: alternating run-length-encoded segments of either
// (LIT, len, bytes...) or (PCT, ) or (UND, ).  Matched by a tiny recursive
// matcher (bounded by dfa_len, no heap).
struct CompiledLike {
    LikeKind kind;
    uint8_t  _pad[3];
    uint32_t literal_len;       // for Exact/Prefix/Suffix/Contains
    char     literal[224];      // inline buffer (TPC-H patterns are tiny)
    uint8_t  dfa_buf[256];      // tokenized pattern for General
    uint16_t dfa_len;
    uint16_t _pad2;
};
static_assert(sizeof(CompiledLike) <= 512, "CompiledLike too large");

// Pattern tokens used by General matcher.
enum : uint8_t {
    kLikeTokLit = 1, // followed by uint8 len, len bytes
    kLikeTokPct = 2, // % — match any (greedy)
    kLikeTokUnd = 3, // _ — match exactly one character
};

// Tokenize an escaped LIKE pattern into dfa_buf, then classify the token
// stream into the same fast shapes the unescaped path uses. Adjacent literal
// bytes (escaped or not) coalesce into one run. False on a trailing lone
// escape (Postgres: "LIKE pattern must not end with escape character") or a
// pattern past CompiledLike's caps.
BOLT_FORCE_INLINE bool utf8_like_compile_escaped(
        const char* p, uint32_t n, uint8_t esc, CompiledLike* out) noexcept {
    assert(out != nullptr);
    assert(p != nullptr || n == 0);
    uint32_t w = 0;
    uint32_t lit_at = 0xFFFFFFFFu;   // dfa_buf index of the open run's len byte
    uint32_t ntok = 0, npct = 0, nund = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint8_t c = static_cast<uint8_t>(p[i]);
        if (c == esc) {
            if (i + 1 >= n) return false;
            c = static_cast<uint8_t>(p[++i]);
        } else if (c == '%' || c == '_') {
            if (w + 1u > sizeof(out->dfa_buf)) return false;
            out->dfa_buf[w++] = (c == '%') ? kLikeTokPct : kLikeTokUnd;
            lit_at = 0xFFFFFFFFu;
            ++ntok;
            if (c == '%') ++npct; else ++nund;
            continue;
        }
        if (lit_at == 0xFFFFFFFFu || out->dfa_buf[lit_at] == 255u) {
            if (w + 2u > sizeof(out->dfa_buf)) return false;
            out->dfa_buf[w++] = kLikeTokLit;
            lit_at = w;
            out->dfa_buf[w++] = 0;
            ++ntok;
        }
        if (w + 1u > sizeof(out->dfa_buf)) return false;
        out->dfa_buf[w++] = c;
        ++out->dfa_buf[lit_at];
    }
    out->dfa_len = static_cast<uint16_t>(w);
    // Shape classification over the token stream: literal run (if any) and
    // where the single/double '%' sit.
    const uint8_t* t = out->dfa_buf;
    const bool lead_pct = w > 0 && t[0] == kLikeTokPct;
    const uint32_t lit_start = lead_pct ? 1u : 0u;
    const bool has_lit = lit_start < w && t[lit_start] == kLikeTokLit;
    const uint32_t lit_len = has_lit ? t[lit_start + 1] : 0u;
    const uint32_t after = has_lit ? lit_start + 2u + lit_len : lit_start;
    const bool trail_pct = after < w && t[after] == kLikeTokPct && after + 1u == w;
    const uint32_t lit_toks = has_lit ? 1u : 0u;
    const bool simple = nund == 0 && ntok == lit_toks + npct &&
                        (after == w || trail_pct) && lit_toks <= 1u &&
                        lit_len <= sizeof(out->literal);
    if (simple) {
        LikeKind k = LikeKind::General;
        if (npct == 0) k = LikeKind::Exact;
        else if (npct == 1 && lead_pct && has_lit && !utf8_is_cont(t[lit_start + 2])) k = LikeKind::Suffix;
        else if (npct == 1 && trail_pct) k = LikeKind::Prefix;
        else if (npct == 2 && lead_pct && trail_pct && !(has_lit && utf8_is_cont(t[lit_start + 2]))) k = LikeKind::Contains;
        if (k != LikeKind::General) {
            out->kind = k;
            out->literal_len = lit_len;
            if (lit_len > 0) memcpy(out->literal, t + lit_start + 2, lit_len);
            out->dfa_len = 0;
            memset(out->dfa_buf, 0, sizeof(out->dfa_buf));
            return true;
        }
    }
    out->kind = LikeKind::General;
    return true;
}

// Compile a SQL LIKE pattern. `escape` (a byte value, or -1 for none) makes
// the byte after it literal; see bytes_like.
BOLT_FORCE_INLINE bool utf8_like_compile(
        StringView pattern, CompiledLike* out,
        const char* spilled_base = nullptr,
        int32_t escape = -1) noexcept {
    assert(out != nullptr);
    assert(escape >= -1 && escape <= 255);
    memset(out, 0, sizeof(*out));
    const char* p = sv_bytes(pattern, spilled_base);
    const uint32_t n = pattern.length;
    if (escape >= 0 && n > 0 &&
        memchr(p, escape, n) != nullptr) {
        return utf8_like_compile_escaped(p, n, static_cast<uint8_t>(escape), out);
    }
    // Fast-path classification.
    if (n == 0) {
        out->kind = LikeKind::Exact;
        out->literal_len = 0;
        return true;
    }
    // Count % and _ to detect simple shapes.
    uint32_t pct = 0, und = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (p[i] == '%') ++pct;
        else if (p[i] == '_') ++und;
    }
    if (pct == 0 && und == 0) {
        if (n > sizeof(out->literal)) return false;
        out->kind = LikeKind::Exact;
        out->literal_len = n;
        memcpy(out->literal, p, n);
        return true;
    }
    // Suffix and Contains compare bytes, which is the characters' answer unless the literal starts inside one.
    const bool inside = n > 1 && p[0] == '%' && utf8_is_cont(static_cast<uint8_t>(p[1]));
    if (und == 0 && pct == 1) {
        if (p[0] == '%' && !inside) {
            const uint32_t L = n - 1;
            if (L > sizeof(out->literal)) return false;
            out->kind = LikeKind::Suffix;
            out->literal_len = L;
            memcpy(out->literal, p + 1, L);
            return true;
        }
        if (p[n - 1] == '%') {
            const uint32_t L = n - 1;
            if (L > sizeof(out->literal)) return false;
            out->kind = LikeKind::Prefix;
            out->literal_len = L;
            memcpy(out->literal, p, L);
            return true;
        }
    }
    if (und == 0 && pct == 2 && p[0] == '%' && p[n - 1] == '%' && !inside) {
        const uint32_t L = n - 2;
        if (L > sizeof(out->literal)) return false;
        out->kind = LikeKind::Contains;
        out->literal_len = L;
        memcpy(out->literal, p + 1, L);
        return true;
    }
    // General case — tokenize into dfa_buf.
    out->kind = LikeKind::General;
    uint32_t w = 0;
    uint32_t i = 0;
    while (i < n) {
        if (p[i] == '%') {
            if (w + 1u > sizeof(out->dfa_buf)) return false;
            out->dfa_buf[w++] = kLikeTokPct;
            ++i;
        } else if (p[i] == '_') {
            if (w + 1u > sizeof(out->dfa_buf)) return false;
            out->dfa_buf[w++] = kLikeTokUnd;
            ++i;
        } else {
            uint32_t j = i;
            while (j < n && p[j] != '%' && p[j] != '_') ++j;
            const uint32_t L = j - i;
            if (L > 255u) return false;
            if (w + 2u + L > sizeof(out->dfa_buf)) return false;
            out->dfa_buf[w++] = kLikeTokLit;
            out->dfa_buf[w++] = static_cast<uint8_t>(L);
            memcpy(out->dfa_buf + w, p + i, L);
            w += L;
            i = j;
        }
    }
    out->dfa_len = static_cast<uint16_t>(w);
    return true;
}

// Where a '%' ends: at the next place the literal after it occurs. No = nowhere, Yes = the whole pattern matches.
enum class LikeSeek : uint8_t { No = 0, Yes = 1, On = 2 };

// `star` is the token after the '%', `*from` the first byte it may end at. On: *ti and *hi are past the literal found.
// A literal that starts with a continuation byte can sit inside a character, so that one is left to the caller's steps.
BOLT_FORCE_INLINE LikeSeek like_seek(
        const uint8_t* BOLT_RESTRICT tok, uint16_t toklen, uint16_t star,
        const char* BOLT_RESTRICT hay, uint32_t hlen,
        uint32_t* from, uint16_t* ti, uint32_t* hi) noexcept {
    assert(star <= toklen);
    assert(*from <= hlen);
    *ti = star;
    *hi = *from;
    if (star == toklen) return LikeSeek::Yes;
    if (tok[star] != kLikeTokLit || utf8_is_cont(tok[star + 2])) return LikeSeek::On;
    const char*    lit  = reinterpret_cast<const char*>(tok + star + 2);
    const uint32_t len  = tok[star + 1];
    const uint32_t left = hlen - *from;
    if (left < len) return LikeSeek::No;
    if (star + 2u + len == toklen) {   // the last token: only the end of the value will do
        return memcmp(hay + (hlen - len), lit, len) == 0 ? LikeSeek::Yes : LikeSeek::No;
    }
    const int32_t at = bytes_find(hay + *from, left, lit, len);
    if (at < 0) return LikeSeek::No;
    *from += static_cast<uint32_t>(at);
    *ti = static_cast<uint16_t>(star + 2u + len);
    *hi = *from + len;
    return LikeSeek::On;
}

// General-case LIKE matcher.  Bounded by dfa_len + hlen.  Iterative
// backtracking — no recursion.  Returns true iff the entire haystack
// matches the tokenized pattern.  Not force-inlined: see bytes_find_simd.
inline bool like_match_general(
        const uint8_t* BOLT_RESTRICT tok, uint16_t toklen,
        const char* BOLT_RESTRICT hay, uint32_t hlen) noexcept {
    assert(tok != nullptr || toklen == 0);
    assert(hay != nullptr || hlen == 0);
    uint16_t ti = 0;        // token cursor
    uint32_t hi = 0;        // haystack cursor
    uint16_t star_ti = 0xFFFFu;
    uint32_t star_hi = 0;
    while (hi <= hlen) {
        if (ti < toklen) {
            const uint8_t op = tok[ti];
            if (op == kLikeTokLit) {
                const uint8_t L = tok[ti + 1];
                if (hi + L <= hlen &&
                    memcmp(hay + hi, tok + ti + 2, L) == 0) {
                    ti += 2u + L;
                    hi += L;
                    continue;
                }
            } else if (op == kLikeTokUnd) {
                if (hi < hlen) {
                    ti += 1u;
                    hi += utf8_unit_len(hay, hlen, hi);
                    continue;
                }
            } else { // kLikeTokPct
                star_ti = static_cast<uint16_t>(ti + 1u);
                star_hi = hi;
                const LikeSeek r = like_seek(tok, toklen, star_ti, hay, hlen, &star_hi, &ti, &hi);
                if (r != LikeSeek::On) return r == LikeSeek::Yes;
                continue;
            }
        } else if (hi == hlen) {
            return true;
        }
        if (star_ti == 0xFFFFu || star_hi >= hlen) return false;
        star_hi += utf8_unit_len(hay, hlen, star_hi);
        const LikeSeek r = like_seek(tok, toklen, star_ti, hay, hlen, &star_hi, &ti, &hi);
        if (r != LikeSeek::On) return r == LikeSeek::Yes;
    }
    return false;
}

BOLT_FORCE_INLINE bool utf8_like_match_one(
        const CompiledLike* BOLT_RESTRICT pat,
        const char* BOLT_RESTRICT hay, uint32_t hlen) noexcept {
    assert(pat != nullptr);
    switch (pat->kind) {
    case LikeKind::Exact:
        return hlen == pat->literal_len &&
               (pat->literal_len == 0 ||
                memcmp(hay, pat->literal, pat->literal_len) == 0);
    case LikeKind::Prefix:
        return hlen >= pat->literal_len &&
               memcmp(hay, pat->literal, pat->literal_len) == 0;
    case LikeKind::Suffix:
        return hlen >= pat->literal_len &&
               memcmp(hay + (hlen - pat->literal_len),
                      pat->literal, pat->literal_len) == 0;
    case LikeKind::Contains:
        return bytes_find(hay, hlen, pat->literal, pat->literal_len) >= 0;
    case LikeKind::General:
        return like_match_general(pat->dfa_buf, pat->dfa_len, hay, hlen);
    }
    return false;
}

BOLT_FORCE_INLINE int64_t utf8_filter_like(
        const StringView*   BOLT_RESTRICT data, int64_t n,
        const CompiledLike* pattern,
        int32_t*            BOLT_RESTRICT sel_out,
        const char* spilled_base = nullptr) noexcept {
    assert(data    != nullptr || n == 0);
    assert(pattern != nullptr);
    assert(sel_out != nullptr || n == 0);
    assert(n >= 0);
    int64_t count = 0;
    for (int64_t i = 0; i < n; ++i) {
        const char* p = sv_bytes(data[i], spilled_base);
        const bool match = utf8_like_match_one(pattern, p, data[i].length);
        sel_out[count] = static_cast<int32_t>(i);
        count += match ? 1 : 0;
    }
    return count;
}

BOLT_FORCE_INLINE int64_t utf8_filter_not_like(
        const StringView*   BOLT_RESTRICT data, int64_t n,
        const CompiledLike* pattern,
        int32_t*            BOLT_RESTRICT sel_out,
        const char* spilled_base = nullptr) noexcept {
    assert(data    != nullptr || n == 0);
    assert(pattern != nullptr);
    assert(sel_out != nullptr || n == 0);
    assert(n >= 0);
    int64_t count = 0;
    for (int64_t i = 0; i < n; ++i) {
        const char* p = sv_bytes(data[i], spilled_base);
        const bool match = utf8_like_match_one(pattern, p, data[i].length);
        sel_out[count] = static_cast<int32_t>(i);
        count += match ? 0 : 1;
    }
    return count;
}

// LIKE as a BOOLEAN COLUMN rather than a selection vector: out[i] = 0/1 in
// the engine's canonical int64 boolean lane, so a LIKE can be an operand of
// a vectorized expression (CASE / AND / OR) instead of only a filter.  Same
// per-row matcher as utf8_filter_like, so the two cannot disagree.
BOLT_FORCE_INLINE void utf8_like_mask(
        const StringView*   BOLT_RESTRICT data, int64_t n,
        const CompiledLike* pattern,
        int64_t*            BOLT_RESTRICT out,
        const char* spilled_base = nullptr) noexcept {
    assert(data    != nullptr || n == 0);
    assert(pattern != nullptr);
    assert(out     != nullptr || n == 0);
    assert(n >= 0);
    for (int64_t i = 0; i < n; ++i) {
        const char* p = sv_bytes(data[i], spilled_base);
        out[i] = utf8_like_match_one(pattern, p, data[i].length) ? 1 : 0;
    }
}

// ===========================================================================
// 5. SUBSTRING(s, start_1based, length) in CHARACTERS (utf8_cp_advance), so
//    it agrees with utf8_char_length and never splits a code point.
//      start_1based <= 0  → treated as 1 (clamped).
//      length      < 0   → empty result.
//      length saturates at the remaining characters.
// ===========================================================================
BOLT_FORCE_INLINE void utf8_substring(
        const StringView* BOLT_RESTRICT data, int64_t n,
        int32_t start_1based, int32_t length,
        StringView*       BOLT_RESTRICT out,
        Arena* arena,
        const char* arena_anchor,
        const char* spilled_base = nullptr) noexcept {
    assert(data != nullptr || n == 0);
    assert(out  != nullptr || n == 0);
    assert(arena != nullptr);
    assert(arena_anchor != nullptr);
    assert(n >= 0);
    const uint32_t s0 = (start_1based < 1) ? 0u : static_cast<uint32_t>(start_1based - 1);
    const uint32_t L  = (length < 0) ? 0u : static_cast<uint32_t>(length);
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t slen = data[i].length;
        const char* p = sv_bytes(data[i], spilled_base);
        const uint32_t b = utf8_cp_advance(p, slen, 0, s0);
        const uint32_t e = utf8_cp_advance(p, slen, b, L);
        out[i] = sv_make(p + b, e - b, arena, arena_anchor);
    }
}

// ===========================================================================
// 6. TRIM / LTRIM / RTRIM — whitespace by default (space/tab/LF/CR/VT/FF).
// ===========================================================================
BOLT_FORCE_INLINE bool is_ws_ascii(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0x0B || c == 0x0C;
}

BOLT_FORCE_INLINE void utf8_ltrim(
        const StringView* BOLT_RESTRICT in, int64_t n,
        StringView*       BOLT_RESTRICT out,
        Arena* arena, const char* arena_anchor,
        const char* spilled_base = nullptr) noexcept {
    assert(in  != nullptr || n == 0);
    assert(out != nullptr || n == 0);
    assert(arena != nullptr);
    assert(arena_anchor != nullptr);
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t L = in[i].length;
        const char* p = sv_bytes(in[i], spilled_base);
        uint32_t k = 0;
        while (k < L && is_ws_ascii(static_cast<unsigned char>(p[k]))) ++k;
        out[i] = sv_make(p + k, L - k, arena, arena_anchor);
    }
}

BOLT_FORCE_INLINE void utf8_rtrim(
        const StringView* BOLT_RESTRICT in, int64_t n,
        StringView*       BOLT_RESTRICT out,
        Arena* arena, const char* arena_anchor,
        const char* spilled_base = nullptr) noexcept {
    assert(in  != nullptr || n == 0);
    assert(out != nullptr || n == 0);
    assert(arena != nullptr);
    assert(arena_anchor != nullptr);
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t L = in[i].length;
        const char* p = sv_bytes(in[i], spilled_base);
        uint32_t k = L;
        while (k > 0 && is_ws_ascii(static_cast<unsigned char>(p[k - 1]))) --k;
        out[i] = sv_make(p, k, arena, arena_anchor);
    }
}

BOLT_FORCE_INLINE void utf8_trim(
        const StringView* BOLT_RESTRICT in, int64_t n,
        StringView*       BOLT_RESTRICT out,
        Arena* arena, const char* arena_anchor,
        const char* spilled_base = nullptr) noexcept {
    assert(in  != nullptr || n == 0);
    assert(out != nullptr || n == 0);
    assert(arena != nullptr);
    assert(arena_anchor != nullptr);
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t L = in[i].length;
        const char* p = sv_bytes(in[i], spilled_base);
        uint32_t a = 0;
        while (a < L && is_ws_ascii(static_cast<unsigned char>(p[a]))) ++a;
        uint32_t b = L;
        while (b > a && is_ws_ascii(static_cast<unsigned char>(p[b - 1]))) --b;
        out[i] = sv_make(p + a, b - a, arena, arena_anchor);
    }
}

// ===========================================================================
// 7. UPPER / LOWER — Unicode simple case mapping (utf8_case_map). ASCII rows
//    take one high-bit check and a byte loop; the output length can differ
//    from the input's for non-ASCII rows, so those are measured first.
// ===========================================================================
BOLT_FORCE_INLINE void utf8_case_map_col(
        const StringView* BOLT_RESTRICT in, int64_t n,
        StringView*       BOLT_RESTRICT out,
        Arena* arena, const char* arena_anchor,
        const char* spilled_base, bool upper) noexcept {
    assert(in  != nullptr || n == 0);
    assert(out != nullptr || n == 0);
    assert(arena != nullptr);
    assert(arena_anchor != nullptr);
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t L = in[i].length;
        const char* p = sv_bytes(in[i], spilled_base);
        const uint32_t M = utf8_is_ascii(p, L) ? L : utf8_case_map(p, L, upper, nullptr);
        if (M <= 12u) {
            char buf[12];
            const uint32_t w = utf8_case_map(p, L, upper, buf);
            assert(w == M);
            out[i] = sv_make_inline(buf, w);
            continue;
        }
        char* dst = static_cast<char*>(arena->allocate(M, 1));
        assert(dst != nullptr);
        const uint32_t w = utf8_case_map(p, L, upper, dst);
        assert(w == M);
        StringView r;
        memset(&r, 0, sizeof(r));
        r.length = w;
        memcpy(r.prefix, dst, 4);
        r.ref.buf_idx = 0;
        r.ref.offset  = static_cast<uint32_t>(dst - arena_anchor);
        out[i] = r;
    }
}

BOLT_FORCE_INLINE void utf8_upper(
        const StringView* BOLT_RESTRICT in, int64_t n,
        StringView*       BOLT_RESTRICT out,
        Arena* arena, const char* arena_anchor,
        const char* spilled_base = nullptr) noexcept {
    utf8_case_map_col(in, n, out, arena, arena_anchor, spilled_base, true);
}

BOLT_FORCE_INLINE void utf8_lower(
        const StringView* BOLT_RESTRICT in, int64_t n,
        StringView*       BOLT_RESTRICT out,
        Arena* arena, const char* arena_anchor,
        const char* spilled_base = nullptr) noexcept {
    utf8_case_map_col(in, n, out, arena, arena_anchor, spilled_base, false);
}

// ===========================================================================
// 8. LENGTH — byte count and codepoint count.
// ===========================================================================
BOLT_FORCE_INLINE void utf8_byte_length(
        const StringView* BOLT_RESTRICT in, int64_t n,
        int32_t*          BOLT_RESTRICT out) noexcept {
    assert(in  != nullptr || n == 0);
    assert(out != nullptr || n == 0);
    for (int64_t i = 0; i < n; ++i) {
        out[i] = static_cast<int32_t>(in[i].length);
    }
}

// Number of units (bolt_utf8_cp.h): every non-continuation byte starts one,
// and a leading run of continuation bytes is one more, exactly as
// utf8_cp_advance steps.
BOLT_FORCE_INLINE int32_t utf8_count_codepoints(
        const char* BOLT_RESTRICT p, uint32_t L) noexcept {
    assert(p != nullptr || L == 0);
    int32_t c = (L > 0 && utf8_is_cont(static_cast<uint8_t>(p[0]))) ? 1 : 0;
    for (uint32_t k = 0; k < L; ++k) {
        if ((static_cast<unsigned char>(p[k]) & 0xC0u) != 0x80u) ++c;
    }
    assert(c >= 0 && static_cast<uint32_t>(c) <= L);
    return c;
}

BOLT_FORCE_INLINE void utf8_char_length(
        const StringView* BOLT_RESTRICT in, int64_t n,
        int32_t*          BOLT_RESTRICT out,
        const char* spilled_base = nullptr) noexcept {
    assert(in  != nullptr || n == 0);
    assert(out != nullptr || n == 0);
    for (int64_t i = 0; i < n; ++i) {
        const char* p = sv_bytes(in[i], spilled_base);
        out[i] = utf8_count_codepoints(p, in[i].length);
    }
}

// ===========================================================================
// 9. POSITION — 1-based CHARACTER index of needle within each haystack; 0
//    if missing (utf8_char_position).
// ===========================================================================
BOLT_FORCE_INLINE int32_t utf8_char_position(
        const char* BOLT_RESTRICT hay, uint32_t hlen,
        const char* BOLT_RESTRICT needle, uint32_t nlen) noexcept {
    assert(hay != nullptr || hlen == 0);
    assert(needle != nullptr || nlen == 0);
    const int32_t at = bytes_find(hay, hlen, needle, nlen);
    if (at < 0) return 0;
    return utf8_count_codepoints(hay, static_cast<uint32_t>(at)) + 1;
}

BOLT_FORCE_INLINE void utf8_position(
        const StringView* BOLT_RESTRICT haystack, int64_t n,
        StringView        needle,
        int32_t*          BOLT_RESTRICT out_pos,
        const char* spilled_base_h = nullptr,
        const char* spilled_base_n = nullptr) noexcept {
    assert(haystack != nullptr || n == 0);
    assert(out_pos  != nullptr || n == 0);
    const char* nb = sv_bytes(needle, spilled_base_n);
    const uint32_t nlen = needle.length;
    for (int64_t i = 0; i < n; ++i) {
        const char* hb = sv_bytes(haystack[i], spilled_base_h);
        out_pos[i] = utf8_char_position(hb, haystack[i].length, nb, nlen);
    }
}

// ===========================================================================
// 10. CONCAT (binary).  Output bytes materialized into the arena.
// ===========================================================================
BOLT_FORCE_INLINE void utf8_concat(
        const StringView* BOLT_RESTRICT a,
        const StringView* BOLT_RESTRICT b,
        int64_t n,
        StringView*       BOLT_RESTRICT out,
        Arena* arena, const char* arena_anchor,
        const char* spilled_base_a = nullptr,
        const char* spilled_base_b = nullptr) noexcept {
    assert(a != nullptr || n == 0);
    assert(b != nullptr || n == 0);
    assert(out != nullptr || n == 0);
    assert(arena != nullptr);
    assert(arena_anchor != nullptr);
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t la = a[i].length;
        const uint32_t lb = b[i].length;
        const uint32_t L  = la + lb;
        const char* pa = sv_bytes(a[i], spilled_base_a);
        const char* pb = sv_bytes(b[i], spilled_base_b);
        if (L <= 12u) {
            char buf[12];
            if (la > 0) memcpy(buf, pa, la);
            if (lb > 0) memcpy(buf + la, pb, lb);
            out[i] = sv_make_inline(buf, L);
        } else {
            char* dst = static_cast<char*>(arena->allocate(L, 1));
            assert(dst != nullptr);
            if (la > 0) memcpy(dst, pa, la);
            if (lb > 0) memcpy(dst + la, pb, lb);
            StringView r;
            memset(&r, 0, sizeof(r));
            r.length = L;
            memcpy(r.prefix, dst, 4);
            r.ref.buf_idx = 0;
            r.ref.offset  = static_cast<uint32_t>(dst - arena_anchor);
            out[i] = r;
        }
    }
}

// ===========================================================================
// 11. REPLACE — every occurrence of `from` with `to`.  Allocates output into
//     arena.  If `from` is empty, the input is passed through unchanged.
// ===========================================================================
BOLT_FORCE_INLINE void utf8_replace(
        const StringView* BOLT_RESTRICT data, int64_t n,
        StringView from, StringView to,
        StringView*       BOLT_RESTRICT out,
        Arena* arena, const char* arena_anchor,
        const char* spilled_base_data = nullptr,
        const char* spilled_base_from = nullptr,
        const char* spilled_base_to   = nullptr) noexcept {
    assert(data != nullptr || n == 0);
    assert(out  != nullptr || n == 0);
    assert(arena != nullptr);
    assert(arena_anchor != nullptr);
    const char* fb = sv_bytes(from, spilled_base_from);
    const char* tb = sv_bytes(to,   spilled_base_to);
    const uint32_t flen = from.length;
    const uint32_t tlen = to.length;
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t L = data[i].length;
        const char* p = sv_bytes(data[i], spilled_base_data);
        if (flen == 0 || L < flen) {
            out[i] = sv_make(p, L, arena, arena_anchor);
            continue;
        }
        // Worst-case output size: every byte is a match start.
        // upper_bound = L * tlen / flen + tlen.  Use 2-pass to keep it tight:
        // pass 1 — count matches, pass 2 — write.
        uint32_t matches = 0;
        uint32_t k = 0;
        while (k + flen <= L) {
            if (p[k] == fb[0] && memcmp(p + k, fb, flen) == 0) {
                ++matches; k += flen;
            } else { ++k; }
        }
        if (matches == 0) {
            out[i] = sv_make(p, L, arena, arena_anchor);
            continue;
        }
        const uint64_t outL64 = static_cast<uint64_t>(L)
                              + static_cast<uint64_t>(matches)
                              * (static_cast<int64_t>(tlen) - static_cast<int64_t>(flen));
        const uint32_t outL = static_cast<uint32_t>(outL64);
        if (outL <= 12u) {
            char buf[12];
            uint32_t r = 0, w = 0;
            while (r < L) {
                if (r + flen <= L && p[r] == fb[0] &&
                    memcmp(p + r, fb, flen) == 0) {
                    if (tlen > 0) memcpy(buf + w, tb, tlen);
                    w += tlen; r += flen;
                } else { buf[w++] = p[r++]; }
            }
            out[i] = sv_make_inline(buf, outL);
        } else {
            char* dst = static_cast<char*>(arena->allocate(outL, 1));
            assert(dst != nullptr);
            uint32_t r = 0, w = 0;
            while (r < L) {
                if (r + flen <= L && p[r] == fb[0] &&
                    memcmp(p + r, fb, flen) == 0) {
                    if (tlen > 0) memcpy(dst + w, tb, tlen);
                    w += tlen; r += flen;
                } else { dst[w++] = p[r++]; }
            }
            StringView rv;
            memset(&rv, 0, sizeof(rv));
            rv.length = outL;
            memcpy(rv.prefix, dst, 4);
            rv.ref.buf_idx = 0;
            rv.ref.offset  = static_cast<uint32_t>(dst - arena_anchor);
            out[i] = rv;
        }
    }
}

} // namespace utf8
} // namespace kernels
} // namespace bolt
