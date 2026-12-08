// bolt_unicode_normalize.h — UAX #15 normalisation: NFC, NFD, NFKC, NFKD
// (G2CHK-1360; contract docs/research/unicode-core-contract.md §7).
//
// Normalises UTF-8 into a caller buffer over the generated Unicode 16.0.0
// tables (bolt_unicode_props.h: decompose, compose_pair, combining_class, the
// per-form quick-check values and the NFKD leading/trailing non-starter
// counts). Working state is one fixed canonical-ordering buffer of
// kNfReorderCp code points on the stack; no heap.
//
// Stream-Safe Text Process (UAX #15 §13), normative for all four forms and
// counted in NFKD terms: before a code point C whose NFKD consists only of
// non-starters, a CGJ (U+034F) is inserted when the run of non-starters would
// exceed kNfStreamSafeRun (30). NfOverlong::kStreamSafe normalises that
// stream-safe text; NfOverlong::kReject returns kUnicodeInvalid exactly when
// a CGJ would be inserted. Every NormalizationTest.txt line is stream-safe.
//
// Invalid UTF-8 (contract §5): each maximal subpart is U+FFFD for context: a
// starter with ccc 0 that composes with nothing and blocks composition across
// it. InvalidUtf8 picks the output: EF BF BD (kReplace), the original bytes
// (kCopy) or kUnicodeInvalid (kReject).
//
// Output convention (contract §5): nf_normalize returns bytes written (>= 0),
// kUnicodeOverflow or kUnicodeInvalid. dst == nullptr with cap == 0 measures
// the exact size. Writing into cap >= nf_bound(f, len) never overflows. On an
// error, dst contents are unspecified and nothing is written past cap. src
// and dst must not overlap.
//
// Fast paths: all-ASCII input is copied with memcpy. Otherwise a quick-check
// scan finds the first code point whose QC is not Yes (or that breaks
// canonical order, is invalid, or would need a CGJ); the prefix up to the last
// earlier code point with ccc 0 and QC Yes (the restart point) is copied
// verbatim and the slow path starts there. The slow path goes back to the
// scan at the next such code point past the stop, so one decomposed character
// costs slow-path work only around itself, not for the rest of the input
// (with a backoff when resumptions keep gaining little, as in dense NFD text).
// nf_is_normalized compares in the same way.
//
// Quick check and the stream-safe form: nf_quick_check answers relative to
// nf_normalize, so Yes always means nf_normalize(x) == x. Input that the
// stream-safe process would change (a non-starter run over 30) is No, and
// nf_is_normalized is false for it, although strict UAX #15 would call some
// such strings normalised.
//
// RULES: No exceptions, no heap, all fns noexcept, bounded loops.
// Layering: includes only bolt/bolt_*.h leaf headers and bolt/unicode/*.

#pragma once

#include <cassert>
#include <cstdint>

#include "bolt/bolt_port.h"
#include "bolt/unicode/bolt_unicode_data.h"
#include "bolt/unicode/bolt_unicode_limits.h"
#include "bolt/unicode/bolt_unicode_props.h"
#include "bolt/unicode/bolt_unicode_utf8.h"

namespace bolt::unicode {

enum class NormForm : uint8_t { kNFC, kNFD, kNFKC, kNFKD };

// What to do with a non-starter run longer than kNfStreamSafeRun.
enum class NfOverlong : uint8_t {
    kStreamSafe,   // insert U+034F CGJ (UAX #15 §13), then normalise
    kReject,       // return kUnicodeInvalid when a CGJ would be inserted
};

// U+034F COMBINING GRAPHEME JOINER, the stream-safe separator (a starter, ccc 0).
inline constexpr uint32_t kCgj = 0x034F;

// UAX #15 quick check: Yes, No or Maybe. Invalid UTF-8 -> No. A non-starter
// run the stream-safe process would split -> No (see the header comment).
QcValue nf_quick_check(NormForm f, const char* BOLT_RESTRICT s, uint32_t len) noexcept;

// True iff nf_normalize(f, s) == s. Resolves Maybe by normalising and
// comparing against s as the output is produced (no scratch). Invalid UTF-8 -> false.
bool nf_is_normalized(NormForm f, const char* BOLT_RESTRICT s, uint32_t len) noexcept;

// Proven worst-case output bytes for len input bytes:
//   len * E + 2 * (len / kNfStreamSafeRun + 1)
// E = kNfExpansionCanon (NFC/NFD) or kNfExpansionCompat (NFKC/NFKD), proven by
// tools/gen_unicode.py over every code point (an invalid byte counts as the 3
// bytes of EF BF BD); the second term is the CGJ allowance (contract §7).
BOLT_FORCE_INLINE uint64_t nf_bound(NormForm f, uint32_t len) noexcept {
    const bool compat = f == NormForm::kNFKC || f == NormForm::kNFKD;
    const uint64_t e = compat ? kNfExpansionCompat : kNfExpansionCanon;
    return uint64_t(len) * e + 2u * (uint64_t(len / kNfStreamSafeRun) + 1u);
}

// Normalises s[0..len) to form f into dst[0..cap). See the header comment.
int64_t nf_normalize(NormForm f, const char* BOLT_RESTRICT s, uint32_t len, char* BOLT_RESTRICT dst,
                     uint32_t cap, InvalidUtf8 inv = InvalidUtf8::kReplace,
                     NfOverlong ol = NfOverlong::kStreamSafe) noexcept;

// ---------------------------------------------------------------------------
// toNFKC_Casefold (G2CHK-1393; UAX #44 §5.7.5, the NFKC_CF property of
// DerivedNormalizationProps.txt): map each code point of NFD(X) by NFKC_CF,
// then NFC. Removes case, compatibility and Default_Ignorable_Code_Point
// variation ("ﬁ" -> "fi", "Ｆ" -> "f", "²" -> "2", U+00AD -> nothing,
// "İ" -> "i̇"). Two stages over fixed buffers, no heap:
//   A: NFD (canonical decomposition and ordering) of the input;
//   B: each NFD code point x becomes E(x) = NFD(NFKC_CF(x)) (generated
//      kNfkcCfPool), which is canonically ordered and composed (NFC).
// Each stage runs the Stream-Safe Text Process (UAX #15 §13) on its own input:
// stage A in NFKD terms as nf_normalize does, stage B in E terms (a code point
// NFKC_CF removes leaves the count unchanged, so removing a starter between two
// mark runs cannot overrun the buffer). A CGJ stage A inserts is removed by
// NFKC_CF; one stage B inserts stays in the output. So for text with no run of
// more than 30 non-starters the result is exactly toNFKC_Casefold; with one,
// it is toNFKC_Casefold of the stream-safe form, as for nf_normalize.
// Invalid UTF-8 is handled as by nf_normalize (InvalidUtf8). Output convention
// as nf_normalize: bytes written, kUnicodeOverflow or kUnicodeInvalid;
// dst == nullptr with cap == 0 measures. src and dst must not overlap.
// ---------------------------------------------------------------------------

// Proven worst-case output bytes for len input bytes:
//   len * kNfkcCfExpansion + 2 * (len / 16 + 1)
// kNfkcCfExpansion bounds the UTF-8 bytes of E over NFD(c) per byte of c
// (tools/gen_unicode.py proves it over every code point; composition never
// lengthens, also proved there). The second term is the stage B CGJ
// allowance: a CGJ needs more than 26 counted non-starters since the previous
// one, and the generator proves no code point yields more non-starters than
// its UTF-8 length.
constexpr uint64_t nfkc_casefold_bound(uint32_t len) noexcept {
    return uint64_t(len) * kNfkcCfExpansion + 2u * (uint64_t(len / 16u) + 1u);
}

int64_t nfkc_casefold(const char* BOLT_RESTRICT s, uint32_t len, char* BOLT_RESTRICT dst, uint32_t cap,
                      InvalidUtf8 inv = InvalidUtf8::kReplace) noexcept;

// ---------------------------------------------------------------------------
// Code-point-level building blocks shared with caseless_equal_nf (G2CHK-1361,
// contract §8), so the stream-safe step and canonical ordering exist once.
// Internal API: names and signatures may change with the contract.
// ---------------------------------------------------------------------------

namespace detail {

// Decoders for a record the caller already holds (one fetch per code point).
// They mirror the qc / digit_ns layout that bolt_unicode_props.h decodes in
// nf*_qc and nfkd_leading/trailing_nonstarters (G2CHK-1350 owns that header,
// contract §11); UnicodeNormalize.RecordDecodersMatchProps checks that both
// agree on every code point, so a layout change cannot drift silently.
BOLT_FORCE_INLINE QcValue nf_record_qc(const CharProps& p, NormForm f) noexcept {
    assert(static_cast<uint32_t>(f) <= static_cast<uint32_t>(NormForm::kNFKD));
    return static_cast<QcValue>((p.qc >> (2u * static_cast<uint32_t>(f))) & 3u);
}
BOLT_FORCE_INLINE uint32_t nf_record_lead_ns(const CharProps& p) noexcept { return (p.digit_ns >> 4) & 3u; }
BOLT_FORCE_INLINE uint32_t nf_record_trail_ns(const CharProps& p) noexcept {
    return static_cast<uint32_t>(p.digit_ns >> 6);
}

// True iff cp's full NFKD consists only of non-starters (lead == NFKD length).
// One record read: on the generated tables lead != 0 and lead == trail holds
// exactly for these code points (proved over every code point by
// UnicodeNormalize.TablePropertiesBehindTheProofs).
BOLT_FORCE_INLINE bool nfkd_all_nonstarters(const CharProps& p) noexcept {
    const uint32_t lead = nf_record_lead_ns(p);
    return lead != 0 && lead == nf_record_trail_ns(p);
}

// Stream-Safe Text Process (UAX #15 §13), contract §7 pseudo-code, NFKD terms.
// *count is the non-starter run before cp; it is updated for cp. Returns true
// when a CGJ goes before cp (the count then restarts from cp's own leading
// non-starters).
BOLT_FORCE_INLINE bool nf_stream_safe_step(uint32_t cp, uint32_t* BOLT_RESTRICT count) noexcept {
    assert(count != nullptr && *count <= kNfStreamSafeRun);
    assert(cp <= kLastCodePoint);
    const CharProps& p = props(cp);
    if (nfkd_all_nonstarters(p)) {
        const uint32_t lead = nf_record_lead_ns(p);
        const bool cgj = *count + lead > kNfStreamSafeRun;
        if (cgj) *count = 0;
        *count += lead;
        return cgj;
    }
    *count = nf_record_trail_ns(p);
    return false;
}

// Full canonical (compat == false) or compatibility decomposition of
// in[0..n) with canonical ordering (stable by ccc within each non-starter
// run), into out[0..cap). No stream-safe step and no composition: callers
// apply nf_stream_safe_step to their input first, and ordering only sees
// in[0..n), so callers cut segments before a code point whose decomposition
// starts with ccc 0. in[] must be scalar values. Returns the code points
// written, or kUnicodeOverflow (out contents then unspecified, nothing
// written past cap).
int64_t nf_decompose_ordered(bool compat, const uint32_t* BOLT_RESTRICT in, uint32_t n,
                             uint32_t* BOLT_RESTRICT out, uint32_t cap) noexcept;

}  // namespace detail

}  // namespace bolt::unicode
