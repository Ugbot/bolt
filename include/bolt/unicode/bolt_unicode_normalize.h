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
// verbatim and only the tail is normalised.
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

#include <cstdint>

#include "bolt/bolt_port.h"
#include "bolt/unicode/bolt_unicode_data.h"
#include "bolt/unicode/bolt_unicode_limits.h"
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

}  // namespace bolt::unicode
