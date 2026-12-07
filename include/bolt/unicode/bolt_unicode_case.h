// bolt_unicode_case.h — full and simple case mapping, case folding and
// default caseless matching over UCD 16.0.0 (G2CHK-1361; contract §8).
//
// Slice 1 (this file): to_upper, to_lower, case_fold, caseless_equal (D144).
// to_title (D139, needs UAX #29 words from G2CHK-1359) and caseless_equal_nf
// (D145/D146, needs NFD/NFKD from G2CHK-1360) land as their own slices once
// those tickets are on main (contract §8, delivery order).
//
// Semantics:
// - Locale-independent: the language-conditional SpecialCasing entries
//   (lt, tr, az) are never applied. Unconditional SpecialCasing entries apply
//   under CaseMapping::kFull ("ß" upper is "SS"); kSimple uses the 1:1
//   UnicodeData mappings and never changes the code-point count.
// - Final_Sigma (ch. 3 Table 3-17) applies under to_lower(kFull) only: U+03A3
//   maps to U+03C2 when preceded by a Cased character followed by zero or
//   more Case_Ignorable characters, and not followed by zero or more
//   Case_Ignorable characters followed by a Cased character. The context is
//   the whole input string, not a word. kSimple never applies it.
//   The regex is read literally: a code point that is both Cased and
//   Case_Ignorable (U+0345, U+02B0 and other Lm/Mn with Other_Lowercase)
//   counts as Cased on both sides, as in Java. ICU and CPython skip it as
//   ignorable first, so "a\u03A3\u0345" lowers to "a\u03C3\u0345" here and
//   to "a\u03C2\u0345" there (pinned by the FinalSigma tests).
// - case_fold: kSimple is CaseFolding C+S, kFull is C+F. turkic = true
//   replaces only the two T entries (U+0049 -> U+0131, U+0130 -> U+0069).
// - Invalid UTF-8: each maximal subpart IS U+FFFD for context (not Cased, not
//   Case_Ignorable). InvalidUtf8 chooses the output: kReplace writes EF BF BD,
//   kCopy copies the subpart bytes, kReject returns kUnicodeInvalid.
//
// Output convention (contract §5): returns bytes written (>= 0), or
// kUnicodeOverflow when cap is too small (nothing is written past cap; dst
// contents are then unspecified), or kUnicodeInvalid. dst == nullptr with
// cap == 0 measures the exact size. cap >= case_bound(len) never overflows;
// cap is a uint32_t, so that guarantee is only reachable while
// case_bound_fits(len) (len <= UINT32_MAX / kCaseExpansion, ~1.43 GB).
// Above that, measure first or split the input at a code-point boundary;
// never narrow case_bound(len) to uint32_t. src and dst must not overlap.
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

enum class CaseMapping : uint8_t { kFull, kSimple };
enum class CaseFolding : uint8_t { kSimple /* C+S */, kFull /* C+F */ };

// Proven worst-case output bytes of any case op on len input bytes
// (kWorstCaseExpansion <= kCaseExpansion is generator-proven, counting an
// invalid byte as 3 output bytes under kReplace).
BOLT_FORCE_INLINE uint64_t case_bound(uint32_t len) noexcept {
    static_assert(kWorstCaseExpansion <= kCaseExpansion, "case_bound covers every mapping");
    const uint64_t b = static_cast<uint64_t>(len) * kCaseExpansion;
    assert(b >= len);
    return b;
}

// True when case_bound(len) fits a uint32_t cap, i.e. one call with
// cap = uint32_t(case_bound(len)) can never return kUnicodeOverflow.
BOLT_FORCE_INLINE constexpr bool case_bound_fits(uint32_t len) noexcept {
    return static_cast<uint64_t>(len) * kCaseExpansion <= UINT32_MAX;
}

int64_t to_upper(const char* BOLT_RESTRICT s, uint32_t len, char* BOLT_RESTRICT dst, uint32_t cap,
                 CaseMapping m = CaseMapping::kFull, InvalidUtf8 inv = InvalidUtf8::kReplace) noexcept;

int64_t to_lower(const char* BOLT_RESTRICT s, uint32_t len, char* BOLT_RESTRICT dst, uint32_t cap,
                 CaseMapping m = CaseMapping::kFull, InvalidUtf8 inv = InvalidUtf8::kReplace) noexcept;

int64_t case_fold(const char* BOLT_RESTRICT s, uint32_t len, char* BOLT_RESTRICT dst, uint32_t cap,
                  CaseFolding f = CaseFolding::kFull, bool turkic = false,
                  InvalidUtf8 inv = InvalidUtf8::kReplace) noexcept;

// D144 default caseless match: toCasefold(a) == toCasefold(b), where
// toCasefold is full C+F folding without the T entries. Streams both sides
// code point by code point (at most kCaseFullCp pending per side), no
// scratch. Invalid subparts compare as U+FFFD, so "\x80" equals "\xFF".
bool caseless_equal(const char* BOLT_RESTRICT a, uint32_t alen,
                    const char* BOLT_RESTRICT b, uint32_t blen) noexcept;

}  // namespace bolt::unicode
