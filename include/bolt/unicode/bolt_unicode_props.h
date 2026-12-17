// bolt_unicode_props.h — per-code-point property lookups over the generated
// Unicode 16.0.0 tables (G2CHK-1350; contract §4).
//
// Every accessor covers all 17 planes. The precondition cp <= kLastCodePoint
// is asserted; a release build clamps out-of-range input to the default
// record (unassigned, gc Cn, script Unknown, no decomposition, scx {Unknown}).
// Case accessors map out-of-range input to U+FFFD (never an invalid scalar);
// compose_pair returns kNoComposite. Lookups are two loads into 256-cp-block
// two-stage tables plus one record load.
//
// Array parameters are spelled `uint32_t* out` with the documented minimum
// length (MSVC/Clang array-parameter warnings).
//
// RULES: No exceptions, no heap, all fns noexcept, bounded loops.
// Layering: includes only bolt/bolt_*.h leaf headers and bolt/unicode/*.

#pragma once

#include <cassert>
#include <cstdint>

#include "bolt/bolt_port.h"
#include "bolt/unicode/bolt_unicode_data.h"
#include "bolt/unicode/bolt_unicode_limits.h"

namespace bolt::unicode {

namespace detail {

BOLT_FORCE_INLINE uint32_t stage_index(const uint16_t* BOLT_RESTRICT stage1,
                                       const uint16_t (*const* BOLT_RESTRICT stage2)[256],
                                       uint32_t cp) noexcept {
    assert(cp <= kLastCodePoint);
    assert(stage1 != nullptr && stage2 != nullptr);
    const uint32_t blk = stage1[cp >> kStage1Shift];
    return stage2[blk >> kStage2PartShift][blk & kStage2PartMask][cp & 0xFFu];
}

// Out-of-range input: asserted in debug; index 0 (default / identity) in release.
BOLT_FORCE_INLINE uint32_t prop_index(uint32_t cp) noexcept {
    assert(cp <= kLastCodePoint);
    if (cp > kLastCodePoint) return 0;
    const uint32_t i = stage_index(kPropStage1, kPropStage2, cp);
    assert(i < kPropRecordCount);
    return i;
}

BOLT_FORCE_INLINE const CaseRec& case_rec(uint32_t cp) noexcept {
    assert(cp <= kLastCodePoint);
    const uint32_t i = cp > kLastCodePoint ? 0 : stage_index(kCaseStage1, kCaseStage2, cp);
    assert(i < kCaseRecordCount);
    return kCaseRecords[i];
}

BOLT_FORCE_INLINE const DecompRec& decomp_rec(uint32_t cp) noexcept {
    assert(cp <= kLastCodePoint);
    const uint32_t i = cp > kLastCodePoint ? 0 : stage_index(kDecompStage1, kDecompStage2, cp);
    assert(i < kDecompRecordCount);
    return kDecompRecords[i];
}

// cp + delta; U+FFFD when cp is out of range (release clamp, contract §4).
BOLT_FORCE_INLINE uint32_t apply_delta(uint32_t cp, int32_t delta) noexcept {
    if (cp > kLastCodePoint) return kReplacementChar;
    const uint32_t out = static_cast<uint32_t>(static_cast<int64_t>(cp) + delta);
    assert(out <= kLastCodePoint);
    return out;
}

// Copies a kCasePool entry (len, cps...) to out; returns len.
BOLT_FORCE_INLINE uint32_t case_pool_copy(uint32_t off, uint32_t* BOLT_RESTRICT out) noexcept {
    assert(off > 0 && off < kCasePoolSize);
    const uint32_t n = kCasePool[off];
    assert(n >= 1 && n <= kCaseFullCp && off + n < kCasePoolSize);
    for (uint32_t i = 0; i < n; ++i) out[i] = kCasePool[off + 1 + i];   // bounded: n <= kCaseFullCp
    return n;
}

// Hangul syllable constants (Unicode ch. 3 §3.12).
inline constexpr uint32_t kHangulSBase = 0xAC00, kHangulLBase = 0x1100, kHangulVBase = 0x1161,
                          kHangulTBase = 0x11A7;
inline constexpr uint32_t kHangulLCount = 19, kHangulVCount = 21, kHangulTCount = 28;
inline constexpr uint32_t kHangulNCount = kHangulVCount * kHangulTCount;
inline constexpr uint32_t kHangulSCount = kHangulLCount * kHangulNCount;

}  // namespace detail

BOLT_FORCE_INLINE const CharProps& props(uint32_t cp) noexcept {
    return kPropRecords[detail::prop_index(cp)];
}

BOLT_FORCE_INLINE GeneralCategory general_category(uint32_t cp) noexcept {
    const uint32_t g = props(cp).gc_flags & 0x1Fu;
    assert(g < kGeneralCategoryCount);
    return static_cast<GeneralCategory>(g);
}

BOLT_FORCE_INLINE bool gc_in(uint32_t cp, GcMask m) noexcept {
    return (gc_bit(general_category(cp)) & m) != 0;
}

BOLT_FORCE_INLINE Script script(uint32_t cp) noexcept {
    const uint32_t s = props(cp).script;
    assert(s < kScriptCount);
    return static_cast<Script>(s);
}

// PropertyValueAliases long name ("Latin") and ISO 15924 code ("Latn").
BOLT_FORCE_INLINE const char* script_name(Script s) noexcept {
    assert(static_cast<uint32_t>(s) < kScriptCount);
    return kScriptNames[static_cast<uint32_t>(s)];
}
BOLT_FORCE_INLINE const char* script_code(Script s) noexcept {
    assert(static_cast<uint32_t>(s) < kScriptCount);
    return kScriptCodes[static_cast<uint32_t>(s)];
}

// Script_Extensions of cp in Script order; {script(cp)} when the file lists none.
// cap >= kScriptExtCap is asserted; a release build never writes more than cap
// entries (the list is truncated). Returns the count written (>= 1 when cap >= 1).
BOLT_FORCE_INLINE uint32_t script_extensions(uint32_t cp, Script* BOLT_RESTRICT out, uint32_t cap) noexcept {
    assert(out != nullptr && cap >= kScriptExtCap);
    assert(cp <= kLastCodePoint);
    uint32_t lo = 0, hi = kScxRangeCount;
    for (uint32_t it = 0; it < 32 && lo < hi; ++it) {   // bounded: binary search, log2(kScxRangeCount) < 32
        const uint32_t mid = lo + (hi - lo) / 2;
        if (kScxRanges[mid].hi < cp) lo = mid + 1;
        else hi = mid;
    }
    if (lo < kScxRangeCount && kScxRanges[lo].lo <= cp && cp <= kScxRanges[lo].hi) {
        const ScxRange& r = kScxRanges[lo];
        assert(r.len >= 1 && r.len <= kScriptExtCap && r.len <= cap);
        const uint32_t n = r.len < cap ? r.len : cap;
        for (uint32_t i = 0; i < n; ++i) out[i] = static_cast<Script>(kScxPool[r.off + i]);  // bounded: n <= kScriptExtCap
        return n;
    }
    if (cap == 0) return 0;
    out[0] = script(cp);
    return 1;
}

BOLT_FORCE_INLINE uint8_t combining_class(uint32_t cp) noexcept { return props(cp).ccc; }

BOLT_FORCE_INLINE GraphemeBreak grapheme_break(uint32_t cp) noexcept {
    const uint32_t v = props(cp).gcb_incb & 0x0Fu;
    assert(v < kGraphemeBreakCount);
    return static_cast<GraphemeBreak>(v);
}

BOLT_FORCE_INLINE IndicConjunctBreak indic_conjunct_break(uint32_t cp) noexcept {
    return static_cast<IndicConjunctBreak>((props(cp).gcb_incb >> 4) & 0x03u);
}

BOLT_FORCE_INLINE WordBreak word_break(uint32_t cp) noexcept {
    const uint32_t v = props(cp).wb;
    assert(v < kWordBreakCount);
    return static_cast<WordBreak>(v);
}

BOLT_FORCE_INLINE SentenceBreak sentence_break(uint32_t cp) noexcept {
    const uint32_t v = props(cp).sb_eaw & 0x0Fu;
    assert(v < kSentenceBreakCount);
    return static_cast<SentenceBreak>(v);
}

BOLT_FORCE_INLINE EastAsianWidth east_asian_width(uint32_t cp) noexcept {
    const uint32_t v = (props(cp).sb_eaw >> 4) & 0x07u;
    assert(v < kEastAsianWidthCount);
    return static_cast<EastAsianWidth>(v);
}

BOLT_FORCE_INLINE bool has(uint32_t cp, BinProp p) noexcept {
    assert(static_cast<uint32_t>(p) < kBinPropCount);
    return ((props(cp).bin >> static_cast<uint32_t>(p)) & 1u) != 0;
}

BOLT_FORCE_INLINE QcValue nfc_qc(uint32_t cp) noexcept { return static_cast<QcValue>(props(cp).qc & 3u); }
BOLT_FORCE_INLINE QcValue nfd_qc(uint32_t cp) noexcept { return static_cast<QcValue>((props(cp).qc >> 2) & 3u); }
BOLT_FORCE_INLINE QcValue nfkc_qc(uint32_t cp) noexcept { return static_cast<QcValue>((props(cp).qc >> 4) & 3u); }
BOLT_FORCE_INLINE QcValue nfkd_qc(uint32_t cp) noexcept { return static_cast<QcValue>(props(cp).qc >> 6); }

// Number of ccc != 0 code points at the start / end of cp's full NFKD
// decomposition (1/1 for an undecomposed non-starter, 0/0 for a starter).
BOLT_FORCE_INLINE uint32_t nfkd_leading_nonstarters(uint32_t cp) noexcept {
    return (props(cp).digit_ns >> 4) & 3u;
}
BOLT_FORCE_INLINE uint32_t nfkd_trailing_nonstarters(uint32_t cp) noexcept {
    return props(cp).digit_ns >> 6;
}

// Segment-start bit for caseless_equal_nf (contract §8): every stage of the
// D145 and D146 pipelines applied to cp alone starts with a ccc 0 code point.
BOLT_FORCE_INLINE bool caseless_boundary(uint32_t cp) noexcept {
    return (props(cp).gc_flags & 0x80u) != 0;
}

// UnicodeData field 6 (Numeric_Type=Decimal value), -1 if none.
BOLT_FORCE_INLINE int32_t decimal_digit_value(uint32_t cp) noexcept {
    const uint32_t d = props(cp).digit_ns & 0x0Fu;
    assert(d <= 9 || d == 0x0F);
    return d == 0x0Fu ? -1 : static_cast<int32_t>(d);
}

// ---- case: simple (1:1) mappings ----
BOLT_FORCE_INLINE uint32_t simple_upper(uint32_t cp) noexcept { return detail::apply_delta(cp, detail::case_rec(cp).d_upper); }
BOLT_FORCE_INLINE uint32_t simple_lower(uint32_t cp) noexcept { return detail::apply_delta(cp, detail::case_rec(cp).d_lower); }
BOLT_FORCE_INLINE uint32_t simple_title(uint32_t cp) noexcept { return detail::apply_delta(cp, detail::case_rec(cp).d_title); }
BOLT_FORCE_INLINE uint32_t simple_fold(uint32_t cp) noexcept {      // CaseFolding C+S
    return detail::apply_delta(cp, detail::case_rec(cp).d_fold_simple);
}

// ---- case: full mappings (out has room for kCaseFullCp; returns count >= 1) ----
// Unconditional SpecialCasing entries only; U+03A3 -> U+03C3 (Final_Sigma is G2CHK-1361's).
BOLT_FORCE_INLINE uint32_t full_upper(uint32_t cp, uint32_t* BOLT_RESTRICT out) noexcept {
    assert(out != nullptr);
    const CaseRec& r = detail::case_rec(cp);
    if (r.full_upper != 0) return detail::case_pool_copy(r.full_upper, out);
    out[0] = detail::apply_delta(cp, r.d_upper);
    return 1;
}
BOLT_FORCE_INLINE uint32_t full_lower(uint32_t cp, uint32_t* BOLT_RESTRICT out) noexcept {
    assert(out != nullptr);
    const CaseRec& r = detail::case_rec(cp);
    if (r.full_lower != 0) return detail::case_pool_copy(r.full_lower, out);
    out[0] = detail::apply_delta(cp, r.d_lower);
    return 1;
}
BOLT_FORCE_INLINE uint32_t full_title(uint32_t cp, uint32_t* BOLT_RESTRICT out) noexcept {
    assert(out != nullptr);
    const CaseRec& r = detail::case_rec(cp);
    if (r.full_title != 0) return detail::case_pool_copy(r.full_title, out);
    out[0] = detail::apply_delta(cp, r.d_title);
    return 1;
}
// CaseFolding C+F.
BOLT_FORCE_INLINE uint32_t full_fold(uint32_t cp, uint32_t* BOLT_RESTRICT out) noexcept {
    assert(out != nullptr);
    const CaseRec& r = detail::case_rec(cp);
    if (r.full_fold != 0) return detail::case_pool_copy(r.full_fold, out);
    out[0] = detail::apply_delta(cp, r.d_fold_simple);
    return 1;
}

// Turkic (status T) entries replace only U+0049 and U+0130; everything else
// follows the simple (C+S) or full (C+F) folding.
BOLT_FORCE_INLINE uint32_t fold_turkic_simple(uint32_t cp) noexcept {
    assert(kFoldTurkicCount == 2);
    for (uint32_t i = 0; i < kFoldTurkicCount; ++i) {   // bounded: 2 entries
        if (kFoldTurkic[i].cp == cp) return kFoldTurkic[i].fold;
    }
    return simple_fold(cp);
}
BOLT_FORCE_INLINE uint32_t fold_turkic_full(uint32_t cp, uint32_t* BOLT_RESTRICT out) noexcept {
    assert(out != nullptr);
    for (uint32_t i = 0; i < kFoldTurkicCount; ++i) {   // bounded: 2 entries
        if (kFoldTurkic[i].cp == cp) {
            out[0] = kFoldTurkic[i].fold;
            return 1;
        }
    }
    return full_fold(cp, out);
}

// True when cp's full upper or lower mapping (unconditional SpecialCasing) differs from
// its simple mapping, or cp is U+03A3 (Final_Sigma makes its lower case context-dependent).
// Title case and folding are not considered (contract §9, G2CHK-1362). Exactly
// kSpecialCasingCount scalar values qualify; out-of-range input is false.
static_assert(kSpecialCasingCount > 0, "has_special_casing: UCD 16.0.0 has unconditional SpecialCasing entries");

BOLT_FORCE_INLINE bool has_special_casing(uint32_t cp) noexcept {
    assert(cp <= kLastCodePoint);
    if (cp > kLastCodePoint) return false;
    const CaseRec& r = detail::case_rec(cp);
    const bool special = r.full_upper != 0 || r.full_lower != 0 || cp == 0x03A3u;
    // U+00DF is the lowest code point with an unconditional SpecialCasing entry, so ASCII
    // fast paths (utf8_case_map) may skip this lookup.
    assert(!special || cp >= 0x00DFu);
    return special;
}

// ---- normalisation data ----

// Full (recursive) canonical or compatibility decomposition of cp into out
// (room for kNfDecompCp). Returns 0 when cp has no decomposition of that kind
// (it maps to itself). Hangul syllables are decomposed algorithmically.
// Not canonically reordered: normalisation (G2CHK-1360) reorders.
BOLT_FORCE_INLINE uint32_t decompose(uint32_t cp, bool compat, uint32_t* BOLT_RESTRICT out) noexcept {
    assert(out != nullptr);
    assert(cp <= kLastCodePoint);
    using namespace detail;
    if (cp - kHangulSBase < kHangulSCount) {
        const uint32_t s = cp - kHangulSBase;
        out[0] = kHangulLBase + s / kHangulNCount;
        out[1] = kHangulVBase + (s % kHangulNCount) / kHangulTCount;
        const uint32_t t = s % kHangulTCount;
        if (t == 0) return 2;
        out[2] = kHangulTBase + t;
        return 3;
    }
    const DecompRec& r = decomp_rec(cp);
    const uint32_t off = compat ? r.compat_off : r.canon_off;
    const uint32_t n = compat ? r.compat_len : r.canon_len;
    assert(n <= kNfDecompCp && off + n <= kDecompPoolSize);
    for (uint32_t i = 0; i < n; ++i) out[i] = kDecompPool[off + i];   // bounded: n <= kNfDecompCp
    return n;
}

// Primary composite of the canonical pair (a, b), or kNoComposite.
// Hangul LV / LVT are composed algorithmically.
BOLT_FORCE_INLINE uint32_t compose_pair(uint32_t a, uint32_t b) noexcept {
    assert(a <= kLastCodePoint && b <= kLastCodePoint);
    if ((a | b) > kLastCodePoint) return kNoComposite;   // release clamp: the 21-bit key would alias
    using namespace detail;
    if (a - kHangulLBase < kHangulLCount && b - kHangulVBase < kHangulVCount) {
        return kHangulSBase + ((a - kHangulLBase) * kHangulVCount + (b - kHangulVBase)) * kHangulTCount;
    }
    if (a - kHangulSBase < kHangulSCount && (a - kHangulSBase) % kHangulTCount == 0 &&
        b - kHangulTBase - 1 < kHangulTCount - 1) {
        return a + (b - kHangulTBase);
    }
    const uint64_t key = (static_cast<uint64_t>(a) << 21) | b;
    uint32_t lo = 0, hi = kCompCount;
    for (uint32_t it = 0; it < 32 && lo < hi; ++it) {   // bounded: binary search, log2(kCompCount) < 32
        const uint32_t mid = lo + (hi - lo) / 2;
        if (kCompKeys[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    const uint32_t out = (lo < kCompCount && kCompKeys[lo] == key) ? kCompValues[lo] : kNoComposite;
    assert(out == kNoComposite || out <= kLastCodePoint);
    return out;
}

// ---- toNFKC_Casefold data (G2CHK-1393; bolt_unicode_normalize.h nfkc_casefold) ----

namespace detail {

inline constexpr uint8_t kNfkcCfMapped = 1u;    // E(x) in kNfkcCfPool (length 0 = removed)
inline constexpr uint8_t kNfkcCfRestart = 2u;   // input may be cut before this code point
inline constexpr uint8_t kNfkcCfAllNs = 64u;    // E(x) non-empty and all non-starters

BOLT_FORCE_INLINE const NfkcCfRec& nfkc_cf_rec(uint32_t cp) noexcept {
    assert(cp <= kLastCodePoint);
    const uint32_t i = cp > kLastCodePoint ? 0 : stage_index(kNfkcCfStage1, kNfkcCfStage2, cp);
    assert(i < kNfkcCfRecordCount);
    return kNfkcCfRecords[i];
}
BOLT_FORCE_INLINE uint32_t nfkc_cf_lead_ns(const NfkcCfRec& r) noexcept { return (r.flags >> 2) & 3u; }
BOLT_FORCE_INLINE uint32_t nfkc_cf_trail_ns(const NfkcCfRec& r) noexcept { return (r.flags >> 4) & 3u; }

}  // namespace detail

// True iff toNFKC_Casefold of a string may be computed as the concatenation of
// toNFKC_Casefold of the part before cp and of the part from cp on, for every
// prefix: cp's canonical decomposition starts with a starter, NFKC_CF does not
// remove that starter or map it to a non-starter, the result composes with
// nothing before it, and cp is not counted as a non-starter by either
// stream-safe step. ASCII and U+FFFD are restart points; marks, ZWJ, the soft
// hyphen and Hangul V/T jamo are not.
BOLT_FORCE_INLINE bool nfkc_cf_restart(uint32_t cp) noexcept {
    assert(cp <= kLastCodePoint);
    return (detail::nfkc_cf_rec(cp).flags & detail::kNfkcCfRestart) != 0;
}

// True iff toNFKC_Casefold maps cp to nothing: the Default_Ignorable_Code_Point
// characters (U+00AD soft hyphen, U+200B..U+200F, U+2060.., U+FE00..U+FE0F,
// U+FEFF, ...). Word rule 2 drops them before segmentation, so a consumer that
// compares source text "as rule 2 sees it" skips them (bolt_text_word_search.h).
BOLT_FORCE_INLINE bool nfkc_cf_removes(uint32_t cp) noexcept {
    assert(cp <= kLastCodePoint);
    const NfkcCfRec& r = detail::nfkc_cf_rec(cp);
    return (r.flags & detail::kNfkcCfMapped) != 0 && r.len == 0;
}

}  // namespace bolt::unicode
