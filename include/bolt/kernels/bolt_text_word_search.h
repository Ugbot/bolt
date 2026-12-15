// bolt_text_word_search.h — has_word / has_phrase (and their case-insensitive
// forms) under a NAMED word rule (G2CHK-1352, epic G2CHK-1349).
//
// A compiled WordSearchPattern carries the word rule it was compiled under:
//
//   rule 0 "ascii-word-v0"           the legacy search of bolt_text_search.h,
//                                    unchanged (token_compile / token_match_one:
//                                    a word is [A-Za-z0-9_]+, ASCII-only folding,
//                                    a phrase is an exact byte string whose word
//                                    ends sit on word boundaries).
//   rule 2 "uax29-16.0.0-nfkccf-v2"  the Unicode search word rule of
//                                    bolt_text_tokenize.h (NFKC_Casefold, then
//                                    UAX #29 words), THE DEFAULT for new callers.
//
// Rule 1 is not offered here: its identity includes an option tuple (fold,
// norm, strip) that belongs to an index declaration (G2CHK-1354), and a search
// that named only the rule would be ambiguous. word_search_compile refuses it
// by name (kRule).
//
// SEMANTICS UNDER RULE 2. Rule 2's identity is "compatibility variants match
// and default-ignorables vanish" (G2CHK-1393), and the search keeps it for
// words AND for the text between them: everything is compared in the MAPPED
// value M = toNFKC_Casefold(text) (as the tokenizer maps it, unit by unit;
// token_mapped). M is the concatenation of the units' mappings; it equals
// whole-value toNFKC_Casefold except after a forced unit cut (a run of
// non-starters over kTokenCfUnitBytes source bytes, G2CHK-1393), where it can
// differ (WordSearch.ForcedUnitCutIsUnitByUnit pins one such row). The pattern is mapped (P) and tokenized once, with
// word_search_options(2) (fold kFull, norm none, max_token_bytes
// kWordSearchTokenBytes > kTokenMaxNeedle, so no pattern token is ever cut),
// giving tokens T1..Tk at P[b_j, e_j) and separators g0 = P[0, b_1),
// gj = P[e_j, b_j+1), gk = P[e_k, |P|). A row matches when it has k
// CONSECUTIVE tokens R1..Rk (its own rule-2 tokenization) at M[rb_j, re_j) with
//   - Rj equal to Tj: the folded token bytes are equal (and the row token was
//     not truncated); case-sensitive, ALSO the row token's source bytes equal
//     Tj's source bytes (each narrowed to the code points the token's mapped
//     bytes come from, src_narrow: a separator sharing an NFKC_CF unit with
//     the token, as the space in " \u1161\u11AB" or before U+0345, is not
//     part of it) once the code points rule 2 removes
//     (unicode::nfkc_cf_removes: soft hyphen, ZWSP, ZWJ, variation selectors,
//     ...) are skipped on both sides. So a case-sensitive match is always a
//     case-insensitive match, and which side of a space a removed code point
//     sits on never changes the answer;
//   - M[re_j, rb_j+1) == gj, M before rb_1 ends with g0, M from re_k starts
//     with gk. Separators are compared MAPPED, in both forms: NBSP, U+3000 and
//     the full-width hyphen are ' ', ' ' and '-'; a separator never matches a
//     word character (a mapped gap holds none: anything that maps to one is
//     already a token).
// So:
//   has_word_ci(text, 'kradzież') is true for "... Kradzież mienia ..." and
//     false for "... kradzieży ..." (one token "kradzieży"); "ＫＲＡＤＺＩＥŻ" and
//     "kra<U+00AD>dzież" also match (NFKC_Casefold).
//   has_word(text, 'Kradzież') needs a word spelt "Kradzież" (removed code
//     points aside): an NFD-spelt "Kradzież" (z + U+0307) is not that word.
//   has_phrase_ci(text, 'kradzież w domu') matches "Kradzież w<NBSP>domu";
//     has_phrase_ci(text, 'Łódź-Bałuty') needs the tokens łódź, bałuty with a
//     '-' (or U+FF0D) between them, and has_phrase_ci('IMAGES HM') still
//     misses "images/hm".
// has_word's pattern must map to exactly one token covering all of P
// (kNotOneWord otherwise: "a b", "foo.", "e.g." belong to has_phrase). A
// phrase with no token at all (only separators, e.g. "--") is a substring
// search of P in M. A pattern that maps to nothing is refused (kEmpty).
//
// ASCII INVARIANT. For an all-ASCII row and an all-ASCII pattern, rule 2
// answers exactly as rule 0 does (rule-2 tokens of ASCII text are the
// [A-Za-z0-9_] runs, ASCII-lowered; ASCII maps to itself but for case, and an
// ASCII separator has no case), so that case takes rule 0's SIMD path
// (token_match_one). Every other row is tokenized, except that a
// case-sensitive search first looks for the source bytes of its longest
// pattern word (one with no removed code point): a row without them, and
// without any removed code point, cannot match. Tests:
// WordSearch.AsciiRowsAnswerAsRule0, WordSearch.UnicodeDifferential.
//
// LIMITS (refused by name at compile, never cut): a pattern of at most
// kTokenMaxNeedle bytes, at most kWordSearchMaxTokens tokens and
// kWordSearchMappedBytes bytes of mapped pattern (kMappedTooLong).
//
// RULES: no exceptions, no heap, all fns noexcept, bounded loops; the row
// matcher keeps its TokenCursor, token scratch and one unit's mapping on the
// stack (kWordSearchStackBytes, within kTokenStackScratchBytes).
#pragma once

#include <cassert>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "bolt/bolt_kernel_limits.h"
#include "bolt/bolt_types.h"
#include "bolt/kernels/bolt_text_search.h"
#include "bolt/kernels/bolt_text_tokenize.h"
#include "bolt/kernels/bolt_utf8.h"
#include "bolt/unicode/bolt_unicode.h"

namespace bolt {
namespace kernels {
namespace text {

// max_token_bytes of the search options: above kTokenMaxNeedle, so a pattern
// token (at most kTokenMaxNeedle source bytes, but NFKC_CF can expand it) that
// does not fit is refused rather than cut.
inline constexpr uint32_t kWordSearchTokenBytes = 256;
static_assert(kWordSearchTokenBytes > kTokenMaxNeedle, "an ASCII pattern token is never truncated");
static_assert(kWordSearchMaxTokens <= 128, "the phrase state is two 64-bit words");

// The tokenizer options a search under `rule` (1 or 2) uses.
constexpr TokenizerOptions word_search_options(uint32_t rule) noexcept {
    TokenizerOptions o{};
    o.fold = TokenFold::kFull;
    o.norm = TokenNorm::kNone;
    o.strip_diacritics = 0;
    o.max_token_bytes = kWordSearchTokenBytes;
    o.word_rule = rule;
    return o;
}

inline constexpr uint32_t kWordSearchScratchBytes =
    static_cast<uint32_t>(token_scratch_bound(word_search_options(kWordRuleVersionV2)));
// One NFKC_CF unit's mapping (the walk that re-maps text between tokens).
inline constexpr uint32_t kWordSearchUnitBytes = static_cast<uint32_t>(tokenize_detail::cf_unit_out_bytes());
// A phrase with no word: mapped row bytes searched per window.
inline constexpr uint32_t kWordSearchWindowBytes = 2048;
static_assert(kWordSearchWindowBytes > kWordSearchMappedBytes, "the kept tail of a window is shorter than a window");
inline constexpr uint32_t kWordSearchStackBytes =
    static_cast<uint32_t>(sizeof(TokenCursor)) + kWordSearchScratchBytes + kWordSearchUnitBytes;
static_assert(tokenizer_options_valid(word_search_options(kWordRuleVersionV2), kWordSearchScratchBytes),
              "the search options are valid with their own scratch");
static_assert(kWordSearchStackBytes <= ::bolt::unicode::kTokenStackScratchBytes,
              "cursor + token scratch + unit scratch of the row matcher fit the stack budget");
static_assert(kWordSearchWindowBytes + kWordSearchUnitBytes <= ::bolt::unicode::kTokenStackScratchBytes,
              "the no-word phrase window fits the stack budget");

enum class WordSearchRefusal : uint8_t {
    kNone = 0,
    kEmpty,           // empty pattern, or (rule 2) one that maps to nothing
    kTooLong,         // pattern over kTokenMaxNeedle bytes, or a token over kWordSearchTokenBytes folded bytes
    kRule,            // a word rule this search does not offer (1, or unknown)
    kNotOneWord,      // has_word: the pattern is not exactly one word
    kTooManyTokens,   // over kWordSearchMaxTokens tokens
    kMappedTooLong,   // over kWordSearchMappedBytes bytes of mapped pattern
};

constexpr const char* word_search_refusal_name(WordSearchRefusal r) noexcept {
    switch (r) {
        case WordSearchRefusal::kNone: return "none";
        case WordSearchRefusal::kEmpty: return "empty pattern";
        case WordSearchRefusal::kTooLong: return "pattern or word too long";
        case WordSearchRefusal::kRule: return "word rule not offered for has_word/has_phrase";
        case WordSearchRefusal::kNotOneWord: return "has_word pattern is not exactly one word";
        case WordSearchRefusal::kTooManyTokens: return "too many words in the pattern";
        case WordSearchRefusal::kMappedTooLong: return "mapped (NFKC_Casefold) pattern too long";
    }
    return "unknown";
}

// The word rule a search names: "ascii-word-v0" -> 0, "uax29-16.0.0-nfkccf-v2"
// -> 2, "uax29-16.0.0-search-v1" -> 1 (which word_search_compile refuses).
// False for any other name.
BOLT_FORCE_INLINE bool word_rule_of_name(const char* s, uint32_t n, uint32_t* rule) noexcept {
    assert(rule != nullptr);
    assert(s != nullptr || n == 0);
    struct Named { const char* name; uint32_t v; };
    constexpr Named k[3] = {{kWordRuleNameAsciiV0, kWordRuleVersionAsciiV0},
                            {kWordRuleNameV1, kWordRuleVersionV1},
                            {kWordRuleNameV2, kWordRuleVersionV2}};
    for (uint32_t i = 0; i < 3; ++i) {
        const uint32_t len = static_cast<uint32_t>(std::strlen(k[i].name));
        if (len == n && std::memcmp(s, k[i].name, n) == 0) { *rule = k[i].v; return true; }
    }
    return false;
}

// POD, trivially copyable, no implicit padding: callers store it in plan
// payloads, copy it with memcpy and hash its bytes.
struct WordSearchPattern {
    uint32_t     rule;          // kWordRuleVersionAsciiV0 or kWordRuleVersionV2
    uint8_t      ci, phrase;
    uint8_t      ascii_exact;   // rule 2: the pattern is ASCII, `ascii` decides ASCII rows exactly
    uint8_t      tok_non_ascii; // rule 2: some folded token holds a non-ASCII byte (no ASCII row matches)
    uint32_t     ntok;          // rule 2: tokens T1..Tk
    uint32_t     src_len;       // pattern bytes in src[]
    uint32_t     map_len;       // rule 2: mapped pattern bytes in mapped[]
    uint16_t     pre_b, pre_e;  // rule 2, case-sensitive: prefilter bytes src[pre_b, pre_e) (pre_e == 0: none)
    TokenPattern ascii;         // rule 0: the pattern; rule 2: the ASCII path when ascii_exact
    char         src[kTokenMaxNeedle + 1];
    uint16_t     src_b[kWordSearchMaxTokens], src_e[kWordSearchMaxTokens];   // token j: src[src_b, src_e)
    uint16_t     map_b[kWordSearchMaxTokens], map_e[kWordSearchMaxTokens];   // token j: mapped[map_b, map_e)
    char         mapped[kWordSearchMappedBytes];   // the mapped pattern P
};
static_assert(std::is_trivially_copyable_v<WordSearchPattern>, "plan payload POD");
static_assert(std::has_unique_object_representations_v<WordSearchPattern>, "no implicit padding: its bytes are hashed");

namespace word_search_detail {

namespace uc = ::bolt::unicode;
namespace td = tokenize_detail;

// The first code point at or after i in s[0..n) that rule 2 does not remove
// (n when none). Invalid bytes are kept (they map to U+FFFD).
BOLT_FORCE_INLINE uint32_t skip_removed(const char* s, uint32_t n, uint32_t i) noexcept {
    for (uint32_t guard = 0; guard < n && i < n; ++guard) {   // bounded: >= 1 byte per step
        if (static_cast<uint8_t>(s[i]) < 0x80u) return i;
        const uc::Decoded d = uc::utf8_decode(s, n, i);
        if (!d.ok || !uc::nfkc_cf_removes(d.cp)) return i;
        i += d.len;
    }
    return i < n ? i : n;
}

// True when s[0..n) holds a code point that rule 2 removes.
BOLT_FORCE_INLINE bool has_removed(const char* s, uint32_t n) noexcept {
    uint32_t i = 0;
    for (uint32_t guard = 0; guard < n && i < n; ++guard) {   // bounded: >= 1 byte per step
        if (static_cast<uint8_t>(s[i]) < 0x80u) { ++i; continue; }
        const uc::Decoded d = uc::utf8_decode(s, n, i);
        if (d.ok && uc::nfkc_cf_removes(d.cp)) return true;
        i += d.len;
    }
    return false;
}

// a[0..na) and b[0..nb) are the same bytes once the code points rule 2
// removes are skipped on both sides.
BOLT_FORCE_INLINE bool src_eq_kept(const char* a, uint32_t na, const char* b, uint32_t nb) noexcept {
    if (na == nb && std::memcmp(a, b, na) == 0) return true;
    uint32_t i = 0, j = 0;
    for (uint64_t guard = 0; guard <= uint64_t(na) + nb; ++guard) {   // bounded: >= 1 byte per step
        i = skip_removed(a, na, i);
        j = skip_removed(b, nb, j);
        if (i >= na || j >= nb) return i >= na && j >= nb;
        const uint32_t la = uc::utf8_decode(a, na, i).len, lb = uc::utf8_decode(b, nb, j).len;
        if (la != lb || std::memcmp(a + i, b + j, la) != 0) return false;
        i += la;
        j += lb;
    }
    assert(false && "word_search: src_eq_kept bound exceeded");
    return false;
}

// Smallest source offset at or after us whose prefix s[us, i) maps to at
// least `need` bytes (one unit's code points, mapped from the unit start us;
// ue when none). need == 0 gives us.
BOLT_FORCE_INLINE uint32_t unit_cp_reaching(const char* s, uint32_t len, uint32_t us, uint32_t ue, uint64_t need,
                                            char* unit) noexcept {
    assert(us < ue && ue <= len && unit != nullptr);
    if (need == 0) return us;
    uint32_t i = us;
    for (uint32_t guard = 0; guard < ue - us && i < ue; ++guard) {   // bounded: >= 1 byte per code point
        i += uc::utf8_decode(s, len, i).len;
        if (i > ue) i = ue;
        if (td::cf_map_unit(s + us, i - us, unit, kWordSearchUnitBytes) >= need) return i;
    }
    return ue;
}

// The code points of a token's source that its mapped bytes come from. The
// tokenizer gives source ranges at unit granularity: [b, e) runs from the
// start of the unit holding the token's first mapped byte (mapped at um) to
// the end of the unit holding its last, so it can take in a separator before
// the token (" \u1161\u11AB": the space and the medial jamo are one unit) or
// text after it. Narrowed, [*nb, *ne) starts after the leading code points
// whose mapping (from the unit start) ends at or before mb, and ends at the
// first code point whose mapping (from its unit's start) reaches me. Ranges
// that already start and end on the token are unchanged.
BOLT_FORCE_INLINE void src_narrow(const char* s, uint32_t len, uint32_t b, uint32_t e, const TokenMapped& m,
                                  char* unit, uint32_t* nb, uint32_t* ne) noexcept {
    assert(s != nullptr && b < e && e <= len && m.um <= m.mb && m.mb < m.me && unit != nullptr);
    *nb = b;
    *ne = e;
    // Leading: past each code point of the first unit whose prefix maps to <= mb - um bytes.
    const uint32_t ue0 = td::cf_unit_end(s, len, b);
    if (m.mb > m.um) {
        const uint64_t before = m.mb - m.um;
        uint32_t i = b;
        for (uint32_t guard = 0; guard < ue0 - b && i < ue0; ++guard) {   // bounded: >= 1 byte per code point
            uint32_t nx = i + uc::utf8_decode(s, len, i).len;
            if (nx > ue0) nx = ue0;
            if (td::cf_map_unit(s + b, nx - b, unit, kWordSearchUnitBytes) > before) break;
            *nb = nx;
            i = nx;
        }
    }
    // Trailing: walk units from (b, um) to the one holding mapped byte me - 1.
    uint32_t us = b;
    uint64_t um = m.um;
    for (uint32_t guard = 0; guard < e - b && us < e; ++guard) {   // bounded: each unit takes >= 1 source byte
        const uint32_t ue = us == b ? ue0 : td::cf_unit_end(s, len, us);
        const uint32_t mlen = td::cf_map_unit(s + us, ue - us, unit, kWordSearchUnitBytes);
        if (um + mlen >= m.me) {
            if (um + mlen > m.me) *ne = unit_cp_reaching(s, len, us, ue, m.me - um, unit);
            break;
        }
        us = ue;
        um += mlen;
    }
    if (*ne <= *nb) {   // a unit whose prefixes do not map to prefixes of its mapping: keep the whole range
        *nb = b;
        *ne = e;
    }
}

// Mapped bytes [x, x + n) of s[0..len) equal want[0..n). The walk maps units
// from (us, um): a unit start and its mapped offset (token_mapped), um <= x.
// False when the value ends first.
BOLT_FORCE_INLINE bool mapped_eq(const char* s, uint32_t len, uint32_t us, uint64_t um, uint64_t x,
                                 const char* want, uint32_t n, char* unit) noexcept {
    assert(um <= x && (s != nullptr || len == 0) && unit != nullptr);
    if (n == 0) return true;
    const uint64_t y = x + n;
    for (uint32_t guard = 0; guard <= len; ++guard) {   // bounded: each unit consumes >= 1 source byte
        if (um >= y) return true;
        if (us >= len) return false;
        const uint32_t ue = td::cf_unit_end(s, len, us);
        const uint32_t m = td::cf_map_unit(s + us, ue - us, unit, kWordSearchUnitBytes);
        const uint64_t lo = um > x ? um : x, hi = um + m < y ? um + m : y;
        if (hi > lo && std::memcmp(unit + (lo - um), want + (lo - x), static_cast<size_t>(hi - lo)) != 0)
            return false;
        us = ue;
        um += m;
    }
    return um >= y;
}

// Records token t of the pattern (mapped at tm). False with *why set when a
// limit is hit.
BOLT_FORCE_INLINE bool add_token(WordSearchPattern* out, const Token& t, const TokenMapped& tm, const char* buf,
                                 char* unit, WordSearchRefusal* why) noexcept {
    assert(out != nullptr && buf != nullptr && unit != nullptr && why != nullptr);
    assert(t.src_begin <= t.src_end && t.src_end <= out->src_len && tm.mb <= tm.me);
    const uint32_t j = out->ntok;
    if (j >= kWordSearchMaxTokens) { *why = WordSearchRefusal::kTooManyTokens; return false; }
    if (t.truncated) { *why = WordSearchRefusal::kTooLong; return false; }
    if (tm.me > kWordSearchMappedBytes) { *why = WordSearchRefusal::kMappedTooLong; return false; }
    assert(tm.me - tm.mb == t.len);
    for (uint32_t i = 0; i < t.len; ++i)
        if (static_cast<uint8_t>(buf[i]) >= 0x80u) out->tok_non_ascii = 1;
    uint32_t nb = t.src_begin, ne = t.src_end;
    src_narrow(out->src, out->src_len, t.src_begin, t.src_end, tm, unit, &nb, &ne);
    out->src_b[j] = static_cast<uint16_t>(nb);
    out->src_e[j] = static_cast<uint16_t>(ne);
    out->map_b[j] = static_cast<uint16_t>(tm.mb);
    out->map_e[j] = static_cast<uint16_t>(tm.me);
    out->ntok = j + 1;
    return true;
}

// Maps the whole pattern into out->mapped, unit by unit as the tokenizer does.
BOLT_FORCE_INLINE bool map_pattern(WordSearchPattern* out, WordSearchRefusal* why) noexcept {
    assert(out != nullptr && why != nullptr);
    char unit[kWordSearchUnitBytes];
    uint32_t us = 0, at = 0;
    for (uint32_t guard = 0; guard < out->src_len && us < out->src_len; ++guard) {   // bounded: >= 1 byte per unit
        const uint32_t ue = td::cf_unit_end(out->src, out->src_len, us);
        const uint32_t m = td::cf_map_unit(out->src + us, ue - us, unit, kWordSearchUnitBytes);
        if (at + m > kWordSearchMappedBytes) { *why = WordSearchRefusal::kMappedTooLong; return false; }
        std::memcpy(out->mapped + at, unit, m);
        at += m;
        us = ue;
    }
    out->map_len = at;
    return true;
}

// Tokenizes the pattern in out->src under rule 2 into out's token tables.
BOLT_FORCE_INLINE bool tokenize_pattern(WordSearchPattern* out, WordSearchRefusal* why) noexcept {
    assert(out != nullptr && why != nullptr);
    assert(out->rule == kWordRuleVersionV2 && out->src_len <= kTokenMaxNeedle);
    const TokenizerOptions o = word_search_options(out->rule);
    TokenCursor c;
    token_cursor_init(&c);
    char buf[kWordSearchScratchBytes];
    char unit[kWordSearchUnitBytes];
    Token t{};
    // Bounded: a token holds at least one folded byte, and NFKC_CF output is
    // at most nfkc_casefold_bound(src_len) bytes.
    const uint64_t cap = uc::nfkc_casefold_bound(out->src_len) + 1u;
    for (uint64_t guard = 0; guard < cap; ++guard) {
        if (tokenize_next(&c, out->src, out->src_len, o, &t, buf, kWordSearchScratchBytes) == 0) return true;
        if (!add_token(out, t, token_mapped(&c), buf, unit, why)) return false;
        assert(std::memcmp(buf, out->mapped + out->map_b[out->ntok - 1], t.len) == 0);
    }
    assert(false && "word_search: pattern token bound exceeded");
    *why = WordSearchRefusal::kTooManyTokens;
    return false;
}

// The case-sensitive prefilter: the longest pattern token whose source holds
// no removed code point.
BOLT_FORCE_INLINE void pick_prefilter(WordSearchPattern* out) noexcept {
    uint32_t best = 0;
    for (uint32_t j = 0; j < out->ntok; ++j) {   // bounded: kWordSearchMaxTokens
        const uint32_t b = out->src_b[j], e = out->src_e[j];
        if (e - b > best && !has_removed(out->src + b, e - b)) {
            best = e - b;
            out->pre_b = static_cast<uint16_t>(b);
            out->pre_e = static_cast<uint16_t>(e);
        }
    }
}

}  // namespace word_search_detail

// Compiles pattern p[0..n) for has_word (phrase = false) or has_phrase
// (phrase = true), case-insensitive when ci, under word rule `rule` (0 or 2).
// False with *why set when the pattern or the rule is refused; *out is then
// unspecified.
BOLT_FORCE_INLINE bool word_search_compile(const char* p, uint32_t n, uint32_t rule, bool ci, bool phrase,
                                           WordSearchPattern* out, WordSearchRefusal* why) noexcept {
    assert(out != nullptr && why != nullptr);
    assert(p != nullptr || n == 0);
    std::memset(static_cast<void*>(out), 0, sizeof(*out));
    *why = WordSearchRefusal::kNone;
    if (n == 0) { *why = WordSearchRefusal::kEmpty; return false; }
    if (n > kTokenMaxNeedle) { *why = WordSearchRefusal::kTooLong; return false; }
    out->rule = rule;
    out->ci = ci ? 1 : 0;
    out->phrase = phrase ? 1 : 0;
    out->src_len = n;
    std::memcpy(out->src, p, n);
    if (rule == kWordRuleVersionAsciiV0) {
        if (!token_compile(p, n, ci, &out->ascii)) { *why = WordSearchRefusal::kTooLong; return false; }
        for (uint32_t i = 0; !phrase && i < n; ++i)   // a rule-0 word is [A-Za-z0-9_]+; separators belong to has_phrase
            if (!is_word_byte(static_cast<uint8_t>(p[i]))) { *why = WordSearchRefusal::kNotOneWord; return false; }
        return true;
    }
    if (rule != kWordRuleVersionV2) { *why = WordSearchRefusal::kRule; return false; }
    if (!word_search_detail::map_pattern(out, why)) return false;
    if (!word_search_detail::tokenize_pattern(out, why)) return false;
    if (out->map_len == 0) { *why = WordSearchRefusal::kEmpty; return false; }
    if (!phrase && (out->ntok != 1u || out->map_b[0] != 0u || out->map_e[0] != out->map_len)) {
        *why = WordSearchRefusal::kNotOneWord;
        return false;
    }
    if (!ci) word_search_detail::pick_prefilter(out);
    if (::bolt::unicode::utf8_is_ascii(p, n)) {
        const bool ok = token_compile(p, n, ci, &out->ascii);
        assert(ok);
        out->ascii_exact = ok ? 1 : 0;
    }
    return true;
}

namespace word_search_detail {

BOLT_FORCE_INLINE bool bit_get(const uint64_t* d, uint32_t j) noexcept { return ((d[j >> 6] >> (j & 63u)) & 1u) != 0; }
BOLT_FORCE_INLINE void bit_set(uint64_t* d, uint32_t j) noexcept { d[j >> 6] |= uint64_t{1} << (j & 63u); }

// A row token: its Token, where it sits in the mapped row, its folded bytes.
struct RowTok {
    Token       t;
    TokenMapped m;
    const char* buf;
};

// Row token r equals pattern token j. Case-sensitive, the sources compared
// are both narrowed to the token's own code points (src_narrow; the pattern's
// at compile time), so a separator that shares a unit with the token does
// not take part.
BOLT_FORCE_INLINE bool tok_eq(const WordSearchPattern* wp, uint32_t j, const RowTok& r, const char* hay,
                              uint32_t hlen, char* unit) noexcept {
    assert(j < wp->ntok);
    assert(r.t.src_begin <= r.t.src_end && r.t.src_end <= hlen);
    const uint32_t len = static_cast<uint32_t>(wp->map_e[j] - wp->map_b[j]);
    if (r.t.truncated != 0 || r.t.len != len || std::memcmp(r.buf, wp->mapped + wp->map_b[j], len) != 0) return false;
    if (wp->ci) return true;
    const char* ps = wp->src + wp->src_b[j];
    const uint32_t pn = static_cast<uint32_t>(wp->src_e[j] - wp->src_b[j]);
    if (src_eq_kept(hay + r.t.src_begin, r.t.src_end - r.t.src_begin, ps, pn)) return true;
    uint32_t nb = r.t.src_begin, ne = r.t.src_end;
    src_narrow(hay, hlen, r.t.src_begin, r.t.src_end, r.m, unit, &nb, &ne);
    if (nb == r.t.src_begin && ne == r.t.src_end) return false;
    return src_eq_kept(hay + nb, ne - nb, ps, pn);
}

// The mapped row between row tokens a and b is the pattern's separator
// between tokens j - 1 and j (j >= 1).
BOLT_FORCE_INLINE bool gap_eq(const WordSearchPattern* wp, uint32_t j, const RowTok& a, const RowTok& b,
                              const char* hay, uint32_t hlen, char* unit) noexcept {
    assert(j >= 1u && j < wp->ntok);
    assert(wp->map_e[j - 1] <= wp->map_b[j] && a.m.me <= b.m.mb);
    const uint32_t gb = wp->map_e[j - 1];
    const uint32_t glen = static_cast<uint32_t>(wp->map_b[j]) - gb;
    if (b.m.mb - a.m.me != glen) return false;
    return mapped_eq(hay, hlen, a.t.src_begin, a.m.um, a.m.me, wp->mapped + gb, glen, unit);
}

// The mapped row before row token r ends with the pattern's leading
// separator. (us, um) is a unit start at or before r: the previous token's,
// or (0, 0). A leading separator reaching before um would take in a word
// character of the previous token, which a separator never holds.
BOLT_FORCE_INLINE bool lead_ok(const WordSearchPattern* wp, const RowTok& r, uint32_t us, uint64_t um,
                               const char* hay, uint32_t hlen, char* unit) noexcept {
    assert(wp->ntok > 0);
    const uint32_t g = wp->map_b[0];
    if (g == 0) return true;
    if (r.m.mb < g || r.m.mb - g < um) return false;
    return mapped_eq(hay, hlen, us, um, r.m.mb - g, wp->mapped, g, unit);
}

// The mapped row after row token r starts with the pattern's trailing separator.
BOLT_FORCE_INLINE bool trail_ok(const WordSearchPattern* wp, const RowTok& r, const char* hay, uint32_t hlen,
                                char* unit) noexcept {
    assert(wp->ntok > 0);
    const uint32_t from = wp->map_e[wp->ntok - 1];
    return mapped_eq(hay, hlen, r.t.src_begin, r.m.um, r.m.me, wp->mapped + from, wp->map_len - from, unit);
}

// One shift-and step over the pattern tokens for row token r: bit j of nd is
// set when the row's tokens ending at r match T1..Tj+1 with their separators.
BOLT_FORCE_INLINE void phrase_step(const WordSearchPattern* wp, const uint64_t* d, const RowTok* prev,
                                   const RowTok& r, const char* hay, uint32_t hlen, char* unit,
                                   uint64_t* nd) noexcept {
    assert(wp->ntok >= 1u && wp->ntok <= kWordSearchMaxTokens);
    assert(nd != nullptr && d != nullptr);
    nd[0] = 0;
    nd[1] = 0;
    for (uint32_t j = 0; j < wp->ntok; ++j) {   // bounded: kWordSearchMaxTokens
        if (j > 0 && (prev == nullptr || !bit_get(d, j - 1))) continue;
        if (!tok_eq(wp, j, r, hay, hlen, unit)) continue;
        const bool pre = j == 0 ? (prev != nullptr ? lead_ok(wp, r, prev->t.src_begin, prev->m.um, hay, hlen, unit)
                                                   : lead_ok(wp, r, 0, 0, hay, hlen, unit))
                                : gap_eq(wp, j, *prev, r, hay, hlen, unit);
        if (pre) bit_set(nd, j);
    }
}

// Tokenizes the row under the pattern's rule and runs the phrase automaton.
BOLT_FORCE_INLINE bool scan_row(const WordSearchPattern* wp, const char* hay, uint32_t hlen) noexcept {
    assert(wp != nullptr && wp->rule == kWordRuleVersionV2 && wp->ntok >= 1u);
    assert(hay != nullptr || hlen == 0);
    const TokenizerOptions o = word_search_options(wp->rule);
    TokenCursor c;
    token_cursor_init(&c);
    char buf[kWordSearchScratchBytes];
    char unit[kWordSearchUnitBytes];
    RowTok cur{}, prev{};
    cur.buf = buf;
    bool have_prev = false;
    uint64_t d[2] = {0, 0}, nd[2] = {0, 0};
    const uint64_t cap = uc::nfkc_casefold_bound(hlen) + 1u;   // tokens <= folded bytes
    for (uint64_t guard = 0; guard < cap; ++guard) {
        if (tokenize_next(&c, hay, hlen, o, &cur.t, buf, kWordSearchScratchBytes) == 0) return false;
        cur.m = token_mapped(&c);
        phrase_step(wp, d, have_prev ? &prev : nullptr, cur, hay, hlen, unit, nd);
        if (bit_get(nd, wp->ntok - 1) && trail_ok(wp, cur, hay, hlen, unit)) return true;
        d[0] = nd[0];
        d[1] = nd[1];
        prev = cur;   // prev.buf is not read: only the current token's bytes are compared
        have_prev = true;
    }
    assert(false && "word_search: row token bound exceeded");
    return false;
}

// A phrase with no word: the mapped pattern is a substring of the mapped row.
// The row is mapped unit by unit into a window; each full window is searched
// and its last map_len - 1 bytes carried over.
BOLT_FORCE_INLINE bool mapped_contains(const WordSearchPattern* wp, const char* hay, uint32_t hlen) noexcept {
    assert(wp != nullptr && wp->ntok == 0 && wp->map_len >= 1u && wp->map_len <= kWordSearchMappedBytes);
    char win[kWordSearchWindowBytes + kWordSearchUnitBytes];
    const uint32_t m = wp->map_len;
    uint32_t wlen = 0, us = 0;
    for (uint32_t guard = 0; guard < hlen && us < hlen; ++guard) {   // bounded: >= 1 source byte per unit
        assert(wlen < kWordSearchWindowBytes);
        const uint32_t ue = td::cf_unit_end(hay, hlen, us);
        wlen += td::cf_map_unit(hay + us, ue - us, win + wlen, kWordSearchUnitBytes);
        us = ue;
        if (wlen < kWordSearchWindowBytes) continue;
        if (utf8::bytes_find(win, wlen, wp->mapped, m) >= 0) return true;
        const uint32_t keep = m - 1u;
        std::memmove(win, win + wlen - keep, keep);
        wlen = keep;
    }
    return utf8::bytes_find(win, wlen, wp->mapped, m) >= 0;
}

}  // namespace word_search_detail

// True when row hay[0..hlen) matches the compiled pattern (see the header).
BOLT_FORCE_INLINE bool word_search_one(const WordSearchPattern* wp, const char* hay, uint32_t hlen) noexcept {
    assert(wp != nullptr && wp->src_len > 0);
    assert(hay != nullptr || hlen == 0);
    if (wp->rule == kWordRuleVersionAsciiV0) return token_match_one(&wp->ascii, hay, hlen);
    const bool ascii_row = ::bolt::unicode::utf8_is_ascii(hay, hlen);
    if (wp->ntok == 0)   // an ASCII row maps to its lower case, and P holds no ASCII letter (it would be a word)
        return ascii_row ? utf8::bytes_find(hay, hlen, wp->mapped, wp->map_len) >= 0
                         : word_search_detail::mapped_contains(wp, hay, hlen);
    if (ascii_row) {
        if (wp->ascii_exact) return token_match_one(&wp->ascii, hay, hlen);
        if (wp->tok_non_ascii) return false;   // an ASCII row has only ASCII tokens
    } else if (!wp->ci && wp->pre_e != 0 &&
               utf8::bytes_find(hay, hlen, wp->src + wp->pre_b, static_cast<uint32_t>(wp->pre_e - wp->pre_b)) < 0 &&
               !word_search_detail::has_removed(hay, hlen)) {
        return false;   // case-sensitive: that word's source bytes are in every matching row without removed code points
    }
    return word_search_detail::scan_row(wp, hay, hlen);
}

// Rows [0,n) (sel_in == nullptr) or the rows named by sel_in[0..n); returns
// the survivor count, ids in sel_out in input order (sel_out may alias sel_in).
BOLT_FORCE_INLINE int64_t utf8_filter_word_search(const StringView* data, const int32_t* sel_in, int64_t n,
                                                  const WordSearchPattern* wp, int32_t* sel_out,
                                                  const char* spilled_base = nullptr) noexcept {
    assert(data != nullptr || n == 0);
    assert(wp != nullptr && (sel_out != nullptr || n == 0));
    int64_t count = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t r = sel_in != nullptr ? sel_in[i] : static_cast<int32_t>(i);
        const char* p = utf8::sv_bytes(data[r], spilled_base);
        if (word_search_one(wp, p, data[r].length)) sel_out[count++] = r;
    }
    return count;
}

}  // namespace text
}  // namespace kernels
}  // namespace bolt
