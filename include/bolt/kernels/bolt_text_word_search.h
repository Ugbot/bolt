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
// SEMANTICS UNDER RULE 2. The pattern is tokenized once, with
// word_search_options(2) (fold kFull, norm none, max_token_bytes
// kWordSearchTokenBytes > kTokenMaxNeedle, so no pattern token is ever cut).
// It yields tokens T1..Tk with source ranges, and the source bytes before T1
// (g0), between Tj and Tj+1 (gj) and after Tk (gk) are its separators. A row
// matches when it has k CONSECUTIVE tokens R1..Rk (in the row's own rule-2
// tokenization) such that
//   - Rj equals Tj: case-insensitive, the folded token bytes are equal (and the
//     row token was not truncated); case-sensitive, the row token's SOURCE
//     bytes equal Tj's source bytes;
//   - the row bytes between Rj and Rj+1 are exactly gj, the row bytes just
//     before R1 end with g0 and the row bytes just after Rk start with gk.
// Separators always compare as source bytes, never folded. So:
//   has_word_ci(text, 'kradzież') is true for "… Kradzież mienia …" and false
//     for "… kradzieży …" (one token "kradzieży"); "ＫＲＡＤＺＩＥŻ" and
//     "kra<U+00AD>dzież" also match (NFKC_Casefold).
//   has_word(text, 'Kradzież') needs a word whose bytes are exactly
//     "Kradzież": an NFD-spelt "Kradzież" (z + U+0307) is not that word.
//   has_phrase_ci(text, 'Łódź-Bałuty') needs the tokens łódź, bałuty with a
//     '-' between them.
// has_word's pattern must be exactly one token covering every pattern byte
// (kNotOneWord otherwise: "a b", "foo.", "e.g." belong to has_phrase). A
// phrase with no token at all (only separators, e.g. "--") is a plain byte
// substring search, as under rule 0.
//
// ASCII INVARIANT. For an all-ASCII row and an all-ASCII pattern, rule 2
// answers exactly as rule 0 does (rule-2 tokens of ASCII text are the
// [A-Za-z0-9_] runs, ASCII-lowered; an ASCII separator has no case). That
// case takes rule 0's SIMD path (token_match_one), as does the case-sensitive
// prefilter: a case-sensitive match is the pattern's bytes in the row, so a
// row without them (utf8::bytes_find) is rejected before it is tokenized.
// Tests: WordSearch.AsciiRowsAnswerAsRule0. Every other row is tokenized.
//
// LIMITS (refused by name at compile, never cut): a pattern of at most
// kTokenMaxNeedle bytes, at most kWordSearchMaxTokens tokens and
// kWordSearchMappedBytes bytes of folded tokens; pattern tokens whose source
// ranges overlap (one NFKC_CF unit producing two tokens, "½" -> 1, 2) are
// refused (kOverlap).
//
// RULES: no exceptions, no heap, all fns noexcept, bounded loops; the row
// matcher keeps its TokenCursor and token scratch on the stack
// (kWordSearchStackBytes, within kTokenStackScratchBytes).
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
inline constexpr uint32_t kWordSearchStackBytes = static_cast<uint32_t>(sizeof(TokenCursor)) + kWordSearchScratchBytes;
static_assert(tokenizer_options_valid(word_search_options(kWordRuleVersionV2), kWordSearchScratchBytes),
              "the search options are valid with their own scratch");
static_assert(kWordSearchStackBytes <= ::bolt::unicode::kTokenStackScratchBytes,
              "cursor + token scratch of the row matcher fit the stack budget");

enum class WordSearchRefusal : uint8_t {
    kNone = 0,
    kEmpty,           // empty pattern
    kTooLong,         // pattern over kTokenMaxNeedle bytes, or a token over kWordSearchTokenBytes folded bytes
    kRule,            // a word rule this search does not offer (1, or unknown)
    kNotOneWord,      // has_word: the pattern is not exactly one word
    kTooManyTokens,   // over kWordSearchMaxTokens tokens
    kMappedTooLong,   // over kWordSearchMappedBytes folded token bytes in all
    kOverlap,         // two pattern tokens share source bytes
};

constexpr const char* word_search_refusal_name(WordSearchRefusal r) noexcept {
    switch (r) {
        case WordSearchRefusal::kNone: return "none";
        case WordSearchRefusal::kEmpty: return "empty pattern";
        case WordSearchRefusal::kTooLong: return "pattern or word too long";
        case WordSearchRefusal::kRule: return "word rule not offered for has_word/has_phrase";
        case WordSearchRefusal::kNotOneWord: return "has_word pattern is not exactly one word";
        case WordSearchRefusal::kTooManyTokens: return "too many words in the pattern";
        case WordSearchRefusal::kMappedTooLong: return "folded pattern words too long";
        case WordSearchRefusal::kOverlap: return "pattern words share source bytes";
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
    uint8_t      tok_non_ascii; // rule 2, ci: some folded token holds a non-ASCII byte (no ASCII row matches)
    uint32_t     ntok;          // rule 2: tokens T1..Tk
    uint32_t     src_len;       // pattern bytes in src[]
    TokenPattern ascii;         // rule 0: the pattern; rule 2: the ASCII path when ascii_exact
    char         src[kTokenMaxNeedle + 1];
    uint16_t     src_b[kWordSearchMaxTokens], src_e[kWordSearchMaxTokens];   // token j: src[src_b, src_e)
    uint16_t     map_off[kWordSearchMaxTokens + 1];   // token j folded: mapped[map_off[j], map_off[j + 1])
    char         mapped[kWordSearchMappedBytes];
    uint8_t      _pad[2];
};
static_assert(std::is_trivially_copyable_v<WordSearchPattern>, "plan payload POD");
static_assert(std::has_unique_object_representations_v<WordSearchPattern>, "no implicit padding: its bytes are hashed");

namespace word_search_detail {

// Records token t of the pattern. False with *why set when a limit is hit.
BOLT_FORCE_INLINE bool add_token(WordSearchPattern* out, const Token& t, const char* buf,
                                 WordSearchRefusal* why) noexcept {
    assert(out != nullptr && buf != nullptr && why != nullptr);
    assert(t.src_begin <= t.src_end && t.src_end <= out->src_len);
    const uint32_t j = out->ntok;
    if (j >= kWordSearchMaxTokens) { *why = WordSearchRefusal::kTooManyTokens; return false; }
    if (t.truncated) { *why = WordSearchRefusal::kTooLong; return false; }
    if (j > 0 && t.src_begin < out->src_e[j - 1]) { *why = WordSearchRefusal::kOverlap; return false; }
    const uint32_t at = out->map_off[j];
    if (at + t.len > kWordSearchMappedBytes) { *why = WordSearchRefusal::kMappedTooLong; return false; }
    std::memcpy(out->mapped + at, buf, t.len);
    for (uint32_t i = 0; i < t.len; ++i)
        if (static_cast<uint8_t>(buf[i]) >= 0x80u) out->tok_non_ascii = 1;
    out->src_b[j] = static_cast<uint16_t>(t.src_begin);
    out->src_e[j] = static_cast<uint16_t>(t.src_end);
    out->map_off[j + 1] = static_cast<uint16_t>(at + t.len);
    out->ntok = j + 1;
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
    Token t{};
    // Bounded: a token holds at least one folded byte, and NFKC_CF output is
    // at most nfkc_casefold_bound(src_len) bytes.
    const uint64_t cap = ::bolt::unicode::nfkc_casefold_bound(out->src_len) + 1u;
    for (uint64_t guard = 0; guard < cap; ++guard) {
        if (tokenize_next(&c, out->src, out->src_len, o, &t, buf, kWordSearchScratchBytes) == 0) return true;
        if (!add_token(out, t, buf, why)) return false;
    }
    assert(false && "word_search: pattern token bound exceeded");
    *why = WordSearchRefusal::kTooManyTokens;
    return false;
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
    if (!word_search_detail::tokenize_pattern(out, why)) return false;
    if (!phrase && (out->ntok != 1u || out->src_b[0] != 0u || out->src_e[0] != n)) {
        *why = WordSearchRefusal::kNotOneWord;
        return false;
    }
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

// Row token t equals pattern token j.
BOLT_FORCE_INLINE bool tok_eq(const WordSearchPattern* wp, uint32_t j, const Token& t, const char* buf,
                              const char* hay) noexcept {
    assert(j < wp->ntok);
    assert(t.src_begin <= t.src_end);
    if (wp->ci) {
        const uint32_t len = static_cast<uint32_t>(wp->map_off[j + 1] - wp->map_off[j]);
        return t.truncated == 0 && t.len == len && std::memcmp(buf, wp->mapped + wp->map_off[j], len) == 0;
    }
    const uint32_t len = static_cast<uint32_t>(wp->src_e[j] - wp->src_b[j]);
    return t.src_end - t.src_begin == len && std::memcmp(hay + t.src_begin, wp->src + wp->src_b[j], len) == 0;
}

// The row bytes [prev_end, cur_begin) are exactly the pattern's separator
// between tokens j - 1 and j (j >= 1).
BOLT_FORCE_INLINE bool gap_eq(const WordSearchPattern* wp, uint32_t j, uint32_t prev_end, uint32_t cur_begin,
                              const char* hay) noexcept {
    assert(j >= 1u && j < wp->ntok);
    assert(wp->src_e[j - 1] <= wp->src_b[j]);
    const uint32_t gb = wp->src_e[j - 1];
    const uint32_t glen = static_cast<uint32_t>(wp->src_b[j]) - gb;
    return cur_begin >= prev_end && cur_begin - prev_end == glen && std::memcmp(hay + prev_end, wp->src + gb, glen) == 0;
}

// The row bytes before `begin` end with the pattern's leading separator.
BOLT_FORCE_INLINE bool lead_ok(const WordSearchPattern* wp, uint32_t begin, const char* hay) noexcept {
    assert(wp->ntok > 0);
    const uint32_t g = wp->src_b[0];
    return begin >= g && std::memcmp(hay + begin - g, wp->src, g) == 0;
}

// The row bytes from `end` start with the pattern's trailing separator.
BOLT_FORCE_INLINE bool trail_ok(const WordSearchPattern* wp, uint32_t end, const char* hay, uint32_t hlen) noexcept {
    assert(wp->ntok > 0 && end <= hlen);
    const uint32_t from = wp->src_e[wp->ntok - 1];
    const uint32_t g = wp->src_len - from;
    return hlen - end >= g && std::memcmp(hay + end, wp->src + from, g) == 0;
}

// One shift-and step over the pattern tokens for row token t: bit j of nd is
// set when the row's tokens ending at t match T1..Tj+1 with their separators.
BOLT_FORCE_INLINE void phrase_step(const WordSearchPattern* wp, const uint64_t* d, bool have_prev, uint32_t prev_end,
                                   const Token& t, const char* buf, const char* hay, uint64_t* nd) noexcept {
    assert(wp->ntok >= 1u && wp->ntok <= kWordSearchMaxTokens);
    assert(nd != nullptr && d != nullptr);
    nd[0] = 0;
    nd[1] = 0;
    for (uint32_t j = 0; j < wp->ntok; ++j) {   // bounded: kWordSearchMaxTokens
        const bool pre = j == 0 ? lead_ok(wp, t.src_begin, hay)
                                : (have_prev && bit_get(d, j - 1) && gap_eq(wp, j, prev_end, t.src_begin, hay));
        if (pre && tok_eq(wp, j, t, buf, hay)) bit_set(nd, j);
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
    Token t{};
    uint64_t d[2] = {0, 0}, nd[2] = {0, 0};
    uint32_t prev_end = 0;
    bool have_prev = false;
    const uint64_t cap = ::bolt::unicode::nfkc_casefold_bound(hlen) + 1u;   // tokens <= folded bytes
    for (uint64_t guard = 0; guard < cap; ++guard) {
        if (tokenize_next(&c, hay, hlen, o, &t, buf, kWordSearchScratchBytes) == 0) return false;
        phrase_step(wp, d, have_prev, prev_end, t, buf, hay, nd);
        if (bit_get(nd, wp->ntok - 1) && trail_ok(wp, t.src_end, hay, hlen)) return true;
        d[0] = nd[0];
        d[1] = nd[1];
        prev_end = t.src_end;
        have_prev = true;
    }
    assert(false && "word_search: row token bound exceeded");
    return false;
}

}  // namespace word_search_detail

// True when row hay[0..hlen) matches the compiled pattern (see the header).
BOLT_FORCE_INLINE bool word_search_one(const WordSearchPattern* wp, const char* hay, uint32_t hlen) noexcept {
    assert(wp != nullptr && wp->src_len > 0);
    assert(hay != nullptr || hlen == 0);
    if (wp->rule == kWordRuleVersionAsciiV0) return token_match_one(&wp->ascii, hay, hlen);
    // Case-sensitive: every match is the pattern's own bytes in the row.
    if (!wp->ci && utf8::bytes_find(hay, hlen, wp->src, wp->src_len) < 0) return false;
    if (wp->ntok == 0) return wp->ci ? utf8::bytes_find(hay, hlen, wp->src, wp->src_len) >= 0 : true;
    const bool ascii_row = ::bolt::unicode::utf8_is_ascii(hay, hlen);
    if (ascii_row && wp->ascii_exact) return token_match_one(&wp->ascii, hay, hlen);
    if (ascii_row && wp->ci && wp->tok_non_ascii) return false;   // an ASCII row has only ASCII tokens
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
