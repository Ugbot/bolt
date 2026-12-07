// bolt_text_tokenize.h — search word tokenizer over bolt::unicode (G2CHK-1351;
// contract docs/research/unicode-core-contract.md §10).
//
// WORD RULE 1, "uax29-16.0.0-search-v1". Consumers persist kWordRuleVersion
// (or kWordRuleName) together with the option tuple (fold, norm,
// strip_diacritics, max_token_bytes) and refuse a mismatch by name.
// - Segments come from the UAX #29 word segmenter (Unicode 16.0.0) tailored by
//   kSearchWordTailoringV1: MidLetter, MidNum, MidNumLet and Single_Quote are
//   treated as Other, so "can't", "3.14", "e.g." and "a:b" split.
// - A segment is a token iff it holds a code point of gc L*, Nd, Nl, No or Pc
//   (token_segment_is_word).
// - The token source is cut to its longest grapheme-boundary prefix of at most
//   S = kTokenSrcFactor * max_token_bytes bytes (when the first grapheme alone
//   is longer than S: to the longest code-point-boundary prefix of at most S).
//   Then, in order:
//     1. norm != kNone or strip_diacritics: NFD (NFKD when norm == kNFKC);
//     2. strip_diacritics: drop every code point of gc Mn. All of them: Latin
//        diacritics, but also Indic vowel signs and viramas, Thai and Hebrew
//        marks. Mc and Me are kept;
//     3. case fold: kSimple = CaseFolding C+S, kFull = C+F, kNone = none;
//     4. norm != kNone or strip_diacritics: a full NFC (NFKC when
//        norm == kNFKC) of the folded text, not composition alone (folding
//        can break canonical order: U+0345, ccc 240, folds to U+03B9, ccc 0);
//     5. truncate to max_token_bytes at a code-point boundary.
//   Token::truncated is 1 when step 5 cut bytes or the source cut dropped any.
//   A token whose output is empty is dropped, so every emitted token has
//   len >= 1. This happens when the word's first code point (or the EF BF BD
//   of an invalid subpart) is wider than max_token_bytes, which needs
//   max_token_bytes < 4: max 1 drops "ą" and "中", max 2 drops "中". ASCII is
//   never affected. Every real consumer uses 64 or 255.
// - Invalid UTF-8: each maximal subpart is U+FFFD (gc So, WB Other), never a
//   word character, though WB4 attaches following marks to it. An invalid
//   subpart reaches a token only when a word character joins its segment
//   after it: WB4 Extend letters (U+FF9E, U+FF9F are gc Lm, WB Extend) or
//   WB4 ZWJ + WB3c Extended_Pictographic letters (U+2139 is Ll). It is then
//   written as EF BF BD (tests: InvalidUtf8IsReplacementChar).
//
// ASCII INVARIANT: for all-ASCII input the tokens are exactly those of word
// rule 0 ("ascii-word-v0": the [A-Za-z0-9_] runs of bolt_text_search.h and
// bolt_text_bloom.h), ASCII-lowered when fold != kNone and truncated to
// max_token_bytes. The only ASCII WB classes still joining are ALetter,
// Numeric and ExtendNumLet ('_'); '"' (Double_Quote) joins only inside
// Hebrew_Letter sequences (WB7b/7c). An all-ASCII value takes a byte-scan fast
// path whose output (bytes, source range, truncated) equals the general path;
// tests/test_bolt_text_tokenize.cpp proves it.
//
// Word-rule versions are their own number space, separate from Bloom
// algorithm tags: the legacy kBloomWordsAsciiV1 = 1 is word rule 0.
//
// Known effects of rule 1: "can't" and "can’t" are two tokens each; Catalan
// "l·l" splits; Han and Hiragana give one code point per token; Thai and Lao
// give one base character plus its attached marks per token (WB4), not whole
// words; "Łódź" strips to "łodz" ("ł" has no decomposition). Also:
// - kNFKC runs per token, after segmentation (steps 1 and 4), so
//   compatibility-equivalent text can segment differently: "x²x" gives
//   [x, 2, x] ('²' is No, WB Other) but "x2x" gives [x2x]. NFKC output can
//   hold non-word characters ("⑴" gives "(1)", U+2488 gives "1.", U+00BD
//   gives "1⁄2"), and such a token does not tokenize back to itself ("(1)"
//   gives [1]). NFC has neither effect. Matching compatibility-equivalent
//   text would need NFKD before segmentation: a new rule, not rule 1.
// - Default-ignorable format characters (Cf: U+00AD soft hyphen, U+200C,
//   U+200D, U+2060, U+FEFF) that WB4 attaches inside a word stay in the token
//   under every option: strip drops Mn only and NFC/NFKC keep Cf. So
//   "pra<U+00AD>wo" never matches "prawo". Dropping them is an owner decision
//   for a new rule version.
// - With norm set and strip off, a run of more than 30 non-starters gets a
//   U+034F CGJ inserted (UAX #15 §13 stream-safe, the nf_normalize default),
//   so "a" + 40 x U+0301 under kNFC holds a CGJ after the 30th mark. strip
//   removes it (CGJ is Mn).
//
// SCRATCH: tokenize_next takes buf[buf_cap], buf_cap >= token_scratch_bound(o)
// (asserted; a release build returns 0 rather than write past buf_cap, which
// reads as "no tokens"). Consumers check tokenizer_options_valid(o, buf_cap)
// once per column, before the row loop, and refuse the column when it fails;
// otherwise a mis-sized arena silently indexes no words. It is
// split into two halves of H bytes that the stages ping-pong between; the
// token ends in buf[0..len). For the default options at max_token_bytes =
// kBloomWordMaxBytes, cursor + scratch fit kTokenStackScratchBytes (the
// static_assert below), so a consumer without an arena may keep both on the
// stack. norm/strip need far more (NFKC at 64 bytes: ~190 KB of scratch):
// G2CHK-1353/1354/1356 must use the default options or pass arena scratch of
// token_scratch_bound(o) bytes.
//
// CURSOR: token_cursor_init, then tokenize_next until it returns 0 (then 0
// again on every later call). The first call binds (s, len) and runs
// utf8_is_ascii once over the value; every later call must pass the same s
// and len (asserted; a release build keeps using the bound pair). The general
// path feeds kTokenizeChunkBytes at a time to segment_feed and carries the
// open segment's start across chunks. token_cursor_init zeroes only the
// fields before b[] (refill writes b[] before any read), so a cursor per short
// row costs offsetof(TokenCursor, b) bytes of stores (96 on arm64 clang), not
// sizeof(TokenCursor). The options and buf_cap are checked once, at bind, and
// latched; every later call must pass the same options and a buf_cap no
// smaller (asserted; a release build returns 0).
//
// SINGLE-NEEDLE MATCHING (has_word and similar): tokenize the needle once
// with the column's options; the haystack must be tokenized with the same
// options and each token compared with the needle token. Searching the raw
// haystack for the needle's folded bytes is NOT a valid filter: the haystack
// is unfolded and unnormalised ("latency_ms" is not a substring of
// "LATENCY_MS=3"; "strasse" is not in "x Straße y"). Rule-1 word boundaries
// cannot be confirmed locally around a hit either (WB4 skips Extend/Format
// backwards, RI pairs count from the run start, and WB6/7/11/12 hold a
// candidate for unbounded bytes), and no API does it.
//
// The one valid prefilter today: the ASCII word search token_match_one
// (bolt_text_search.h, compiled with ci = (fold != kNone)) decides an ASCII
// row exactly only when ALL of these hold: the needle is one [A-Za-z0-9_]+
// run (so it tokenizes to exactly one token), its length is
// < o.max_token_bytes and <= kTokenMaxNeedle. It is not exact otherwise:
// "e.g.", "latency ms" and "user_id=4711" tokenize to 2 tokens, which
// token_match_one matches as a bounded phrase; and a needle of max_token_bytes
// or more bytes matches a longer row word that truncates to the same bytes
// (max 64: "x"*64 is a token of "x"*65), which token_match_one rejects. Any
// other row, or any other needle, is tokenized. has_word defines a needle as
// exactly one token; a needle that tokenizes to 0 or 2+ tokens is the
// consumer's to define (phrase or AND semantics) in its own ticket. Tests:
// SingleNeedlePrefilterExactness. Cost of tokenizing every row
// (bench_text_tokenize, Release, Apple M-series, 96 B rows; varies with host
// load): about 0.7-1.1 ns/B on the ASCII path and ~3.8 ns/B on the general
// path, against ~0.17 ns/B for token_match_one.
//
// RULES: no exceptions, no heap, all fns noexcept, bounded loops, caller-owned
// output. Kernels may include the core; the core never includes kernels.

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "bolt/bolt_kernel_limits.h"
#include "bolt/bolt_port.h"
#include "bolt/unicode/bolt_unicode.h"

namespace bolt {
namespace kernels {
namespace text {

// Word-rule versions (persisted); a separate number space from Bloom tags.
inline constexpr uint32_t kWordRuleVersionAsciiV0 = 0;            // legacy [A-Za-z0-9_] runs, ASCII-lowered
inline constexpr char     kWordRuleNameAsciiV0[]  = "ascii-word-v0";
inline constexpr uint32_t kWordRuleVersion = 1;                   // this rule; persisted by every consumer
inline constexpr char     kWordRuleName[]  = "uax29-16.0.0-search-v1";

// All MidLetter, MidNum, MidNumLet and Single_Quote code points act as Other.
inline constexpr ::bolt::unicode::WordTailoring kSearchWordTailoringV1 = {
    kWordRuleVersion,
    ::bolt::unicode::wb_bit(::bolt::unicode::WordBreak::MidLetter) |
        ::bolt::unicode::wb_bit(::bolt::unicode::WordBreak::MidNum) |
        ::bolt::unicode::wb_bit(::bolt::unicode::WordBreak::MidNumLet) |
        ::bolt::unicode::wb_bit(::bolt::unicode::WordBreak::Single_Quote)};
static_assert((kSearchWordTailoringV1.wb_as_other & ~::bolt::unicode::kAllowedWbTailorMask) == 0,
              "search tailoring stays inside the allowed mask");

enum class TokenFold : uint8_t { kNone, kSimple, kFull };
enum class TokenNorm : uint8_t { kNone, kNFC, kNFKC };

struct TokenizerOptions {
    TokenFold fold = TokenFold::kFull;
    TokenNorm norm = TokenNorm::kNone;
    uint8_t   strip_diacritics = 0;
    uint32_t  max_token_bytes = 255;   // 1..kTokenMaxBytesCap
};

// One token: the source byte range of its whole word segment, the output
// length in buf[0..len), and whether the output was cut.
struct Token {
    uint32_t src_begin, src_end;
    uint32_t len;
    uint8_t  truncated;
};

struct TokenCursor {
    ::bolt::unicode::SegmentState seg;
    const char* s;
    uint32_t len;                // bound on the first tokenize_next; later calls must pass the same (asserted)
    uint32_t pos;                // next source byte to feed (ASCII path: next byte to scan)
    uint32_t nb, ib;             // boundaries in b[], next unread index
    uint32_t seg_start;          // start of the current, not yet closed segment (carried across chunks)
    uint32_t buf_cap;            // latched at bind; later calls must pass at least this much
    TokenizerOptions o;          // latched at bind; later calls must pass the same options
    uint8_t  bound, ascii, finished, _pad;   // bound: s/len/o latched; ascii: utf8_is_ascii(value); finished: segment_finish done
    uint64_t b[::bolt::unicode::kTokenizeChunkBytes + 2];   // segment_feed_bound(chunk) or segment_finish output; last member
};

namespace tokenize_detail {

namespace uc = ::bolt::unicode;

// nf_bound (bolt_unicode_normalize.h) as a constexpr; transform() asserts
// that both agree.
constexpr uint64_t nf_bound_c(bool compat, uint64_t len) noexcept {
    return len * (compat ? uc::kNfExpansionCompat : uc::kNfExpansionCanon) +
           2u * (len / uc::kNfStreamSafeRun + 1u);
}

constexpr bool needs_nf(const TokenizerOptions& o) noexcept {
    return o.norm != TokenNorm::kNone || o.strip_diacritics != 0;
}

// H = max(D, F, C), the size of one scratch half (contract §10).
constexpr uint64_t half_bytes(const TokenizerOptions& o) noexcept {
    const uint64_t s = uint64_t(uc::kTokenSrcFactor) * o.max_token_bytes;
    const bool compat = o.norm == TokenNorm::kNFKC;
    const uint64_t d = needs_nf(o) ? nf_bound_c(compat, s) : s;
    const uint64_t f = o.fold != TokenFold::kNone ? d * uc::kCaseExpansion : d;
    const uint64_t c = needs_nf(o) ? nf_bound_c(compat, f) : f;
    const uint64_t df = d > f ? d : f;
    return df > c ? df : c;
}

}  // namespace tokenize_detail

// Exact scratch size for options o: 2 * max(D, F, C) (contract §10).
constexpr uint64_t token_scratch_bound(const TokenizerOptions& o) noexcept {
    return 2u * tokenize_detail::half_bytes(o);
}

static_assert(token_scratch_bound(TokenizerOptions{TokenFold::kFull, TokenNorm::kNone, 0, kBloomWordMaxBytes}) ==
                  2u * ::bolt::unicode::kCaseExpansion * ::bolt::unicode::kTokenSrcFactor * kBloomWordMaxBytes,
              "default scratch at kBloomWordMaxBytes is 2 * H with H = F = 3 * 4 * 64");
static_assert(sizeof(TokenCursor) +
                      token_scratch_bound(TokenizerOptions{TokenFold::kFull, TokenNorm::kNone, 0,
                                                           kBloomWordMaxBytes}) <=
                  ::bolt::unicode::kTokenStackScratchBytes,
              "cursor + default scratch fit the stack budget of G2CHK-1353 add_bytes");

// True iff tokenize_next accepts o with a buffer of buf_cap bytes. Check it
// once per column before the row loop: a release-mode tokenize_next returns 0
// (end) on invalid options, indistinguishable from a value with no words.
// Also rejects enum values and strip_diacritics outside their ranges, so a
// corrupt or forward-version option tuple read from index metadata is refused
// rather than tokenized under another rule.
constexpr bool tokenizer_options_valid(const TokenizerOptions& o, uint64_t buf_cap) noexcept {
    return static_cast<uint8_t>(o.fold) <= static_cast<uint8_t>(TokenFold::kFull) &&
           static_cast<uint8_t>(o.norm) <= static_cast<uint8_t>(TokenNorm::kNFKC) && o.strip_diacritics <= 1u &&
           o.max_token_bytes >= 1u && o.max_token_bytes <= ::bolt::unicode::kTokenMaxBytesCap &&
           buf_cap >= token_scratch_bound(o);
}

static_assert(token_scratch_bound(TokenizerOptions{TokenFold::kFull, TokenNorm::kNFKC, 0, kBloomWordMaxBytes}) ==
                  188180u,
              "contract §10 figure: NFKC at kBloomWordMaxBytes needs about 188 KB of arena scratch");

static_assert(tokenizer_options_valid(TokenizerOptions{}, token_scratch_bound(TokenizerOptions{})),
              "default options are valid with exactly token_scratch_bound bytes");

// Zeroes the fields before b[] only: b[] is written by refill before any read
// (and never touched by the ASCII path), and zeroing its 2 KiB per row was
// half the ASCII path's cost on short values.
BOLT_FORCE_INLINE void token_cursor_init(TokenCursor* c) noexcept {
    static_assert(offsetof(TokenCursor, b) + sizeof(TokenCursor::b) == sizeof(TokenCursor),
                  "b[] is the last member of TokenCursor");
    static_assert(std::is_standard_layout_v<TokenCursor>, "offsetof(TokenCursor, b) needs a standard-layout type");
    assert(c != nullptr);
    // void*: TokenizerOptions has member initializers, so GCC's -Wclass-memaccess
    // would flag a typed pointer.
    std::memset(static_cast<void*>(c), 0, offsetof(TokenCursor, b));
    ::bolt::unicode::segment_init(&c->seg, ::bolt::unicode::BreakKind::kWord, &kSearchWordTailoringV1);
    assert(c->bound == 0 && c->finished == 0 && c->ib == 0 && c->nb == 0);
}

// The token predicate of rule 1: seg[0..n) holds a code point with gc in
// {L*, Nd, Nl, No, Pc}. Invalid subparts are U+FFFD (So): never word.
BOLT_FORCE_INLINE bool token_segment_is_word(const char* seg, uint32_t n) noexcept {
    namespace uc = ::bolt::unicode;
    assert(seg != nullptr || n == 0);
    constexpr uc::GcMask kWordGc = uc::kGcL | uc::kGcN | uc::gc_bit(uc::GeneralCategory::Pc);
    uint32_t pos = 0;
    for (uint32_t guard = 0; guard < n && pos < n; ++guard) {   // bounded: each step consumes >= 1 byte
        const uint8_t b = static_cast<uint8_t>(seg[pos]);
        if (b < 0x80u) {
            if ((b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_') return true;
            ++pos;
            continue;
        }
        const uc::Decoded d = uc::utf8_decode(seg, n, pos);
        assert(d.len >= 1 && pos + d.len <= n);
        if ((uc::gc_bit(uc::general_category(d.cp)) & kWordGc) != 0) return true;
        pos += d.len;
    }
    return false;
}

namespace tokenize_detail {

BOLT_FORCE_INLINE bool ascii_word_byte(uint8_t b) noexcept {
    return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_';
}

// Longest prefix of seg[0..n) of at most cap bytes that ends on a grapheme
// boundary (the segment read as a string of its own); when the first grapheme
// is longer than cap, the longest code-point-boundary prefix. n > cap >= 4.
// The view given to grapheme_next ends 4 bytes past cap, so every code point
// that starts at or before cap is whole and each boundary <= cap is exact
// (grapheme rules look at most one code point ahead). Work is O(cap).
BOLT_FORCE_INLINE uint32_t source_cut(const char* seg, uint32_t n, uint32_t cap) noexcept {
    assert(seg != nullptr && n > cap && cap >= 4u);
    const uint32_t view = n < cap + 4u ? n : cap + 4u;
    uint32_t cut = 0;
    for (uint32_t guard = 0; guard <= view && cut < view; ++guard) {   // bounded: boundaries strictly increase
        const uint32_t nx = uc::grapheme_next(seg, view, cut);
        assert(nx > cut);
        if (nx > cap) break;
        cut = nx;
    }
    if (cut > 0) return cut;
    for (uint32_t guard = 0; guard <= cap; ++guard) {   // bounded: each step consumes >= 1 byte
        const uc::Decoded d = uc::utf8_decode(seg, view, cut);
        if (cut + d.len > cap) break;
        cut += d.len;
    }
    assert(cut >= 1u && cut <= cap);
    return cut;
}

// Copies src[0..n) to dst, each invalid subpart as EF BF BD, stopping before
// the first code point that would pass lim bytes. Returns the bytes written;
// sets *cut when input was left over.
BOLT_FORCE_INLINE uint32_t copy_replacing(const char* BOLT_RESTRICT src, uint32_t n, char* BOLT_RESTRICT dst,
                                          uint32_t lim, uint8_t* BOLT_RESTRICT cut) noexcept {
    assert(src != nullptr && dst != nullptr && cut != nullptr);
    uint32_t i = 0, o = 0;
    for (uint32_t guard = 0; guard < n && i < n; ++guard) {   // bounded: each step consumes >= 1 byte
        const uc::Decoded d = uc::utf8_decode(src, n, i);
        const uint32_t w = d.ok ? d.len : 3u;   // U+FFFD is 3 bytes
        if (o + w > lim) break;
        if (d.ok) std::memcpy(dst + o, src + i, d.len);
        // Reachable: FFFD + WB4 Extend U+FF9E/FF9F (Lm), or FFFD ZWJ U+2139 (WB3c).
        else (void)uc::utf8_encode(uc::kReplacementChar, dst + o);
        o += w;
        i += d.len;
    }
    if (i < n) *cut = 1;
    assert(o <= lim);
    return o;
}

// Drops every gc Mn code point of the valid UTF-8 p[0..n), in place.
BOLT_FORCE_INLINE uint32_t strip_mn(char* BOLT_RESTRICT p, uint32_t n) noexcept {
    assert(p != nullptr || n == 0);
    uint32_t i = 0, o = 0;
    for (uint32_t guard = 0; guard < n && i < n; ++guard) {   // bounded: each step consumes >= 1 byte
        const uc::Decoded d = uc::utf8_decode(p, n, i);
        assert(d.ok);
        if (uc::general_category(d.cp) != uc::GeneralCategory::Mn) {
            std::memmove(p + o, p + i, d.len);
            o += d.len;
        }
        i += d.len;
    }
    assert(o <= n);
    return o;
}

// Longest prefix of the valid UTF-8 p[0..n) of at most lim bytes that ends
// on a code-point boundary.
BOLT_FORCE_INLINE uint32_t cp_prefix(const char* BOLT_RESTRICT p, uint32_t n, uint32_t lim) noexcept {
    assert(p != nullptr || n == 0);
    if (n <= lim) return n;
    uint32_t k = lim;
    for (uint32_t i = 0; i < 4u && k > 0 && (static_cast<uint8_t>(p[k]) & 0xC0u) == 0x80u; ++i) --k;   // bounded: 4
    assert(k <= lim);
    return k;
}

// Steps 1-4 on src[0..n) (n <= S), ping-ponging between the halves a and b
// (h bytes each). Returns the half holding the result; its length in *out_len.
BOLT_FORCE_INLINE const char* transform(const char* BOLT_RESTRICT src, uint32_t n, const TokenizerOptions& o,
                                        char* BOLT_RESTRICT a, char* BOLT_RESTRICT b, uint32_t h,
                                        uint32_t* BOLT_RESTRICT out_len) noexcept {
    assert(src != nullptr && a != nullptr && b != nullptr && out_len != nullptr);
    const bool nf = needs_nf(o);
    const bool compat = o.norm == TokenNorm::kNFKC;
    const char* cur = src;
    int64_t len = n;
    if (nf) {
        assert(nf_bound_c(compat, n) == uc::nf_bound(compat ? uc::NormForm::kNFKD : uc::NormForm::kNFD, n));
        len = uc::nf_normalize(compat ? uc::NormForm::kNFKD : uc::NormForm::kNFD, src, n, a, h);
        assert(len >= 0);
        if (len > 0 && o.strip_diacritics) len = strip_mn(a, static_cast<uint32_t>(len));
        cur = a;
    }
    if (len >= 0 && o.fold != TokenFold::kNone) {
        char* dst = cur == a ? b : a;
        const auto f = o.fold == TokenFold::kFull ? uc::CaseFolding::kFull : uc::CaseFolding::kSimple;
        len = uc::case_fold(cur, static_cast<uint32_t>(len), dst, h, f);
        assert(len >= 0);
        cur = dst;
    }
    if (len >= 0 && nf) {
        char* dst = cur == a ? b : a;
        len = uc::nf_normalize(compat ? uc::NormForm::kNFKC : uc::NormForm::kNFC, cur, static_cast<uint32_t>(len),
                               dst, h);
        assert(len >= 0);
        cur = dst;
    }
    *out_len = len < 0 ? 0u : static_cast<uint32_t>(len);   // release: a failed stage yields an empty (dropped) token
    return cur;
}

// Builds the token of the word segment s[beg..end) into buf[0..out->len).
// False: the output is empty (the caller drops the token).
BOLT_FORCE_INLINE bool emit_general(const char* BOLT_RESTRICT s, uint32_t beg, uint32_t end,
                                    const TokenizerOptions& o, Token* BOLT_RESTRICT out,
                                    char* BOLT_RESTRICT buf) noexcept {
    assert(s != nullptr && out != nullptr && buf != nullptr);
    assert(beg < end);
    const uint32_t src_cap = uc::kTokenSrcFactor * o.max_token_bytes;
    uint8_t cut = 0;
    uint32_t n = end - beg;
    if (n > src_cap) {
        n = source_cut(s + beg, n, src_cap);
        cut = 1;
    }
    uint32_t len;
    if (o.fold == TokenFold::kNone && !needs_nf(o)) {
        len = copy_replacing(s + beg, n, buf, o.max_token_bytes, &cut);
    } else {
        const uint32_t h = static_cast<uint32_t>(half_bytes(o));
        uint32_t tl = 0;
        const char* r = transform(s + beg, n, o, buf, buf + h, h, &tl);
        len = cp_prefix(r, tl, o.max_token_bytes);
        if (len < tl) cut = 1;
        if (r != buf) std::memcpy(buf, r, len);   // r == buf + h and len <= h: no overlap
    }
    out->src_begin = beg;
    out->src_end = end;
    out->len = len;
    out->truncated = cut;
    return len > 0;
}

// ASCII fast path: the next [A-Za-z0-9_] run from c->pos. 1 = token, 0 = end.
BOLT_FORCE_INLINE uint32_t next_ascii(TokenCursor* BOLT_RESTRICT c, const TokenizerOptions& o, Token* out,
                                      char* buf) noexcept {
    assert(c != nullptr && c->ascii == 1);
    assert(out != nullptr && buf != nullptr);
    const uint8_t* p = reinterpret_cast<const uint8_t*>(c->s);
    uint32_t i = c->pos;
    while (i < c->len && !ascii_word_byte(p[i])) ++i;   // bounded: len
    if (i >= c->len) {
        c->pos = c->len;
        return 0;
    }
    const uint32_t beg = i;
    while (i < c->len && ascii_word_byte(p[i])) ++i;    // bounded: len
    c->pos = i;
    const uint32_t n = i - beg;
    const uint32_t k = n < o.max_token_bytes ? n : o.max_token_bytes;
    const bool fold = o.fold != TokenFold::kNone;
    for (uint32_t j = 0; j < k; ++j) {                  // bounded: k <= max_token_bytes
        const uint8_t b = p[beg + j];
        buf[j] = static_cast<char>((fold && b >= 'A' && b <= 'Z') ? b + 32u : b);
    }
    out->src_begin = beg;
    out->src_end = i;
    out->len = k;
    out->truncated = k < n ? 1 : 0;
    return 1;
}

// Refills c->b from the segmenter: one chunk, or segment_finish at the end.
BOLT_FORCE_INLINE void refill(TokenCursor* c) noexcept {
    assert(c != nullptr && c->ib == c->nb && !c->finished);
    constexpr uint32_t kSlots = sizeof(c->b) / sizeof(c->b[0]);
    if (c->pos < c->len) {
        const uint32_t rem = c->len - c->pos;
        const uint32_t n = rem < uc::kTokenizeChunkBytes ? rem : uc::kTokenizeChunkBytes;
        assert(uc::segment_feed_bound(n) <= kSlots);
        c->nb = uc::segment_feed(&c->seg, c->s + c->pos, n, c->b, kSlots);
        c->pos += n;
    } else {
        assert(uc::segment_finish_bound() <= kSlots);
        c->nb = uc::segment_finish(&c->seg, c->b, kSlots);
        c->finished = 1;
    }
    c->ib = 0;
}

// General path: the next word segment from the segmenter. 1 = token, 0 = end.
BOLT_FORCE_INLINE uint32_t next_general(TokenCursor* BOLT_RESTRICT c, const TokenizerOptions& o, Token* out,
                                        char* buf) noexcept {
    assert(c != nullptr && c->bound);
    assert(out != nullptr && buf != nullptr);
    // bounded: each pass consumes one boundary (<= len of them) or one refill (<= len / chunk + 2)
    const uint64_t passes = 2u * uint64_t(c->len) + 4u;
    for (uint64_t guard = 0; guard < passes; ++guard) {
        if (c->ib < c->nb) {
            const uint32_t e = static_cast<uint32_t>(c->b[c->ib++]);
            const uint32_t beg = c->seg_start;
            assert(e > beg && e <= c->len);
            c->seg_start = e;
            if (token_segment_is_word(c->s + beg, e - beg) && emit_general(c->s, beg, e, o, out, buf)) return 1;
            continue;
        }
        if (c->finished) return 0;
        refill(c);
    }
    assert(false && "tokenize_next: pass bound exceeded");
    return 0;
}

BOLT_FORCE_INLINE bool options_same(const TokenizerOptions& a, const TokenizerOptions& b) noexcept {
    return a.fold == b.fold && a.norm == b.norm && a.strip_diacritics == b.strip_diacritics &&
           a.max_token_bytes == b.max_token_bytes;
}

// Binds the cursor to (s, len, o, buf_cap): ascii = utf8_is_ascii(s, len), or
// 0 when force_general (the tests and the benchmark drive the general path
// with it). o and buf_cap must already pass tokenizer_options_valid.
BOLT_FORCE_INLINE void bind(TokenCursor* c, const char* s, uint32_t len, const TokenizerOptions& o,
                            uint32_t buf_cap, bool force_general) noexcept {
    assert(c != nullptr && !c->bound);
    assert(s != nullptr || len == 0);
    assert(tokenizer_options_valid(o, buf_cap));
    c->s = s;
    c->len = len;
    c->o = o;
    c->buf_cap = buf_cap;
    c->ascii = (!force_general && ::bolt::unicode::utf8_is_ascii(s, len)) ? 1 : 0;
    c->bound = 1;
}

}  // namespace tokenize_detail

// The next token of s[0..len): 1 = token in buf[0..out->len), 0 = end
// (idempotent). tokenizer_options_valid(o, buf_cap) is asserted and checked
// once, on the binding call; later calls must pass the same o and a buf_cap
// no smaller (asserted). A release build returns 0 when any of these fails.
BOLT_FORCE_INLINE uint32_t tokenize_next(TokenCursor* BOLT_RESTRICT c, const char* BOLT_RESTRICT s, uint32_t len,
                                         const TokenizerOptions& o, Token* out, char* buf,
                                         uint32_t buf_cap) noexcept {
    assert(c != nullptr && out != nullptr && buf != nullptr);
    assert(tokenizer_options_valid(o, buf_cap));
    if (!c->bound) {
        if (!tokenizer_options_valid(o, buf_cap)) return 0;   // release: see tokenizer_options_valid
        tokenize_detail::bind(c, s, len, o, buf_cap, false);
    }
    assert(c->s == s && c->len == len);   // rebinding a cursor to another value is a caller bug
    assert(tokenize_detail::options_same(c->o, o) && buf_cap >= c->buf_cap);
    // release: options changed mid-value (a caller bug) would break the latched bound
    if (!tokenize_detail::options_same(c->o, o) || buf_cap < c->buf_cap) return 0;
    if (c->ascii) return tokenize_detail::next_ascii(c, o, out, buf);
    return tokenize_detail::next_general(c, o, out, buf);
}

}  // namespace text
}  // namespace kernels
}  // namespace bolt
