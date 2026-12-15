// bolt_text_bloom.h — per-page word filter kernels (G2CHK-1198, logs).
//
// A page of Utf8 rows is summarised as a split-block Bloom over its distinct
// words, so a reader can skip the page when a required word cannot be in it.
//
// WORD RULE: the one of bolt_text_search.h. A word byte is [A-Za-z0-9_]; every
// other byte, bytes >= 0x80 included, separates words. Words are ASCII
// case-folded to lower case before hashing, so a case-insensitive search uses
// the same filter. A word longer than kBloomWordMaxBytes is hashed on its first
// kBloomWordMaxBytes bytes (a prefix test: a necessary condition, so it never
// rejects a page that holds the word).
//
// HASH (persisted, never changes without a new algorithm tag): the folded bytes
// through bolt::hash_bytes_wyhash3_v1; a result of 0 is stored as 1 (0 marks an
// empty slot of the distinct-word set). The same value is probed with
// sbbf_fr_test.
//
// ALGORITHM TAG (G2CHK-1353): the rule above (words, folding, prefix cut, hash)
// is algorithm kBloomWordsAsciiV1. A stored filter names its tag; a writer takes
// the tag from configuration, a reader dispatches on the stored tag (never on its
// own default), so filters of different tags can sit side by side in one column.
// A query is hashed under one rule, the column's declared tag (BloomProbe), and
// probes only pages whose stored tag answers for that rule (today: the same
// tag); a page of any other or unknown tag admits. A word the query's rule
// cannot hash (for v1: any byte outside [A-Za-z0-9_], bytes >= 0x80 above all)
// never prunes: "cannot skip", never a false skip. See "Algorithm tags and
// dispatch" below for the cross-tag rule and how a tag is added.
//
// TAG 2, kBloomWordsUnicodeV2 "bloom-words-uax29-nfkccf-v2" (G2CHK-1353): the
// words are the tokens of search word rule 2, "uax29-16.0.0-nfkccf-v2"
// (bolt_text_tokenize.h: toNFKC_Casefold of the value, then UAX #29 words of
// Unicode 16.0.0 under kSearchWordTailoringV1), under exactly the options
// kBloomV2TokenOptions: fold kFull, norm kNone, strip_diacritics 0,
// max_token_bytes kBloomWordMaxBytes (64), the only tuple rule 2 accepts at 64.
// A token is already folded and cut to at most 64 bytes at a code-point
// boundary (a longer word is hashed on that prefix: a necessary condition, as
// for v1); its bytes go through hash_bytes_wyhash3_v1 unchanged (0 stored as
// 1). A query word is answerable iff rule 2 cuts it, alone, into exactly one
// token spanning all of its bytes; the probe hashes that token. On all-ASCII
// input rule 2 equals rule 0 lowered (the tokenizer's ASCII invariant), so a
// v2 hash of an ASCII word equals its v1 hash; the tags still never answer
// for each other (a page's non-ASCII text splits differently under them).
// The writer keeps a TokenCursor and kBloomV2Scratch bytes on the stack (both
// within kTokenStackScratchBytes, asserted).
//
// Nothing allocates: the caller owns the slot array and the block array.
#pragma once

#include "bolt/bolt_kernel_limits.h"
#include <cassert>
#include <cstdint>
#include <cstring>

#include "bolt/bolt_hash.h"
#include "bolt/bolt_port.h"
#include "bolt/bolt_types.h"
#include "bolt/join/bolt_sbbf.h"
#include "bolt/kernels/bolt_text_tokenize.h"

namespace bolt {
namespace kernels {
namespace text {


BOLT_FORCE_INLINE bool bloom_is_word_byte(uint8_t b) noexcept {
    return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_';
}

// Hash of one word (any case); len >= 1. The value stored in, and probed
// against, a page filter.
BOLT_FORCE_INLINE uint64_t bloom_word_hash(const uint8_t* w, uint32_t len) noexcept {
    assert(w != nullptr && len >= 1u);
    uint8_t buf[kBloomWordMaxBytes];
    const uint32_t n = len < kBloomWordMaxBytes ? len : kBloomWordMaxBytes;
    for (uint32_t i = 0; i < n; ++i) {                  // bounded: kBloomWordMaxBytes
        const uint8_t b = w[i];
        buf[i] = (b >= 'A' && b <= 'Z') ? static_cast<uint8_t>(b + 32) : b;
    }
    const uint64_t h = hash_bytes_wyhash3_v1(buf, n);
    return h == 0u ? 1u : h;
}

// Open-addressing set of word hashes. `slots` is zeroed by the caller, a power
// of two long (mask + 1); `limit` < mask + 1 bounds the distinct words held.
struct WordSet {
    uint64_t* slots;
    uint32_t  mask;
    uint32_t  count;
    uint32_t  limit;
    uint32_t  _pad;
};

BOLT_FORCE_INLINE void wordset_init(WordSet* s, uint64_t* slots, uint32_t cap_pow2, uint32_t limit) noexcept {
    assert(s != nullptr && slots != nullptr);
    assert(cap_pow2 >= 2u && (cap_pow2 & (cap_pow2 - 1u)) == 0u && limit < cap_pow2);
    std::memset(slots, 0, size_t{cap_pow2} * sizeof(uint64_t));
    s->slots = slots;
    s->mask = cap_pow2 - 1u;
    s->count = 0;
    s->limit = limit;
    s->_pad = 0;
}

// False: a new word would pass `limit` (the set is left unchanged).
BOLT_FORCE_INLINE bool wordset_add(WordSet* s, uint64_t h) noexcept {
    assert(s != nullptr && h != 0u);
    uint32_t i = static_cast<uint32_t>(h >> 32) & s->mask;
    for (;;) {                                          // bounded: limit < capacity, so a slot is free
        const uint64_t v = s->slots[i];
        if (v == h) return true;
        if (v == 0u) break;
        i = (i + 1u) & s->mask;
    }
    if (s->count >= s->limit) return false;
    s->slots[i] = h;
    ++s->count;
    return true;
}

// The words of bytes[0, n) into the set. False: the set filled.
BOLT_FORCE_INLINE bool words_add_bytes(const uint8_t* b, uint32_t n, WordSet* s) noexcept {
    assert(b != nullptr || n == 0u);
    uint32_t i = 0;
    while (i < n) {                                     // bounded: n
        while (i < n && !bloom_is_word_byte(b[i])) ++i;
        const uint32_t beg = i;
        while (i < n && bloom_is_word_byte(b[i])) ++i;
        if (i > beg && !wordset_add(s, bloom_word_hash(b + beg, i - beg))) return false;
    }
    return true;
}

BOLT_FORCE_INLINE bool row_valid_bit(const uint8_t* validity, int64_t off, int64_t r) noexcept {
    if (validity == nullptr) return true;
    const int64_t bit = off + r;
    return ((validity[bit >> 3] >> (bit & 7)) & 1u) != 0u;
}

// Rows of a flat StringView column (inline up to 12 bytes, else in `overflow`),
// each through Rule::add_bytes.
template <typename Rule>
BOLT_FORCE_INLINE bool words_add_views_r(const StringView* v, const uint8_t* validity, int64_t voff, int64_t n,
                                         const char* overflow, WordSet* s) noexcept {
    assert(v != nullptr || n == 0);
    assert(s != nullptr);
    for (int64_t r = 0; r < n; ++r) {                   // bounded: n
        if (!row_valid_bit(validity, voff, r)) continue;
        const uint32_t len = v[r].length;
        if (len == 0u) continue;
        const char* p = len <= 12u ? v[r].prefix : overflow + v[r].ref.offset;
        assert(len <= 12u || overflow != nullptr);
        if (!Rule::add_bytes(reinterpret_cast<const uint8_t*>(p), len, s)) return false;
    }
    return true;
}

// Rows of a VarBinary column: row r spans payload[offs[r], offs[r + 1]).
template <typename Rule>
BOLT_FORCE_INLINE bool words_add_offsets_r(const uint8_t* payload, const int32_t* offs, const uint8_t* validity,
                                           int64_t voff, int64_t n, WordSet* s) noexcept {
    assert(offs != nullptr || n == 0);
    assert(s != nullptr);
    for (int64_t r = 0; r < n; ++r) {                   // bounded: n
        if (!row_valid_bit(validity, voff, r)) continue;
        const int32_t a = offs[r], e = offs[r + 1];
        assert(a >= 0 && e >= a);
        if (e == a) continue;
        if (!Rule::add_bytes(payload + a, static_cast<uint32_t>(e - a), s)) return false;
    }
    return true;
}

// The v1 rule (kBloomWordsAsciiV1): the word rule, folding and hash above.
struct BloomRuleAsciiV1 {
    static constexpr uint8_t kTag = 1;                  // kBloomWordsAsciiV1
    // Writer: the words of bytes[0, n) into the set. False: the set filled.
    static BOLT_FORCE_INLINE bool add_bytes(const uint8_t* b, uint32_t n, WordSet* s) noexcept {
        return words_add_bytes(b, n, s);
    }
    // Query: the hash of one required word. False when a v1 filter cannot answer
    // for it: a byte outside [A-Za-z0-9_] means the text holding the word was
    // cut into other v1 words (or none), so its whole-word hash is in no v1 page
    // and probing it would skip pages that match.
    static BOLT_FORCE_INLINE bool query_hash(const uint8_t* w, uint32_t len, uint64_t* h) noexcept {
        assert(h != nullptr);
        assert(w != nullptr || len == 0u);
        if (len == 0u) return false;
        for (uint32_t i = 0; i < len; ++i)              // bounded: len
            if (!bloom_is_word_byte(w[i])) return false;
        *h = bloom_word_hash(w, len);
        return true;
    }
};

// ---- Tag 2: word rule 2 tokens (G2CHK-1353) ----------------------------------

// The one option tuple of tag 2 (persisted with the tag: changing any field is a new tag).
inline constexpr TokenizerOptions kBloomV2TokenOptions = {TokenFold::kFull, TokenNorm::kNone, 0, kBloomWordMaxBytes,
                                                          kWordRuleVersionV2};
inline constexpr uint32_t kBloomV2Scratch = static_cast<uint32_t>(token_scratch_bound(kBloomV2TokenOptions));
static_assert(tokenizer_options_valid(kBloomV2TokenOptions, kBloomV2Scratch), "tag 2 options are valid rule 2 options");
static_assert(kBloomV2Scratch == kBloomWordMaxBytes + 714u, "tag 2 scratch: a 64-byte token plus one unit's mapping");
static_assert(sizeof(TokenCursor) + kBloomV2Scratch <= ::bolt::unicode::kTokenStackScratchBytes,
              "tag 2 keeps its cursor and scratch on the stack");

// Hash of one rule-2 token (already folded, 1..kBloomWordMaxBytes bytes): no further folding.
BOLT_FORCE_INLINE uint64_t bloom_token_hash(const char* t, uint32_t len) noexcept {
    assert(t != nullptr && len >= 1u);
    assert(len <= kBloomWordMaxBytes);
    const uint64_t h = hash_bytes_wyhash3_v1(t, len);
    return h == 0u ? 1u : h;
}

// The v2 rule (kBloomWordsUnicodeV2): word rule 2 tokens at kBloomV2TokenOptions, hashed by bloom_token_hash.
struct BloomRuleUnicodeV2 {
    static constexpr uint8_t kTag = 2;                  // kBloomWordsUnicodeV2
    // Writer: the tokens of bytes[0, n) into the set. False: the set filled.
    static BOLT_FORCE_INLINE bool add_bytes(const uint8_t* b, uint32_t n, WordSet* s) noexcept {
        assert(b != nullptr || n == 0u);
        assert(s != nullptr);
        TokenCursor c;
        char buf[kBloomV2Scratch];
        Token t;
        token_cursor_init(&c);
        const char* v = reinterpret_cast<const char*>(b);
        // bounded: every token holds >= 1 mapped byte, and the mapping of n bytes is at most nfkc_casefold_bound(n)
        const uint64_t cap = ::bolt::unicode::nfkc_casefold_bound(n) + 1u;
        for (uint64_t k = 0; k < cap; ++k) {
            if (tokenize_next(&c, v, n, kBloomV2TokenOptions, &t, buf, kBloomV2Scratch) == 0u) return true;
            assert(t.len >= 1u && t.len <= kBloomWordMaxBytes);
            if (!wordset_add(s, bloom_token_hash(buf, t.len))) return false;
        }
        assert(false && "rule 2 tokenizer passed its token bound");
        return false;                                   // release: no filter for the page (admits it)
    }
    // Query: the hash of one required word. False unless rule 2 cuts the word, alone, into exactly one token that
    // spans all of its bytes: anything else ("foo.bar", "x y", "1/2", a leading or trailing separator) is not one
    // token of any page, and a hash of a part would skip pages that match.
    static BOLT_FORCE_INLINE bool query_hash(const uint8_t* w, uint32_t len, uint64_t* h) noexcept {
        assert(h != nullptr);
        assert(w != nullptr || len == 0u);
        if (len == 0u) return false;
        TokenCursor c;
        char buf[kBloomV2Scratch];
        Token t;
        token_cursor_init(&c);
        const char* v = reinterpret_cast<const char*>(w);
        if (tokenize_next(&c, v, len, kBloomV2TokenOptions, &t, buf, kBloomV2Scratch) == 0u) return false;
        if (t.src_begin != 0u || t.src_end != len) return false;
        const uint64_t hv = bloom_token_hash(buf, t.len);
        if (tokenize_next(&c, v, len, kBloomV2TokenOptions, &t, buf, kBloomV2Scratch) != 0u) return false;
        *h = hv;
        return true;
    }
};

// The v1 entry points (G2CHK-1198), unchanged.
BOLT_FORCE_INLINE bool words_add_views(const StringView* v, const uint8_t* validity, int64_t voff, int64_t n,
                                       const char* overflow, WordSet* s) noexcept {
    return words_add_views_r<BloomRuleAsciiV1>(v, validity, voff, n, overflow, s);
}
BOLT_FORCE_INLINE bool words_add_offsets(const uint8_t* payload, const int32_t* offs, const uint8_t* validity,
                                         int64_t voff, int64_t n, WordSet* s) noexcept {
    return words_add_offsets_r<BloomRuleAsciiV1>(payload, offs, validity, voff, n, s);
}

// Every hash of the set into the (zeroed) blocks.
BOLT_FORCE_INLINE void wordset_fill_bloom(const WordSet& s, SbbfBlock* blocks, uint32_t num_blocks) noexcept {
    assert(blocks != nullptr && num_blocks >= 1u);
    SplitBlockBloomFr bf{blocks, num_blocks};
    for (uint32_t i = 0; i <= s.mask; ++i)              // bounded: capacity
        if (s.slots[i] != 0u) sbbf_fr_add(bf, s.slots[i]);
}

// True when every word hash may be in the filter (AND). No false negatives.
BOLT_FORCE_INLINE bool bloom_has_all(const SbbfBlock* blocks, uint32_t num_blocks, const uint64_t* hashes,
                                     uint32_t n) noexcept {
    assert(blocks != nullptr && num_blocks >= 1u && (hashes != nullptr || n == 0u));
    SplitBlockBloomFr bf{const_cast<SbbfBlock*>(blocks), num_blocks};
    for (uint32_t i = 0; i < n; ++i)                    // bounded: n
        if (!sbbf_fr_test(bf, hashes[i])) return false;
    return true;
}

// ---- Algorithm tags and dispatch (G2CHK-1353) -------------------------------
//
// Tags are persisted: a registered rule never changes; a new word rule, folding
// or hash is a new tag. Registry (also BOLT_DECISION_LOG.md, G2CHK-1353):
//   0  kBloomWordAlgoNone   no filter
//   1  kBloomWordsAsciiV1   fixed for good: the G2CHK-1198 rule above
//   2  kBloomWordsUnicodeV2 fixed for good: word rule 2 tokens (TAG 2 above)
// To add one: a
// rule struct like BloomRuleAsciiV1 (kTag, add_bytes, query_hash), its
// enumerator below, a case in each switch of this section, and
// kBloomWordAlgoMax raised. Tags are dense: every tag in 1..kBloomWordAlgoMax
// is registered (consumers static_assert their own per-tag tables over it).
//
// CROSS-TAG RULE: a query's words are words of ONE rule, the column's declared
// tag (BloomProbe::tag), and its hashes may test a page only when the page's
// stored tag answers for that rule (bloom_tag_answers). Today only a tag
// answers for itself; a page of any other tag admits. Two rules disagree on
// what a word is (a folding rule maps "Straße" to "strasse", which v1 cuts into
// "stra" + "e"; UAX #29 keeps "foo.bar" whole, v1 cuts it), so a word valid
// under one rule says nothing about a page filtered under another. A pair may
// join the table only with a proof that the page rule keeps every token the
// query rule makes, and then the probe must also carry that page rule's hashes.
enum BloomWordAlgo : uint8_t {
    kBloomWordAlgoNone = 0,     // no filter
    kBloomWordsAsciiV1 = 1,     // [A-Za-z0-9_] words, ASCII-folded, 64-byte prefix, hash_bytes_wyhash3_v1
    kBloomWordsUnicodeV2 = 2,   // word rule 2 tokens (NFKC_CF, UAX #29), 64-byte cut, hash_bytes_wyhash3_v1
};
inline constexpr uint8_t kBloomWordAlgoMax = kBloomWordsUnicodeV2;   // the highest registered tag
static_assert(BloomRuleAsciiV1::kTag == kBloomWordsAsciiV1, "the v1 rule carries tag 1");
static_assert(BloomRuleUnicodeV2::kTag == kBloomWordsUnicodeV2, "the v2 rule carries tag 2");

inline constexpr char kBloomWordAlgoNameAsciiV1[] = "bloom-words-ascii-v1";            // word rule ascii-word-v0
inline constexpr char kBloomWordAlgoNameUnicodeV2[] = "bloom-words-uax29-nfkccf-v2";   // word rule uax29-16.0.0-nfkccf-v2

constexpr bool bloom_algo_known(uint8_t tag) noexcept {
    switch (tag) {
    case kBloomWordsAsciiV1: return true;
    case kBloomWordsUnicodeV2: return true;
    default: return false;
    }
}

// The tag's name, for refusals ("?" when unknown).
constexpr const char* bloom_algo_name(uint8_t tag) noexcept {
    switch (tag) {
    case kBloomWordsAsciiV1: return kBloomWordAlgoNameAsciiV1;
    case kBloomWordsUnicodeV2: return kBloomWordAlgoNameUnicodeV2;
    default: return "?";
    }
}

// May hashes made under query tag `query` test a page stored under tag `page`?
// The cross-rule table: identity only, and only for a registered tag. Any pair
// not listed cannot answer (the page admits).
constexpr bool bloom_tag_answers(uint8_t query, uint8_t page) noexcept {
    return query == page && bloom_algo_known(page);
}

// Writer: the page's words under `tag`. False: the set filled, or the tag is
// unknown (the caller records no filter for the page, which admits it).
BOLT_FORCE_INLINE bool words_add_views_algo(uint8_t tag, const StringView* v, const uint8_t* validity, int64_t voff,
                                            int64_t n, const char* overflow, WordSet* s) noexcept {
    assert(s != nullptr);
    switch (tag) {
    case kBloomWordsAsciiV1: return words_add_views_r<BloomRuleAsciiV1>(v, validity, voff, n, overflow, s);
    case kBloomWordsUnicodeV2: return words_add_views_r<BloomRuleUnicodeV2>(v, validity, voff, n, overflow, s);
    default: return false;
    }
}
BOLT_FORCE_INLINE bool words_add_offsets_algo(uint8_t tag, const uint8_t* payload, const int32_t* offs,
                                              const uint8_t* validity, int64_t voff, int64_t n, WordSet* s) noexcept {
    assert(s != nullptr);
    switch (tag) {
    case kBloomWordsAsciiV1: return words_add_offsets_r<BloomRuleAsciiV1>(payload, offs, validity, voff, n, s);
    case kBloomWordsUnicodeV2: return words_add_offsets_r<BloomRuleUnicodeV2>(payload, offs, validity, voff, n, s);
    default: return false;
    }
}

// Query: the hash of one required word under `tag`. False when that tag cannot
// answer for the word (or the tag is unknown). Also the validity test of a
// query word against a column's declared rule: a word no page of the declared
// tag could ever hold is refused by the caller. The input is one token already
// cut under this rule: a rule's query_hash folds and hashes it, and never
// re-segments it (one probe word is one hash; a rule that would split an input
// word into several tokens needs the caller to cut first).
BOLT_FORCE_INLINE bool bloom_query_word_hash(uint8_t tag, const uint8_t* w, uint32_t len, uint64_t* h) noexcept {
    assert(h != nullptr);
    assert(w != nullptr || len == 0u);
    switch (tag) {
    case kBloomWordsAsciiV1: return BloomRuleAsciiV1::query_hash(w, len, h);
    case kBloomWordsUnicodeV2: return BloomRuleUnicodeV2::query_hash(w, len, h);
    default: return false;
    }
}

// A query (AND of required words) under one rule, the column's declared tag,
// built once per query. hashes holds n <= n_words hashes: the words `tag`
// answers for. A word left out only makes the probe weaker (a subset of the
// required words is a sound hint), never wrong.
struct BloomProbe {
    uint64_t* hashes;    // `cap` slots
    uint32_t  n;         // hashes held
    uint32_t  n_words;   // words added
    uint32_t  cap;       // words the probe can hold
    uint8_t   tag;       // the query's rule (BloomWordAlgo)
    uint8_t   _pad[3];
};

// Slots a probe of `cap` words needs (the caller owns them).
BOLT_FORCE_INLINE uint64_t bloom_probe_slots(uint32_t cap) noexcept {
    return uint64_t{cap};
}

BOLT_FORCE_INLINE void bloom_probe_init(BloomProbe* p, uint8_t tag, uint64_t* slots, uint32_t cap) noexcept {
    assert(p != nullptr);
    assert(slots != nullptr || cap == 0u);
    std::memset(p, 0, sizeof(*p));
    p->hashes = slots;
    p->cap = cap;
    p->tag = tag;
}

// One required word under rule `Rule` (whose tag the probe carries). False:
// the probe is full (the word is not added).
template <typename Rule>
BOLT_FORCE_INLINE bool bloom_probe_add_r(BloomProbe* p, const uint8_t* w, uint32_t len) noexcept {
    assert(p != nullptr && p->tag == Rule::kTag);
    assert(w != nullptr || len == 0u);
    if (p->n_words >= p->cap) return false;
    uint64_t h = 0;
    if (Rule::query_hash(w, len, &h)) p->hashes[p->n++] = h;
    ++p->n_words;
    assert(p->n <= p->n_words && p->n_words <= p->cap);
    return true;
}

// One required word under the probe's tag. False: the probe is full. A word
// the tag cannot answer for (or an unknown tag) is counted and not hashed.
BOLT_FORCE_INLINE bool bloom_probe_add(BloomProbe* p, const uint8_t* w, uint32_t len) noexcept {
    assert(p != nullptr);
    assert(w != nullptr || len == 0u);
    switch (p->tag) {
    case kBloomWordsAsciiV1: return bloom_probe_add_r<BloomRuleAsciiV1>(p, w, len);
    case kBloomWordsUnicodeV2: return bloom_probe_add_r<BloomRuleUnicodeV2>(p, w, len);
    default:
        if (p->n_words >= p->cap) return false;
        ++p->n_words;
        return true;
    }
}

// May a page whose filter has tag `tag` hold every required word? True unless
// proven no: a tag that does not answer for the probe's rule (another rule, or
// unknown), or no word hashed, admits the page.
BOLT_FORCE_INLINE bool bloom_probe_page(const BloomProbe& p, uint8_t tag, const SbbfBlock* blocks,
                                        uint32_t num_blocks) noexcept {
    assert(blocks != nullptr && num_blocks >= 1u);
    assert(p.n <= p.cap);
    if (!bloom_tag_answers(p.tag, tag) || p.n == 0u) return true;
    assert(p.hashes != nullptr);
    return bloom_has_all(blocks, num_blocks, p.hashes, p.n);
}

// May a page that holds no word at all under `tag` hold every required word?
// Only when no hashed word can be tested against it (a word its rule cannot
// answer for may still be in the page's text: v1 keeps no non-ASCII word).
BOLT_FORCE_INLINE bool bloom_probe_empty_page(const BloomProbe& p, uint8_t tag) noexcept {
    assert(p.n <= p.n_words && p.n_words <= p.cap);
    if (!bloom_tag_answers(p.tag, tag)) return true;
    return p.n == 0u;
}

}  // namespace text
}  // namespace kernels
}  // namespace bolt
