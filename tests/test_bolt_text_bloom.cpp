// test_bolt_text_bloom.cpp — per-page word filter: the v1 rule through the
// algorithm-tag dispatch (G2CHK-1353), its persisted hash pinned to literal
// values from origin/main (b4fef1e), the "cannot skip" property of a v1 page
// probed with a word v1 cannot answer for (non-ASCII bytes), and the cross-tag
// rule: a page stored under another rule than the query's admits. Tag 2
// (kBloomWordsUnicodeV2, word rule 2 tokens): query-word acceptance, the ASCII
// identity with v1 hashes, pinned v2 hashes, a never-false-skip model over
// Unicode text, and v1/v2 pages side by side.

#include "bolt/kernels/bolt_text_bloom.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <gtest/gtest.h>
#include <random>
#include <string>
#include <vector>

using namespace bolt;
using namespace bolt::kernels::text;

namespace {

const uint8_t* u8(const std::string& s) { return reinterpret_cast<const uint8_t*>(s.data()); }

struct Page {
    std::vector<uint64_t> slots;
    std::vector<SbbfBlock> blocks;
    uint32_t words = 0;
    bool full = false;
};

// One page of rows under `tag` (VarBinary layout), into a filter at 10 bits/word.
Page build(uint8_t tag, const std::vector<std::string>& rows) {
    Page p;
    p.slots.assign(1024, 0);
    std::string pool;
    std::vector<int32_t> offs;
    for (const auto& r : rows) { offs.push_back(static_cast<int32_t>(pool.size())); pool += r; }
    offs.push_back(static_cast<int32_t>(pool.size()));
    WordSet s;
    wordset_init(&s, p.slots.data(), 1024, 900);
    p.full = !words_add_offsets_algo(tag, u8(pool), offs.data(), nullptr, 0, static_cast<int64_t>(rows.size()), &s);
    p.words = s.count;
    if (p.words != 0u) {
        const uint32_t nb = sbbf_fr_blocks_for(s.count, 10u, 1u);
        p.blocks.assign(nb, SbbfBlock{});
        wordset_fill_bloom(s, p.blocks.data(), nb);
    }
    return p;
}

// What a reader does with a page of tag `tag`.
bool may_have(const Page& pg, uint8_t tag, const BloomProbe& q) {
    if (pg.words == 0u) return bloom_probe_empty_page(q, tag);
    return bloom_probe_page(q, tag, pg.blocks.data(), static_cast<uint32_t>(pg.blocks.size()));
}

struct Probe {
    std::vector<uint64_t> slots;
    BloomProbe p{};
    explicit Probe(const std::vector<std::string>& words, uint8_t tag = kBloomWordsAsciiV1) {
        slots.assign(static_cast<size_t>(bloom_probe_slots(static_cast<uint32_t>(words.size()) + 1u)), 0);
        bloom_probe_init(&p, tag, slots.data(), static_cast<uint32_t>(words.size()) + 1u);
        for (const auto& w : words) EXPECT_TRUE(bloom_probe_add(&p, u8(w), static_cast<uint32_t>(w.size())));
    }
};

}  // namespace

TEST(TextBloom, TagRegistry) {
    static_assert(bloom_algo_known(kBloomWordsAsciiV1) && bloom_tag_answers(kBloomWordsAsciiV1, kBloomWordsAsciiV1));
    for (uint32_t t = 1; t <= kBloomWordAlgoMax; ++t) EXPECT_TRUE(bloom_algo_known(static_cast<uint8_t>(t)));   // dense
    EXPECT_STREQ(bloom_algo_name(kBloomWordsAsciiV1), "bloom-words-ascii-v1");
    EXPECT_STREQ(bloom_algo_name(kBloomWordsUnicodeV2), "bloom-words-uax29-nfkccf-v2");
    EXPECT_EQ(unsigned{kBloomWordsUnicodeV2}, 2u);
    EXPECT_EQ(unsigned{kBloomWordAlgoMax}, 2u);
    EXPECT_TRUE(bloom_algo_known(kBloomWordsUnicodeV2));
    EXPECT_TRUE(bloom_tag_answers(kBloomWordsUnicodeV2, kBloomWordsUnicodeV2));
    EXPECT_FALSE(bloom_tag_answers(kBloomWordsUnicodeV2, kBloomWordsAsciiV1));
    EXPECT_FALSE(bloom_tag_answers(kBloomWordsAsciiV1, kBloomWordsUnicodeV2));
    EXPECT_STREQ(bloom_algo_name(200), "?");
    EXPECT_FALSE(bloom_algo_known(kBloomWordAlgoNone));
    EXPECT_TRUE(bloom_algo_known(kBloomWordsAsciiV1));
    EXPECT_FALSE(bloom_algo_known(static_cast<uint8_t>(kBloomWordAlgoMax + 1u)));
    EXPECT_FALSE(bloom_algo_known(255));
    uint64_t h = 0;
    EXPECT_FALSE(bloom_query_word_hash(255, u8("abc"), 3, &h));
    WordSet s;
    uint64_t slots[32];
    wordset_init(&s, slots, 32, 16);
    const int32_t offs[2] = {0, 3};
    EXPECT_FALSE(words_add_offsets_algo(255, u8("abc"), offs, nullptr, 0, 1, &s));   // unknown: no filter
}

// The tag-dispatched v1 path is byte-identical to the G2CHK-1198 entry points (the persisted hash cannot move).
TEST(TextBloom, V1DispatchIdenticalToLegacy) {
    std::mt19937_64 r(5);
    const char* alpha = "abcXYZ_09 ./-\xc3\xa9\xc5\xbc";
    for (int it = 0; it < 200; ++it) {
        std::string row;
        const int n = static_cast<int>(r() % 120);
        for (int i = 0; i < n; ++i) row += alpha[r() % std::strlen(alpha)];
        uint64_t a_slots[256], b_slots[256];
        WordSet a, b;
        wordset_init(&a, a_slots, 256, 200);
        wordset_init(&b, b_slots, 256, 200);
        const int32_t offs[2] = {0, static_cast<int32_t>(row.size())};
        const bool ra = words_add_offsets(u8(row), offs, nullptr, 0, 1, &a);
        const bool rb = words_add_offsets_algo(kBloomWordsAsciiV1, u8(row), offs, nullptr, 0, 1, &b);
        ASSERT_EQ(ra, rb);
        ASSERT_EQ(a.count, b.count);
        ASSERT_EQ(0, std::memcmp(a_slots, b_slots, sizeof(a_slots)));
    }
    // The query hash of an ASCII word is bloom_word_hash, case-folded.
    uint64_t h = 0;
    ASSERT_TRUE(bloom_query_word_hash(kBloomWordsAsciiV1, u8("HeLLo_9"), 7, &h));
    EXPECT_EQ(h, bloom_word_hash(u8("hello_9"), 7));
}

// v1 answers only for [A-Za-z0-9_] words.
TEST(TextBloom, V1QueryWordAcceptance) {
    uint64_t h = 0;
    EXPECT_TRUE(bloom_query_word_hash(kBloomWordsAsciiV1, u8("abc"), 3, &h));
    EXPECT_FALSE(bloom_query_word_hash(kBloomWordsAsciiV1, u8("abc"), 0, &h));
    EXPECT_FALSE(bloom_query_word_hash(kBloomWordsAsciiV1, u8("has space"), 9, &h));
    const std::string zolw = "\xc5\xbc\xc3\xb3\xc5\x82w";   // żółw
    EXPECT_FALSE(bloom_query_word_hash(kBloomWordsAsciiV1, u8(zolw), static_cast<uint32_t>(zolw.size()), &h));
    const std::string kradziez = "kradzie\xc5\xbc";           // kradzież
    EXPECT_FALSE(bloom_query_word_hash(kBloomWordsAsciiV1, u8(kradziez), static_cast<uint32_t>(kradziez.size()), &h));
}

// A v1 page probed with a non-ASCII word never skips on it, including a page that holds no v1 word at all.
TEST(TextBloom, V1NonAsciiWordCannotSkip) {
    const std::string zolw = "\xc5\xbc\xc3\xb3\xc5\x82w";
    const std::string kradziez = "Kradzie\xc5\xbc";
    const Page only_unicode = build(kBloomWordsAsciiV1, {"\xc5\xbc\xc3\xb3\xc5\x82", "\xc5\x81\xc3\xb3\xc5\xba"});
    ASSERT_EQ(only_unicode.words, 0u);                          // v1 keeps no word of "żół" / "Łóź"
    const Page mixed = build(kBloomWordsAsciiV1, {"kot i " + zolw, kradziez + " roweru"});
    ASSERT_GT(mixed.words, 0u);
    {
        Probe q({zolw});
        EXPECT_EQ(q.p.n_words, 1u);
        EXPECT_EQ(q.p.n, 0u);
        EXPECT_TRUE(may_have(only_unicode, kBloomWordsAsciiV1, q.p));
        EXPECT_TRUE(may_have(mixed, kBloomWordsAsciiV1, q.p));
    }
    {
        Probe q({"kradzie\xc5\xbc"});                             // the v1 page holds "kradzie", not the word
        EXPECT_TRUE(may_have(mixed, kBloomWordsAsciiV1, q.p));
    }
    {   // an ASCII word alongside still prunes; dropped non-ASCII words weaken, never break, the AND
        Probe present({zolw, "KOT"});
        EXPECT_EQ(present.p.n, 1u);
        EXPECT_TRUE(may_have(mixed, kBloomWordsAsciiV1, present.p));
        Probe absent({zolw, "absentword123"});
        ASSERT_EQ(absent.p.n, 1u);                               // only the ASCII word is hashed
        uint64_t h = 0;
        ASSERT_TRUE(bloom_query_word_hash(kBloomWordsAsciiV1, u8("absentword123"), 13, &h));
        const bool direct = bloom_has_all(mixed.blocks.data(), static_cast<uint32_t>(mixed.blocks.size()), &h, 1u);
        EXPECT_EQ(may_have(mixed, kBloomWordsAsciiV1, absent.p), direct);   // the probe is exactly the ASCII test
        EXPECT_FALSE(may_have(only_unicode, kBloomWordsAsciiV1, absent.p));   // empty page, an answerable word
    }
}

// Model: random rows over ASCII and Polish words; for every query (ASCII or not), a page that holds a row
// containing all the query words as whole words (byte-exact, case-folded for ASCII) is never skipped.
TEST(TextBloom, V1NeverFalseSkipModel) {
    const std::vector<std::string> vocab = {"kot", "Pies", "rower", "\xc5\xbc\xc3\xb3\xc5\x82w", "kradzie\xc5\xbc",
                                            "M\xc3\xbcller", "\xc5\x81\xc3\xb3\xc5\xba", "caf\xc3\xa9", "w1", "w_2"};
    const char* seps[] = {" ", ", ", "/", "-"};
    std::mt19937_64 r(11);
    uint64_t skipped = 0;
    for (int page = 0; page < 300; ++page) {
        std::vector<std::string> rows;
        std::vector<std::vector<std::string>> row_words;
        const int nrows = 1 + static_cast<int>(r() % 4);
        for (int i = 0; i < nrows; ++i) {
            std::string row;
            std::vector<std::string> ws;
            const int nw = 1 + static_cast<int>(r() % 3);
            for (int k = 0; k < nw; ++k) {
                if (k) row += seps[r() % 4];
                ws.push_back(vocab[r() % vocab.size()]);
                row += ws.back();
            }
            rows.push_back(row);
            row_words.push_back(ws);
        }
        const Page pg = build(kBloomWordsAsciiV1, rows);
        ASSERT_FALSE(pg.full);
        for (int q = 0; q < 20; ++q) {
            std::vector<std::string> words;
            const int nq = 1 + static_cast<int>(r() % 2);
            for (int k = 0; k < nq; ++k) words.push_back(vocab[r() % vocab.size()]);
            bool holds = false;
            for (const auto& ws : row_words) {
                bool all = true;
                for (const auto& w : words) {
                    bool f = false;
                    for (const auto& x : ws) f = f || x == w;
                    all = all && f;
                }
                holds = holds || all;
            }
            Probe pr(words);
            const bool adm = may_have(pg, kBloomWordsAsciiV1, pr.p);
            if (holds) ASSERT_TRUE(adm) << "page " << page << " query " << words[0];
            if (!adm) ++skipped;
        }
    }
    EXPECT_GT(skipped, 0u);                                    // ASCII-word queries still prune
}

// An unknown stored tag (a newer writer's filter) admits every page.
TEST(TextBloom, UnknownTagAdmits) {
    const Page pg = build(kBloomWordsAsciiV1, {"alpha beta"});
    Probe q({"gamma"});
    EXPECT_FALSE(may_have(pg, kBloomWordsAsciiV1, q.p));
    EXPECT_TRUE(bloom_probe_page(q.p, 200, pg.blocks.data(), static_cast<uint32_t>(pg.blocks.size())));
    EXPECT_TRUE(bloom_probe_empty_page(q.p, 200));
    EXPECT_TRUE(bloom_probe_empty_page(q.p, kBloomWordAlgoNone));
}

TEST(TextBloom, ProbeCapacity) {
    std::vector<uint64_t> slots(static_cast<size_t>(bloom_probe_slots(2)));
    BloomProbe p;
    bloom_probe_init(&p, kBloomWordsAsciiV1, slots.data(), 2);
    EXPECT_TRUE(bloom_probe_add(&p, u8("a"), 1));
    EXPECT_TRUE(bloom_probe_add(&p, u8("\xc3\xa9"), 2));
    EXPECT_FALSE(bloom_probe_add(&p, u8("b"), 1));
    EXPECT_EQ(p.n_words, 2u);
    EXPECT_EQ(p.n, 1u);
}

// The persisted v1 hash, pinned to literal values computed with origin/main (bolt b4fef1e, before G2CHK-1353):
// a change to the word rule, folding, prefix cut or hash fails here, not only against the forwarding entry points.
TEST(TextBloom, V1HashGoldenFromMain) {
    EXPECT_EQ(bloom_word_hash(u8("hello_9"), 7), 0xf8ae0e795ae56f9fULL);
    EXPECT_EQ(bloom_word_hash(u8("a"), 1), 0x3bd4427392951cd5ULL);
    EXPECT_EQ(bloom_word_hash(u8("strasse"), 7), 0x4aa92ece836050e7ULL);
    EXPECT_EQ(bloom_word_hash(u8("Kot"), 3), 0x913c42bd83335d5bULL);
    EXPECT_EQ(bloom_word_hash(u8("w_2"), 3), 0xf997b7665fe310dcULL);
    const std::string row = "Kot i \xc5\xbc\xc3\xb3\xc5\x82w, KOT/Pies-rower Stra\xc3\x9f" "e w_2 9x";
    const uint64_t want[] = {0x2710a6b8856f03b8ULL, 0x4b821aedbee29a5eULL, 0x8683ff2d8118ae16ULL,
                             0x913c42bd83335d5bULL, 0xc71a28ee77c711c5ULL, 0xcf041dfdb22ea493ULL,
                             0xf23c54ae4d70e5ecULL, 0xf76650492ec49479ULL, 0xf997b7665fe310dcULL};
    for (int via = 0; via < 2; ++via) {                      // the legacy entry point and the tag dispatch
        uint64_t slots[64];
        WordSet s;
        wordset_init(&s, slots, 64, 48);
        const int32_t offs[2] = {0, static_cast<int32_t>(row.size())};
        ASSERT_TRUE(via == 0 ? words_add_offsets(u8(row), offs, nullptr, 0, 1, &s)
                             : words_add_offsets_algo(kBloomWordsAsciiV1, u8(row), offs, nullptr, 0, 1, &s));
        std::vector<uint64_t> got;
        for (uint64_t x : slots) if (x != 0u) got.push_back(x);
        std::sort(got.begin(), got.end());
        ASSERT_EQ(got, std::vector<uint64_t>(std::begin(want), std::end(want)));
        SbbfBlock b[2] = {};
        wordset_fill_bloom(s, b, 2);
        uint64_t f = 1469598103934665603ULL;                 // FNV-1a over the filter bytes
        const auto* p = reinterpret_cast<const uint8_t*>(b);
        for (size_t i = 0; i < sizeof(b); ++i) { f ^= p[i]; f *= 1099511628211ULL; }
        EXPECT_EQ(f, 0xba2394115a460c29ULL);
    }
}

namespace {
// A stand-in for a second rule that disagrees with v1 (as a folding Unicode rule does): 'ß' (C3 9F) folds to
// "ss" and '.' joins, so "Straße" is one word "strasse" and "foo.bar" one word "foo.bar". Not registered.
struct StubFoldRule {
    static constexpr uint8_t kTag = 200;
    static size_t fold(const uint8_t* b, uint32_t n, uint8_t* out) {
        size_t k = 0;
        for (uint32_t i = 0; i < n && k + 2 < 128; ++i) {
            if (b[i] == 0xC3 && i + 1 < n && b[i + 1] == 0x9F) { out[k++] = 's'; out[k++] = 's'; ++i; continue; }
            out[k++] = (b[i] >= 'A' && b[i] <= 'Z') ? static_cast<uint8_t>(b[i] + 32) : b[i];
        }
        return k;
    }
    static bool is_word(uint8_t c) { return bloom_is_word_byte(c) || c == '.'; }
    static bool add_bytes(const uint8_t* b, uint32_t n, WordSet* s) {
        uint8_t f[128];
        const size_t k = fold(b, n, f);
        size_t i = 0;
        while (i < k) {
            while (i < k && !is_word(f[i])) ++i;
            const size_t beg = i;
            while (i < k && is_word(f[i])) ++i;
            if (i > beg && !wordset_add(s, bloom_word_hash_any(f + beg, i - beg))) return false;
        }
        return true;
    }
    static uint64_t bloom_word_hash_any(const uint8_t* w, size_t n) {
        const uint64_t h = hash_bytes_wyhash3_v1(w, n) ^ 0x5bd1e995u;
        return h == 0u ? 1u : h;
    }
    static bool query_hash(const uint8_t* w, uint32_t len, uint64_t* h) {
        uint8_t f[128];
        const size_t k = fold(w, len, f);
        if (k == 0u) return false;
        for (size_t i = 0; i < k; ++i) if (!is_word(f[i])) return false;
        *h = bloom_word_hash_any(f, k);
        return true;
    }
};

Page build_stub(const std::vector<std::string>& rows) {
    Page p;
    p.slots.assign(1024, 0);
    std::string pool;
    std::vector<int32_t> offs;
    for (const auto& r : rows) { offs.push_back(static_cast<int32_t>(pool.size())); pool += r; }
    offs.push_back(static_cast<int32_t>(pool.size()));
    WordSet s;
    wordset_init(&s, p.slots.data(), 1024, 900);
    p.full = !words_add_offsets_r<StubFoldRule>(u8(pool), offs.data(), nullptr, 0, static_cast<int64_t>(rows.size()), &s);
    p.words = s.count;
    const uint32_t nb = sbbf_fr_blocks_for(s.count == 0u ? 1u : s.count, 10u, 1u);
    p.blocks.assign(nb, SbbfBlock{});
    wordset_fill_bloom(s, p.blocks.data(), nb);
    return p;
}
}  // namespace

// G2CHK-1353 review: answerability is a property of the pair (query rule, page rule). A query under one rule never
// prunes a page stored under another, even when its words are pure ASCII and the other rule would hash them.
TEST(TextBloom, CrossTagPageAdmits) {
    // Repro 1: the column moved to a folding rule; an old v1 page holds "Straße" (v1 words: stra, e).
    const Page v1_page = build(kBloomWordsAsciiV1, {"Stra\xc3\x9f" "e"});
    ASSERT_EQ(v1_page.words, 2u);
    std::vector<uint64_t> stub_slots(2);
    BloomProbe folded;
    bloom_probe_init(&folded, StubFoldRule::kTag, stub_slots.data(), 2);
    ASSERT_TRUE(bloom_probe_add_r<StubFoldRule>(&folded, u8("Stra\xc3\x9f" "e"), 7));
    ASSERT_EQ(folded.n, 1u);
    // The word is "strasse", pure ASCII: a design that tested it under v1 would skip this page (false negative).
    const uint64_t as_v1 = bloom_word_hash(u8("strasse"), 7);
    EXPECT_FALSE(bloom_has_all(v1_page.blocks.data(), static_cast<uint32_t>(v1_page.blocks.size()), &as_v1, 1u));
    EXPECT_TRUE(may_have(v1_page, kBloomWordsAsciiV1, folded));
    EXPECT_FALSE(bloom_tag_answers(StubFoldRule::kTag, kBloomWordsAsciiV1));

    // Repro 2, the reverse: a v1 query "foo" against a stub page holding "foo.bar" (one stub word).
    const Page stub_page = build_stub({"foo.bar"});
    ASSERT_EQ(stub_page.words, 1u);
    Probe v1q({"foo"});
    ASSERT_EQ(v1q.p.n, 1u);
    EXPECT_FALSE(bloom_has_all(stub_page.blocks.data(), static_cast<uint32_t>(stub_page.blocks.size()), v1q.p.hashes,
                               v1q.p.n));                  // would be a false skip: v1 has_word("foo") matches
    EXPECT_TRUE(bloom_probe_page(v1q.p, StubFoldRule::kTag, stub_page.blocks.data(),
                                 static_cast<uint32_t>(stub_page.blocks.size())));
    EXPECT_TRUE(bloom_probe_empty_page(v1q.p, StubFoldRule::kTag));
    EXPECT_FALSE(bloom_tag_answers(kBloomWordsAsciiV1, StubFoldRule::kTag));

    // Same tag still prunes: a v1 query "gamma" against the v1 page.
    Probe miss({"gamma"});
    EXPECT_FALSE(may_have(v1_page, kBloomWordsAsciiV1, miss.p));
}

// ---- Tag 2 (G2CHK-1353): word rule 2 tokens -----------------------------------------------------------------

namespace {

const std::string kZolw = "\xc5\xbc\xc3\xb3\xc5\x82w";          // żółw
const std::string kZolwUp = "\xc5\xbb\xc3\x93\xc5\x81W";        // ŻÓŁW
const std::string kKradziez = "kradzie\xc5\xbc";                // kradzież
const std::string kKradziezUp = "KRADZIE\xc5\xbb";              // KRADZIEŻ
const std::string kStrasse = "Stra\xc3\x9f" "e";                // Straße

uint64_t v2h(const std::string& w) {
    uint64_t h = 0;
    EXPECT_TRUE(bloom_query_word_hash(kBloomWordsUnicodeV2, u8(w), static_cast<uint32_t>(w.size()), &h)) << w;
    return h;
}
bool v2ok(const std::string& w) {
    uint64_t h = 0;
    return bloom_query_word_hash(kBloomWordsUnicodeV2, u8(w), static_cast<uint32_t>(w.size()), &h);
}

// The reference word test, independent of the filter: the rule 2 tokens of a text (at max 255, has_word's cap).
std::vector<std::string> rule2_tokens(const std::string& s) {
    TokenizerOptions o;
    o.max_token_bytes = 255;
    std::vector<char> buf(static_cast<size_t>(token_scratch_bound(o)));
    std::vector<std::string> out;
    TokenCursor c;
    token_cursor_init(&c);
    Token t;
    while (tokenize_next(&c, s.data(), static_cast<uint32_t>(s.size()), o, &t, buf.data(),
                         static_cast<uint32_t>(buf.size())) != 0u)
        out.emplace_back(buf.data(), t.len);
    return out;
}

}  // namespace

TEST(TextBloom, V2QueryWordAcceptance) {
    uint64_t h = 0;
    EXPECT_FALSE(bloom_query_word_hash(kBloomWordsUnicodeV2, u8("abc"), 0, &h));
    EXPECT_EQ(v2h(kZolw), v2h(kZolwUp));                       // case folded
    EXPECT_EQ(v2h(kKradziez), v2h(kKradziezUp));
    EXPECT_EQ(v2h(kStrasse), v2h("strasse"));                  // full case folding: ß -> ss
    EXPECT_EQ(v2h("\xef\xac\x81le"), v2h("file"));             // NFKC: U+FB01 ligature fi
    EXPECT_EQ(v2h("\xef\xbc\xa6\xef\xbd\x8f\xef\xbd\x8f"), v2h("foo"));   // full-width Ｆｏｏ
    EXPECT_EQ(v2h("x\xc2\xb2x"), v2h("x2x"));                  // x²x is one token under rule 2
    EXPECT_EQ(v2h("kra\xc2\xad" "dzie\xc5\xbc"), v2h(kKradziez));   // soft hyphen dropped
    EXPECT_NE(v2h(kKradziez), v2h("kradziez"));                // no diacritic folding in rule 2
    EXPECT_FALSE(v2ok("foo.bar"));                             // two tokens under the search tailoring
    EXPECT_FALSE(v2ok("has space"));
    EXPECT_FALSE(v2ok(kZolw + ","));                           // a separator is not part of the token
    EXPECT_FALSE(v2ok(" " + kZolw));
    EXPECT_FALSE(v2ok("\xc2\xbd"));                            // ½ maps to "1⁄2": two tokens
    EXPECT_FALSE(v2ok("?!"));                                  // no token
    EXPECT_TRUE(v2ok("\xe4\xb8\xad"));                         // one Han code point is one token
    EXPECT_FALSE(v2ok("\xe4\xb8\xad\xe6\x96\x87"));            // two Han code points are two tokens
    // A word past 64 bytes is hashed on its 64-byte token (a prefix test, as for v1).
    const std::string long_a = std::string(80, 'L') + "a", long_b = std::string(80, 'L') + "b";
    EXPECT_EQ(v2h(long_a), v2h(long_b));
    EXPECT_EQ(v2h(long_a), v2h(std::string(64, 'l')));
}

// The tokenizer's ASCII invariant carries over: an ASCII word hashes the same under v1 and v2 (both the query hash
// and the page's word set). The tags still never answer for each other.
TEST(TextBloom, V2AsciiHashesEqualV1) {
    std::mt19937_64 r(23);
    const char* alpha = "abcXYZ_0189";
    for (int it = 0; it < 300; ++it) {
        std::string w;
        const int n = 1 + static_cast<int>(r() % 90);
        for (int i = 0; i < n; ++i) w += alpha[r() % std::strlen(alpha)];
        uint64_t a = 0, b = 0;
        ASSERT_TRUE(bloom_query_word_hash(kBloomWordsAsciiV1, u8(w), static_cast<uint32_t>(w.size()), &a));
        ASSERT_TRUE(bloom_query_word_hash(kBloomWordsUnicodeV2, u8(w), static_cast<uint32_t>(w.size()), &b)) << w;
        ASSERT_EQ(a, b) << w;
    }
    const char* row_alpha = "abcXYZ_09 ./-,:'\"";
    for (int it = 0; it < 200; ++it) {
        std::string row;
        const int n = static_cast<int>(r() % 160);
        for (int i = 0; i < n; ++i) row += row_alpha[r() % std::strlen(row_alpha)];
        uint64_t a_slots[256], b_slots[256];
        WordSet a, b;
        wordset_init(&a, a_slots, 256, 200);
        wordset_init(&b, b_slots, 256, 200);
        const int32_t offs[2] = {0, static_cast<int32_t>(row.size())};
        ASSERT_TRUE(words_add_offsets_algo(kBloomWordsAsciiV1, u8(row), offs, nullptr, 0, 1, &a));
        ASSERT_TRUE(words_add_offsets_algo(kBloomWordsUnicodeV2, u8(row), offs, nullptr, 0, 1, &b));
        ASSERT_EQ(a.count, b.count) << row;
        ASSERT_EQ(0, std::memcmp(a_slots, b_slots, sizeof(a_slots))) << row;
    }
}

// The persisted v2 hash, pinned to literal values (computed at this commit): a change to word rule 2, its options,
// the 64-byte cut or the hash fails here. The v1 pins (V1HashGoldenFromMain) are unchanged by tag 2.
TEST(TextBloom, V2HashGolden) {
    EXPECT_EQ(v2h(kZolw), 0x3c735c6fc8feb146ULL);
    EXPECT_EQ(v2h(kStrasse), 0x4aa92ece836050e7ULL);
    EXPECT_EQ(v2h(kStrasse), bloom_word_hash(u8("strasse"), 7));   // ASCII token: the v1 value
    EXPECT_EQ(v2h(kKradziezUp), 0xa690eca584513cf3ULL);
    const std::string row = "Kot i " + kZolw + ", KOT/Pies-rower " + kStrasse + " w_2 9x \xef\xac\x81le " + kKradziezUp;
    // kot i żółw pies rower strasse w_2 9x file kradzież: seven are the v1 values of V1HashGoldenFromMain.
    const uint64_t want[] = {0x3c735c6fc8feb146ULL, 0x4aa92ece836050e7ULL, 0x4b821aedbee29a5eULL, 0x730900bf94591209ULL,
                             0x913c42bd83335d5bULL, 0xa690eca584513cf3ULL, 0xc71a28ee77c711c5ULL, 0xcf041dfdb22ea493ULL,
                             0xf76650492ec49479ULL, 0xf997b7665fe310dcULL};
    for (int layout = 0; layout < 2; ++layout) {               // VarBinary and StringView rows
        uint64_t slots[64];
        WordSet s;
        wordset_init(&s, slots, 64, 48);
        if (layout == 0) {
            const int32_t offs[2] = {0, static_cast<int32_t>(row.size())};
            ASSERT_TRUE(words_add_offsets_algo(kBloomWordsUnicodeV2, u8(row), offs, nullptr, 0, 1, &s));
        } else {
            StringView sv{};
            sv.length = static_cast<uint32_t>(row.size());
            std::memcpy(sv.prefix, row.data(), 4);
            sv.ref.offset = 0;
            ASSERT_TRUE(words_add_views_algo(kBloomWordsUnicodeV2, &sv, nullptr, 0, 1, row.data(), &s));
        }
        std::vector<uint64_t> got;
        for (uint64_t x : slots) if (x != 0u) got.push_back(x);
        std::sort(got.begin(), got.end());
        ASSERT_EQ(got, std::vector<uint64_t>(std::begin(want), std::end(want)));
        SbbfBlock b[2] = {};
        wordset_fill_bloom(s, b, 2);
        uint64_t f = 1469598103934665603ULL;
        const auto* p = reinterpret_cast<const uint8_t*>(b);
        for (size_t i = 0; i < sizeof(b); ++i) { f ^= p[i]; f *= 1099511628211ULL; }
        EXPECT_EQ(f, 0x2a5cf57647ba4eb0ULL);
    }
}

// Ticket acceptance: a v2 page skips correctly for "żółw" (admitted where a row holds it in any case, skipped
// where none does, up to the filter's false-positive rate).
TEST(TextBloom, V2PageSkipsForZolw) {
    uint32_t skipped = 0;
    for (int i = 0; i < 64; ++i) {
        const std::string n = std::to_string(i);
        const Page with = build(kBloomWordsUnicodeV2, {"kot" + n + " " + kZolwUp + " rower", "pies" + n});
        const Page without = build(kBloomWordsUnicodeV2, {"kot" + n + " " + kZolw + "ie rower", "\xc5\xbc\xc3\xb3\xc5\x82 pies" + n});
        ASSERT_FALSE(with.full);
        Probe q({kZolw}, kBloomWordsUnicodeV2);
        ASSERT_EQ(q.p.n, 1u);
        EXPECT_TRUE(may_have(with, kBloomWordsUnicodeV2, q.p)) << i;
        skipped += may_have(without, kBloomWordsUnicodeV2, q.p) ? 0u : 1u;
    }
    EXPECT_GE(skipped, 60u);                                  // ~1 % false positives at 10 bits/word
    // A page with no rule 2 token at all skips every answerable word; a word v2 cannot answer never prunes.
    const Page empty = build(kBloomWordsUnicodeV2, {" ,.? ", "\xe2\x80\x94"});
    EXPECT_EQ(empty.words, 0u);
    Probe q({kZolw}, kBloomWordsUnicodeV2);
    EXPECT_FALSE(may_have(empty, kBloomWordsUnicodeV2, q.p));
    Probe two({"foo.bar"}, kBloomWordsUnicodeV2);
    EXPECT_EQ(two.p.n, 0u);
    EXPECT_TRUE(may_have(empty, kBloomWordsUnicodeV2, two.p));
}

// Model: rows over Polish, German, ligature, full-width, Han and long words joined by ASCII and Unicode
// separators; a page holding a row whose rule 2 tokens include every query token is never skipped.
TEST(TextBloom, V2NeverFalseSkipModel) {
    const std::vector<std::string> vocab = {
        kZolw, kZolwUp, kKradziez, kKradziezUp, kStrasse, "STRASSE", "M\xc3\xbcller", "\xc5\x81\xc3\xb3\xc5\xba",
        "\xef\xac\x81le", "FILE", "\xef\xbc\xa6\xef\xbd\x8f\xef\xbd\x8f", "foo", "x\xc2\xb2x", "\xe4\xb8\xad",
        "caf\xc3\xa9", "cafe\xcc\x81", "w_2", "kot", std::string(70, 'z') + "\xc4\x85", std::string(70, 'z') + "b",
        "\xd0\x9c\xd0\xbe\xd1\x81\xd0\xba\xd0\xb2\xd0\xb0", "\xce\xb1\xce\xb2\xce\xb3"};
    const char* seps[] = {" ", ", ", "/", "-", ".", "\xe2\x80\x94", "\xc2\xa0", "\xe3\x80\x81"};
    std::mt19937_64 r(29);
    uint64_t skipped = 0, held = 0;
    for (int page = 0; page < 200; ++page) {
        std::vector<std::string> rows;
        std::vector<std::vector<std::string>> row_tokens;
        const int nrows = 1 + static_cast<int>(r() % 4);
        for (int i = 0; i < nrows; ++i) {
            std::string row;
            const int nw = 1 + static_cast<int>(r() % 4);
            for (int k = 0; k < nw; ++k) {
                if (k) row += seps[r() % (sizeof(seps) / sizeof(seps[0]))];
                row += vocab[r() % vocab.size()];
            }
            rows.push_back(row);
            row_tokens.push_back(rule2_tokens(row));
        }
        const Page pg = build(kBloomWordsUnicodeV2, rows);
        ASSERT_FALSE(pg.full);
        for (int q = 0; q < 25; ++q) {
            std::vector<std::string> words;
            const int nq = 1 + static_cast<int>(r() % 2);
            for (int k = 0; k < nq; ++k) words.push_back(vocab[r() % vocab.size()]);
            bool holds = false;
            for (const auto& toks : row_tokens) {
                bool all = true;
                for (const auto& w : words) {
                    const auto wt = rule2_tokens(w);
                    ASSERT_EQ(wt.size(), 1u) << w;            // every vocabulary word is one token
                    all = all && std::find(toks.begin(), toks.end(), wt[0]) != toks.end();
                }
                holds = holds || all;
            }
            Probe pr(words, kBloomWordsUnicodeV2);
            ASSERT_EQ(pr.p.n, static_cast<uint32_t>(words.size()));
            const bool adm = may_have(pg, kBloomWordsUnicodeV2, pr.p);
            if (holds) { ++held; ASSERT_TRUE(adm) << "page " << page << " query " << words[0]; }
            if (!adm) ++skipped;
        }
    }
    EXPECT_GT(held, 0u);
    EXPECT_GT(skipped, 0u);
}

// Mixed tags: v1 and v2 pages side by side. A query under the column's tag tests only pages of that tag; the other
// tag's pages are admitted (read unpruned until compaction rewrites them), never wrongly skipped.
TEST(TextBloom, V1V2PagesSideBySide) {
    const Page v1_page = build(kBloomWordsAsciiV1, {kStrasse + " " + kZolw});
    const Page v2_page = build(kBloomWordsUnicodeV2, {kStrasse + " " + kZolw});
    const Page v2_other = build(kBloomWordsUnicodeV2, {"kot pies"});
    Probe v2q({"STRASSE"}, kBloomWordsUnicodeV2);
    ASSERT_EQ(v2q.p.n, 1u);
    // Under v1 rules "strasse" is not in the v1 page (it holds "stra", "e"): testing it would be a false skip.
    EXPECT_FALSE(bloom_has_all(v1_page.blocks.data(), static_cast<uint32_t>(v1_page.blocks.size()), v2q.p.hashes, 1u));
    EXPECT_TRUE(may_have(v1_page, kBloomWordsAsciiV1, v2q.p));
    EXPECT_TRUE(may_have(v2_page, kBloomWordsUnicodeV2, v2q.p));
    EXPECT_FALSE(may_have(v2_other, kBloomWordsUnicodeV2, v2q.p));
    Probe v2z({kZolwUp}, kBloomWordsUnicodeV2);
    EXPECT_TRUE(may_have(v1_page, kBloomWordsAsciiV1, v2z.p));
    EXPECT_TRUE(may_have(v2_page, kBloomWordsUnicodeV2, v2z.p));
    // A v1 query against a v2 page admits it, the empty case included.
    Probe v1q({"gamma"});
    EXPECT_TRUE(may_have(v2_other, kBloomWordsUnicodeV2, v1q.p));
    EXPECT_FALSE(may_have(v1_page, kBloomWordsAsciiV1, v1q.p));
    const Page v2_empty = build(kBloomWordsUnicodeV2, {" - "});
    EXPECT_TRUE(may_have(v2_empty, kBloomWordsUnicodeV2, v1q.p));
}
