// test_bolt_text_bloom.cpp — per-page word filter: the v1 rule through the
// algorithm-tag dispatch (G2CHK-1353), its persisted hash pinned to literal
// values from origin/main (b4fef1e), the "cannot skip" property of a v1 page
// probed with a word v1 cannot answer for (non-ASCII bytes), and the cross-tag
// rule: a page stored under another rule than the query's admits.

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
