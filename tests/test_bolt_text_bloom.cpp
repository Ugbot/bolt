// test_bolt_text_bloom.cpp — per-page word filter: the v1 rule through the
// algorithm-tag dispatch (G2CHK-1353), and the "cannot skip" property of a v1
// page probed with a word v1 cannot answer for (non-ASCII bytes).

#include "bolt/kernels/bolt_text_bloom.h"

#include <cstring>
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
    explicit Probe(const std::vector<std::string>& words) {
        slots.assign(static_cast<size_t>(bloom_probe_slots(static_cast<uint32_t>(words.size()) + 1u)), 0);
        bloom_probe_init(&p, slots.data(), static_cast<uint32_t>(words.size()) + 1u);
        for (const auto& w : words) EXPECT_TRUE(bloom_probe_add(&p, u8(w), static_cast<uint32_t>(w.size())));
    }
};

}  // namespace

TEST(TextBloom, TagRegistry) {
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
        EXPECT_EQ(q.p.n[kBloomWordsAsciiV1], 0u);
        EXPECT_TRUE(may_have(only_unicode, kBloomWordsAsciiV1, q.p));
        EXPECT_TRUE(may_have(mixed, kBloomWordsAsciiV1, q.p));
    }
    {
        Probe q({"kradzie\xc5\xbc"});                             // the v1 page holds "kradzie", not the word
        EXPECT_TRUE(may_have(mixed, kBloomWordsAsciiV1, q.p));
    }
    {   // an ASCII word alongside still prunes; dropped non-ASCII words weaken, never break, the AND
        Probe present({zolw, "KOT"});
        EXPECT_EQ(present.p.n[kBloomWordsAsciiV1], 1u);
        EXPECT_TRUE(may_have(mixed, kBloomWordsAsciiV1, present.p));
        Probe absent({zolw, "absentword123"});
        uint32_t admitted = 0;
        for (int i = 0; i < 4; ++i) admitted += may_have(mixed, kBloomWordsAsciiV1, absent.p) ? 1u : 0u;
        EXPECT_TRUE(admitted == 0u || admitted == 4u);           // deterministic; a false positive is possible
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
    bloom_probe_init(&p, slots.data(), 2);
    EXPECT_TRUE(bloom_probe_add(&p, u8("a"), 1));
    EXPECT_TRUE(bloom_probe_add(&p, u8("\xc3\xa9"), 2));
    EXPECT_FALSE(bloom_probe_add(&p, u8("b"), 1));
    EXPECT_EQ(p.n_words, 2u);
    EXPECT_EQ(p.n[kBloomWordsAsciiV1], 1u);
}
