// test_bolt_unicode_segment.cpp — UAX #29 segmentation (G2CHK-1359; contract §6, §12).
//
// Reads the pinned GraphemeBreakTest, WordBreakTest and SentenceBreakTest
// (BOLT_UNICODE_DATA_DIR/auxiliary) and requires every line to give exactly its
// ÷ positions, whole-buffer and under every 1- and 2-split, 1-byte chunks and
// seeded random partitions. Then: long-lookahead cases (SB8, WB6/7, WB11/12)
// over many chunks, invalid UTF-8 as U+FFFD (§5), the tailoring hook, the
// output bounds, and grapheme_next against segment_boundaries.
// A missing data file fails the test; it never skips.
// Test code may use std::string / std::vector / std::ifstream (contract §0).

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "bolt/unicode/bolt_unicode.h"

namespace {

using namespace bolt::unicode;
using Offsets = std::vector<uint64_t>;

std::string utf8(uint32_t cp) {
    char b[4];
    const uint32_t n = utf8_encode(cp, b);
    return std::string(b, n);
}

std::string repeat(const std::string& s, size_t n) {
    std::string r;
    r.reserve(s.size() * n);
    for (size_t i = 0; i < n; ++i) r += s;
    return r;
}

// ---- official test files ------------------------------------------------------

struct Case {
    std::string text;
    std::vector<uint32_t> cps;
    std::vector<uint32_t> cp_off;   // byte offset of each code point
    Offsets want;                   // ÷ positions, excluding 0
    int line = 0;
};

std::vector<Case> load(const char* rel) {
    const std::string path = std::string(BOLT_UNICODE_DATA_DIR) + "/auxiliary/" + rel;
    std::ifstream f(path, std::ios::binary);
    EXPECT_TRUE(f.good()) << "missing pinned UCD file " << path;
    std::vector<Case> out;
    std::string line;
    int ln = 0;
    while (std::getline(f, line)) {
        ++ln;
        const size_t hash = line.find('#');
        const std::string body = line.substr(0, hash);
        std::istringstream in(body);
        std::string tok;
        Case c;
        c.line = ln;
        bool any = false;
        while (in >> tok) {
            if (tok == "\xC3\xB7") {          // ÷
                if (!c.text.empty()) c.want.push_back(c.text.size());
            } else if (tok == "\xC3\x97") {   // ×
            } else {
                const uint32_t cp = static_cast<uint32_t>(std::stoul(tok, nullptr, 16));
                c.cp_off.push_back(static_cast<uint32_t>(c.text.size()));
                c.cps.push_back(cp);
                c.text += utf8(cp);
                any = true;
            }
        }
        if (any) out.push_back(c);
    }
    return out;
}

Offsets whole(BreakKind k, const WordTailoring* t, const std::string& s) {
    std::vector<uint32_t> b(s.size() + 1, 0xDEADBEEFu);
    const uint32_t n = segment_boundaries(k, t, s.data(), static_cast<uint32_t>(s.size()), b.data(),
                                          static_cast<uint32_t>(b.size()));
    return Offsets(b.begin(), b.begin() + n);
}

// Streams s split at the given cut points; checks every call against its bound.
Offsets streamed(BreakKind k, const WordTailoring* t, const std::string& s, const std::vector<size_t>& cuts,
                 int* max_pending_chunks = nullptr) {
    SegmentState st;
    segment_init(&st, k, t);
    Offsets r;
    size_t prev = 0;
    std::vector<size_t> ends = cuts;
    ends.push_back(s.size());
    int pend_run = 0;
    for (size_t e : ends) {
        const uint32_t n = static_cast<uint32_t>(e - prev);
        const uint32_t cap = segment_feed_bound(n);
        std::vector<uint64_t> buf(cap + 1, 0xFEEDu);   // one guard slot
        const uint32_t got = segment_feed(&st, s.data() + prev, n, buf.data(), cap);
        EXPECT_LE(got, cap);
        EXPECT_EQ(buf[cap], 0xFEEDu) << "wrote past segment_feed_bound";
        r.insert(r.end(), buf.begin(), buf.begin() + got);
        pend_run = st.pend != 0 ? pend_run + 1 : 0;
        if (max_pending_chunks != nullptr && pend_run > *max_pending_chunks) *max_pending_chunks = pend_run;
        prev = e;
    }
    const uint32_t cap = segment_finish_bound();
    std::vector<uint64_t> buf(cap + 1, 0xFEEDu);
    const uint32_t got = segment_finish(&st, buf.data(), cap);
    EXPECT_EQ(buf[cap], 0xFEEDu);
    r.insert(r.end(), buf.begin(), buf.begin() + got);
    return r;
}

std::vector<size_t> every(size_t len, size_t step) {
    std::vector<size_t> c;
    for (size_t i = step; i < len; i += step) c.push_back(i);
    return c;
}

std::vector<size_t> random_cuts(size_t len, std::mt19937_64& rng) {
    std::vector<size_t> c;
    if (len < 2) return c;
    for (size_t i = 1; i < len; ++i)
        if (rng() % 3 == 0) c.push_back(i);
    return c;
}

void check_file(const char* rel, BreakKind k, size_t expect_lines) {
    const std::vector<Case> cases = load(rel);
    ASSERT_EQ(cases.size(), expect_lines) << rel;
    std::mt19937_64 rng(0x1359u);
    size_t pass = 0;
    for (const Case& c : cases) {
        const Offsets got = whole(k, nullptr, c.text);
        EXPECT_EQ(got, c.want) << rel << ":" << c.line;
        if (got != c.want) continue;
        const size_t L = c.text.size();
        bool ok = streamed(k, nullptr, c.text, every(L, 1)) == c.want;
        for (size_t i = 1; i < L && ok; ++i) {
            ok = streamed(k, nullptr, c.text, {i}) == c.want;
            for (size_t j = i + 1; j < L && ok; ++j) ok = streamed(k, nullptr, c.text, {i, j}) == c.want;
        }
        for (int r = 0; r < 8 && ok; ++r) ok = streamed(k, nullptr, c.text, random_cuts(L, rng)) == c.want;
        EXPECT_TRUE(ok) << rel << ":" << c.line << " chunk-split variance";
        pass += ok ? 1 : 0;
    }
    EXPECT_EQ(pass, expect_lines) << rel;
    std::printf("%s: %zu/%zu lines (whole, all 1- and 2-splits, 1-byte, 8 random partitions)\n", rel, pass,
                expect_lines);
}

TEST(UnicodeSegment, GraphemeBreakTest) { check_file("GraphemeBreakTest.txt", BreakKind::kGrapheme, 1093); }
TEST(UnicodeSegment, WordBreakTest) { check_file("WordBreakTest.txt", BreakKind::kWord, 1826); }
TEST(UnicodeSegment, SentenceBreakTest) { check_file("SentenceBreakTest.txt", BreakKind::kSentence, 512); }

// ---- grapheme_next / grapheme_count ------------------------------------------------

Offsets by_next(const std::string& s) {
    Offsets r;
    uint32_t pos = 0;
    const uint32_t len = static_cast<uint32_t>(s.size());
    while (pos < len) {
        const uint32_t nx = grapheme_next(s.data(), len, pos);
        EXPECT_GT(nx, pos);
        r.push_back(nx);
        pos = nx;
    }
    return r;
}

TEST(UnicodeSegment, GraphemeNextAgrees) {
    for (const Case& c : load("GraphemeBreakTest.txt")) {
        EXPECT_EQ(by_next(c.text), c.want) << c.line;
        EXPECT_EQ(grapheme_count(c.text.data(), static_cast<uint32_t>(c.text.size())), c.want.size());
    }
    EXPECT_EQ(grapheme_count("", 0), 0u);
    EXPECT_EQ(grapheme_next("ab", 2, 2), 2u);
}

// ---- random mixed input: whole == streamed, bounds hold ----------------------------

std::string random_text(std::mt19937_64& rng, size_t n_units) {
    static const uint32_t pool[] = {
        'a', 'Z', '1', '.', '!', '?', ' ', ',', ':', '\'', '"', '_', '(', ')', '\r', '\n', 0x85, 0x2028, 0x0308,
        0x200D, 0x00AD, 0x05D0, 0x30A2, 0x1F1E6, 0x1F1E7, 0x1F600, 0x2764, 0x1F3FB, 0x1100, 0x1161, 0x11A8, 0xAC00,
        0xAC01, 0x0915, 0x094D, 0x0924, 0x0E40, 0x0903, 0x0600, 0x3000, 0x00B7, 0x2019, 0x0661, 0xFF0E, 0x4E00,
        0xFFFD, 0x10D40, 0xE0001};
    static const char* bad[] = {"\x80", "\xC0", "\xE1\x80", "\xF0\x90\x80", "\xED\xA0\x80", "\xF4\x90", "\xFF",
                                "\xC2"};
    std::string s;
    for (size_t i = 0; i < n_units; ++i) {
        const uint64_t r = rng() % 20;
        if (r == 0) s += bad[rng() % (sizeof(bad) / sizeof(bad[0]))];
        else s += utf8(pool[rng() % (sizeof(pool) / sizeof(pool[0]))]);
    }
    return s;
}

TEST(UnicodeSegment, RandomChunkSplitInvariance) {
    std::mt19937_64 rng(42);
    const BreakKind kinds[] = {BreakKind::kGrapheme, BreakKind::kWord, BreakKind::kSentence};
    for (int it = 0; it < 3000; ++it) {
        const std::string s = random_text(rng, 1 + rng() % 40);
        for (BreakKind k : kinds) {
            const Offsets w = whole(k, nullptr, s);
            ASSERT_FALSE(w.empty());
            EXPECT_EQ(w.back(), s.size());
            for (size_t i = 1; i < w.size(); ++i) EXPECT_LT(w[i - 1], w[i]);
            EXPECT_EQ(streamed(k, nullptr, s, every(s.size(), 1)), w);
            EXPECT_EQ(streamed(k, nullptr, s, random_cuts(s.size(), rng)), w);
            if (k == BreakKind::kGrapheme) EXPECT_EQ(by_next(s), w);
        }
    }
}

// ---- ASCII run shortcut (feed_impl) ---------------------------------------------------

// The UCD facts the ASCII run shortcut relies on, over all 128 ASCII code points.
TEST(UnicodeSegment, AsciiRunClassAssumptions) {
    for (uint32_t cp = 0; cp < 0x80; ++cp) {
        const GraphemeBreak g = grapheme_break(cp);
        const GraphemeBreak want_g = cp == '\r' ? GraphemeBreak::CR
                                   : cp == '\n' ? GraphemeBreak::LF
                                   : g == GraphemeBreak::Control ? GraphemeBreak::Control : GraphemeBreak::Other;
        EXPECT_EQ(g, want_g) << cp;
        EXPECT_EQ(indic_conjunct_break(cp), IndicConjunctBreak::None) << cp;
        EXPECT_FALSE(has(cp, BinProp::Extended_Pictographic)) << cp;

        const bool word = (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') || (cp >= '0' && cp <= '9') || cp == '_';
        const WordBreak w = word_break(cp);
        if (word) EXPECT_TRUE(w == WordBreak::ALetter || w == WordBreak::Numeric || w == WordBreak::ExtendNumLet) << cp;
        EXPECT_EQ(w == WordBreak::WSegSpace, cp == ' ') << cp;
        EXPECT_TRUE(w != WordBreak::Extend && w != WordBreak::Format && w != WordBreak::ZWJ) << cp;
        EXPECT_EQ(kAllowedWbTailorMask & (wb_bit(WordBreak::ALetter) | wb_bit(WordBreak::Numeric) |
                                          wb_bit(WordBreak::ExtendNumLet) | wb_bit(WordBreak::WSegSpace)), 0u);

        const SentenceBreak sbv = sentence_break(cp);
        const bool special = sbv == SentenceBreak::CR || sbv == SentenceBreak::LF || sbv == SentenceBreak::Sep ||
                             sbv == SentenceBreak::STerm || sbv == SentenceBreak::ATerm ||
                             sbv == SentenceBreak::Extend || sbv == SentenceBreak::Format;
        const bool excluded = cp == '\r' || cp == '\n' || cp == '.' || cp == '!' || cp == '?';
        EXPECT_EQ(special, excluded) << cp;
    }
}

// ASCII-heavy text with the non-ASCII classes that change what follows an ASCII
// run (Prepend, ZWJ, Extend, Hebrew, Katakana, RI, ExtPict, Close/Sp after a
// terminator) and tailorings. Whole-buffer feeds take the ASCII run shortcut;
// 1-byte feeds never do, so equality checks the shortcut against the rule chain.
std::string ascii_heavy(std::mt19937_64& rng, size_t n_units) {
    static const char* ascii[] = {"a", "Z", "q", "0", "7", "_", " ", "  ", "ab cd", ".", "!", "?", ",", ":", ";", "'", "\"",
                                  "(", ")", "-", "\r", "\n", "\r\n", "\t", "\x0B", "\x7F", "$", "e.g.", "3.5"};
    static const uint32_t other[] = {0x0600, 0x200D, 0x0308, 0x05D0, 0x30A2, 0x1F1E6, 0x1F600, 0x0915, 0x094D,
                                     0x00AD, 0x2019, 0x0085, 0x1100, 0x00E9, 0xFF0E, 0x2028};
    std::string s;
    for (size_t i = 0; i < n_units; ++i) {
        const uint64_t r = rng() % 12;
        if (r == 0) s += utf8(other[rng() % (sizeof(other) / sizeof(other[0]))]);
        else if (r == 1) s += "\xE1\x80";
        else {
            const size_t run = 1 + rng() % 6;
            for (size_t j = 0; j < run; ++j) s += ascii[rng() % (sizeof(ascii) / sizeof(ascii[0]))];
        }
    }
    return s;
}

TEST(UnicodeSegment, AsciiRunShortcutMatchesRuleChain) {
    std::mt19937_64 rng(0xA5C11u);
    const WordTailoring tail{1, wb_bit(WordBreak::MidNumLet) | wb_bit(WordBreak::Single_Quote)};
    const BreakKind kinds[] = {BreakKind::kGrapheme, BreakKind::kWord, BreakKind::kSentence};
    for (int it = 0; it < 4000; ++it) {
        const std::string s = ascii_heavy(rng, 1 + rng() % 24);
        for (BreakKind k : kinds) {
            const WordTailoring* t = (k == BreakKind::kWord && (it & 1)) ? &tail : nullptr;
            const Offsets w = whole(k, t, s);
            ASSERT_EQ(streamed(k, t, s, every(s.size(), 1)), w) << it;
            EXPECT_EQ(streamed(k, t, s, random_cuts(s.size(), rng)), w) << it;
        }
        EXPECT_EQ(grapheme_count(s.data(), static_cast<uint32_t>(s.size())), whole(BreakKind::kGrapheme, nullptr, s).size());
    }
    const std::string crlf = "a\r\n\r\r\n\n\r";
    EXPECT_EQ(grapheme_count(crlf.data(), static_cast<uint32_t>(crlf.size())), 6u);
    EXPECT_EQ(grapheme_count("\r", 1), 1u);
}

// ---- output bounds ------------------------------------------------------------------

TEST(UnicodeSegment, FeedAndFinishBounds) {
    EXPECT_EQ(segment_feed_bound(0), 2u);
    EXPECT_EQ(segment_feed_bound(256), 258u);
    EXPECT_EQ(segment_finish_bound(), 3u);
    // Word: "a." holds WB6 at 1; E1 80 is carried; "b" proves it is a 2-byte
    // invalid subpart, so one 1-byte feed emits the pending 1, 2 and 4.
    SegmentState st;
    segment_init(&st, BreakKind::kWord, nullptr);
    uint64_t b[4] = {};
    EXPECT_EQ(segment_feed(&st, "a.\xE1\x80", 4, b, segment_feed_bound(4)), 0u);
    EXPECT_NE(st.pend, 0);
    EXPECT_EQ(st.carry_len, 2);
    ASSERT_EQ(segment_feed(&st, "b", 1, b, segment_feed_bound(1)), 3u);
    EXPECT_EQ(b[0], 1u);
    EXPECT_EQ(b[1], 2u);
    EXPECT_EQ(b[2], 4u);
    EXPECT_EQ(segment_finish(&st, b, segment_finish_bound()), 1u);
    EXPECT_EQ(b[0], 5u);
    // The same at eot: finish emits the pending 1, the carried U+FFFD at 2, and eot.
    segment_init(&st, BreakKind::kWord, nullptr);
    EXPECT_EQ(segment_feed(&st, "a.\xE1\x80", 4, b, segment_feed_bound(4)), 0u);
    ASSERT_EQ(segment_finish(&st, b, segment_finish_bound()), 3u);
    EXPECT_EQ(b[0], 1u);
    EXPECT_EQ(b[1], 2u);
    EXPECT_EQ(b[2], 4u);
    // Empty input: no boundaries at all.
    segment_init(&st, BreakKind::kSentence, nullptr);
    EXPECT_EQ(segment_feed(&st, nullptr, 0, b, segment_feed_bound(0)), 0u);
    EXPECT_EQ(segment_finish(&st, b, segment_finish_bound()), 0u);
    EXPECT_TRUE(whole(BreakKind::kWord, nullptr, "").empty());
}

// ---- long lookahead ------------------------------------------------------------------

struct Long {
    BreakKind kind;
    std::string text;
    Offsets want;
};

void check_long(const Long& c) {
    EXPECT_EQ(whole(c.kind, nullptr, c.text), c.want);
    for (size_t step : {size_t{1}, size_t{3}, size_t{7}, size_t{64}, size_t{256}, size_t{1000}}) {
        int max_pend = 0;
        EXPECT_EQ(streamed(c.kind, nullptr, c.text, every(c.text.size(), step), &max_pend), c.want) << step;
        // the one candidate stays pending across the many chunks of the run
        EXPECT_GE(static_cast<size_t>(max_pend), (c.text.size() - 16) / step - 2) << step;
    }
    std::mt19937_64 rng(7);
    for (int r = 0; r < 4; ++r) EXPECT_EQ(streamed(c.kind, nullptr, c.text, random_cuts(c.text.size(), rng)), c.want);
}

TEST(UnicodeSegment, LongLookaheadSB8) {
    const std::string head = "etc.)) \xC2\xA0 ";        // ATerm Close Close Sp Sp Sp
    const std::string run = repeat("1-", 2500);           // 5,000 Numeric/Other: neither stop nor Lower
    const std::string lower = head + run + "x";
    check_long({BreakKind::kSentence, lower, {lower.size()}});   // SB8: no break
    const std::string upper = head + run + "X";
    check_long({BreakKind::kSentence, upper, {head.size(), upper.size()}});   // SB11 at the candidate
}

TEST(UnicodeSegment, LongLookaheadWB6) {
    const std::string marks = repeat(utf8(0x0308), 5000);
    const std::string join = "a:" + marks + "b";        // WB6/7 through WB4
    check_long({BreakKind::kWord, join, {join.size()}});
    const std::string split = "a:" + marks + "1";
    check_long({BreakKind::kWord, split, {1, split.size() - 1, split.size()}});
}

TEST(UnicodeSegment, LongLookaheadWB11) {
    const std::string fmts = repeat(utf8(0x00AD), 5000);   // Format
    const std::string join = "1," + fmts + "2";           // WB11/12 through WB4
    check_long({BreakKind::kWord, join, {join.size()}});
    const std::string split = "1," + fmts + "a";
    check_long({BreakKind::kWord, split, {1, split.size() - 1, split.size()}});
}

// ---- invalid UTF-8 (contract §5) ------------------------------------------------

TEST(UnicodeSegment, InvalidSubpartIsReplacementChar) {
    EXPECT_EQ(whole(BreakKind::kGrapheme, nullptr, "\x80\xCC\x81"), (Offsets{3}));   // one cluster
    EXPECT_EQ(whole(BreakKind::kGrapheme, nullptr, "\x80" "A"), (Offsets{1, 2}));
    EXPECT_EQ(grapheme_count("\x80\xCC\x81", 3), 1u);
    // Table 3-8 example: maximal subparts F1 80 80 | E1 80 | C2 are three U+FFFD units.
    const std::string t38 = "\x61\xF1\x80\x80\xE1\x80\xC2\x62\x80\x63\x80\xBF\x64";
    EXPECT_EQ(whole(BreakKind::kGrapheme, nullptr, t38), (Offsets{1, 4, 6, 7, 8, 9, 10, 11, 12, 13}));
    for (size_t i = 1; i < t38.size(); ++i)
        EXPECT_EQ(streamed(BreakKind::kGrapheme, nullptr, t38, {i}), whole(BreakKind::kGrapheme, nullptr, t38));
    // Word: U+FFFD is Other, and WB4 attaches the mark to it.
    EXPECT_EQ(whole(BreakKind::kWord, nullptr, "a\x80\xCC\x81" "b"), (Offsets{1, 4, 5}));
    // A truncated sequence at eot is one U+FFFD.
    EXPECT_EQ(whole(BreakKind::kGrapheme, nullptr, "a\xF0\x9F\x98"), (Offsets{1, 4}));
    EXPECT_EQ(streamed(BreakKind::kGrapheme, nullptr, "a\xF0\x9F\x98", {2, 3}), (Offsets{1, 4}));
    // Sentence: U+FFFD is Other (SB8 keeps scanning through it).
    EXPECT_EQ(whole(BreakKind::kSentence, nullptr, "a. \x80 b"), (Offsets{6}));
}

// ---- tailoring -----------------------------------------------------------------

// The mask of G2CHK-1351's kSearchWordTailoringV1 (contract §10), spelled here
// because the tokenizer header is not part of the core.
constexpr WordTailoring kSearchMask{1, wb_bit(WordBreak::MidLetter) | wb_bit(WordBreak::MidNum) |
                                           wb_bit(WordBreak::MidNumLet) | wb_bit(WordBreak::Single_Quote)};

bool remapped(uint32_t cp, uint32_t mask) { return ((mask >> static_cast<uint32_t>(word_break(cp))) & 1u) != 0; }
bool wb4_ignorable(uint32_t cp) {
    const WordBreak w = word_break(cp);
    return w == WordBreak::Extend || w == WordBreak::Format || w == WordBreak::ZWJ;
}

TEST(UnicodeSegment, TailoringOnlyTouchesRemappedClasses) {
    size_t untouched = 0, changed = 0;
    for (const Case& c : load("WordBreakTest.txt")) {
        const Offsets un = whole(BreakKind::kWord, nullptr, c.text);
        const Offsets ta = whole(BreakKind::kWord, &kSearchMask, c.text);
        EXPECT_EQ(streamed(BreakKind::kWord, &kSearchMask, c.text, every(c.text.size(), 1)), ta) << c.line;
        bool any = false;
        std::vector<uint64_t> allowed;   // start of a remapped cp, end of its WB4 run
        for (size_t i = 0; i < c.cps.size(); ++i) {
            if (!remapped(c.cps[i], kSearchMask.wb_as_other)) continue;
            any = true;
            allowed.push_back(c.cp_off[i]);
            size_t j = i + 1;
            while (j < c.cps.size() && wb4_ignorable(c.cps[j])) ++j;
            allowed.push_back(j < c.cps.size() ? c.cp_off[j] : c.text.size());
        }
        if (!any) {
            EXPECT_EQ(ta, un) << c.line;
            ++untouched;
            continue;
        }
        changed += ta != un ? 1 : 0;
        std::vector<uint64_t> diff;
        for (uint64_t b : un)
            if (std::find(ta.begin(), ta.end(), b) == ta.end()) diff.push_back(b);
        for (uint64_t b : ta)
            if (std::find(un.begin(), un.end(), b) == un.end()) diff.push_back(b);
        for (uint64_t b : diff)
            EXPECT_NE(std::find(allowed.begin(), allowed.end(), b), allowed.end()) << c.line << " offset " << b;
    }
    EXPECT_GT(untouched, 500u);   // 609 lines hold no remapped class
    EXPECT_GT(changed, 10u);
    EXPECT_EQ(whole(BreakKind::kWord, &kSearchMask, "can't"), (Offsets{3, 4, 5}));
    EXPECT_EQ(whole(BreakKind::kWord, nullptr, "can't"), (Offsets{5}));
    EXPECT_EQ(whole(BreakKind::kWord, &kSearchMask, "3.14"), (Offsets{1, 2, 4}));
    EXPECT_EQ(whole(BreakKind::kWord, nullptr, "3.14"), (Offsets{4}));
}

TEST(UnicodeSegment, TailoringDisallowedBit) {
    const WordTailoring bad{1, wb_bit(WordBreak::Extend)};
    const std::string s = "a\xCC\x88:b c";
#ifdef NDEBUG
    // Release: an invalid tailoring is ignored, the segmenter is untailored.
    EXPECT_EQ(whole(BreakKind::kWord, &bad, s), whole(BreakKind::kWord, nullptr, s));
    EXPECT_EQ(whole(BreakKind::kGrapheme, &kSearchMask, s), whole(BreakKind::kGrapheme, nullptr, s));
#else
    SegmentState st;
    EXPECT_DEATH(segment_init(&st, BreakKind::kWord, &bad), "");
    EXPECT_DEATH(segment_init(&st, BreakKind::kGrapheme, &kSearchMask), "");
#endif
    SegmentState ok;
    segment_init(&ok, BreakKind::kWord, &kSearchMask);
    EXPECT_EQ(ok.wb_as_other, kSearchMask.wb_as_other);
}

// ---- spot cases ------------------------------------------------------------------

TEST(UnicodeSegment, Spots) {
    // CR LF is one grapheme; emoji ZWJ sequence and flags.
    EXPECT_EQ(grapheme_count("\r\n", 2), 1u);
    const std::string family = utf8(0x1F468) + utf8(0x200D) + utf8(0x1F469) + utf8(0x200D) + utf8(0x1F467);
    EXPECT_EQ(grapheme_count(family.data(), static_cast<uint32_t>(family.size())), 1u);
    const std::string flags = utf8(0x1F1F5) + utf8(0x1F1F1) + utf8(0x1F1EC) + utf8(0x1F1E7) + utf8(0x1F1E6);
    EXPECT_EQ(grapheme_count(flags.data(), static_cast<uint32_t>(flags.size())), 3u);
    // GB9c: Devanagari KA + VIRAMA + SSA is one cluster.
    const std::string ksha = utf8(0x0915) + utf8(0x094D) + utf8(0x0937);
    EXPECT_EQ(grapheme_count(ksha.data(), static_cast<uint32_t>(ksha.size())), 1u);
    // Hangul L V T.
    const std::string han = utf8(0x1100) + utf8(0x1161) + utf8(0x11A8);
    EXPECT_EQ(grapheme_count(han.data(), static_cast<uint32_t>(han.size())), 1u);
    // Words and sentences on plain text.
    EXPECT_EQ(whole(BreakKind::kWord, nullptr, "Kradzież 3.5 kg"), (Offsets{9, 10, 13, 14, 16}));
    EXPECT_EQ(whole(BreakKind::kSentence, nullptr, "Mr. Smith went. He left."),
              (Offsets{4, 16, 24}));
    EXPECT_EQ(whole(BreakKind::kSentence, nullptr, "e.g. the end"), (Offsets{12}));
}

}  // namespace
