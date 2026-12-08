// test_bolt_text_tokenize.cpp — search word tokenizer, word rule 1 (G2CHK-1351;
// contract docs/research/unicode-core-contract.md §10, §12).
//
// - ASCII byte-identity against an in-test copy of word rule 0 ([A-Za-z0-9_]
//   runs, ASCII-lowered), over the test_bolt_text_search fixtures and 10^6
//   (10^5 without NDEBUG) seeded random ASCII strings biased toward '.:,;_" and digits, for every
//   fold mode and several max_token_bytes, through the ASCII fast path and the
//   forced general path.
// - WordBreakTest oracle in three parts: (a) token_segment_is_word on every
//   untailored segment against the gc rule computed here from UnicodeData.txt;
//   (b) on lines without MidLetter/MidNum/MidNumLet/Single_Quote, the tailored
//   segments equal the ÷ positions and the tokens are its word segments;
//   (c) a hand table of the remapped classes.
// - Folding, NFC/NFKC, diacritic stripping, truncation, the source cut at a
//   grapheme boundary, invalid UTF-8, multi-chunk values against a whole-buffer
//   reference, scratch bounds with guard bytes, and the asserted preconditions.
// Official files are read from BOLT_UNICODE_DATA_DIR; a missing file fails.
// Test code may use std::string / std::vector / std::ifstream (contract §0).

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "bolt/kernels/bolt_text_search.h"
#include "bolt/kernels/bolt_text_tokenize.h"
#include "bolt/unicode/bolt_unicode.h"

namespace {

namespace uc = ::bolt::unicode;
using namespace bolt::kernels::text;

// ---- helpers ------------------------------------------------------------------

std::string u(uint32_t cp) {
    char b[4];
    const uint32_t n = uc::utf8_encode(cp, b);
    return std::string(b, n);
}

std::string cps(std::initializer_list<uint32_t> l) {
    std::string s;
    for (uint32_t c : l) s += u(c);
    return s;
}

struct Tok {
    std::string text;
    uint32_t b = 0, e = 0;
    int trunc = 0;
    bool operator==(const Tok& o) const { return text == o.text && b == o.b && e == o.e && trunc == o.trunc; }
};

std::ostream& operator<<(std::ostream& os, const Tok& t) {
    os << "{\"";
    for (char ch : t.text) {
        const auto c = static_cast<unsigned char>(ch);
        if (c >= 0x20 && c < 0x7F) os << c;
        else os << "\\x" << std::hex << static_cast<int>(c) << std::dec;
    }
    return os << "\" [" << t.b << "," << t.e << ") t=" << t.trunc << "}";
}

constexpr uint32_t kGuard = 32;
constexpr char kGuardByte = '\x5A';

// Tokenizes s; general = force the general path. Checks guard bytes past the
// scratch bound and that end is idempotent.
std::vector<Tok> run(const std::string& s, const TokenizerOptions& o, bool general) {
    TokenCursor c;
    token_cursor_init(&c);
    const uint32_t len = static_cast<uint32_t>(s.size());
    const uint32_t cap = static_cast<uint32_t>(token_scratch_bound(o));
    if (general) tokenize_detail::bind(&c, s.data(), len, o, cap, true);
    std::vector<char> buf(cap + kGuard, kGuardByte);
    std::vector<Tok> out;
    Token t{};
    for (size_t guard = 0; guard <= s.size() + 1; ++guard) {
        if (!tokenize_next(&c, s.data(), len, o, &t, buf.data(), cap)) break;
        EXPECT_GE(t.len, 1u);
        EXPECT_LE(t.len, o.max_token_bytes);
        EXPECT_LT(t.src_begin, t.src_end);
        EXPECT_LE(t.src_end, len);
        out.push_back(Tok{std::string(buf.data(), t.len), t.src_begin, t.src_end, t.truncated});
    }
    EXPECT_EQ(tokenize_next(&c, s.data(), len, o, &t, buf.data(), cap), 0u);
    EXPECT_EQ(tokenize_next(&c, s.data(), len, o, &t, buf.data(), cap), 0u);
    for (uint32_t i = 0; i < kGuard; ++i) EXPECT_EQ(buf[cap + i], kGuardByte) << "scratch written past bound";
    return out;
}

std::vector<std::string> texts(const std::vector<Tok>& v) {
    std::vector<std::string> r;
    for (const Tok& t : v) r.push_back(t.text);
    return r;
}

TokenizerOptions v1o();

std::vector<std::string> toks(const std::string& s, TokenizerOptions o = v1o()) {
    const std::vector<Tok> a = run(s, o, false);
    const std::vector<Tok> g = run(s, o, true);
    EXPECT_EQ(a, g) << "ASCII path and general path differ";
    return texts(a);
}

// This file tests word rule 1; word rule 2 (the default) is test_bolt_text_tokenize_v2.cpp.
TokenizerOptions v1o() {
    TokenizerOptions o;
    o.word_rule = kWordRuleVersionV1;
    return o;
}

TokenizerOptions opts(TokenFold f, TokenNorm n = TokenNorm::kNone, bool strip = false, uint32_t max = 255) {
    TokenizerOptions o = v1o();
    o.fold = f;
    o.norm = n;
    o.strip_diacritics = strip ? 1 : 0;
    o.max_token_bytes = max;
    return o;
}

// Word rule 0, written out again: [A-Za-z0-9_] runs, ASCII-lowered, truncated.
std::vector<Tok> legacy(const std::string& s, TokenFold f, uint32_t max) {
    auto wb = [](unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    };
    std::vector<Tok> r;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && !wb(static_cast<unsigned char>(s[i]))) ++i;
        const size_t b = i;
        while (i < s.size() && wb(static_cast<unsigned char>(s[i]))) ++i;
        if (i == b) continue;
        Tok t;
        t.b = static_cast<uint32_t>(b);
        t.e = static_cast<uint32_t>(i);
        const size_t n = i - b;
        t.trunc = n > max ? 1 : 0;
        for (size_t j = b; j < b + (n > max ? max : n); ++j) {
            char c = s[j];
            if (f != TokenFold::kNone && c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
            t.text.push_back(c);
        }
        r.push_back(t);
    }
    return r;
}

// ---- UCD readers (independent of the generator) ---------------------------------

std::string ucd_path(const char* rel) { return std::string(BOLT_UNICODE_DATA_DIR) + "/" + rel; }

// gc per code point from UnicodeData.txt (First/Last ranges expanded; absent = Cn).
const std::vector<std::string>& gc_table() {
    static std::vector<std::string> t;
    if (!t.empty()) return t;
    t.assign(0x110000, "Cn");
    std::ifstream f(ucd_path("UnicodeData.txt"), std::ios::binary);
    EXPECT_TRUE(f.good()) << "missing pinned UnicodeData.txt";
    std::string line;
    uint32_t first = 0;
    while (std::getline(f, line)) {
        std::vector<std::string> fld;
        std::stringstream ss(line);
        std::string x;
        while (std::getline(ss, x, ';')) fld.push_back(x);
        if (fld.size() < 3) continue;
        const uint32_t cp = static_cast<uint32_t>(std::stoul(fld[0], nullptr, 16));
        if (fld[1].find(", First>") != std::string::npos) { first = cp; continue; }
        const uint32_t lo = fld[1].find(", Last>") != std::string::npos ? first : cp;
        for (uint32_t c = lo; c <= cp; ++c) t[c] = fld[2];
    }
    return t;
}

bool gc_word(uint32_t cp) {
    const std::string& g = gc_table()[cp];
    return g[0] == 'L' || g == "Nd" || g == "Nl" || g == "No" || g == "Pc";
}

// WB per code point from WordBreakProperty.txt (@missing default Other).
const std::vector<std::string>& wb_table() {
    static std::vector<std::string> t;
    if (!t.empty()) return t;
    t.assign(0x110000, "Other");
    std::ifstream f(ucd_path("auxiliary/WordBreakProperty.txt"), std::ios::binary);
    EXPECT_TRUE(f.good()) << "missing pinned WordBreakProperty.txt";
    std::string line;
    while (std::getline(f, line)) {
        const std::string body = line.substr(0, line.find('#'));
        const size_t semi = body.find(';');
        if (semi == std::string::npos) continue;
        std::string range = body.substr(0, semi), val = body.substr(semi + 1);
        val.erase(0, val.find_first_not_of(' '));
        val.erase(val.find_last_not_of(' ') + 1);
        const size_t dots = range.find("..");
        const uint32_t lo = static_cast<uint32_t>(std::stoul(range, nullptr, 16));
        const uint32_t hi = dots == std::string::npos ? lo : static_cast<uint32_t>(std::stoul(range.substr(dots + 2), nullptr, 16));
        for (uint32_t c = lo; c <= hi; ++c) t[c] = val;
    }
    return t;
}

// Decodes s as the core does: invalid maximal subparts are U+FFFD.
std::vector<uint32_t> decode(const std::string& s) {
    std::vector<uint32_t> r;
    for (uint32_t i = 0; i < s.size();) {
        const uc::Decoded d = uc::utf8_decode(s.data(), static_cast<uint32_t>(s.size()), i);
        r.push_back(d.cp);
        i += d.len;
    }
    return r;
}

struct BreakCase {
    std::string text;
    std::vector<uint32_t> cps;
    std::vector<uint32_t> want;   // ÷ positions, excluding 0
    int line = 0;
};

std::vector<BreakCase> load_word_break_test() {
    std::ifstream f(ucd_path("auxiliary/WordBreakTest.txt"), std::ios::binary);
    EXPECT_TRUE(f.good()) << "missing pinned WordBreakTest.txt";
    std::vector<BreakCase> out;
    std::string line;
    int ln = 0;
    while (std::getline(f, line)) {
        ++ln;
        std::istringstream in(line.substr(0, line.find('#')));
        std::string tok;
        BreakCase c;
        c.line = ln;
        while (in >> tok) {
            if (tok == "\xC3\xB7") {
                if (!c.text.empty()) c.want.push_back(static_cast<uint32_t>(c.text.size()));
            } else if (tok != "\xC3\x97") {
                const uint32_t cp = static_cast<uint32_t>(std::stoul(tok, nullptr, 16));
                c.cps.push_back(cp);
                c.text += u(cp);
            }
        }
        if (!c.cps.empty()) out.push_back(c);
    }
    return out;
}

std::vector<uint32_t> boundaries(const std::string& s, const uc::WordTailoring* t) {
    std::vector<uint32_t> b(s.size() + 1);
    const uint32_t n = uc::segment_boundaries(uc::BreakKind::kWord, t, s.data(), static_cast<uint32_t>(s.size()),
                                              b.data(), static_cast<uint32_t>(b.size()));
    b.resize(n);
    return b;
}

// ---- whole-buffer reference of rule 1 (contract §10 steps, std::string) ---------

std::string nf(uc::NormForm f, const std::string& s) {
    const int64_t n = uc::nf_normalize(f, s.data(), static_cast<uint32_t>(s.size()), nullptr, 0);
    EXPECT_GE(n, 0);
    std::string r(static_cast<size_t>(n), '\0');
    EXPECT_EQ(uc::nf_normalize(f, s.data(), static_cast<uint32_t>(s.size()), &r[0], static_cast<uint32_t>(n)), n);
    return r;
}

std::string fold(uc::CaseFolding f, const std::string& s) {
    const int64_t n = uc::case_fold(s.data(), static_cast<uint32_t>(s.size()), nullptr, 0, f);
    EXPECT_GE(n, 0);
    std::string r(static_cast<size_t>(n), '\0');
    EXPECT_EQ(uc::case_fold(s.data(), static_cast<uint32_t>(s.size()), &r[0], static_cast<uint32_t>(n), f), n);
    return r;
}

std::string replace_invalid(const std::string& s) {
    std::string r;
    for (uint32_t c : decode(s)) r += u(c);
    return r;
}

// Longest prefix <= cap ending on a grapheme boundary of seg alone; else on a cp boundary.
size_t ref_source_cut(const std::string& seg, size_t cap) {
    std::vector<uint32_t> g(seg.size() + 1);
    const uint32_t n = uc::segment_boundaries(uc::BreakKind::kGrapheme, nullptr, seg.data(),
                                              static_cast<uint32_t>(seg.size()), g.data(),
                                              static_cast<uint32_t>(g.size()));
    size_t cut = 0;
    for (uint32_t i = 0; i < n && g[i] <= cap; ++i) cut = g[i];
    if (cut > 0) return cut;
    for (uint32_t i = 0; i < seg.size();) {
        const uc::Decoded d = uc::utf8_decode(seg.data(), static_cast<uint32_t>(seg.size()), i);
        if (i + d.len > cap) break;
        i += d.len;
        cut = i;
    }
    return cut;
}

std::vector<Tok> reference(const std::string& s, const TokenizerOptions& o) {
    std::vector<Tok> r;
    uint32_t beg = 0;
    const bool nfo = o.norm != TokenNorm::kNone || o.strip_diacritics;
    const bool compat = o.norm == TokenNorm::kNFKC;
    for (uint32_t e : boundaries(s, &kSearchWordTailoringV1)) {
        std::string seg = s.substr(beg, e - beg);
        Tok t;
        t.b = beg;
        t.e = e;
        beg = e;
        bool word = false;
        for (uint32_t c : decode(seg)) word = word || gc_word(c);
        if (!word) continue;
        const size_t cap = size_t(uc::kTokenSrcFactor) * o.max_token_bytes;
        if (seg.size() > cap) { seg.resize(ref_source_cut(seg, cap)); t.trunc = 1; }
        std::string x = replace_invalid(seg);
        if (nfo) x = nf(compat ? uc::NormForm::kNFKD : uc::NormForm::kNFD, x);
        if (o.strip_diacritics) {
            std::string y;
            for (uint32_t c : decode(x)) if (gc_table()[c] != "Mn") y += u(c);
            x = y;
        }
        if (o.fold != TokenFold::kNone)
            x = fold(o.fold == TokenFold::kFull ? uc::CaseFolding::kFull : uc::CaseFolding::kSimple, x);
        if (nfo) x = nf(compat ? uc::NormForm::kNFKC : uc::NormForm::kNFC, x);
        if (x.size() > o.max_token_bytes) {
            size_t k = 0;
            for (uint32_t c : decode(x)) { if (k + u(c).size() > o.max_token_bytes) break; k += u(c).size(); }
            x.resize(k);
            t.trunc = 1;
        }
        t.text = x;
        if (!x.empty()) r.push_back(t);
    }
    return r;
}

}  // namespace

// ---- constants and options ---------------------------------------------------------

TEST(TextTokenize, RuleConstants) {
    EXPECT_EQ(kWordRuleVersionAsciiV0, 0u);
    EXPECT_STREQ(kWordRuleNameAsciiV0, "ascii-word-v0");
    EXPECT_EQ(kWordRuleVersionV1, 1u);
    EXPECT_STREQ(kWordRuleNameV1, "uax29-16.0.0-search-v1");
    EXPECT_EQ(kWordRuleVersionV2, 2u);
    EXPECT_STREQ(kWordRuleNameV2, "uax29-16.0.0-nfkccf-v2");
    // New indexes default to rule 2 (owner decision 2026-12-08).
    EXPECT_EQ(kWordRuleVersion, kWordRuleVersionV2);
    EXPECT_STREQ(kWordRuleName, kWordRuleNameV2);
    EXPECT_STREQ(word_rule_name(1), kWordRuleNameV1);
    EXPECT_STREQ(word_rule_name(2), kWordRuleNameV2);
    EXPECT_EQ(word_rule_name(0), nullptr);   // rule 0 is the legacy ASCII kernels, not this tokenizer
    EXPECT_EQ(word_rule_name(3), nullptr);
    EXPECT_EQ(kSearchWordTailoringV1.version, kWordRuleVersionV1);
    EXPECT_EQ(kSearchWordTailoringV1.wb_as_other,
              uc::wb_bit(uc::WordBreak::MidLetter) | uc::wb_bit(uc::WordBreak::MidNum) |
                  uc::wb_bit(uc::WordBreak::MidNumLet) | uc::wb_bit(uc::WordBreak::Single_Quote));
    const TokenizerOptions d;
    EXPECT_EQ(d.word_rule, kWordRuleVersion);
    EXPECT_EQ(d.fold, TokenFold::kFull);
    EXPECT_EQ(d.norm, TokenNorm::kNone);
    EXPECT_EQ(d.strip_diacritics, 0);
    EXPECT_EQ(d.max_token_bytes, 255u);
}

TEST(TextTokenize, ScratchBoundFormula) {
    // Contract §10: default options at kBloomWordMaxBytes: S = 256, H = 768, bound 1,536.
    constexpr TokenizerOptions kBloom{TokenFold::kFull, TokenNorm::kNone, 0, kBloomWordMaxBytes, kWordRuleVersionV1};
    static_assert(token_scratch_bound(kBloom) == 1536u, "contract §10 figure");
    static_assert(sizeof(TokenCursor) + token_scratch_bound(kBloom) <= uc::kTokenStackScratchBytes, "stack budget");
    EXPECT_LE(offsetof(TokenCursor, wbase), 2304u);   // rule 1's part: "about 2.2 KiB"
    for (TokenFold f : {TokenFold::kNone, TokenFold::kSimple, TokenFold::kFull})
        for (TokenNorm n : {TokenNorm::kNone, TokenNorm::kNFC, TokenNorm::kNFKC})
            for (bool strip : {false, true})
                for (uint32_t m : {1u, 64u, 255u, uc::kTokenMaxBytesCap}) {
                    const TokenizerOptions o = opts(f, n, strip, m);
                    const uint32_t s = uc::kTokenSrcFactor * m;
                    const bool nfo = n != TokenNorm::kNone || strip;
                    const uc::NormForm de = n == TokenNorm::kNFKC ? uc::NormForm::kNFKD : uc::NormForm::kNFD;
                    const uc::NormForm co = n == TokenNorm::kNFKC ? uc::NormForm::kNFKC : uc::NormForm::kNFC;
                    const uint64_t d = nfo ? uc::nf_bound(de, s) : s;
                    const uint64_t ff = f != TokenFold::kNone ? d * uc::kCaseExpansion : d;
                    const uint64_t c = nfo ? uc::nf_bound(co, static_cast<uint32_t>(ff)) : ff;
                    const uint64_t h = std::max(d, std::max(ff, c));
                    EXPECT_EQ(token_scratch_bound(o), 2 * h);
                }
}

// ---- ASCII byte-identity ------------------------------------------------------------

namespace {

void check_ascii(const std::string& s, uint32_t max) {
    for (TokenFold f : {TokenFold::kNone, TokenFold::kSimple, TokenFold::kFull}) {
        const TokenizerOptions o = opts(f, TokenNorm::kNone, false, max);
        const std::vector<Tok> want = legacy(s, f, max);
        ASSERT_EQ(run(s, o, false), want) << "ascii path, s=\"" << s << "\" max=" << max;
        ASSERT_EQ(run(s, o, true), want) << "general path, s=\"" << s << "\" max=" << max;
    }
}

}  // namespace

TEST(TextTokenize, AsciiFixturesMatchWordRule0) {
    // The haystacks of test_bolt_text_search.cpp (KnownAnswers, RegexDifferential
    // fixed rows) and its random alphabets' ASCII members.
    const char* fixtures[] = {"a.gif", "gif", "gifs", "xgif", "a_gif", "GET images/hm HTTP", "GET images/hm_bg.gif",
                              "images/hm", "a/xb", "a/x b", "a/b", "abc", "cab", "xab", "GET /hm_bg.gif",
                              "GET /hm_bg.png", "GET /images/hm_bg.gif HTTP/1.0", "hm_bg.jpg", "hm_bg.png", "", " ",
                              "head a tail", "Hello, World!", "can't won't", "3.14 1,000 a:b e.g. U.S.A.",
                              "\"quoted\" 'single'", "__init__", "a\r\nb\tc\x0B" "d\x0C" "e", "x--y;;z::w"};
    for (const char* s : fixtures)
        for (uint32_t m : {1u, 3u, 64u, 255u}) check_ascii(s, m);
    std::mt19937 g(7);
    const char a1[] = {'a', 'b', 'A', 'B', '_', '/', ' ', '.', '1'};
    const char a2[] = {'a', 'b', 'c', 'd', 'x', 'y', '.', '/', '1', '_', 'h', 'm', 'g', 'i', 'f', 'A', 'B', '\n'};
    for (int i = 0; i < 2000; ++i) {
        std::string s;
        const char* al = i % 2 ? a1 : a2;
        const size_t an = i % 2 ? sizeof(a1) : sizeof(a2);
        for (size_t n = g() % 41, k = 0; k < n; ++k) s.push_back(al[g() % an]);
        check_ascii(s, 1u + g() % 12u);
    }
}

TEST(TextTokenize, AsciiRandomMillionMatchWordRule0) {
    // 10^6 seeded strings in a release build, 10^5 in a debug or sanitizer
    // build (BOLT_TOKENIZE_ASCII_ITERS overrides), biased toward '.:,;_" and
    // digits; every fold mode, rotating max_token_bytes, both paths.
#ifdef NDEBUG
    uint64_t iters = 1000000;
#else
    uint64_t iters = 100000;
#endif
    if (const char* e = std::getenv("BOLT_TOKENIZE_ASCII_ITERS")) iters = std::strtoull(e, nullptr, 10);
    std::mt19937_64 g(0x1351);
    const char biased[] = ".:,;_\"'0123456789";
    const uint32_t maxes[] = {1, 2, 5, 8, 16, 64, 255};
    std::string s;
    for (uint64_t i = 0; i < iters; ++i) {
        s.clear();
        const size_t n = g() % 33;
        for (size_t k = 0; k < n; ++k) {
            const uint64_t r = g() % 8;
            if (r < 3) s.push_back(biased[g() % (sizeof(biased) - 1)]);
            else if (r < 6) s.push_back(static_cast<char>("aZbYcXqQ"[g() % 8]));
            else if (r < 7) s.push_back(' ');
            else s.push_back(static_cast<char>(g() % 0x80));
        }
        check_ascii(s, maxes[i % (sizeof(maxes) / sizeof(maxes[0]))]);
        if (::testing::Test::HasFatalFailure()) return;
    }
}

TEST(TextTokenize, AsciiLongRunsAcrossChunks) {
    // Runs longer than kTokenizeChunkBytes and than S, and values spanning many chunks.
    std::mt19937 g(99);
    for (int i = 0; i < 200; ++i) {
        std::string s;
        const size_t n = g() % 3000;
        for (size_t k = 0; k < n; ++k) s.push_back(g() % 50 == 0 ? '.' : static_cast<char>('a' + g() % 3));
        check_ascii(s, 1u + g() % 300u);
        check_ascii(s, uc::kTokenMaxBytesCap);
    }
}

// ---- WordBreakTest oracle --------------------------------------------------------------

TEST(TextTokenize, WordBreakTestA_SegmentPredicate) {
    const std::vector<BreakCase> cases = load_word_break_test();
    ASSERT_GT(cases.size(), 1800u);
    size_t segs = 0, words = 0;
    for (const BreakCase& c : cases) {
        const std::vector<uint32_t> b = boundaries(c.text, nullptr);
        ASSERT_EQ(b, c.want) << "line " << c.line;
        uint32_t beg = 0;
        size_t ci = 0, off = 0;
        for (uint32_t e : b) {
            bool want = false;
            while (ci < c.cps.size() && off < e) {   // cps of this segment
                want = want || gc_word(c.cps[ci]);
                off += u(c.cps[ci]).size();
                ++ci;
            }
            EXPECT_EQ(token_segment_is_word(c.text.data() + beg, e - beg), want) << "line " << c.line << " seg@" << beg;
            ++segs;
            words += want;
            beg = e;
        }
    }
    EXPECT_GT(words, 1000u);
    EXPECT_GT(segs, words);
}

TEST(TextTokenize, WordBreakTestB_TailoredSegmentsOnUntouchedLines) {
    const std::vector<BreakCase> cases = load_word_break_test();
    const std::vector<std::string>& wb = wb_table();
    size_t used = 0;
    for (const BreakCase& c : cases) {
        bool remapped = false;
        for (uint32_t cp : c.cps) {
            const std::string& w = wb[cp];
            remapped = remapped || w == "MidLetter" || w == "MidNum" || w == "MidNumLet" || w == "Single_Quote";
        }
        if (remapped) continue;
        ++used;
        ASSERT_EQ(boundaries(c.text, &kSearchWordTailoringV1), c.want) << "line " << c.line;
        // The tokens are exactly the word segments among the ÷ positions.
        std::vector<std::pair<uint32_t, uint32_t>> want;
        uint32_t beg = 0;
        for (uint32_t e : c.want) {
            bool w = false;
            for (uint32_t cp : decode(c.text.substr(beg, e - beg))) w = w || gc_word(cp);
            if (w) want.emplace_back(beg, e);
            beg = e;
        }
        for (TokenFold f : {TokenFold::kNone, TokenFold::kFull}) {
            const std::vector<Tok> got = run(c.text, opts(f), false);
            ASSERT_EQ(got.size(), want.size()) << "line " << c.line;
            for (size_t i = 0; i < got.size(); ++i) {
                EXPECT_EQ(got[i].b, want[i].first) << "line " << c.line;
                EXPECT_EQ(got[i].e, want[i].second) << "line " << c.line;
            }
            EXPECT_EQ(got, reference(c.text, opts(f))) << "line " << c.line;
        }
    }
    // UCD 16.0.0 WordBreakTest.txt: 1,826 cases, 609 of them hold no
    // MidLetter/MidNum/MidNumLet/Single_Quote code point (counted independently
    // from WordBreakProperty.txt). Exact, so a reader regression that skips
    // lines cannot pass silently; a UCD bump updates this number.
    EXPECT_EQ(used, 609u);
}

TEST(TextTokenize, WordBreakTestC_RemappedClassesHandTable) {
    struct Case {
        std::string in;
        std::vector<std::string> want;   // default options (full fold)
    };
    const std::string heb_alef = u(0x05D0), heb_bet = u(0x05D1);
    const std::vector<Case> cases = {
        {"can't", {"can", "t"}},
        {"can" + u(0x2019) + "t", {"can", "t"}},                     // MidNumLet
        {"l" + u(0x00B7) + "l", {"l", "l"}},                         // MidLetter
        {"3.14", {"3", "14"}},
        {"1,000", {"1", "000"}},
        {"a:b", {"a", "b"}},
        {"e.g.", {"e", "g"}},
        {"rock'n'roll", {"rock", "n", "roll"}},
        {"U.S.A.", {"u", "s", "a"}},
        {"x;y", {"x", "y"}},                                          // MidNum
        {"12:30", {"12", "30"}},
        {"$100.50", {"100", "50"}},
        {"a" + u(0xFF0E) + "b", {"a", "b"}},                         // fullwidth full stop, MidNumLet
        {"a" + u(0xFE13) + "b", {"a", "b"}},                         // presentation colon, MidLetter
        {"1" + u(0x066C) + "2", {"1", "2"}},                         // Arabic thousands separator, MidNum
        {heb_alef + u(0x05F4) + heb_bet, {heb_alef, heb_bet}},       // gershayim: MidLetter -> Other
        {heb_alef + u(0x05F3), {heb_alef + u(0x05F3)}},              // geresh is ALetter: stays
        {heb_alef + "\"" + heb_bet, {heb_alef + "\"" + heb_bet}},    // WB7b/7c Double_Quote kept
        {heb_alef + "'", {heb_alef}},                                // WB7a Single_Quote -> Other
        {heb_alef + "\"", {heb_alef}},                               // no WB7c without the second letter
        {"foo_bar __x__", {"foo_bar", "__x__"}},                      // ExtendNumLet joins
        {"Hello, World!", {"hello", "world"}},
        {"C++ & C#", {"c", "c"}},
        {"abc" + cps({0x0414, 0x0435, 0x0444}), {"abc" + cps({0x0434, 0x0435, 0x0444})}},   // mixed script, one word
        {cps({0x65E5, 0x672C, 0x8A9E}), {u(0x65E5), u(0x672C), u(0x8A9E)}},                // Han: one per cp
        {cps({0x3072, 0x3089}), {u(0x3072), u(0x3089)}},                                    // Hiragana
        {cps({0x30AB, 0x30BF, 0x30AB, 0x30CA}), {cps({0x30AB, 0x30BF, 0x30AB, 0x30CA})}},   // Katakana WB13
        {cps({0x0661, 0x0662, 0x0663}), {cps({0x0661, 0x0662, 0x0663})}},                   // Arabic-Indic digits
        {"a" + u(0x200D) + "b", {"a" + u(0x200D) + "b"}},             // WB4 ZWJ inside a word
        {u(0x1F44D) + u(0x1F3FD) + " ok", {"ok"}},                    // emoji is So
        {u(0x1F1F5) + u(0x1F1F1), {}},                                // RI pair: no token
        {u(0x216B), {u(0x217B)}},                                     // Nl, folds to small roman twelve
        {u(0x00BD) + " " + u(0x2460), {u(0x00BD), u(0x2460)}},       // No
        {"Stra" + u(0x00DF) + "e", {"strasse"}},                     // full fold ß
        {u(0xFB01) + "ne", {"fine"}},                                // ligature fold
        {u(0x0130) + "stanbul", {"i" + u(0x0307) + "stanbul"}},      // İ full fold without T
        {u(0x03A3) + u(0x0391) + u(0x03A3), {cps({0x03C3, 0x03B1, 0x03C3})}},
        {"na" + u(0x00EF) + "ve caf" + u(0x00E9), {"na" + u(0x00EF) + "ve", "caf" + u(0x00E9)}},
    };
    EXPECT_GE(cases.size(), 30u);
    for (const Case& c : cases) {
        EXPECT_EQ(toks(c.in), c.want) << "input: " << Tok{c.in};
        EXPECT_EQ(run(c.in, v1o(), false), reference(c.in, v1o())) << Tok{c.in};
    }
    // Untailored, the same inputs keep the joins the search rule drops.
    EXPECT_EQ(boundaries("can't", nullptr), (std::vector<uint32_t>{5}));
    EXPECT_EQ(boundaries("3.14", nullptr), (std::vector<uint32_t>{4}));
    EXPECT_EQ(boundaries("can't", &kSearchWordTailoringV1), (std::vector<uint32_t>{3, 4, 5}));
}

// ---- folding, normalisation, stripping -------------------------------------------------

TEST(TextTokenize, PolishAndGermanExamples) {
    const std::string kradziez_up = "Kradzie" + u(0x017C), kradziez = "kradzie" + u(0x017C);
    EXPECT_EQ(toks(kradziez_up), toks(kradziez));
    EXPECT_EQ(toks(kradziez_up), (std::vector<std::string>{kradziez}));
    const std::string lodz = u(0x0141) + u(0x00F3) + "d" + u(0x017A);             // Łódź
    EXPECT_EQ(toks(lodz), (std::vector<std::string>{u(0x0142) + u(0x00F3) + "d" + u(0x017A)}));   // łódź
    EXPECT_EQ(toks(lodz, opts(TokenFold::kFull, TokenNorm::kNone, true)),
              (std::vector<std::string>{u(0x0142) + "odz"}));                      // łodz
    const std::string lodz_nfd = u(0x0141) + "o" + u(0x0301) + "dz" + u(0x0301);
    EXPECT_EQ(toks(lodz_nfd, opts(TokenFold::kFull, TokenNorm::kNFC)), toks(lodz));
    EXPECT_NE(toks(lodz_nfd), toks(lodz));                                         // no norm: bytes differ
    const std::string muller = "M" + u(0x00FC) + "ller", muller_up = "M" + u(0x00DC) + "LLER";
    EXPECT_EQ(toks(muller), toks(muller_up));
    EXPECT_EQ(toks(muller), (std::vector<std::string>{"m" + u(0x00FC) + "ller"}));
    EXPECT_EQ(toks(muller_up, opts(TokenFold::kFull, TokenNorm::kNone, true)), (std::vector<std::string>{"muller"}));
    EXPECT_EQ(toks(kradziez_up, opts(TokenFold::kNone)), (std::vector<std::string>{kradziez_up}));
    EXPECT_EQ(toks("Kradzie" + u(0x017C) + " mienia, art. 278 \xC2\xA7 1"),
              (std::vector<std::string>{kradziez, "mienia", "art", "278", "1"}));
}

TEST(TextTokenize, FoldModes) {
    const std::string s = "Stra" + u(0x00DF) + "e " + u(0x0130);
    EXPECT_EQ(toks(s, opts(TokenFold::kNone)), (std::vector<std::string>{"Stra" + u(0x00DF) + "e", u(0x0130)}));
    EXPECT_EQ(toks(s, opts(TokenFold::kSimple)), (std::vector<std::string>{"stra" + u(0x00DF) + "e", u(0x0130)}));
    EXPECT_EQ(toks(s, opts(TokenFold::kFull)), (std::vector<std::string>{"strasse", "i" + u(0x0307)}));
}

TEST(TextTokenize, NormalisationOptions) {
    // NFKC: the ligature and fullwidth letters become ASCII; NFC keeps them.
    const std::string s = u(0xFB01) + "x " + u(0xFF21) + u(0xFF22);
    EXPECT_EQ(toks(s, opts(TokenFold::kNone, TokenNorm::kNFKC)), (std::vector<std::string>{"fix", "AB"}));
    EXPECT_EQ(toks(s, opts(TokenFold::kNone, TokenNorm::kNFC)),
              (std::vector<std::string>{u(0xFB01) + "x", u(0xFF21) + u(0xFF22)}));
    EXPECT_EQ(toks(s, opts(TokenFold::kFull, TokenNorm::kNFKC)), (std::vector<std::string>{"fix", "ab"}));
    // Precomposed and decomposed e-acute agree under NFC.
    EXPECT_EQ(toks("caf" + u(0x00E9), opts(TokenFold::kFull, TokenNorm::kNFC)),
              toks("cafe" + u(0x0301), opts(TokenFold::kFull, TokenNorm::kNFC)));
}

TEST(TextTokenize, NfkcRunsAfterSegmentation) {
    // Known effect (header, contract §10): NFKC is per token, after
    // segmentation, so compatibility-equivalent values can segment differently
    // and NFKC tokens can hold non-word characters.
    const TokenizerOptions k = opts(TokenFold::kFull, TokenNorm::kNFKC);
    EXPECT_EQ(toks("x" + u(0x00B2) + "x", k), (std::vector<std::string>{"x", "2", "x"}));
    EXPECT_EQ(toks("x2x", k), (std::vector<std::string>{"x2x"}));
    EXPECT_EQ(toks(u(0x2474), k), (std::vector<std::string>{"(1)"}));
    EXPECT_EQ(toks("(1)", k), (std::vector<std::string>{"1"}));   // not a fixed point
    EXPECT_EQ(toks(u(0x2488), k), (std::vector<std::string>{"1."}));
    EXPECT_EQ(toks(u(0x00BD), k), (std::vector<std::string>{"1" + u(0x2044) + "2"}));
    // NFC keeps the compatibility characters.
    EXPECT_EQ(toks(u(0x2474), opts(TokenFold::kFull, TokenNorm::kNFC)), (std::vector<std::string>{u(0x2474)}));
}

TEST(TextTokenize, DefaultIgnorableFormatCharsStayInToken) {
    // Known effect: WB4 attaches Cf to the word, strip drops Mn only and
    // NFC/NFKC keep Cf, so "pra<SHY>wo" never yields "prawo" under rule 1.
    const std::string shy = "pra" + u(0x00AD) + "wo";
    EXPECT_EQ(toks(shy, opts(TokenFold::kFull)), (std::vector<std::string>{shy}));
    EXPECT_EQ(toks(shy, opts(TokenFold::kSimple, TokenNorm::kNFC)), (std::vector<std::string>{shy}));
    EXPECT_EQ(toks(shy, opts(TokenFold::kFull, TokenNorm::kNFKC, true)), (std::vector<std::string>{shy}));
    for (uint32_t cp : {0x200Cu, 0x200Du, 0x2060u, 0xFEFFu}) {
        const std::string w = "ab" + u(cp) + "cd";
        EXPECT_EQ(toks(w, opts(TokenFold::kFull, TokenNorm::kNFKC, true)), (std::vector<std::string>{w}))
            << std::hex << cp;
    }
}

TEST(TextTokenize, StreamSafeCgjInNormTokens) {
    // Known effect: with norm on and strip off, a run of more than 30
    // non-starters gets a U+034F CGJ (UAX #15 §13); strip removes it (Mn).
    std::string s = "a";
    for (int i = 0; i < 40; ++i) s += u(0x0301);
    const std::string cgj = u(0x034F);
    for (TokenNorm n : {TokenNorm::kNFC, TokenNorm::kNFKC}) {
        const std::vector<std::string> t = toks(s, opts(TokenFold::kSimple, n));
        ASSERT_EQ(t.size(), 1u);
        const size_t at = t[0].find(cgj);
        ASSERT_NE(at, std::string::npos);
        EXPECT_EQ(t[0].find(cgj, at + 1), std::string::npos);
        // a + 0301 composes to U+00E1, so 29 marks precede the CGJ and 10 follow it.
        std::string want = u(0x00E1);
        for (int i = 0; i < 29; ++i) want += u(0x0301);
        want += cgj;
        for (int i = 0; i < 10; ++i) want += u(0x0301);
        EXPECT_EQ(t[0], want);
        EXPECT_EQ(toks(s, opts(TokenFold::kSimple, n, true)), (std::vector<std::string>{"a"}));
    }
    // No norm, no strip: the source bytes, no CGJ.
    EXPECT_EQ(toks(s, opts(TokenFold::kSimple)), (std::vector<std::string>{s}));
}

TEST(TextTokenize, YpogegrammeniNormalisedAfterFold) {
    // U+0345 (ccc 240) folds to U+03B9 (ccc 0): step 4 is a full NFC, so the
    // token is NFC and tokenizing the token again gives it back.
    const std::string s = "a" + u(0x0345) + u(0x0301);
    for (TokenNorm n : {TokenNorm::kNFC, TokenNorm::kNFKC}) {
        const std::vector<std::string> t = toks(s, opts(TokenFold::kFull, n));
        ASSERT_EQ(t, (std::vector<std::string>{u(0x00E1) + u(0x03B9)}));
        EXPECT_TRUE(uc::nf_is_normalized(uc::NormForm::kNFC, t[0].data(), static_cast<uint32_t>(t[0].size())));
        EXPECT_EQ(toks(t[0], opts(TokenFold::kFull, n)), t);
    }
    const std::string greek = cps({0x0391, 0x0345});   // capital alpha + ypogegrammeni
    const std::vector<std::string> g = toks(greek, opts(TokenFold::kFull, TokenNorm::kNFC));
    EXPECT_EQ(g, (std::vector<std::string>{cps({0x03B1, 0x03B9})}));
    EXPECT_EQ(toks(g[0], opts(TokenFold::kFull, TokenNorm::kNFC)), g);
}

TEST(TextTokenize, StripRemovesEveryMnOnly) {
    // Devanagari: virama (Mn) and vowel sign AA (Mc): strip drops the virama only.
    const std::string deva = cps({0x0915, 0x094D, 0x0937, 0x093E});
    EXPECT_EQ(toks(deva, opts(TokenFold::kFull, TokenNorm::kNone, true)), (std::vector<std::string>{cps({0x0915, 0x0937, 0x093E})}));
    EXPECT_EQ(toks(deva), (std::vector<std::string>{deva}));
    // Enclosing mark (Me) kept.
    EXPECT_EQ(toks("a" + u(0x20DD), opts(TokenFold::kFull, TokenNorm::kNone, true)), (std::vector<std::string>{"a" + u(0x20DD)}));
}

// ---- truncation and the source cut ------------------------------------------------------

TEST(TextTokenize, TruncationNeverSplitsACodePoint) {
    const std::string w = "kradzie" + u(0x017C);                 // 9 bytes, ż is 2
    std::vector<Tok> t = run(w, opts(TokenFold::kFull, TokenNorm::kNone, false, 8), false);
    ASSERT_EQ(t.size(), 1u);
    EXPECT_EQ(t[0].text, "kradzie");
    EXPECT_EQ(t[0].trunc, 1);
    EXPECT_EQ(t[0].e, 9u);
    t = run(w, opts(TokenFold::kFull, TokenNorm::kNone, false, 9), false);
    EXPECT_EQ(t[0].text, w);
    EXPECT_EQ(t[0].trunc, 0);
    const std::string han = cps({0x10000 + 0x0, 0x10001});        // 4-byte letters (Linear B)
    for (uint32_t m = 1; m <= 9; ++m) {
        for (const std::string& s : {w, han, std::string("\xC3\x9F") + "\xC3\x9F" + "\xC3\x9F"}) {
            for (TokenFold f : {TokenFold::kNone, TokenFold::kFull}) {
                for (const Tok& k : run(s, opts(f, TokenNorm::kNone, false, m), false)) {
                    EXPECT_LE(k.text.size(), m);
                    EXPECT_TRUE(uc::utf8_valid(k.text.data(), static_cast<uint32_t>(k.text.size()))) << k;
                }
            }
        }
    }
}

TEST(TextTokenize, SourceCutAtGraphemeBoundary) {
    // max 16 -> S = 64. "ab" then e + 300 x U+0301 (one grapheme of 601 bytes):
    // the source is cut after "ab", never inside the grapheme.
    std::string s = "abe";
    for (int i = 0; i < 300; ++i) s += u(0x0301);
    const TokenizerOptions o = opts(TokenFold::kFull, TokenNorm::kNone, false, 16);
    std::vector<Tok> t = run(s, o, false);
    ASSERT_EQ(t.size(), 1u);
    EXPECT_EQ(t[0].text, "ab");
    EXPECT_EQ(t[0].trunc, 1);
    EXPECT_EQ(t[0].b, 0u);
    EXPECT_EQ(t[0].e, s.size());
    EXPECT_EQ(t, reference(s, o));
    // First grapheme alone longer than S: cut at a code-point boundary (63 bytes),
    // then truncated to 16 bytes = e + 7 marks.
    std::string m = "e";
    for (int i = 0; i < 300; ++i) m += u(0x0301);
    t = run(m, o, false);
    ASSERT_EQ(t.size(), 1u);
    EXPECT_EQ(t[0].text, m.substr(0, 15));
    EXPECT_EQ(t[0].trunc, 1);
    EXPECT_EQ(t, reference(m, o));
    // With strip, the marks go and the cut prefix is "e".
    EXPECT_EQ(texts(run(m, opts(TokenFold::kFull, TokenNorm::kNone, true, 16), false)), (std::vector<std::string>{"e"}));
    // A 300-mark grapheme under the default options fits S = 1020: no cut.
    t = run(s, v1o(), false);
    EXPECT_EQ(t[0].text, s.substr(0, 255));
    EXPECT_EQ(t[0].trunc, 1);
}

// ---- invalid UTF-8 -----------------------------------------------------------------

TEST(TextTokenize, InvalidUtf8IsReplacementChar) {
    // Invalid subparts are U+FFFD (So): separators, never words.
    EXPECT_EQ(toks("ab\x80" "cd\xFF" "ef"), (std::vector<std::string>{"ab", "cd", "ef"}));
    EXPECT_EQ(toks("\xE2\x82" "x"), (std::vector<std::string>{"x"}));
    EXPECT_EQ(toks("\x80\xCC\x81"), (std::vector<std::string>{}));   // FFFD + mark: one non-word segment
    EXPECT_EQ(toks("a\xC3"), (std::vector<std::string>{"a"}));         // truncated at eot
    // U+2139 is Ll and Extended_Pictographic: WB4 + WB3c join FFFD ZWJ U+2139 into
    // one segment holding a letter, so the token carries EF BF BD.
    const std::string s = "\x80" + u(0x200D) + u(0x2139);
    for (TokenizerOptions o : {opts(TokenFold::kNone), opts(TokenFold::kFull), opts(TokenFold::kFull, TokenNorm::kNFC, true)}) {
        const std::vector<Tok> t = run(s, o, false);
        ASSERT_EQ(t.size(), 1u);
        EXPECT_EQ(t[0].text, u(0xFFFD) + u(0x200D) + u(0x2139));
        EXPECT_EQ(t, reference(s, o));
    }
    // U+FF9E/U+FF9F are gc Lm and WB Extend: WB4 attaches them to FFFD, giving a
    // word segment that starts with an invalid subpart.
    for (uint32_t cp : {0xFF9Eu, 0xFF9Fu}) {
        const std::string x = "a \xFF" + u(cp) + " b";
        for (TokenizerOptions o : {opts(TokenFold::kNone), opts(TokenFold::kFull)}) {
            for (bool general : {false, true}) {
                const std::vector<Tok> t = run(x, o, general);
                ASSERT_EQ(t.size(), 3u);
                EXPECT_EQ(t[1].text, u(0xFFFD) + u(cp));
                EXPECT_EQ(t[1].b, 2u);
                EXPECT_EQ(t[1].e, 6u);
                EXPECT_EQ(t, reference(x, o));
            }
        }
    }
}

// ---- single-needle prefilter (header SINGLE-NEEDLE MATCHING) ---------------------------

// Rule 1: the row holds a token equal to the needle's single token.
bool rule1_has_word(const std::string& needle, const std::string& row, const TokenizerOptions& o) {
    const std::vector<Tok> n = run(needle, o, false);
    if (n.size() != 1) return false;
    for (const Tok& t : run(row, o, false))
        if (t.text == n[0].text) return true;
    return false;
}

bool prefilter(const std::string& needle, const std::string& row, const TokenizerOptions& o) {
    TokenPattern p;
    EXPECT_TRUE(token_compile(needle.data(), static_cast<uint32_t>(needle.size()), o.fold != TokenFold::kNone, &p));
    return token_match_one(&p, row.data(), static_cast<uint32_t>(row.size()));
}

TEST(TextTokenize, SingleNeedlePrefilterExactness) {
    // Exact inside the stated conditions: one [A-Za-z0-9_]+ run, shorter than
    // max_token_bytes, ASCII row, ci = (fold != kNone). Seeded differential.
    std::mt19937 rng(1351u);
    const char alpha[] = "aAbB_09 .:=-'\"xX";
    for (TokenFold f : {TokenFold::kNone, TokenFold::kSimple, TokenFold::kFull}) {
        for (uint32_t max : {4u, 8u, 64u}) {
            const TokenizerOptions o = opts(f, TokenNorm::kNone, false, max);
            for (int it = 0; it < 4000; ++it) {
                std::string row;
                const int rl = static_cast<int>(rng() % 24u);
                for (int i = 0; i < rl; ++i) row += alpha[rng() % (sizeof(alpha) - 1)];
                std::string needle;
                const uint32_t nl = 1u + rng() % (max - 1u);   // 1 .. max-1
                for (uint32_t i = 0; i < nl; ++i) needle += "aAbB_09xX"[rng() % 9u];
                if (rng() % 3u == 0 && row.size() >= nl) needle = row.substr(rng() % (row.size() - nl + 1), nl);
                bool one_run = true;
                for (char ch : needle) one_run = one_run && tokenize_detail::ascii_word_byte(static_cast<uint8_t>(ch));
                if (!one_run) continue;
                EXPECT_EQ(prefilter(needle, row, o), rule1_has_word(needle, row, o))
                    << "needle '" << needle << "' row '" << row << "' max " << max;
            }
        }
    }
    const TokenizerOptions o64 = opts(TokenFold::kFull, TokenNorm::kNone, false, 64);
    // Outside the conditions it is not exact. Truncation: a needle of
    // max_token_bytes bytes is a token of any longer run of the same prefix.
    const std::string x64(64, 'x'), x65(65, 'x');
    EXPECT_TRUE(rule1_has_word(x64, x65, o64));
    EXPECT_FALSE(prefilter(x64, x65, o64));
    // Punctuated needles tokenize to 2 tokens; token_match_one takes them as a phrase.
    for (const char* n : {"e.g.", "latency ms", "user_id=4711"}) {
        EXPECT_EQ(run(n, o64, false).size(), 2u) << n;
        EXPECT_TRUE(prefilter(n, std::string("see ") + n + " here", o64)) << n;
        EXPECT_FALSE(rule1_has_word(n, std::string("see ") + n + " here", o64)) << n;
    }
}

// ---- multi-chunk values against the whole-buffer reference ---------------------------

TEST(TextTokenize, RandomUnicodeMatchesReference) {
    const std::vector<std::string> alpha = {
        "a", "Z", "7", "_", " ", ".", ",", ":", ";", "'", "\"", "-", "\n", "\r\n",
        u(0x00E9), "e" + u(0x0301), u(0x0345), u(0x0301), u(0x00B7), u(0x2019), u(0x05D0), u(0x05F4), u(0x05F3),
        u(0x017C), u(0x0141), u(0x00DF), u(0x0130), u(0x03A3), u(0xFB01), u(0xFF21), u(0x65E5), u(0x30AB),
        u(0x0E01), u(0x0E34), u(0x200D), u(0x00AD), u(0x1F44D), u(0x1F1F5), u(0x2139), u(0x0661), u(0x216B),
        u(0x0915), u(0x094D), u(0x093E), "\x80", "\xFF", "\xE2\x82", u(0x0344), u(0x1E9E), u(0xFF0E)};
    std::mt19937 g(1351);
    for (int i = 0; i < 1500; ++i) {
        std::string s;
        const size_t n = g() % (i % 10 == 0 ? 700 : 60);
        for (size_t k = 0; k < n; ++k) s += alpha[g() % alpha.size()];
        const uint32_t maxes[] = {1, 4, 13, 64, 255};
        const TokenizerOptions o = opts(static_cast<TokenFold>(g() % 3), static_cast<TokenNorm>(g() % 3), g() % 2 == 0,
                                        maxes[g() % 5]);
        ASSERT_EQ(run(s, o, false), reference(s, o)) << "iteration " << i;
    }
}

TEST(TextTokenize, WordsSpanningChunkBoundaries) {
    // A long word crossing several kTokenizeChunkBytes chunks with a pending
    // WB4 run, and words placed exactly at the chunk edges.
    std::string s(uc::kTokenizeChunkBytes - 2, ' ');
    s += "Kradzie" + u(0x017C);                                     // straddles the first chunk edge
    for (int i = 0; i < 400; ++i) s += u(0x0301);                   // 800 bytes of Extend
    s += " " + std::string(uc::kTokenizeChunkBytes, 'x') + " end";
    const TokenizerOptions o = v1o();
    const std::vector<Tok> t = run(s, o, false);
    EXPECT_EQ(t, reference(s, o));
    ASSERT_EQ(t.size(), 3u);
    EXPECT_EQ(t[2].text, "end");
}

// ---- preconditions -------------------------------------------------------------------

TEST(TextTokenize, EmptyAndSeparatorOnly) {
    EXPECT_TRUE(toks("").empty());
    EXPECT_TRUE(toks(" .,;:!? ").empty());
    EXPECT_TRUE(toks(u(0x3000) + u(0x2014)).empty());
}

TEST(TextTokenize, OptionsValid) {
    const TokenizerOptions d = v1o();
    EXPECT_TRUE(tokenizer_options_valid(d, token_scratch_bound(d)));
    EXPECT_FALSE(tokenizer_options_valid(d, token_scratch_bound(d) - 1));
    TokenizerOptions o = d;
    o.max_token_bytes = 0;
    EXPECT_FALSE(tokenizer_options_valid(o, 1u << 30));
    o.max_token_bytes = uc::kTokenMaxBytesCap + 1;
    EXPECT_FALSE(tokenizer_options_valid(o, 1u << 30));
    o.max_token_bytes = uc::kTokenMaxBytesCap;
    EXPECT_TRUE(tokenizer_options_valid(o, token_scratch_bound(o)));
    // Enum fields and strip_diacritics out of range (a corrupt or
    // forward-version persisted tuple) are refused.
    const uint64_t big = 1u << 30;
    TokenizerOptions e = d;
    e.fold = static_cast<TokenFold>(3);
    EXPECT_FALSE(tokenizer_options_valid(e, big));
    e.fold = static_cast<TokenFold>(7);
    EXPECT_FALSE(tokenizer_options_valid(e, big));
    e = d;
    e.norm = static_cast<TokenNorm>(3);
    EXPECT_FALSE(tokenizer_options_valid(e, big));
    e.norm = static_cast<TokenNorm>(9);
    EXPECT_FALSE(tokenizer_options_valid(e, big));
    e = d;
    e.strip_diacritics = 2;
    EXPECT_FALSE(tokenizer_options_valid(e, big));
    e.strip_diacritics = 5;
    EXPECT_FALSE(tokenizer_options_valid(e, big));
    e.strip_diacritics = 1;
    EXPECT_TRUE(tokenizer_options_valid(e, token_scratch_bound(e)));
    e = TokenizerOptions{static_cast<TokenFold>(7), static_cast<TokenNorm>(9), 5, 255, kWordRuleVersionV1};
    EXPECT_FALSE(tokenizer_options_valid(e, big));
    // Contract §10 arena figure: NFKC at kBloomWordMaxBytes is 188,180 B (2 x 94,090).
    EXPECT_EQ(token_scratch_bound(opts(TokenFold::kFull, TokenNorm::kNFKC, false, kBloomWordMaxBytes)), 188180u);
    // The 1,536 B default buffer is too small once norm/strip are on.
    TokenizerOptions n = opts(TokenFold::kFull, TokenNorm::kNFC, true, kBloomWordMaxBytes);
    EXPECT_FALSE(tokenizer_options_valid(n, token_scratch_bound(opts(TokenFold::kFull, TokenNorm::kNone, false,
                                                                     kBloomWordMaxBytes))));
}

TEST(TextTokenize, InitOnDirtyCursor) {
    // token_cursor_init leaves b[] as it was; refill must write it before any read.
    const std::string s = std::string(uc::kTokenizeChunkBytes + 7, 'q') + " Kradzie" + u(0x017C) + " " + u(0x65E5);
    for (bool general : {false, true}) {
        TokenCursor c;
        std::memset(&c, 0xA5, sizeof c);
        token_cursor_init(&c);
        const TokenizerOptions o = v1o();
        std::vector<char> buf(token_scratch_bound(o));
        if (general)
            tokenize_detail::bind(&c, s.data(), static_cast<uint32_t>(s.size()), o,
                                  static_cast<uint32_t>(buf.size()), true);
        Token t{};
        std::vector<std::string> got;
        for (int guard = 0; guard < 8; ++guard) {
            if (!tokenize_next(&c, s.data(), static_cast<uint32_t>(s.size()), o, &t, buf.data(),
                               static_cast<uint32_t>(buf.size())))
                break;
            got.emplace_back(buf.data(), t.len);
        }
        EXPECT_EQ(got, texts(reference(s, o))) << "general=" << general;
    }
}

TEST(TextTokenize, MaxBelowFourDropsWideFirstCodePoint) {
    // A word whose first code point is wider than max_token_bytes has empty
    // output and is dropped (documented in the header); ASCII is unaffected.
    for (TokenFold f : {TokenFold::kNone, TokenFold::kFull}) {
        EXPECT_TRUE(run(u(0x0105), opts(f, TokenNorm::kNone, false, 1), false).empty());
        EXPECT_TRUE(run(u(0x4E2D), opts(f, TokenNorm::kNone, false, 2), false).empty());
        EXPECT_EQ(texts(run(u(0x4E2D), opts(f, TokenNorm::kNone, false, 3), false)),
                  (std::vector<std::string>{u(0x4E2D)}));
        EXPECT_EQ(texts(run("ab " + u(0x0105) + "c", opts(f, TokenNorm::kNone, false, 1), false)),
                  (std::vector<std::string>{"a"}));
        EXPECT_EQ(toks("Ab_9 xy", opts(f, TokenNorm::kNone, false, 1)),
                  (std::vector<std::string>{f == TokenFold::kNone ? "A" : "a", "x"}));
    }
}

TEST(TextTokenizeDeathTest, SmallScratchAsserts) {
    const TokenizerOptions o = v1o();
    std::vector<char> buf(token_scratch_bound(o));
    TokenCursor c;
    token_cursor_init(&c);
    Token t{};
    const uint32_t small = static_cast<uint32_t>(token_scratch_bound(o) - 1);
    EXPECT_DEBUG_DEATH(tokenize_next(&c, "abc", 3, o, &t, buf.data(), small), "");
#ifdef NDEBUG
    EXPECT_EQ(tokenize_next(&c, "abc", 3, o, &t, buf.data(), small), 0u);   // release: refuses, writes nothing
#endif
}

TEST(TextTokenizeDeathTest, RebindingAsserts) {
    const TokenizerOptions o = v1o();
    std::vector<char> buf(token_scratch_bound(o));
    const std::string a = "alpha beta", b = "gamma delta";
    TokenCursor c;
    token_cursor_init(&c);
    Token t{};
    ASSERT_EQ(tokenize_next(&c, a.data(), static_cast<uint32_t>(a.size()), o, &t, buf.data(), static_cast<uint32_t>(buf.size())), 1u);
    EXPECT_DEBUG_DEATH(tokenize_next(&c, b.data(), static_cast<uint32_t>(b.size()), o, &t, buf.data(),
                                     static_cast<uint32_t>(buf.size())),
                       "");
}

TEST(TextTokenizeDeathTest, InvalidEnumOptionsRefused) {
    // Release: an out-of-range option tuple yields no tokens, never tokens of another rule.
    TokenizerOptions o{static_cast<TokenFold>(7), static_cast<TokenNorm>(9), 5, 255, kWordRuleVersionV1};
    std::vector<char> buf(1u << 20);
    TokenCursor c;
    token_cursor_init(&c);
    Token t{};
    EXPECT_DEBUG_DEATH(tokenize_next(&c, "Ab", 2, o, &t, buf.data(), static_cast<uint32_t>(buf.size())), "");
#ifdef NDEBUG
    EXPECT_EQ(tokenize_next(&c, "Ab", 2, o, &t, buf.data(), static_cast<uint32_t>(buf.size())), 0u);
#endif
}

TEST(TextTokenizeDeathTest, OptionsChangedMidValueAsserts) {
    // Options and buf_cap are latched at bind; changing them mid-value is a caller bug.
    const TokenizerOptions o = v1o();
    std::vector<char> buf(token_scratch_bound(opts(TokenFold::kFull, TokenNorm::kNFKC, true, 255)));
    const std::string a = "alpha beta gamma";
    const uint32_t n = static_cast<uint32_t>(a.size());
    for (bool cap_shrinks : {false, true}) {
        TokenCursor c;
        token_cursor_init(&c);
        Token t{};
        const uint32_t cap = static_cast<uint32_t>(buf.size());
        ASSERT_EQ(tokenize_next(&c, a.data(), n, o, &t, buf.data(), cap), 1u);
        const TokenizerOptions o2 = cap_shrinks ? o : opts(TokenFold::kNone);
        const uint32_t cap2 = cap_shrinks ? static_cast<uint32_t>(token_scratch_bound(o)) : cap;
        EXPECT_DEBUG_DEATH(tokenize_next(&c, a.data(), n, o2, &t, buf.data(), cap2), "");
#ifdef NDEBUG
        EXPECT_EQ(tokenize_next(&c, a.data(), n, o2, &t, buf.data(), cap2), 0u);
#endif
    }
}
