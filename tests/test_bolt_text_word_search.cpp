// test_bolt_text_word_search.cpp — has_word / has_phrase (+ci) under a named
// word rule (G2CHK-1352): known answers (Polish, compatibility variants,
// default-ignorables, case-sensitive exact bytes), refusals by name, the
// ASCII invariant against rule 0 on both the SIMD and the tokenizing path,
// and a differential against a plain reference over random multilingual rows.

#include "bolt/kernels/bolt_text_word_search.h"

#include <cstring>
#include <gtest/gtest.h>
#include <random>
#include <string>
#include <vector>

using namespace bolt;
using namespace bolt::kernels::text;

namespace {

constexpr uint32_t kV0 = kWordRuleVersionAsciiV0;
constexpr uint32_t kV2 = kWordRuleVersionV2;

struct Compiled {
    WordSearchPattern p;
    bool ok;
    WordSearchRefusal why;
};

Compiled compile(const std::string& pat, uint32_t rule, bool ci, bool phrase) {
    Compiled c{};
    c.ok = word_search_compile(pat.data(), static_cast<uint32_t>(pat.size()), rule, ci, phrase, &c.p, &c.why);
    return c;
}

bool match(const std::string& pat, const std::string& row, bool ci, bool phrase, uint32_t rule = kV2) {
    const Compiled c = compile(pat, rule, ci, phrase);
    EXPECT_TRUE(c.ok) << pat << ": " << word_search_refusal_name(c.why);
    return c.ok && word_search_one(&c.p, row.data(), static_cast<uint32_t>(row.size()));
}

bool word_ci(const std::string& w, const std::string& row) { return match(w, row, true, false); }
bool word_cs(const std::string& w, const std::string& row) { return match(w, row, false, false); }
bool phrase_ci(const std::string& w, const std::string& row) { return match(w, row, true, true); }
bool phrase_cs(const std::string& w, const std::string& row) { return match(w, row, false, true); }

// ---- reference: the definition in the header, over materialised tokens -----

struct RefTok {
    uint32_t b, e;
    std::string folded;
    bool truncated;
};

std::vector<RefTok> ref_tokens(const std::string& s) {
    const TokenizerOptions o = word_search_options(kV2);
    std::vector<RefTok> out;
    std::vector<char> buf(token_scratch_bound(o));
    TokenCursor c;
    token_cursor_init(&c);
    Token t{};
    while (tokenize_next(&c, s.data(), static_cast<uint32_t>(s.size()), o, &t, buf.data(),
                         static_cast<uint32_t>(buf.size())) != 0)
        out.push_back(RefTok{t.src_begin, t.src_end, std::string(buf.data(), t.len), t.truncated != 0});
    return out;
}

bool ref_match(const std::string& pat, const std::string& row, bool ci) {
    const std::vector<RefTok> pt = ref_tokens(pat), rt = ref_tokens(row);
    if (pt.empty()) return row.find(pat) != std::string::npos;
    const std::string lead = pat.substr(0, pt.front().b), trail = pat.substr(pt.back().e);
    for (size_t i = 0; i + pt.size() <= rt.size(); ++i) {
        bool ok = true;
        for (size_t j = 0; j < pt.size() && ok; ++j) {
            const RefTok& r = rt[i + j];
            const RefTok& p = pt[j];
            ok = ci ? (!r.truncated && r.folded == p.folded)
                    : row.compare(r.b, r.e - r.b, pat, p.b, p.e - p.b) == 0 && r.e - r.b == p.e - p.b;
            if (ok && j > 0) {
                const RefTok& rp = rt[i + j - 1];
                const std::string g = pat.substr(pt[j - 1].e, p.b - pt[j - 1].e);
                ok = r.b >= rp.e && row.substr(rp.e, r.b - rp.e) == g;
            }
        }
        if (!ok) continue;
        const RefTok& first = rt[i];
        const RefTok& last = rt[i + pt.size() - 1];
        if (first.b < lead.size() || row.compare(first.b - lead.size(), lead.size(), lead) != 0) continue;
        if (row.size() - last.e < trail.size() || row.compare(last.e, trail.size(), trail) != 0) continue;
        return true;
    }
    return false;
}

}  // namespace

// ---- the ticket's acceptance -------------------------------------------------

TEST(WordSearch, PolishAcceptance) {
    const std::string kradziez = "kradzie\xC5\xBC";                 // kradzież
    const std::string row_hit = "art. 278 \xC2\xA7 1: Kradzie\xC5\xBC mienia ruchomego";   // … Kradzież mienia …
    const std::string row_miss = "przedmiot kradzie\xC5\xBCy mienia";                    // … kradzieży …
    EXPECT_TRUE(word_ci(kradziez, row_hit));
    EXPECT_FALSE(word_ci(kradziez, row_miss));
    EXPECT_FALSE(word_cs(kradziez, row_hit));                       // case-sensitive: "Kradzież" is not "kradzież"
    EXPECT_TRUE(word_cs("Kradzie\xC5\xBC", row_hit));
    // has_phrase_ci across non-ASCII words, separators byte for byte.
    EXPECT_TRUE(phrase_ci("KRADZIE\xC5\xBB MIENIA", row_hit));      // KRADZIEŻ MIENIA
    EXPECT_FALSE(phrase_ci("kradzie\xC5\xBC  mienia", row_hit));    // two spaces: another separator
    EXPECT_FALSE(phrase_ci("kradzie\xC5\xBC mienia", row_miss));
    EXPECT_TRUE(phrase_ci("\xC5\x81\xC3\xB3" "d\xC5\xBA-Ba\xC5\x82uty", "ul. \xC5\x82\xC3\xB3" "d\xC5\xBA-ba\xC5\x82uty 7"));   // Łódź-Bałuty
    EXPECT_FALSE(phrase_ci("\xC5\x81\xC3\xB3" "d\xC5\xBA-Ba\xC5\x82uty", "ul. \xC5\x82\xC3\xB3" "d\xC5\xBA ba\xC5\x82uty 7"));
    EXPECT_TRUE(phrase_ci("\xC2\xA7 1:", row_hit));                 // a leading separator ("§ 1:")
}

TEST(WordSearch, Rule2Folding) {
    // NFKC_Casefold: compatibility variants and default-ignorables.
    EXPECT_TRUE(word_ci("gif", "a \xEF\xBD\x87\xEF\xBD\x89\xEF\xBD\x86 b"));        // full-width ｇｉｆ
    EXPECT_FALSE(word_cs("gif", "a \xEF\xBD\x87\xEF\xBD\x89\xEF\xBD\x86 b"));       // not its bytes
    EXPECT_TRUE(word_ci("\xEF\xAC\x81x", "the fix"));                               // ﬁx = fix
    EXPECT_TRUE(word_ci("kradzie\xC5\xBC", "kra\xC2\xAD" "dzie\xC5\xBC"));          // soft hyphen dropped
    EXPECT_TRUE(word_ci("strasse", "x Stra\xC3\x9F" "e y"));                         // ß folds to ss
    EXPECT_TRUE(word_ci("M\xC3\xBCller", "herr MU\xCC\x88LLER"));                    // NFC vs NFD + case
    EXPECT_FALSE(word_cs("M\xC3\xBCller", "herr Mu\xCC\x88ller"));                   // case-sensitive: exact bytes
    EXPECT_TRUE(word_ci("\xCE\xA3\xCE\xBF\xCF\x86\xCE\xAF\xCE\xB1", "\xCF\x83\xCE\xBF\xCF\x86\xCE\xAF\xCE\xB1!"));  // Σοφία / σοφία
    EXPECT_TRUE(word_ci("\xD0\x9C\xD0\xBE\xD1\x81\xD0\xBA\xD0\xB2\xD0\xB0", "\xD0\xB2 \xD0\x9C\xD0\x9E\xD0\xA1\xD0\x9A\xD0\x92\xD0\x90."));  // Москва
    // A word is a whole UAX #29 word: "café" is not "caf", "kradzieży" is not "kradzież".
    EXPECT_FALSE(word_ci("caf", "un caf\xC3\xA9"));
    EXPECT_TRUE(word_ci("caf\xC3\xA9", "un CAF\xC3\x89!"));
    // Han: one code point per token, so a phrase of two ideographs is their run.
    EXPECT_TRUE(phrase_ci("\xE6\x9D\xB1\xE4\xBA\xAC", "\xE5\x9C\xA8\xE6\x9D\xB1\xE4\xBA\xAC\xE9\x83\xBD"));  // 東京 in 在東京都
    EXPECT_TRUE(word_ci("\xE6\x9D\xB1", "\xE5\x9C\xA8\xE6\x9D\xB1\xE4\xBA\xAC"));
}

TEST(WordSearch, PhraseSemantics) {
    // Rule-0 phrase answers that the Unicode rule keeps on ASCII text.
    EXPECT_TRUE(phrase_cs("images/hm_bg", "GET /images/hm_bg.gif"));
    EXPECT_FALSE(phrase_cs("images/hm", "GET /images/hm_bg.gif"));        // hm_bg is one word
    EXPECT_FALSE(phrase_ci("IMAGES HM", "GET /images/hm bg.gif"));         // '/' is not ' '
    EXPECT_TRUE(phrase_ci("IMAGES HM", "images hm"));
    EXPECT_TRUE(phrase_cs("/hm_bg.gif", "a/hm_bg.gif"));                   // separators at the ends
    EXPECT_TRUE(phrase_cs("gif ", "gif x"));
    EXPECT_FALSE(phrase_cs("gif ", "gif"));
    EXPECT_TRUE(phrase_cs("--", "a -- b"));                                // no word: a byte search
    EXPECT_FALSE(phrase_cs("--", "a - b"));
    // The same with a non-ASCII byte in the row, so the tokenizing path answers.
    EXPECT_TRUE(phrase_cs("images/hm_bg", "\xC2\xA0GET /images/hm_bg.gif"));
    EXPECT_FALSE(phrase_cs("images/hm", "\xC2\xA0GET /images/hm_bg.gif"));
    EXPECT_TRUE(phrase_cs("gif ", "\xC2\xA0gif x"));
    EXPECT_TRUE(phrase_ci("IMAGES HM", "\xC2\xA0images hm"));
    EXPECT_FALSE(phrase_ci("IMAGES HM", "\xC2\xA0images/hm"));
    // A repeated prefix: the automaton keeps every partial match.
    EXPECT_TRUE(phrase_ci("a a b", "\xC3\xA9 a a a b"));
    EXPECT_FALSE(phrase_ci("a a b", "\xC3\xA9 a a a c"));
}

TEST(WordSearch, Refusals) {
    auto why = [](const std::string& p, uint32_t rule, bool phrase) {
        const Compiled c = compile(p, rule, true, phrase);
        EXPECT_FALSE(c.ok) << p;
        return c.why;
    };
    EXPECT_EQ(why("", kV2, false), WordSearchRefusal::kEmpty);
    EXPECT_EQ(why(std::string(kTokenMaxNeedle + 1, 'a'), kV2, true), WordSearchRefusal::kTooLong);
    EXPECT_EQ(why("gif", kWordRuleVersionV1, false), WordSearchRefusal::kRule);
    EXPECT_EQ(why("gif", 7, false), WordSearchRefusal::kRule);
    EXPECT_EQ(why("a b", kV2, false), WordSearchRefusal::kNotOneWord);
    EXPECT_EQ(why("foo.", kV2, false), WordSearchRefusal::kNotOneWord);
    EXPECT_EQ(why("--", kV2, false), WordSearchRefusal::kNotOneWord);
    EXPECT_EQ(why("a b", kV0, false), WordSearchRefusal::kNotOneWord);
    EXPECT_EQ(why("kradzie\xC5\xBC", kV0, false), WordSearchRefusal::kNotOneWord);   // rule 0 keeps its refusal
    EXPECT_EQ(why("\xC2\xBD", kV2, true), WordSearchRefusal::kOverlap);              // ½ -> 1, 2 from one unit
    std::string many;
    for (int i = 0; i < 129; ++i) many += "a ";
    // 128 tokens fit; the 255-byte pattern "a a … a" has exactly 128. Han
    // ideographs are one token each with no separator: 85 of them fit too.
    EXPECT_TRUE(compile(many.substr(0, 255), kV2, true, true).ok);
    std::string han;
    for (int i = 0; i < 85; ++i) han += "\xE6\x9D\xB1";
    EXPECT_TRUE(compile(han, kV2, true, true).ok);
    // Folded bytes over kWordSearchMappedBytes: U+3315 (3 bytes) maps to
    // キログラム (15 bytes); "㌕㌕ " x 36 = 252 source bytes, 36 words of 30.
    std::string wide;
    for (int i = 0; i < 36; ++i) wide += "\xE3\x8C\x95\xE3\x8C\x95 ";
    EXPECT_EQ(why(wide, kV2, true), WordSearchRefusal::kMappedTooLong);
    // One word past kWordSearchTokenBytes folded bytes is refused, not cut.
    std::string kilo;
    for (int i = 0; i < 20; ++i) kilo += "\xE3\x8C\x95";
    EXPECT_EQ(why(kilo, kV2, false), WordSearchRefusal::kTooLong);
    // Rule 2 accepts the Polish word rule 0 refuses.
    EXPECT_TRUE(compile("kradzie\xC5\xBC", kV2, true, false).ok);
    EXPECT_TRUE(compile(std::string(kTokenMaxNeedle, 'x'), kV2, false, false).ok);
}

TEST(WordSearch, RuleNames) {
    uint32_t r = 99;
    EXPECT_TRUE(word_rule_of_name("ascii-word-v0", 13, &r));
    EXPECT_EQ(r, kV0);
    EXPECT_TRUE(word_rule_of_name(kWordRuleNameV2, static_cast<uint32_t>(std::strlen(kWordRuleNameV2)), &r));
    EXPECT_EQ(r, kV2);
    EXPECT_TRUE(word_rule_of_name(kWordRuleNameV1, static_cast<uint32_t>(std::strlen(kWordRuleNameV1)), &r));
    EXPECT_EQ(r, kWordRuleVersionV1);
    EXPECT_FALSE(word_rule_of_name("ascii-word", 10, &r));
    EXPECT_FALSE(word_rule_of_name("", 0, &r));
    EXPECT_EQ(kWordRuleVersion, kV2);   // the default new callers use
}

TEST(WordSearch, Rule0IsTheLegacySearch) {
    // Rule 0 is token_match_one, byte for byte the G2CHK-1198 search.
    EXPECT_TRUE(match("gif", "GET /a.gif", false, false, kV0));
    EXPECT_FALSE(match("gif", "GET /a.GIF", false, false, kV0));
    EXPECT_TRUE(match("gif", "GET /a.GIF", true, false, kV0));
    EXPECT_TRUE(match("kradzie", "Kradzie\xC5\xBC", true, false, kV0));   // the ASCII bug the rule keeps
    EXPECT_FALSE(match("kradzie", "Kradzie\xC5\xBC", true, false, kV2));  // and the Unicode rule fixes
}

// For ASCII rows and ASCII patterns rule 2 answers as rule 0, on the SIMD path
// (word_search_one) and on the tokenizing path (scan_row) alike.
TEST(WordSearch, AsciiRowsAnswerAsRule0) {
    std::mt19937 g(1352);
    const char alpha[] = "abAB_1 ./-x";
    int compared = 0;
    for (int it = 0; it < 30000; ++it) {
        std::string row, pat;
        for (size_t n = g() % 24, i = 0; i < n; ++i) row.push_back(alpha[g() % (sizeof(alpha) - 1)]);
        for (size_t n = 1 + g() % 5, i = 0; i < n; ++i) pat.push_back(alpha[g() % (sizeof(alpha) - 1)]);
        for (int mode = 0; mode < 4; ++mode) {
            const bool ci = (mode & 1) != 0, phrase = (mode & 2) != 0;
            const Compiled a = compile(pat, kV0, ci, phrase), b = compile(pat, kV2, ci, phrase);
            ASSERT_EQ(a.ok, b.ok) << "compile [" << pat << "] mode " << mode;
            if (!a.ok) continue;
            const uint32_t n = static_cast<uint32_t>(row.size());
            const bool want = word_search_one(&a.p, row.data(), n);
            ASSERT_EQ(word_search_one(&b.p, row.data(), n), want) << "[" << pat << "] in [" << row << "] mode " << mode;
            if (b.p.ntok > 0)
                ASSERT_EQ(word_search_detail::scan_row(&b.p, row.data(), n), want)
                    << "tokenized [" << pat << "] in [" << row << "] mode " << mode;
            ++compared;
        }
    }
    EXPECT_GT(compared, 30000);
}

// Random multilingual rows: the kernel against the reference definition.
TEST(WordSearch, UnicodeDifferential) {
    const std::vector<std::string> atoms = {
        "a", "b", "A", "x1", "_", " ", " ", ".", "-", "/", "\xC5\xBC", "\xC5\xBB", "\xC3\xB3", "\xC5\x81",   // ż Ż ó Ł
        "\xCC\x81", "\xC2\xAD", "\xE2\x80\x8D", "\xEF\xBD\x81", "\xEF\xAC\x81", "\xC3\x9F", "ss", "\xC4\xB0",  // ́ SHY ZWJ ａ ﬁ ß ss İ
        "\xE6\x9D\xB1", "\xC2\xA0", "\xCF\x83", "\xCE\xA3", "\xF0\x9F\x98\x80", "\xFF"};                      // 東 NBSP σ Σ 😀 invalid
    std::mt19937 g(20261215);
    auto gen = [&](size_t maxn) {
        std::string s;
        for (size_t n = g() % (maxn + 1), i = 0; i < n; ++i) s += atoms[g() % atoms.size()];
        return s;
    };
    int compared = 0, hits = 0;
    for (int it = 0; it < 20000; ++it) {
        const std::string row = gen(16);
        std::string pat = gen(4);
        if (pat.empty()) pat = "a";
        if ((g() & 3u) == 0 && !row.empty()) {   // often take the pattern from the row, so matches occur
            const size_t at = g() % row.size();
            pat = row.substr(at, 1 + g() % 8);
        }
        for (int ci = 0; ci < 2; ++ci) {
            const Compiled c = compile(pat, kV2, ci != 0, true);
            if (!c.ok) continue;
            const bool want = ref_match(pat, row, ci != 0);
            const bool got = word_search_one(&c.p, row.data(), static_cast<uint32_t>(row.size()));
            ASSERT_EQ(got, want) << "ci=" << ci << " pattern [" << pat << "] row [" << row << "]";
            ++compared;
            hits += got ? 1 : 0;
        }
    }
    EXPECT_GT(compared, 30000);
    EXPECT_GT(hits, 1000);
}

TEST(WordSearch, ColumnFilter) {
    const std::vector<std::string> rows = {"Kradzie\xC5\xBC mienia ruchomego, art. 278 kk",   // spilled (> 12 bytes)
                                           "kradzie\xC5\xBCy",                                // inline
                                           "KRADZIE\xC5\xBB", "", "x"};
    std::vector<StringView> sv(rows.size());
    std::string spill;
    for (size_t i = 0; i < rows.size(); ++i) {
        std::memset(&sv[i], 0, sizeof(StringView));
        const std::string& r = rows[i];
        sv[i].length = static_cast<uint32_t>(r.size());
        std::memcpy(sv[i].prefix, r.data(), r.size() > 4 ? 4 : r.size());
        if (r.size() <= 12) {
            if (r.size() > 4) std::memcpy(sv[i].inline_data, r.data() + 4, r.size() - 4);
        } else {
            sv[i].ref.buf_idx = 0;
            sv[i].ref.offset = static_cast<uint32_t>(spill.size());
            spill += r;
        }
    }
    const Compiled c = compile("kradzie\xC5\xBC", kV2, true, false);
    ASSERT_TRUE(c.ok);
    int32_t out[8];
    ASSERT_EQ(utf8_filter_word_search(sv.data(), nullptr, 5, &c.p, out, spill.data()), 2);
    EXPECT_EQ(out[0], 0);
    EXPECT_EQ(out[1], 2);
    const int32_t sel[3] = {1, 2, 4};
    int32_t inplace[3] = {1, 2, 4};
    ASSERT_EQ(utf8_filter_word_search(sv.data(), sel, 3, &c.p, inplace, spill.data()), 1);   // sel_out aliases sel_in
    EXPECT_EQ(inplace[0], 2);
}
