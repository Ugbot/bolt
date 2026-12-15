// test_bolt_text_word_search.cpp — has_word / has_phrase (+ci) under a named
// word rule (G2CHK-1352): known answers (Polish, compatibility variants,
// default-ignorables, case-sensitive exact bytes), refusals by name, the
// ASCII invariant against rule 0 on both the SIMD and the tokenizing path,
// and a differential against a plain reference over random multilingual rows.

#include "bolt/kernels/bolt_text_word_search.h"

#include <cstring>
#include <gtest/gtest.h>
#include <random>
#include <utility>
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

// ---- reference: the definition in the header, over materialised values -----
//
// Independent of the kernel's walks: the mapped value M is the concatenation
// of the NFKC_CF units' mappings (the header's definition; equal to
// nfkc_casefold of the whole string unless a unit was cut, which
// map_units_is_whole checks on the short rows), the tokens are the word
// segments of M (UAX #29 with the search tailoring), and "removed" is decided
// by mapping each code point alone. Only the tokens' source ranges come from
// the tokenizer (the case-sensitive check needs them); their mapped ranges and
// bytes are checked against the independent segmentation, and the source is
// narrowed to the token's own code points from materialised prefix mappings.

std::string map_all(const std::string& s) {
    std::string out(::bolt::unicode::nfkc_casefold_bound(static_cast<uint32_t>(s.size())) + 1, '\0');
    const int64_t n = ::bolt::unicode::nfkc_casefold(s.data(), static_cast<uint32_t>(s.size()), out.data(),
                                                     static_cast<uint32_t>(out.size()));
    EXPECT_GE(n, 0);
    out.resize(n < 0 ? 0 : static_cast<size_t>(n));
    return out;
}

// M as the header defines it: unit by unit.
std::string map_units(const std::string& s) {
    namespace td = tokenize_detail;
    std::string out;
    char unit[td::cf_unit_out_bytes()];
    const uint32_t n = static_cast<uint32_t>(s.size());
    for (uint32_t us = 0; us < n;) {
        const uint32_t ue = td::cf_unit_end(s.data(), n, us);
        out.append(unit, td::cf_map_unit(s.data() + us, ue - us, unit, sizeof(unit)));
        us = ue;
    }
    return out;
}

bool removed_alone(const std::string& cp) { return map_all(cp).empty(); }

// s with every code point rule 2 removes taken out (invalid bytes kept).
std::string kept(const std::string& s) {
    std::string out;
    for (uint32_t i = 0; i < s.size();) {
        const auto d = ::bolt::unicode::utf8_decode(s.data(), static_cast<uint32_t>(s.size()), i);
        const std::string cp = s.substr(i, d.len);
        if (!d.ok || !removed_alone(cp)) out += cp;
        i += d.len;
    }
    return out;
}

struct RefTok {
    uint32_t b, e;     // the token's own code points (narrowed)
    uint64_t mb, me;
    std::string folded;
    bool truncated;
};

// Code point boundaries of s in [b, e].
std::vector<uint32_t> cp_bounds(const std::string& s, uint32_t b, uint32_t e) {
    std::vector<uint32_t> out{b};
    for (uint32_t i = b; i < e;) {
        i += ::bolt::unicode::utf8_decode(s.data(), static_cast<uint32_t>(s.size()), i).len;
        out.push_back(i < e ? i : e);
    }
    return out;
}

// [b, e) narrowed to the code points the mapped bytes [mb, me) come from: b is
// a unit start mapped at um, so M of s[0, x) for x in [b, e] is
// M(s[0, b)) + map_units(s[b, x)).
void ref_narrow(const std::string& s, uint64_t um, RefTok* t) {
    const std::vector<uint32_t> cps = cp_bounds(s, t->b, t->e);
    auto mlen = [&](uint32_t x) { return um + map_units(s.substr(t->b, x - t->b)).size(); };
    uint32_t nb = t->b, ne = t->e;
    for (uint32_t x : cps) if (x < t->e && mlen(x) <= t->mb) nb = x;
    for (uint32_t x : cps) if (x > nb && mlen(x) >= t->me) { ne = x; break; }
    if (ne > nb) { t->b = nb; t->e = ne; }
}

std::vector<RefTok> ref_tokens(const std::string& s) {
    const TokenizerOptions o = word_search_options(kV2);
    std::vector<RefTok> out;
    std::vector<char> buf(token_scratch_bound(o));
    TokenCursor c;
    token_cursor_init(&c);
    Token t{};
    while (tokenize_next(&c, s.data(), static_cast<uint32_t>(s.size()), o, &t, buf.data(),
                         static_cast<uint32_t>(buf.size())) != 0) {
        const TokenMapped m = token_mapped(&c);
        if (s.size() <= 256) EXPECT_EQ(map_units(s.substr(0, t.src_begin)).size(), m.um) << s;
        out.push_back(RefTok{t.src_begin, t.src_end, m.mb, m.me, std::string(buf.data(), t.len), t.truncated != 0});
        if (!out.back().truncated) ref_narrow(s, m.um, &out.back());
    }
    // The mapped ranges against an independent segmentation of the mapped value.
    const std::string mapped = map_units(s);
    std::vector<uint32_t> bounds(mapped.size() + 1);
    const uint32_t nb = ::bolt::unicode::segment_boundaries(::bolt::unicode::BreakKind::kWord, &kSearchWordTailoringV1,
                                                            mapped.data(), static_cast<uint32_t>(mapped.size()),
                                                            bounds.data(), static_cast<uint32_t>(bounds.size()));
    size_t k = 0;
    uint32_t prev = 0;
    for (uint32_t i = 0; i < nb; ++i) {
        const uint32_t e = bounds[i];
        if (token_segment_is_word(mapped.data() + prev, e - prev)) {
            EXPECT_LT(k, out.size()) << "segment [" << mapped.substr(prev, e - prev) << "] of [" << s << "]";
            if (k < out.size()) {
                EXPECT_EQ(out[k].mb, prev) << s;
                EXPECT_EQ(out[k].me, e) << s;
                if (!out[k].truncated) EXPECT_EQ(out[k].folded, mapped.substr(prev, e - prev)) << s;
            }
            ++k;
        }
        prev = e;
    }
    EXPECT_EQ(k, out.size()) << s;
    return out;
}

bool ref_match(const std::string& pat, const std::string& row, bool ci) {
    const std::string P = map_units(pat), M = map_units(row);
    const std::vector<RefTok> pt = ref_tokens(pat), rt = ref_tokens(row);
    if (pt.empty()) return M.find(P) != std::string::npos;
    const std::string lead = P.substr(0, pt.front().mb), trail = P.substr(pt.back().me);
    for (size_t i = 0; i + pt.size() <= rt.size(); ++i) {
        bool ok = true;
        for (size_t j = 0; j < pt.size() && ok; ++j) {
            const RefTok& r = rt[i + j];
            const RefTok& p = pt[j];
            ok = !r.truncated && r.folded == p.folded &&
                 (ci || kept(row.substr(r.b, r.e - r.b)) == kept(pat.substr(p.b, p.e - p.b)));
            if (ok && j > 0) {
                const RefTok& rp = rt[i + j - 1];
                ok = M.substr(rp.me, r.mb - rp.me) == P.substr(pt[j - 1].me, p.mb - pt[j - 1].me);
            }
        }
        if (!ok) continue;
        const RefTok& first = rt[i];
        const RefTok& last = rt[i + pt.size() - 1];
        if (first.mb < lead.size() || M.compare(first.mb - lead.size(), lead.size(), lead) != 0) continue;
        if (M.size() - last.me < trail.size() || M.compare(last.me, trail.size(), trail) != 0) continue;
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

// Review finding (G2CHK-1352): a code point rule 2 removes, next to a word,
// never changes a case-sensitive answer, on either side of a space; the
// case-sensitive answer is a subset of the case-insensitive one.
TEST(WordSearch, RemovedCodePointsCaseSensitive) {
    const char* trailing[] = {"\xE2\x80\x8B", "\xC2\xAD", "\xE2\x80\x8D", "\xEF\xB8\x8F", "\xE2\x81\xA0", "\xEF\xBB\xBF"};
    for (const char* ig : trailing) {
        const std::string row = std::string("gif") + ig + " x";
        EXPECT_TRUE(word_cs("gif", row)) << row;
        EXPECT_TRUE(word_ci("gif", row)) << row;
        EXPECT_TRUE(word_cs("x", std::string("gif ") + ig + "x")) << row;   // leading, before the next word
    }
    EXPECT_TRUE(word_cs("foo", "foo\xC2\xAD bar"));
    EXPECT_TRUE(word_cs("bar", "foo \xC2\xAD" "bar"));
    EXPECT_TRUE(word_cs("ok", "ok\xEF\xB8\x8F"));
    EXPECT_TRUE(word_cs("Kradzie\xC5\xBC", "kk Kra\xC2\xAD" "dzie\xC5\xBC"));   // inside the word too
    EXPECT_FALSE(word_cs("Kradzie\xC5\xBC", "kk kra\xC2\xAD" "dzie\xC5\xBC"));  // but case still counts
    EXPECT_TRUE(word_cs("gif", "\xC5\xBC gif"));                               // prefilter hit
    EXPECT_FALSE(word_cs("gif", "\xC5\xBC gaf"));                              // prefilter miss, nothing removed
    EXPECT_TRUE(phrase_cs("gif x", "\xC5\xBC gif\xE2\x80\x8B x"));
}

// Review finding (G2CHK-1352): separators compare after rule 2's mapping.
TEST(WordSearch, MappedSeparators) {
    const std::string kwd = "kradzie\xC5\xBC w domu";                          // kradzież w domu
    EXPECT_TRUE(phrase_ci(kwd, "Kradzie\xC5\xBC w\xC2\xA0" "domu"));           // NBSP after a one-letter word
    EXPECT_TRUE(phrase_cs(kwd, "x kradzie\xC5\xBC\xC2\xA0w\xC2\xA0" "domu."));
    EXPECT_TRUE(phrase_ci("art. 278", "Art.\xC2\xA0" "278 \xC2\xA7\xC2\xA0" "1"));
    EXPECT_TRUE(phrase_ci("\xC2\xA7 1", "Art.\xC2\xA0" "278 \xC2\xA7\xC2\xA0" "1"));
    EXPECT_TRUE(phrase_ci("\xEF\xBC\xA6\xEF\xBC\xAF\xEF\xBC\xAF\xE3\x80\x80\xEF\xBC\xA2\xEF\xBC\xA1\xEF\xBC\xB2",
                          "foo bar"));                                          // ＦＯＯ　ＢＡＲ
    EXPECT_TRUE(phrase_ci("\xC5\x82\xC3\xB3" "d\xC5\xBA\xEF\xBC\x8D" "ba\xC5\x82uty",
                          "\xC5\x81\xC3\xB3" "d\xC5\xBA-Ba\xC5\x82uty"));        // łódź－bałuty vs Łódź-Bałuty
    EXPECT_TRUE(phrase_ci("\xC2\xAD" "foo", "x foo \xC5\xBC"));                 // the pattern maps to "foo"
    EXPECT_TRUE(phrase_ci("foo bar", "foo \xC2\xAD" "bar"));                    // SHY on either side of the space
    EXPECT_TRUE(phrase_ci("foo bar", "foo\xC2\xAD bar"));
    EXPECT_TRUE(phrase_cs("foo bar", "foo \xC2\xAD" "bar"));
    EXPECT_TRUE(phrase_cs("foo bar", "foo\xC2\xAD bar"));
    // Separators are still separators: '/' is not ' ', two spaces are not one.
    EXPECT_FALSE(phrase_ci("IMAGES HM", "\xC2\xA0images/hm"));
    EXPECT_FALSE(phrase_ci("foo bar", "foo\xC2\xA0\xC2\xA0" "bar"));
    // One unit, two words: "½" is "1⁄2" mapped.
    EXPECT_TRUE(phrase_ci("1\xE2\x81\x84" "2", "\xC2\xBD"));
    EXPECT_TRUE(phrase_ci("\xC2\xBD", "1\xE2\x81\x84" "2"));
    EXPECT_TRUE(phrase_cs("\xC2\xBD", "x \xC2\xBD"));
    EXPECT_FALSE(phrase_cs("\xC2\xBD", "1\xE2\x81\x84" "2"));                   // case-sensitive: another spelling
    EXPECT_TRUE(phrase_ci("(1)", "\xE2\x91\xB4 x"));                            // ⑴ maps to "(1)"
    // A phrase with no word is a substring of the mapped row.
    EXPECT_TRUE(phrase_cs("--", "\xC5\xBC \xEF\xBC\x8D\xEF\xBC\x8D x"));        // －－
    EXPECT_FALSE(phrase_cs("--", "\xC5\xBC \xEF\xBC\x8D x"));
}

// The no-word phrase window: a match across every window boundary position.
TEST(WordSearch, NoWordPhraseWindows) {
    const std::string pat = "-\xEF\xBC\x8D-";   // maps to "---"
    const Compiled c = compile(pat, kV2, false, true);
    ASSERT_TRUE(c.ok);
    ASSERT_EQ(c.p.ntok, 0u);
    for (uint32_t pad = kWordSearchWindowBytes - 8; pad < kWordSearchWindowBytes + 8; ++pad) {
        for (int hit = 0; hit < 2; ++hit) {
            std::string row(pad - 1, '.');
            row.insert(0, "\xC5\xBC");   // non-ASCII: the window path
            row += hit ? "---" : "-.-";
            row += std::string(3000, ':');
            EXPECT_EQ(word_search_one(&c.p, row.data(), static_cast<uint32_t>(row.size())), hit != 0) << pad;
        }
    }
}

TEST(WordSearch, RemovesIsNfkcCfToNothing) {
    int removed = 0;
    for (uint32_t cp = 0; cp <= 0x10FFFF; ++cp) {
        if (cp >= 0xD800 && cp <= 0xDFFF) continue;
        char b[4];
        uint32_t n;
        if (cp < 0x80) { b[0] = static_cast<char>(cp); n = 1; }
        else if (cp < 0x800) { b[0] = static_cast<char>(0xC0 | (cp >> 6)); b[1] = static_cast<char>(0x80 | (cp & 63)); n = 2; }
        else if (cp < 0x10000) {
            b[0] = static_cast<char>(0xE0 | (cp >> 12)); b[1] = static_cast<char>(0x80 | ((cp >> 6) & 63));
            b[2] = static_cast<char>(0x80 | (cp & 63)); n = 3;
        } else {
            b[0] = static_cast<char>(0xF0 | (cp >> 18)); b[1] = static_cast<char>(0x80 | ((cp >> 12) & 63));
            b[2] = static_cast<char>(0x80 | ((cp >> 6) & 63)); b[3] = static_cast<char>(0x80 | (cp & 63)); n = 4;
        }
        char out[64];
        const int64_t m = ::bolt::unicode::nfkc_casefold(b, n, out, sizeof(out));
        ASSERT_GE(m, 0) << cp;
        ASSERT_EQ(::bolt::unicode::nfkc_cf_removes(cp), m == 0) << std::hex << cp;
        removed += m == 0 ? 1 : 0;
    }
    EXPECT_GT(removed, 4000);   // Default_Ignorable_Code_Point: ~4174 in 16.0.0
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
    EXPECT_EQ(why("\xC2\xAD", kV2, true), WordSearchRefusal::kEmpty);                // maps to nothing
    EXPECT_EQ(why("\xC2\xADgif", kV0, false), WordSearchRefusal::kNotOneWord);     // rule 0: a byte rule
    EXPECT_TRUE(compile("\xC2\xADgif\xE2\x80\x8B", kV2, false, false).ok);         // rule 2: one word "gif"
    std::string many;
    for (int i = 0; i < 129; ++i) many += "a ";
    // 128 tokens fit; the 255-byte pattern "a a … a" has exactly 128. Han
    // ideographs are one token each with no separator: 85 of them fit too.
    EXPECT_TRUE(compile(many.substr(0, 255), kV2, true, true).ok);
    std::string han;
    for (int i = 0; i < 85; ++i) han += "\xE6\x9D\xB1";
    EXPECT_TRUE(compile(han, kV2, true, true).ok);
    // Mapped bytes over kWordSearchMappedBytes: U+3315 (3 bytes) maps to
    // キログラム (15 bytes); "㌕㌕ " x 36 = 252 source bytes, 1116 mapped.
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
// Returns {compared, hits}.
static std::pair<int, int> differential(uint32_t seed, int iterations, size_t max_row_atoms,
                                 const std::vector<std::string>& extra) {
    std::vector<std::string> atoms = {
        "a", "b", "A", "x1", "_", " ", " ", ".", "-", "/", "\xC5\xBC", "\xC5\xBB", "\xC3\xB3", "\xC5\x81",   // ż Ż ó Ł
        "\xCC\x81", "\xC2\xAD", "\xE2\x80\x8D", "\xEF\xBD\x81", "\xEF\xAC\x81", "\xC3\x9F", "ss", "\xC4\xB0",  // ́ SHY ZWJ ａ ﬁ ß ss İ
        "\xE6\x9D\xB1", "\xC2\xA0", "\xCF\x83", "\xCE\xA3", "\xF0\x9F\x98\x80", "\xFF",                       // 東 NBSP σ Σ 😀 invalid
        "\xE2\x80\x8B", "\xE3\x80\x80", "\xEF\xBC\x8D", "\xC2\xBD", "\xE2\x91\xB4", "\xEF\xB8\x8F",   // ZWSP U+3000 U+FF0D ½ ⑴ VS16
        "\xCD\x85", "\xE1\x84\x80", "\xE1\x85\xA1", "\xE1\x86\xAB"};   // U+0345, Hangul L/V/T jamo (not restart points)
    atoms.insert(atoms.end(), extra.begin(), extra.end());
    std::mt19937 g(seed);
    auto gen = [&](size_t maxn) {
        std::string s;
        for (size_t n = g() % (maxn + 1), i = 0; i < n; ++i) s += atoms[g() % atoms.size()];
        return s;
    };
    int compared = 0, hits = 0;
    for (int it = 0; it < iterations; ++it) {
        const std::string row = gen(max_row_atoms);
        std::string pat = gen(4);
        if (pat.empty()) pat = "a";
        if ((g() & 3u) == 0 && !row.empty()) {   // often take the pattern from the row, so matches occur
            const size_t at = g() % row.size();
            pat = row.substr(at, 1 + g() % 8);
        }
        for (int mode = 0; mode < 4; ++mode) {
            const int ci = mode & 1;
            const bool phrase = (mode & 2) == 0;
            const Compiled c = compile(pat, kV2, ci != 0, phrase);
            if (!c.ok) continue;
            const bool want = ref_match(pat, row, ci != 0);
            const bool got = word_search_one(&c.p, row.data(), static_cast<uint32_t>(row.size()));
            EXPECT_EQ(got, want) << "ci=" << ci << " phrase=" << phrase << " pattern [" << pat << "] row [" << row << "]";
            if (got != want) return {compared, hits};
            if (ci == 0 && got) {   // case-sensitive is a subset of case-insensitive
                const Compiled cc = compile(pat, kV2, true, phrase);
                EXPECT_TRUE(cc.ok && word_search_one(&cc.p, row.data(), static_cast<uint32_t>(row.size()))) << pat;
            }
            ++compared;
            hits += got ? 1 : 0;
        }
    }
    return {compared, hits};
}

TEST(WordSearch, UnicodeDifferential) {
    const auto [compared, hits] = differential(20261215, 20000, 16, {});
    EXPECT_GT(compared, 30000);
    EXPECT_GT(hits, 1000);
}

// Short rows have no forced unit cut, so M unit by unit is whole-value NFKC_CF.
TEST(WordSearch, MapUnitsIsWholeValueWithoutCuts) {
    const std::vector<std::string> rows = {"Kradzie\xC5\xBC mienia", "e\xCC\x81\xCC\x81 \xEF\xAC\x81", "x \xE1\x85\xA1\xE1\x86\xAB",
                                           "a \xCD\x85", "\xE1\x84\x80\xE1\x85\xA1\xE1\x86\xAB"};
    for (const std::string& r : rows) EXPECT_EQ(map_units(r), map_all(r)) << r;
}

// Review finding (G2CHK-1352): rows of 300+ bytes cross tokenizer chunks
// (kTokenizeChunkBytes), CF windows (kTokenCfWindowUnits) and, with the long
// combining-mark atoms, forced unit cuts (kTokenCfUnitBytes); the token_mapped
// offsets the separator checks use must hold across all of them.
TEST(WordSearch, UnicodeDifferentialLongRows) {
    std::string acutes, iotas;
    for (int i = 0; i < 20; ++i) acutes += "\xCC\x81";   // 20 x U+0301
    for (int i = 0; i < 12; ++i) iotas += "\xCD\x85";    // 12 x U+0345
    const auto [compared, hits] = differential(20261216, 1500, 400, {acutes, iotas, "kradzie\xC5\xBC mienia "});
    EXPECT_GT(compared, 2000);
    EXPECT_GT(hits, 200);
}

// Review finding (G2CHK-1352): M is unit by unit. A run of non-starters over
// kTokenCfUnitBytes source bytes is cut into units, and the cut can change the
// mapping against whole-value NFKC_CF; the search follows the units.
TEST(WordSearch, ForcedUnitCutIsUnitByUnit) {
    std::string row = "x";
    for (int i = 0; i < 40; ++i) row += "\xCD\x85\xCC\x81";   // (U+0345 U+0301) x 40: 160 bytes of non-starters
    row += " \xEF\xAC\x81 ";                                       // then " ﬁ "
    const std::string units = map_units(row), whole = map_all(row);
    EXPECT_NE(units, whole) << "the row must exercise a cut that changes the mapping";
    EXPECT_TRUE(phrase_ci("fi ", row));
    EXPECT_TRUE(word_ci("fi", row));
    EXPECT_TRUE(word_cs("\xEF\xAC\x81", row));
    for (int mode = 0; mode < 4; ++mode) {
        const bool ci = (mode & 1) != 0, phrase = (mode & 2) != 0;
        for (const std::string& pat : {std::string("fi"), std::string("\xEF\xAC\x81"), std::string("x")}) {
            const Compiled c = compile(pat, kV2, ci, phrase);
            ASSERT_TRUE(c.ok) << pat;
            EXPECT_EQ(word_search_one(&c.p, row.data(), static_cast<uint32_t>(row.size())), ref_match(pat, row, ci))
                << pat << " ci=" << ci << " phrase=" << phrase;
        }
    }
}

// Review finding (G2CHK-1352): a row that holds the pattern verbatim between
// separators is always a case-sensitive hit, also when the pattern starts
// with a code point that shares an NFKC_CF unit with the separator before it
// (U+0345, Hangul medial/final jamo).
TEST(WordSearch, CaseSensitiveSelfMatch) {
    const std::string jamo_vt = "\xE1\x85\xA1\xE1\x86\xAB";   // U+1161 U+11AB
    EXPECT_TRUE(word_cs(jamo_vt, jamo_vt));
    EXPECT_TRUE(word_cs(jamo_vt, "x " + jamo_vt));
    EXPECT_TRUE(word_ci(jamo_vt, "x " + jamo_vt));
    EXPECT_TRUE(phrase_cs(jamo_vt, "x " + jamo_vt + " y"));
    EXPECT_TRUE(word_cs("\xCD\x85", "a \xCD\x85"));
    EXPECT_TRUE(phrase_cs("\xCD\x85", "a \xCD\x85"));
    EXPECT_TRUE(phrase_cs("x \xCD\x85", "q x \xCD\x85 q"));
    EXPECT_FALSE(word_cs("\xCE\xB9", "a \xCD\x85"));   // ι is not the source spelling, case-sensitive
    EXPECT_TRUE(word_ci("\xCE\xB9", "a \xCD\x85"));
    // Property: has_phrase(x) hits "q " + x + " q" whenever x compiles to a
    // pattern that starts and ends on a word.
    const std::vector<std::string> atoms = {"a", "B", "\xC5\xBC", "\xC5\xBB", "\xCD\x85", "\xE1\x84\x80", "\xE1\x85\xA1",
                                            "\xE1\x86\xAB", "\xEF\xAC\x81", "\xC2\xAD", "\xCE\xA3", "\xE6\x9D\xB1", " ", "-"};
    std::mt19937 g(1352);
    int tried = 0;
    for (int it = 0; it < 20000; ++it) {
        std::string x;
        for (size_t n = 1 + g() % 5, i = 0; i < n; ++i) x += atoms[g() % atoms.size()];
        const Compiled c = compile(x, kV2, false, true);
        if (!c.ok || c.p.ntok == 0 || c.p.map_b[0] != 0 || c.p.map_e[c.p.ntok - 1] != c.p.map_len) continue;
        const std::string row = "q " + x + " q";
        ++tried;
        ASSERT_TRUE(word_search_one(&c.p, row.data(), static_cast<uint32_t>(row.size()))) << "[" << x << "]";
    }
    EXPECT_GT(tried, 5000);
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
