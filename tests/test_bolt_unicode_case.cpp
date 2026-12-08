// test_bolt_unicode_case.cpp — bolt::unicode case mapping, title casing,
// folding and D144/D145/D146 caseless matching (G2CHK-1361; contract §8, §12).
//
// An independent reader of the pinned UnicodeData.txt, CaseFolding.txt and
// SpecialCasing.txt (BOLT_UNICODE_DATA_DIR) builds the expected mappings and
// checks every code point 0..0x10FFFF through the public string API. It shares
// no code with tools/gen_unicode.py. A missing data file fails the test.
// Test code may use std::string / std::vector / std::ifstream (contract §0).
//
// to_title is checked against a reference D139 built from segment_boundaries
// and the reader; caseless_equal_nf against D145/D146 composed from the
// whole-string nf_normalize and case_fold.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "bolt/kernels/bolt_utf8_cp.h"
#include "bolt/unicode/bolt_unicode.h"

namespace {

using namespace bolt::unicode;
using Cps = std::vector<uint32_t>;

constexpr uint32_t kN = 0x110000;

bool is_surrogate(uint32_t cp) { return cp >= 0xD800 && cp <= 0xDFFF; }

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == sep) {
            out.push_back(trim(cur));
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    out.push_back(trim(cur));
    return out;
}

uint32_t hex(const std::string& s) { return static_cast<uint32_t>(std::stoul(s, nullptr, 16)); }

Cps hex_list(const std::string& s) {
    Cps out;
    std::istringstream in(s);
    std::string tok;
    while (in >> tok) out.push_back(hex(tok));
    return out;
}

std::vector<std::string> data_lines(const char* rel) {
    const std::string path = std::string(BOLT_UNICODE_DATA_DIR) + "/" + rel;
    std::ifstream in(path);
    EXPECT_TRUE(in.good()) << "missing UCD file " << path;
    std::vector<std::string> out;
    std::string line;
    while (std::getline(in, line)) {
        const size_t h = line.find('#');
        if (h != std::string::npos) {
            // Contract §2: "# @missing:" lines are data, applied in file order
            // before explicit entries. Keep them, marked with a leading '@'.
            const size_t mi = line.find("@missing:", h);
            line = mi != std::string::npos ? "@" + trim(line.substr(mi + 9)) : line.substr(0, h);
        }
        line = trim(line);
        if (!line.empty()) out.push_back(line);
    }
    EXPECT_FALSE(out.empty()) << path;
    return out;
}

struct Ucd {
    std::vector<uint32_t> upper, lower, title;            // UnicodeData 12/13/14 (identity if empty)
    std::map<uint32_t, Cps> sc_lower, sc_title, sc_upper;  // SpecialCasing unconditional
    std::map<uint32_t, uint32_t> cf_c, cf_s, cf_t;         // CaseFolding C / S / T
    std::map<uint32_t, Cps> cf_f;                          // CaseFolding F
};

void read_unicode_data(Ucd* u) {
    u->upper.resize(kN);
    u->lower.resize(kN);
    u->title.resize(kN);
    for (uint32_t cp = 0; cp < kN; ++cp) u->upper[cp] = u->lower[cp] = u->title[cp] = cp;
    // Contract §2: @missing lines apply in file order before explicit entries
    // (UnicodeData.txt has none; any default this reader cannot apply fails),
    // and <..., First>/<..., Last> pairs expand to every code point between.
    uint32_t first = kN;   // pending <..., First> code point, kN when none
    uint32_t ranges = 0;
    for (const std::string& line : data_lines("UnicodeData.txt")) {
        ASSERT_NE(line[0], '@') << "UnicodeData @missing default not handled: " << line;
        const std::vector<std::string> f = split(line, ';');
        ASSERT_EQ(f.size(), 15u) << line;
        const uint32_t cp = hex(f[0]);
        const bool is_first = f[1].size() > 8 && f[1].compare(f[1].size() - 8, 8, ", First>") == 0;
        const bool is_last = f[1].size() > 7 && f[1].compare(f[1].size() - 7, 7, ", Last>") == 0;
        if (is_first) {
            ASSERT_EQ(first, kN) << "nested First " << line;
            first = cp;
            continue;
        }
        uint32_t lo = cp;
        if (is_last) {
            ASSERT_LT(first, cp) << "Last without First " << line;
            lo = first;
            first = kN;
            ++ranges;
        }
        for (uint32_t c = lo; c <= cp; ++c) {
            if (!f[12].empty()) u->upper[c] = hex(f[12]);
            if (!f[13].empty()) u->lower[c] = hex(f[13]);
            u->title[c] = f[14].empty() ? u->upper[c] : hex(f[14]);
        }
    }
    EXPECT_EQ(first, kN) << "unterminated First";
    EXPECT_GT(ranges, 10u);
}

void read_special_casing(Ucd* u) {
    uint32_t conditional = 0;
    for (const std::string& line : data_lines("SpecialCasing.txt")) {
        ASSERT_NE(line[0], '@') << "SpecialCasing @missing default not handled: " << line;
        std::vector<std::string> f = split(line, ';');
        while (!f.empty() && f.back().empty()) f.pop_back();
        ASSERT_GE(f.size(), 4u) << line;
        if (f.size() >= 5) {   // condition list present: language or context conditional
            ++conditional;
            continue;
        }
        const uint32_t cp = hex(f[0]);
        u->sc_lower[cp] = hex_list(f[1]);
        u->sc_title[cp] = hex_list(f[2]);
        u->sc_upper[cp] = hex_list(f[3]);
    }
    EXPECT_GT(conditional, 0u);
    EXPECT_GT(u->sc_upper.size(), 90u);
}

void read_case_folding(Ucd* u) {
    for (const std::string& line : data_lines("CaseFolding.txt")) {
        ASSERT_NE(line[0], '@') << "CaseFolding @missing default not handled: " << line;
        const std::vector<std::string> f = split(line, ';');
        ASSERT_GE(f.size(), 3u) << line;
        const uint32_t cp = hex(f[0]);
        const Cps m = hex_list(f[2]);
        ASSERT_FALSE(m.empty()) << line;
        if (f[1] == "C") u->cf_c[cp] = m[0];
        else if (f[1] == "S") u->cf_s[cp] = m[0];
        else if (f[1] == "T") u->cf_t[cp] = m[0];
        else if (f[1] == "F") u->cf_f[cp] = m;
        else ADD_FAILURE() << "unknown status " << line;
    }
    EXPECT_EQ(u->cf_t.size(), 2u);
}

const Ucd& ucd() {
    static const Ucd* u = [] {
        Ucd* p = new Ucd();
        read_unicode_data(p);
        read_special_casing(p);
        read_case_folding(p);
        return p;
    }();
    return *u;
}

// Expected mappings, built only from the reader.
Cps exp_upper(uint32_t cp, bool full) {
    const Ucd& u = ucd();
    if (full && u.sc_upper.count(cp)) return u.sc_upper.at(cp);
    return {u.upper[cp]};
}
Cps exp_lower(uint32_t cp, bool full) {   // single character: no Final_Sigma context
    const Ucd& u = ucd();
    if (full && u.sc_lower.count(cp)) return u.sc_lower.at(cp);
    return {u.lower[cp]};
}
Cps exp_fold(uint32_t cp, bool full, bool turkic) {
    const Ucd& u = ucd();
    if (turkic && u.cf_t.count(cp)) return {u.cf_t.at(cp)};
    if (full && u.cf_f.count(cp)) return u.cf_f.at(cp);
    if (!full && u.cf_s.count(cp)) return {u.cf_s.at(cp)};
    if (u.cf_c.count(cp)) return {u.cf_c.at(cp)};
    return {cp};
}

// ---------------------------------------------------------------------------
// UTF-8 helpers and a checked runner
// ---------------------------------------------------------------------------

std::string enc(const Cps& cps) {
    std::string out;
    for (uint32_t cp : cps) {
        char b[4];
        out.append(b, utf8_encode(cp, b));
    }
    return out;
}
std::string enc1(uint32_t cp) { return enc(Cps{cp}); }

using CaseFn = int64_t (*)(const char*, uint32_t, char*, uint32_t);

constexpr uint32_t kGuard = 8;
constexpr char kGuardByte = '\x5A';

// Measures, writes into an exact-size buffer with guard bytes, checks
// measure == write, the guard and the bound; returns the output.
template <typename F>
std::string run(F f, const std::string& in) {
    const int64_t m = f(in.data(), static_cast<uint32_t>(in.size()), nullptr, 0);
    EXPECT_GE(m, 0) << "measure failed";
    if (m < 0) return "<err>";
    EXPECT_LE(static_cast<uint64_t>(m), case_bound(static_cast<uint32_t>(in.size())));
    std::vector<char> buf(static_cast<size_t>(m) + kGuard, kGuardByte);
    const int64_t w = f(in.data(), static_cast<uint32_t>(in.size()), buf.data(), static_cast<uint32_t>(m));
    EXPECT_EQ(w, m);
    for (uint32_t i = 0; i < kGuard; ++i) EXPECT_EQ(buf[static_cast<size_t>(m) + i], kGuardByte);
    return std::string(buf.data(), static_cast<size_t>(m));
}

auto upper_f(CaseMapping m, InvalidUtf8 inv = InvalidUtf8::kReplace) {
    return [=](const char* s, uint32_t n, char* d, uint32_t c) { return to_upper(s, n, d, c, m, inv); };
}
auto lower_f(CaseMapping m, InvalidUtf8 inv = InvalidUtf8::kReplace) {
    return [=](const char* s, uint32_t n, char* d, uint32_t c) { return to_lower(s, n, d, c, m, inv); };
}
auto fold_f(CaseFolding f, bool turkic, InvalidUtf8 inv = InvalidUtf8::kReplace) {
    return [=](const char* s, uint32_t n, char* d, uint32_t c) { return case_fold(s, n, d, c, f, turkic, inv); };
}

// Fast unchecked call for the exhaustive loops (guard/measure checked elsewhere).
template <typename F>
std::string quick(F f, const std::string& in) {
    char buf[64];
    const int64_t w = f(in.data(), static_cast<uint32_t>(in.size()), buf, sizeof buf);
    if (w < 0) return "<err>";
    return std::string(buf, static_cast<size_t>(w));
}

// ---------------------------------------------------------------------------
// Exhaustive checks against the reader
// ---------------------------------------------------------------------------

TEST(UnicodeCase, CaseFoldingEveryCodePointEveryMode) {
    const Ucd& u = ucd();
    const bool fulls[2] = {false, true};
    uint64_t checked = 0;
    for (uint32_t cp = 0; cp < kN; ++cp) {
        if (is_surrogate(cp)) continue;
        const std::string in = enc1(cp);
        for (bool full : fulls) {
            for (bool turkic : fulls) {
                const CaseFolding f = full ? CaseFolding::kFull : CaseFolding::kSimple;
                ASSERT_EQ(quick(fold_f(f, turkic), in), enc(exp_fold(cp, full, turkic)))
                    << std::hex << "U+" << cp << " full=" << full << " turkic=" << turkic;
                ++checked;
            }
        }
    }
    EXPECT_EQ(checked, 4u * (kN - 0x800));
    // Every file entry was exercised by the loop above; spot-check its size.
    EXPECT_GT(u.cf_c.size() + u.cf_s.size() + u.cf_f.size() + u.cf_t.size(), 1500u);
}

TEST(UnicodeCase, SimpleMappingsEveryCodePoint) {
    for (uint32_t cp = 0; cp < kN; ++cp) {
        if (is_surrogate(cp)) continue;
        const std::string in = enc1(cp);
        ASSERT_EQ(quick(upper_f(CaseMapping::kSimple), in), enc(exp_upper(cp, false))) << std::hex << cp;
        ASSERT_EQ(quick(lower_f(CaseMapping::kSimple), in), enc(exp_lower(cp, false))) << std::hex << cp;
    }
}

TEST(UnicodeCase, FullMappingsEveryCodePoint) {
    for (uint32_t cp = 0; cp < kN; ++cp) {
        if (is_surrogate(cp)) continue;
        const std::string in = enc1(cp);
        ASSERT_EQ(quick(upper_f(CaseMapping::kFull), in), enc(exp_upper(cp, true))) << std::hex << cp;
        ASSERT_EQ(quick(lower_f(CaseMapping::kFull), in), enc(exp_lower(cp, true))) << std::hex << cp;
    }
}

TEST(UnicodeCase, SpecialCasingUnconditionalEntries) {
    const Ucd& u = ucd();
    for (const auto& e : u.sc_upper) {
        EXPECT_EQ(run(upper_f(CaseMapping::kFull), enc1(e.first)), enc(e.second)) << std::hex << e.first;
        EXPECT_EQ(run(lower_f(CaseMapping::kFull), enc1(e.first)), enc(u.sc_lower.at(e.first))) << std::hex << e.first;
        // Title: the accessor here, the string API in TitleSpecialCasingEntries.
        uint32_t out[kCaseFullCp];
        const uint32_t n = full_title(e.first, out);
        EXPECT_EQ(Cps(out, out + n), u.sc_title.at(e.first)) << std::hex << e.first;
    }
    EXPECT_EQ(run(upper_f(CaseMapping::kFull), "Straße"), "STRASSE");
    EXPECT_EQ(run(upper_f(CaseMapping::kSimple), "Straße"), "STRAßE");
    EXPECT_EQ(run(upper_f(CaseMapping::kFull), "ŉ"), "ʼN");
    EXPECT_EQ(run(lower_f(CaseMapping::kFull), "İ"), "i̇");     // 0069 0307
    EXPECT_EQ(run(lower_f(CaseMapping::kSimple), "İ"), "i");
}

TEST(UnicodeCase, FoldIsIdempotentEveryCodePoint) {
    const bool b[2] = {false, true};
    for (uint32_t cp = 0; cp < kN; ++cp) {
        if (is_surrogate(cp)) continue;
        const std::string in = enc1(cp);
        for (bool full : b) {
            for (bool turkic : b) {
                const auto f = fold_f(full ? CaseFolding::kFull : CaseFolding::kSimple, turkic);
                const std::string once = quick(f, in);
                ASSERT_EQ(quick(f, once), once) << std::hex << cp << " full=" << full << " turkic=" << turkic;
            }
        }
    }
}

TEST(UnicodeCase, SimpleKeepsCodePointCount) {
    std::mt19937 rng(1361);
    for (int it = 0; it < 2000; ++it) {
        Cps cps;
        for (int i = 0; i < 8; ++i) {
            uint32_t cp = rng() % kN;
            if (is_surrogate(cp)) cp = 0x41;
            cps.push_back(cp);
        }
        const std::string in = enc(cps);
        for (const std::string& out : {run(upper_f(CaseMapping::kSimple), in), run(lower_f(CaseMapping::kSimple), in),
                                       run(fold_f(CaseFolding::kSimple, false), in)}) {
            uint32_t n = 0;
            for (uint32_t p = 0; p < out.size(); p += utf8_decode(out.data(), uint32_t(out.size()), p).len) ++n;
            EXPECT_EQ(n, cps.size());
        }
    }
}

// ---------------------------------------------------------------------------
// Turkic
// ---------------------------------------------------------------------------

TEST(UnicodeCase, TurkicFourCombinations) {
    const std::string dotted = "\xC4\xB0";   // U+0130
    EXPECT_EQ(run(fold_f(CaseFolding::kSimple, false), dotted), dotted);
    EXPECT_EQ(run(fold_f(CaseFolding::kFull, false), dotted), enc({0x69, 0x307}));
    EXPECT_EQ(run(fold_f(CaseFolding::kSimple, true), dotted), "i");
    EXPECT_EQ(run(fold_f(CaseFolding::kFull, true), dotted), "i");
    EXPECT_EQ(run(fold_f(CaseFolding::kSimple, false), "I"), "i");
    EXPECT_EQ(run(fold_f(CaseFolding::kFull, false), "I"), "i");
    EXPECT_EQ(run(fold_f(CaseFolding::kSimple, true), "I"), enc1(0x131));
    EXPECT_EQ(run(fold_f(CaseFolding::kFull, true), "I"), enc1(0x131));
    // turkic replaces only the T entries: ß still folds per mode.
    EXPECT_EQ(run(fold_f(CaseFolding::kFull, true), "ISTANBUL ß"), enc1(0x131) + "stanbul ss");
    EXPECT_EQ(run(fold_f(CaseFolding::kSimple, true), "ẞ"), "ß");
    // turkic never affects mapping: to_lower("I") is "i".
    EXPECT_EQ(run(lower_f(CaseMapping::kFull), "I"), "i");
}

// ---------------------------------------------------------------------------
// Final_Sigma
// ---------------------------------------------------------------------------

TEST(UnicodeCase, FinalSigma) {
    const auto lf = lower_f(CaseMapping::kFull);
    EXPECT_EQ(run(lf, "ΣΑΣ"), "σας");
    EXPECT_EQ(run(lf, "Σ"), "σ");
    EXPECT_EQ(run(lf, "ΑΣ'"), "ας'");
    EXPECT_EQ(run(lf, "ΑΣ Β"), "ας β");       // whole-string context, word boundary
    EXPECT_EQ(run(lf, "ΑΣ'Β"), "ασ'β");       // followed by CI* then Cased: not final
    EXPECT_EQ(run(lf, "Α'Σ"), "α'ς");         // preceded by Cased CI*
    EXPECT_EQ(run(lf, " Σ "), " σ ");
    EXPECT_EQ(run(lf, "ΌΣΟΣ ΣΑΣ"), "όσος σας");
    EXPECT_EQ(run(lf, "AΣ"), "aς");           // any Cased, not only Greek
    EXPECT_EQ(run(lf, "ΣΣΣ"), "σσς");
    // ASCII runs feed the context too ('.' ':' '\'' '^' '`' are Case_Ignorable, '-' is not).
    EXPECT_EQ(run(lf, "a''Σ"), "a''ς");
    EXPECT_EQ(run(lf, "a.Σb"), "a.σb");
    EXPECT_EQ(run(lf, "a-Σ"), "a-σ");
    EXPECT_EQ(run(lf, "a-'Σ"), "a-'σ");
    EXPECT_EQ(run(lf, "Σ:."), "σ:.");
    EXPECT_EQ(run(lf, "X:Σ:.1"), "x:ς:.1");
    // Cased+Case_Ignorable (U+0345, U+02B0) counts as Cased on both sides: the
    // literal Table 3-17 reading, as in Java. ICU/CPython give "aςͅ" and "ͅσ-".
    EXPECT_EQ(run(lf, "AΣ\u0345"), "aσ\u0345");
    EXPECT_EQ(run(lf, "AΣ\u02B0"), "aσ\u02B0");
    EXPECT_EQ(run(lf, "AΣ'\u0345"), "aσ'\u0345");
    EXPECT_EQ(run(lf, "\u0345Σ-"), "\u0345ς-");
    EXPECT_EQ(run(lf, "\u02B0Σ"), "\u02B0ς");
    EXPECT_EQ(run(lf, "\u02B0\u0301Σ"), "\u02B0\u0301ς");
    EXPECT_EQ(run(lf, " \u0345Σ\u0345 "), " \u0345σ\u0345 ");
    // G2CHK-1363 review: CPython's str.lower differs on these (it skips U+0345).
    EXPECT_EQ(run(lf, "ΑΣ\u0345 "), "ασ\u0345 ");
    EXPECT_EQ(run(lf, "Α\u0345Σ"), "α\u0345ς");
    EXPECT_EQ(run(lower_f(CaseMapping::kSimple), "ΣΑΣ"), "σασ");   // kSimple: no Final_Sigma
    EXPECT_EQ(run(upper_f(CaseMapping::kFull), "σας"), "ΣΑΣ");
    // Long Case_Ignorable runs on both sides.
    std::string pre = "Α", post;
    for (int i = 0; i < 500; ++i) pre += "\xCC\x81";   // U+0301 is Case_Ignorable
    for (int i = 0; i < 500; ++i) post += "'";
    EXPECT_EQ(run(lf, pre + "Σ" + post), run(lf, pre) + "ς" + post);
    EXPECT_EQ(run(lf, pre + "Σ" + post + "Β"), run(lf, pre) + "σ" + post + "β");
}

TEST(UnicodeCase, FinalSigmaNextToInvalidByte) {
    // 0x80 is U+FFFD for context: neither Cased nor Case_Ignorable.
    const std::string before = "Α\x80Σ";   // no Cased right before Σ -> σ
    const std::string after = "ΑΣ\x80";    // FFFD after Σ ends the look-ahead -> ς
    EXPECT_EQ(run(lower_f(CaseMapping::kFull, InvalidUtf8::kReplace), before), "α\xEF\xBF\xBDσ");
    EXPECT_EQ(run(lower_f(CaseMapping::kFull, InvalidUtf8::kCopy), before), "α\x80σ");
    EXPECT_EQ(to_lower(before.data(), uint32_t(before.size()), nullptr, 0, CaseMapping::kFull, InvalidUtf8::kReject),
              kUnicodeInvalid);
    EXPECT_EQ(run(lower_f(CaseMapping::kFull, InvalidUtf8::kReplace), after), "ας\xEF\xBF\xBD");
    EXPECT_EQ(run(lower_f(CaseMapping::kFull, InvalidUtf8::kCopy), after), "ας\x80");
    char buf[32];
    EXPECT_EQ(to_lower(after.data(), uint32_t(after.size()), buf, sizeof buf, CaseMapping::kFull, InvalidUtf8::kReject),
              kUnicodeInvalid);
    // Σ'\x80: CI then FFFD is not "CI* Cased" -> final.
    EXPECT_EQ(run(lower_f(CaseMapping::kFull, InvalidUtf8::kCopy), "ΑΣ'\x80" "Β"), "ας'\x80" "β");
}

// ---------------------------------------------------------------------------
// Invalid UTF-8, bounds, overflow
// ---------------------------------------------------------------------------

TEST(UnicodeCase, InvalidPolicies) {
    const std::string in = "a\xF1\x80\x80" "b\xE1\x80\xC2" "c\xFF";   // maximal subparts: F18080, E180, C2, FF
    EXPECT_EQ(run(upper_f(CaseMapping::kFull, InvalidUtf8::kReplace), in),
              "A\xEF\xBF\xBD" "B\xEF\xBF\xBD\xEF\xBF\xBD" "C\xEF\xBF\xBD");
    EXPECT_EQ(run(upper_f(CaseMapping::kFull, InvalidUtf8::kCopy), in), "A\xF1\x80\x80" "B\xE1\x80\xC2" "C\xFF");
    for (auto f : {to_upper, to_lower}) {
        EXPECT_EQ(f(in.data(), uint32_t(in.size()), nullptr, 0, CaseMapping::kFull, InvalidUtf8::kReject),
                  kUnicodeInvalid);
    }
    EXPECT_EQ(case_fold(in.data(), uint32_t(in.size()), nullptr, 0, CaseFolding::kFull, false, InvalidUtf8::kReject),
              kUnicodeInvalid);
    EXPECT_EQ(run(fold_f(CaseFolding::kFull, false, InvalidUtf8::kCopy), "\xC0\xAF" "A"), "\xC0\xAF" "a");
}

TEST(UnicodeCase, BoundReachedAtWorstInputs) {
    // Invalid bytes under kReplace: 1 -> 3 bytes, exactly case_bound.
    const std::string bad(64, '\xFF');
    EXPECT_EQ(static_cast<uint64_t>(run(upper_f(CaseMapping::kFull), bad).size()), case_bound(64));
    // U+0390 (2 bytes) full upper is 0399 0308 0301 (6 bytes).
    std::string g;
    for (int i = 0; i < 20; ++i) g += "\xCE\x90";
    EXPECT_EQ(static_cast<uint64_t>(run(upper_f(CaseMapping::kFull), g).size()), case_bound(uint32_t(g.size())));
    // Every code point, every op: output <= case_bound(input).
    for (uint32_t cp = 0x80; cp < kN; ++cp) {
        if (is_surrogate(cp)) continue;
        const std::string in = enc1(cp);
        const uint64_t b = case_bound(uint32_t(in.size()));
        ASSERT_LE(quick(upper_f(CaseMapping::kFull), in).size(), b) << std::hex << cp;
        ASSERT_LE(quick(lower_f(CaseMapping::kFull), in).size(), b) << std::hex << cp;
        ASSERT_LE(quick(fold_f(CaseFolding::kFull, true), in).size(), b) << std::hex << cp;
    }
}

// Sweeps every cap below the exact size for each op/policy: kUnicodeOverflow,
// nothing written past cap, and the exact size (and case_bound) succeeds.
template <typename F>
void sweep_overflow(F f, const std::string& in, const char* what) {
    const int64_t m = f(in.data(), uint32_t(in.size()), nullptr, 0);
    ASSERT_GT(m, 0) << what;
    for (int64_t cap = 0; cap < m; ++cap) {
        std::vector<char> buf(static_cast<size_t>(cap) + kGuard, kGuardByte);
        ASSERT_EQ(f(in.data(), uint32_t(in.size()), buf.data(), uint32_t(cap)), kUnicodeOverflow) << what << cap;
        for (uint32_t i = 0; i < kGuard; ++i) ASSERT_EQ(buf[static_cast<size_t>(cap) + i], kGuardByte) << what << cap;
    }
    std::vector<char> exact(static_cast<size_t>(m) + kGuard, kGuardByte);
    ASSERT_EQ(f(in.data(), uint32_t(in.size()), exact.data(), uint32_t(m)), m) << what;
    for (uint32_t i = 0; i < kGuard; ++i) ASSERT_EQ(exact[static_cast<size_t>(m) + i], kGuardByte) << what;
    std::vector<char> big(static_cast<size_t>(case_bound(uint32_t(in.size()))));
    ASSERT_EQ(f(in.data(), uint32_t(in.size()), big.data(), uint32_t(big.size())), m) << what;
}

TEST(UnicodeCase, OverflowLeavesGuardIntact) {
    // Mixes Σ (Final_Sigma both ways), invalid subparts, U+0130, U+0390, ß, ŉ, 'I'.
    const std::string ins[] = {"hello world",
                               "Straße ΣΑΣ ŉ İ",
                               "\xFF\xFF abc",
                               std::string(300, 'x') + "ß",
                               "ΑΣ\x80Σ' İΐ\xE1\x80Σ ISTANBUL \xF1\x80\x80ΑΣ",
                               "ΐİΣ\xC0\xAFIıΣ'Β\xFF"};
    for (const std::string& in : ins) {
        for (InvalidUtf8 inv : {InvalidUtf8::kReplace, InvalidUtf8::kCopy}) {
            for (CaseMapping m : {CaseMapping::kFull, CaseMapping::kSimple}) {
                sweep_overflow(upper_f(m, inv), in, "upper ");
                sweep_overflow(lower_f(m, inv), in, "lower ");
            }
            for (CaseFolding f : {CaseFolding::kFull, CaseFolding::kSimple}) {
                for (bool turkic : {false, true}) sweep_overflow(fold_f(f, turkic, inv), in, "fold ");
            }
        }
    }
    EXPECT_EQ(to_upper(nullptr, 0, nullptr, 0), 0);
    EXPECT_EQ(case_fold(nullptr, 0, nullptr, 0), 0);
}

TEST(UnicodeCase, CaseBoundFits) {
    static_assert(case_bound_fits(0), "empty fits");
    static_assert(case_bound_fits(UINT32_MAX / kCaseExpansion), "largest fitting length");
    static_assert(!case_bound_fits(UINT32_MAX / kCaseExpansion + 1), "first length past uint32 cap");
    EXPECT_EQ(case_bound(UINT32_MAX / kCaseExpansion), uint64_t(UINT32_MAX / kCaseExpansion) * kCaseExpansion);
    EXPECT_GT(case_bound(UINT32_MAX), uint64_t(UINT32_MAX));
}

TEST(UnicodeCase, AsciiMatchesUtf8CaseMap) {
    std::mt19937 rng(42);
    for (int it = 0; it < 2000; ++it) {
        std::string in(rng() % 70, ' ');
        for (char& c : in) c = static_cast<char>(rng() % 128);
        for (bool up : {false, true}) {
            std::vector<char> ref(in.size() + 1);
            const uint32_t w = bolt::kernels::utf8::utf8_case_map(in.data(), uint32_t(in.size()), up, ref.data());
            const std::string want(ref.data(), w);
            EXPECT_EQ(up ? run(upper_f(CaseMapping::kFull), in) : run(lower_f(CaseMapping::kFull), in), want);
            if (!up) EXPECT_EQ(run(fold_f(CaseFolding::kFull, false), in), want);
        }
        // Mixed path (a non-ASCII char forces the general loop) agrees on the ASCII part.
        EXPECT_EQ(run(upper_f(CaseMapping::kFull), in + "é"), run(upper_f(CaseMapping::kFull), in) + "É");
    }
}

// ---------------------------------------------------------------------------
// D144 caseless_equal
// ---------------------------------------------------------------------------

bool ceq(const std::string& a, const std::string& b) {
    const bool r = caseless_equal(a.data(), uint32_t(a.size()), b.data(), uint32_t(b.size()));
    EXPECT_EQ(r, caseless_equal(b.data(), uint32_t(b.size()), a.data(), uint32_t(a.size()))) << "symmetry";
    return r;
}

TEST(UnicodeCase, CaselessEqualDefault) {
    EXPECT_TRUE(ceq("Straße", "STRASSE"));
    EXPECT_TRUE(ceq("ΣΑΣ", "σας"));
    EXPECT_TRUE(ceq("ﬁ", "FI"));
    EXPECT_TRUE(ceq("", ""));
    EXPECT_TRUE(ceq("Kradzież", "KRADZIEŻ"));
    EXPECT_TRUE(ceq("\x80", "\xFF"));                     // both U+FFFD
    EXPECT_TRUE(ceq("\x80", "\xEF\xBF\xBD"));
    EXPECT_TRUE(ceq("İ", "i\xCC\x87"));                    // C+F, no T
    EXPECT_FALSE(ceq("İ", "i"));
    EXPECT_FALSE(ceq("I", "ı"));
    EXPECT_FALSE(ceq("Straße", "STRASS"));
    EXPECT_FALSE(ceq("Straße", "STRASSEN"));
    EXPECT_FALSE(ceq("a", ""));
    EXPECT_TRUE(ceq("\u212B", "\u00C5"));                 // ANGSTROM SIGN and Å both fold to U+00E5
}

TEST(UnicodeCase, CaselessEqualAgreesWithFold) {
    std::mt19937 rng(7);
    const uint32_t pool[] = {'a', 'A', 's', 'S', 0xDF, 0x1E9E, 0x3A3, 0x3C3, 0x3C2, 0x130, 0x69, 0x307,
                             0xFB01, 'f', 'i', 0x390, 0x3B9, 0x308, 0x301, 0x212B, 0xE5, 0x10400, 0x10428};
    for (int it = 0; it < 20000; ++it) {
        Cps x, y;
        for (uint32_t i = rng() % 5; i > 0; --i) x.push_back(pool[rng() % (sizeof pool / sizeof pool[0])]);
        for (uint32_t i = rng() % 5; i > 0; --i) y.push_back(pool[rng() % (sizeof pool / sizeof pool[0])]);
        const std::string a = enc(x), b = enc(y);
        const bool want = run(fold_f(CaseFolding::kFull, false), a) == run(fold_f(CaseFolding::kFull, false), b);
        ASSERT_EQ(ceq(a, b), want) << a << " vs " << b;
    }
}

// ---------------------------------------------------------------------------
// to_title (D139)
// ---------------------------------------------------------------------------

auto title_f(CaseMapping m, InvalidUtf8 inv = InvalidUtf8::kReplace) {
    return [=](const char* s, uint32_t n, char* d, uint32_t c) { return to_title(s, n, d, c, m, inv); };
}

Cps exp_title(uint32_t cp, bool full) {
    const Ucd& u = ucd();
    if (full && u.sc_title.count(cp)) return u.sc_title.at(cp);
    return {u.title[cp]};
}

// Reference D139 over valid UTF-8, written from the definition: word
// boundaries from segment_boundaries (checked against WordBreakTest by
// G2CHK-1359), mappings from the reader, Final_Sigma over the whole string
// with the literal Table 3-17 reading (Cased is tested before Case_Ignorable).
std::string ref_title(const std::string& s, bool full) {
    Cps cps;
    std::vector<uint32_t> at;   // byte offset of each code point
    for (uint32_t p = 0; p < s.size();) {
        const Decoded d = utf8_decode(s.data(), uint32_t(s.size()), p);
        EXPECT_TRUE(d.ok) << "ref_title takes valid UTF-8";
        cps.push_back(d.cp);
        at.push_back(p);
        p += d.len;
    }
    std::vector<uint32_t> bnd(s.size() + 1);
    const uint32_t nb = segment_boundaries(BreakKind::kWord, nullptr, s.data(), uint32_t(s.size()), bnd.data(),
                                           uint32_t(bnd.size()));
    std::vector<bool> is_bnd(s.size() + 1, false);
    is_bnd[0] = true;
    for (uint32_t i = 0; i < nb; ++i) is_bnd[bnd[i]] = true;
    auto cased = [](uint32_t c) { return has(c, BinProp::Cased); };
    auto ign = [](uint32_t c) { return has(c, BinProp::Case_Ignorable); };
    auto final_sigma = [&](size_t i) {
        bool before = false;
        for (size_t j = i; j > 0; --j) {
            if (cased(cps[j - 1])) {
                before = true;
                break;
            }
            if (!ign(cps[j - 1])) break;
        }
        if (!before) return false;
        for (size_t k = i + 1; k < cps.size(); ++k) {
            if (cased(cps[k])) return false;
            if (!ign(cps[k])) return true;
        }
        return true;
    };
    Cps out;
    bool seen = false;
    for (size_t i = 0; i < cps.size(); ++i) {
        if (is_bnd[at[i]]) seen = false;
        const uint32_t c = cps[i];
        if (!seen) {
            if (cased(c)) {
                seen = true;
                const Cps t = exp_title(c, full);
                out.insert(out.end(), t.begin(), t.end());
            } else {
                out.push_back(c);
            }
            continue;
        }
        if (full && c == 0x3A3 && final_sigma(i)) {
            out.push_back(0x3C2);
            continue;
        }
        const Cps l = exp_lower(c, full);
        out.insert(out.end(), l.begin(), l.end());
    }
    return enc(out);
}

TEST(UnicodeCase, TitleEveryCodePoint) {
    // A single code point is a single word.
    for (uint32_t cp = 0; cp < kN; ++cp) {
        if (is_surrogate(cp)) continue;
        const std::string in = enc1(cp);
        const bool c = has(cp, BinProp::Cased);
        ASSERT_EQ(quick(title_f(CaseMapping::kFull), in), c ? enc(exp_title(cp, true)) : in) << std::hex << cp;
        ASSERT_EQ(quick(title_f(CaseMapping::kSimple), in), c ? enc(exp_title(cp, false)) : in) << std::hex << cp;
        // In a word after a Cased letter, a letter is lowered.
        if (c && word_break(cp) == WordBreak::ALetter && cp != 0x3A3) {   // "AΣ" is final: FinalSigma tests
            ASSERT_EQ(quick(title_f(CaseMapping::kFull), "A" + in), "A" + enc(exp_lower(cp, true))) << std::hex << cp;
            ASSERT_EQ(quick(title_f(CaseMapping::kSimple), "A" + in), "A" + enc(exp_lower(cp, false)))
                << std::hex << cp;
        }
    }
}

TEST(UnicodeCase, TitleSpecialCasingEntries) {
    const Ucd& u = ucd();
    uint32_t checked = 0;
    for (const auto& e : u.sc_title) {
        if (!has(e.first, BinProp::Cased)) continue;   // left unchanged by D139
        EXPECT_EQ(run(title_f(CaseMapping::kFull), enc1(e.first)), enc(e.second)) << std::hex << e.first;
        ++checked;
    }
    EXPECT_GT(checked, 80u);
}

TEST(UnicodeCase, TitleContractExamples) {
    const auto tf = title_f(CaseMapping::kFull);
    const auto ts = title_f(CaseMapping::kSimple);
    EXPECT_EQ(run(tf, "ǆemal"), "ǅemal");
    EXPECT_EQ(run(tf, "’hello"), "’Hello");
    EXPECT_EQ(run(tf, "ΌΣΟΣ ΣΑΣ"), "Όσος Σας");
    EXPECT_EQ(run(tf, "ŉ"), "ʼN");
    EXPECT_EQ(run(ts, "ŉ"), "ŉ");
    EXPECT_EQ(run(tf, "123abc"), "123Abc");
    EXPECT_EQ(run(tf, ""), "");
    EXPECT_EQ(run(tf, "hello WORLD"), "Hello World");
    EXPECT_EQ(run(tf, "can't stop"), "Can't Stop");     // WB6/7: one word
    EXPECT_EQ(run(tf, "e.g. 3.14x"), "E.g. 3.14X");      // "3.14x" is one word (WB11/12, WB10)
    EXPECT_EQ(run(tf, "straße STRASSE"), "Straße Strasse");
    EXPECT_EQ(run(tf, "ßa"), "Ssa");                     // ß titlecases to "Ss"
    EXPECT_EQ(run(ts, "ßa"), "ßa");
    EXPECT_EQ(run(tf, "ﬁne"), "Fine");
    EXPECT_EQ(run(ts, "ΣΑΣ"), "Σασ");                    // kSimple: no Final_Sigma
    EXPECT_EQ(run(tf, "ΣΑΣ"), "Σας");
    EXPECT_EQ(run(tf, "ΑΣ'"), "Ας'");
    EXPECT_EQ(run(tf, "ΑΣ Β"), "Ας Β");
    EXPECT_EQ(run(tf, "İSTANBUL"), "İstanbul");          // locale-independent
    EXPECT_EQ(run(tf, "ISTANBUL"), "Istanbul");
    EXPECT_EQ(run(tf, "東京 tokyo"), "東京 Tokyo");
    EXPECT_EQ(run(tf, "\xF0\x90\x90\xA8\xF0\x90\x90\xA8"), "\xF0\x90\x90\x80\xF0\x90\x90\xA8");   // Deseret
    EXPECT_EQ(run(tf, "áb"), "Áb");           // WB4: the mark stays in the word
    EXPECT_EQ(run(tf, "ǈUBLJANA"), "ǈubljana");          // a titlecase digraph is Cased
}

TEST(UnicodeCase, TitleFinalSigmaWholeString) {
    const auto tf = title_f(CaseMapping::kFull);
    EXPECT_EQ(run(tf, "ΑΣ ΑΣ"), "Ας Ας");
    EXPECT_EQ(run(tf, "αΣ.Β"), "Ασ.β");    // one word (WB6/7 MidNumLet): Σ followed by CI then Cased
    EXPECT_EQ(run(tf, "αΣ. Β"), "Ας. Β");
    // The first Cased character of a word is titled even when it is a Σ.
    EXPECT_EQ(run(tf, "ΑΣ Σ"), "Ας Σ");
    // The look-back crosses a word boundary: "Α'" then a new word "Σα"? No:
    // "'" between letters joins them (WB6/7), so "Α'ΣΑ" is one word.
    EXPECT_EQ(run(tf, "Α'ΣΑ"), "Α'σα");
    // "ΑΣ" then ":" + space: Σ is final; context crosses into the next word.
    EXPECT_EQ(run(tf, "ΑΣ: ΑΣ:Β"), "Ας: Ασ:β");
}

TEST(UnicodeCase, TitleNextToInvalidByte) {
    // 0x80 is U+FFFD: not Cased, not Case_Ignorable, never the first Cased.
    const std::string in = "Α\x80ΣΑ \x80σΑΣ";
    EXPECT_EQ(run(title_f(CaseMapping::kFull, InvalidUtf8::kReplace), in), "Α\xEF\xBF\xBDΣα \xEF\xBF\xBDΣας");
    EXPECT_EQ(run(title_f(CaseMapping::kFull, InvalidUtf8::kCopy), in), "Α\x80Σα \x80Σας");
    EXPECT_EQ(to_title(in.data(), uint32_t(in.size()), nullptr, 0, CaseMapping::kFull, InvalidUtf8::kReject),
              kUnicodeInvalid);
    char buf[64];
    EXPECT_EQ(to_title(in.data(), uint32_t(in.size()), buf, sizeof buf, CaseMapping::kFull, InvalidUtf8::kReject),
              kUnicodeInvalid);
    EXPECT_EQ(run(title_f(CaseMapping::kFull, InvalidUtf8::kCopy), "ΑΣ\x80"), "Ας\x80");   // FFFD ends the look-ahead
    // An invalid subpart followed by a mark (WB4 attaches it), then letters.
    EXPECT_EQ(run(title_f(CaseMapping::kFull, InvalidUtf8::kCopy), "\x80\xCC\x81" "ab"), "\x80\xCC\x81" "Ab");
}

TEST(UnicodeCase, TitleAgreesWithReference) {
    std::mt19937 rng(1361);
    const uint32_t pool[] = {'a', 'B', ' ', '\'', '.', ',', ':', '1', '_', '-', 0x3A3, 0x3C3, 0x391, 0x3B1,
                             0xDF, 0x149, 0x1C4, 0x1C5, 0x1C6, 0x130, 0x301, 0x345, 0x2B0, 0x2019, 0xB7,
                             0x5D0, 0x5F3, 0x30A2, 0x4E00, 0x10400, 0x1F600, 0x200D, 0xFB01, 0x1F88, 0x390,
                             0x3000, '\n', 0x0E01, 0x1E9E, 0x1F1E6};
    const uint32_t np = sizeof pool / sizeof pool[0];
    for (int it = 0; it < 20000; ++it) {
        Cps x;
        for (uint32_t i = rng() % 12; i > 0; --i) x.push_back(pool[rng() % np]);
        const std::string in = enc(x);
        ASSERT_EQ(run(title_f(CaseMapping::kFull), in), ref_title(in, true)) << in;
        ASSERT_EQ(run(title_f(CaseMapping::kSimple), in), ref_title(in, false)) << in;
    }
}

// All-ASCII input takes title_ascii_all (hand-coded WB rules, no segmenter).
// ref_title gets its boundaries from segment_boundaries, so these pin the
// fast path to the segmenter: every ASCII byte in every position of the
// WB6/7/11/12 four-byte windows, and long random text biased toward the
// characters with a non-Other word class.
TEST(UnicodeCase, TitleAsciiEveryPairAndTriple) {
    std::string in;
    for (uint32_t a = 0; a < 0x80; ++a) {
        for (uint32_t b = 0; b < 0x80; ++b) {
            in.assign({char(a), char(b)});
            ASSERT_EQ(run(title_f(CaseMapping::kFull), in), ref_title(in, true)) << a << "," << b;
        }
    }
    const char ctx[] = {'a', 'Z', '0', '_', ':', '.', '\'', ',', ';', '"', ' ', '\r', '\n', '\v', '-'};
    for (uint32_t m = 0; m < 0x80; ++m) {
        for (char l : ctx) {
            for (char r : ctx) {
                in.assign({l, char(m), r});
                ASSERT_EQ(run(title_f(CaseMapping::kFull), in), ref_title(in, true)) << m;
                ASSERT_EQ(run(title_f(CaseMapping::kSimple), in), ref_title(in, false)) << m;
            }
        }
    }
}

TEST(UnicodeCase, TitleAsciiEveryFourByteWindow) {
    const char ctx[] = {'a', 'Z', '0', '_', ':', '.', '\'', ',', ';', '"', ' ', '\r', '\n', '\f', '-'};
    std::string in(4, ' ');
    for (char a : ctx)
        for (char b : ctx)
            for (char c : ctx)
                for (char d : ctx) {
                    in[0] = a, in[1] = b, in[2] = c, in[3] = d;
                    ASSERT_EQ(run(title_f(CaseMapping::kFull), in), ref_title(in, true)) << in;
                }
}

TEST(UnicodeCase, TitleAsciiAgreesWithSegmenter) {
    std::mt19937 rng(13611);
    const char pool[] = "aAbBzZ0179_:.',;\" \r\n\v\f-!?/@[`{~\t";
    const uint32_t np = sizeof pool - 1;
    for (int it = 0; it < 20000; ++it) {
        std::string in;
        for (uint32_t i = rng() % 48; i > 0; --i) {
            in += (rng() % 4 == 0) ? char(rng() % 0x80) : pool[rng() % np];
        }
        ASSERT_EQ(run(title_f(CaseMapping::kFull), in), ref_title(in, true)) << in;
        ASSERT_EQ(run(title_f(CaseMapping::kSimple), in), ref_title(in, false)) << in;
    }
    // Longer than a segmenter chunk: the fast path has no chunking at all.
    std::string big;
    for (int i = 0; i < 3000; ++i) big += pool[rng() % np];
    EXPECT_EQ(run(title_f(CaseMapping::kFull), big), ref_title(big, true));
    EXPECT_EQ(run(title_f(CaseMapping::kFull), "e.g. 3.14x a_b c:d 1,2 x\r\ny  z"), "E.g. 3.14X A_b C:d 1,2 X\r\nY  Z");
}

TEST(UnicodeCase, TitleAcrossChunks) {
    // Words, Σ contexts and pending WB6/7 candidates that straddle the
    // kTokenizeChunkBytes feed chunks, including a word held pending across
    // thousands of bytes (an Extend run between a MidLetter and the letter).
    std::mt19937 rng(29);
    const char* const words[] = {"ΌΣΟΣ ", "ΣΑΣ ", "can't ", "e.g. ", "3.14 ", "STRASSE ", "ǆemal ", "ŉ ",
                                 "東京 ", "\xF0\x90\x90\xA8\xF0\x90\x90\x80 ", "á́b ", "x'y ", "Ὰͅ "};
    for (int it = 0; it < 200; ++it) {
        std::string in;
        const uint32_t n = 50 + rng() % 400;
        for (uint32_t i = 0; i < n; ++i) in += words[rng() % (sizeof words / sizeof words[0])];
        ASSERT_EQ(run(title_f(CaseMapping::kFull), in), ref_title(in, true));
        ASSERT_EQ(run(title_f(CaseMapping::kSimple), in), ref_title(in, false));
    }
    std::string marks;
    for (int i = 0; i < 3000; ++i) marks += "\xCC\x88";   // U+0308, Extend
    const std::string pend = "AB:" + marks + "CD EF";      // WB6/7: "AB:..CD" is one word through the marks
    EXPECT_EQ(run(title_f(CaseMapping::kFull), pend), "Ab:" + marks + "cd Ef");
    EXPECT_EQ(run(title_f(CaseMapping::kFull), pend), ref_title(pend, true));
    const std::string split = "AB:" + marks + " CD";       // no letter after: the ':' breaks
    EXPECT_EQ(run(title_f(CaseMapping::kFull), split), "Ab:" + marks + " Cd");
}

TEST(UnicodeCase, TitleOverflowAndBound) {
    const std::string ins[] = {"hello world", "ΌΣΟΣ ΣΑΣ ŉ İ ß", "\xFF\xFF abc", std::string(600, 'x') + " ßa",
                               "ΑΣ\x80Σ' İΐ\xE1\x80Σ ISTANBUL \xF1\x80\x80ΑΣ"};
    for (const std::string& in : ins) {
        for (InvalidUtf8 inv : {InvalidUtf8::kReplace, InvalidUtf8::kCopy}) {
            for (CaseMapping m : {CaseMapping::kFull, CaseMapping::kSimple}) sweep_overflow(title_f(m, inv), in, "title ");
        }
    }
    const std::string bad(64, '\xFF');   // invalid bytes under kReplace: 1 -> 3 bytes, exactly case_bound
    EXPECT_EQ(uint64_t(run(title_f(CaseMapping::kFull), bad).size()), case_bound(64));
    std::string g;
    for (int i = 0; i < 20; ++i) g += "\xCE\x90";   // ΐΐ...: one word, first titles to 0399 0308 0301
    EXPECT_LE(uint64_t(run(title_f(CaseMapping::kFull), g).size()), case_bound(uint32_t(g.size())));
    for (uint32_t cp = 0x80; cp < kN; ++cp) {
        if (is_surrogate(cp)) continue;
        const std::string in = enc1(cp);
        ASSERT_LE(quick(title_f(CaseMapping::kFull), in).size(), case_bound(uint32_t(in.size()))) << std::hex << cp;
    }
    EXPECT_EQ(to_title(nullptr, 0, nullptr, 0), 0);
}

// ---------------------------------------------------------------------------
// caseless_equal_nf (D144 / D145 / D146)
// ---------------------------------------------------------------------------

std::string nfs(NormForm f, const std::string& s) {
    std::vector<char> buf(static_cast<size_t>(nf_bound(f, uint32_t(s.size()))) + 1);
    const int64_t w = nf_normalize(f, s.data(), uint32_t(s.size()), buf.data(), uint32_t(buf.size()));
    EXPECT_GE(w, 0);
    return w < 0 ? "<err>" : std::string(buf.data(), static_cast<size_t>(w));
}
std::string folds(const std::string& s) {
    std::vector<char> buf(static_cast<size_t>(case_bound(uint32_t(s.size()))) + 1);
    const int64_t w = case_fold(s.data(), uint32_t(s.size()), buf.data(), uint32_t(buf.size()));
    EXPECT_GE(w, 0);
    return w < 0 ? "<err>" : std::string(buf.data(), static_cast<size_t>(w));
}

// D145 / D146 composed from the whole-string public operations (no segments).
std::string ref145(const std::string& x) { return nfs(NormForm::kNFD, folds(nfs(NormForm::kNFD, x))); }
std::string ref146(const std::string& x) {
    return nfs(NormForm::kNFKD, folds(nfs(NormForm::kNFKD, folds(nfs(NormForm::kNFD, x)))));
}

// Strict D145 / D146 with no stream-safe step, for the documented
// deviations: each code point is decomposed on its own (one code point never
// has 30 non-starters, so nf_normalize inserts no CGJ), then canonically
// ordered here. Valid UTF-8 input only.
Cps dec_all(const std::string& s) {
    Cps out;
    for (uint32_t i = 0; i < s.size();) {
        const Decoded d = utf8_decode(s.data(), uint32_t(s.size()), i);
        EXPECT_TRUE(d.ok);
        out.push_back(d.cp);
        i += d.len;
    }
    return out;
}
std::string strict_nfd(bool compat, const std::string& s) {
    Cps out;
    for (uint32_t cp : dec_all(s)) {
        for (uint32_t x : dec_all(nfs(compat ? NormForm::kNFKD : NormForm::kNFD, enc1(cp)))) out.push_back(x);
    }
    for (size_t i = 1; i < out.size(); ++i) {   // stable insertion sort inside non-starter runs
        for (size_t j = i; j > 0 && props(out[j]).ccc != 0 && props(out[j - 1]).ccc > props(out[j]).ccc; --j) {
            std::swap(out[j], out[j - 1]);
        }
    }
    return enc(out);
}
std::string strict145(const std::string& x) { return strict_nfd(false, folds(strict_nfd(false, x))); }
std::string strict146(const std::string& x) {
    return strict_nfd(true, folds(strict_nfd(true, folds(strict_nfd(false, x)))));
}

bool ceq_nf(const std::string& a, const std::string& b, Caseless k) {
    const bool r = caseless_equal_nf(a.data(), uint32_t(a.size()), b.data(), uint32_t(b.size()), k);
    EXPECT_EQ(r, caseless_equal_nf(b.data(), uint32_t(b.size()), a.data(), uint32_t(a.size()), k)) << "symmetry";
    return r;
}

TEST(UnicodeCase, CaselessNfContractExamples) {
    const Caseless D144 = Caseless::kDefault, D145 = Caseless::kCanonical, D146 = Caseless::kCompatibility;
    // U+0345 (ccc 240, folds to ι, a starter).
    EXPECT_TRUE(ceq_nf("ᾼ", "αι", D145));
    EXPECT_TRUE(ceq_nf("ᾼ", "ΑΙ", D146));
    EXPECT_TRUE(ceq_nf("ᾳ", "ᾼ", D145));
    EXPECT_TRUE(ceq_nf("ᾳ", "αι", D145));
    EXPECT_TRUE(ceq_nf("ͅ", "ι", D144));
    EXPECT_TRUE(ceq_nf("ͅ", "Ι", D145));
    // U+0390 vs its decomposition and its canonical singleton U+1FD3.
    EXPECT_TRUE(ceq_nf("ΐ", "ΐ", D145));
    EXPECT_TRUE(ceq_nf("ΐ", "ΐ", D145));
    EXPECT_TRUE(ceq_nf("ΐ", "Ϊ́", D145));
    EXPECT_TRUE(ceq_nf("ΐ", "Ϊ́", D146));
    for (Caseless k : {D144, D145, D146}) EXPECT_TRUE(ceq_nf("ﬁ", "FI", k));
    EXPECT_TRUE(ceq_nf("Å", "å", D145));
    EXPECT_TRUE(ceq_nf("Å", "å", D145));
    EXPECT_FALSE(ceq_nf("Å", "å", D144));
    EXPECT_TRUE(ceq_nf("㎒", "mhz", D146));
    EXPECT_TRUE(ceq_nf("㎒", "MHZ", D146));
    EXPECT_FALSE(ceq_nf("㎒", "mhz", D145));
    EXPECT_FALSE(ceq_nf("㎒", "mhz", D144));
    for (Caseless k : {D144, D145, D146}) {
        EXPECT_TRUE(ceq_nf("Straße", "STRASSE", k));
        EXPECT_TRUE(ceq_nf("ΣΑΣ", "σας", k));
        EXPECT_FALSE(ceq_nf("Straße", "STRASS", k));
        EXPECT_TRUE(ceq_nf("", "", k));
        EXPECT_FALSE(ceq_nf("", "a", k));
        EXPECT_TRUE(ceq_nf("\x80", "\xFF", k));   // both U+FFFD
        EXPECT_TRUE(ceq_nf("a\x80" "b", "A\xEF\xBF\xBD" "B", k));
        EXPECT_FALSE(ceq_nf("İ", "i", k));         // no T entries
        EXPECT_TRUE(ceq_nf("İ", "i̇", k));
        EXPECT_TRUE(ceq_nf("Hello, World", "hELLO, wORLD", k));   // ASCII path
        EXPECT_FALSE(ceq_nf("Hello", "Hell", k));
        EXPECT_FALSE(ceq_nf("Hello", "Hellp", k));
    }
    EXPECT_TRUE(ceq_nf("ạ́", "Ạ́", D145));   // canonical reordering
    EXPECT_FALSE(ceq_nf("ạ́", "Ạ́", D144));
    EXPECT_TRUE(ceq_nf("ǰ", "J̌", D145));
    EXPECT_TRUE(ceq_nf("ﬃ", "FFI", D146));
    EXPECT_TRUE(ceq_nf("①", "1", D146));
    EXPECT_FALSE(ceq_nf("①", "1", D145));
}

// G2CHK-1363 review: D144 does not imply D145, and D146 does not accept every
// compatibility equivalent (it starts from NFD, not NFKD). The fuzz harness
// once asserted both; these pin the correct answers.
TEST(UnicodeCase, CaselessNfNotImpliedByDefault) {
    const Caseless D144 = Caseless::kDefault, D145 = Caseless::kCanonical, D146 = Caseless::kCompatibility;
    // U+0345 U+0323 vs its fold U+03B9 U+0323: NFD reorders U+0323 (ccc 220)
    // before U+0345 (ccc 240), so D145 compares U+0323 U+03B9 with U+03B9 U+0323.
    EXPECT_TRUE(ceq_nf("\u0345\u0323", "\u03B9\u0323", D144));
    EXPECT_FALSE(ceq_nf("\u0345\u0323", "\u03B9\u0323", D145));
    EXPECT_FALSE(ceq_nf("\u0345\u0323", "\u03B9\u0323", D146));
    EXPECT_TRUE(ceq_nf("\u03B1\u0345\u0301", "\u03B1\u03B9\u0301", D144));
    EXPECT_FALSE(ceq_nf("\u03B1\u0345\u0301", "\u03B1\u03B9\u0301", D145));
    EXPECT_FALSE(ceq_nf("\u03B1\u0345\u0301", "\u03B1\u03B9\u0301", D146));
    // x = U+1FBC U+FF9F, NFKC(x) = U+1FBC U+309A. D146(x) = a i U+309A but
    // D146(NFKC x) = a U+309A i (U+309A ccc 8 sorts before U+0345 ccc 240).
    for (const char* x : {"\u1FBC\uFF9F", "\u1FFC\uFF9F"}) {
        const std::string y = std::string(x).substr(0, 3) + "\u309A";
        EXPECT_FALSE(ceq_nf(x, y, D146)) << x;
        EXPECT_FALSE(ceq_nf(x, y, D145)) << x;
    }
}

TEST(UnicodeCase, CaselessNfEveryCodePointAgainstReference) {
    // Every code point against its full uppercase, full lowercase, NFD and
    // NFKC, under D145 and D146, against the whole-string reference.
    for (uint32_t cp = 0; cp < kN; ++cp) {
        if (is_surrogate(cp)) continue;
        const std::string x = enc1(cp);
        const std::string others[] = {enc(exp_upper(cp, true)), enc(exp_lower(cp, true)), nfs(NormForm::kNFD, x),
                                      nfs(NormForm::kNFKC, x)};
        const std::string r145 = ref145(x), r146 = ref146(x);
        for (const std::string& y : others) {
            ASSERT_EQ(caseless_equal_nf(x.data(), uint32_t(x.size()), y.data(), uint32_t(y.size()),
                                        Caseless::kCanonical),
                      r145 == ref145(y))
                << std::hex << "D145 U+" << cp;
            ASSERT_EQ(caseless_equal_nf(x.data(), uint32_t(x.size()), y.data(), uint32_t(y.size()),
                                        Caseless::kCompatibility),
                      r146 == ref146(y))
                << std::hex << "D146 U+" << cp;
        }
    }
}

TEST(UnicodeCase, CaselessNfAgreesWithReference) {
    std::mt19937 rng(1346);
    const uint32_t pool[] = {'a', 'A', 'i', 'I', 's', 'S', 'm', 'H', 'z', 0xDF, 0x1E9E, 0x3A3, 0x3C3, 0x3C2,
                             0x3B9, 0x399, 0x345, 0x390, 0x1FD3, 0x3AA, 0x1FBC, 0x1FB3, 0x1F88, 0x130, 0x307,
                             0x308, 0x301, 0x323, 0x30A, 0x212B, 0xC5, 0xE5, 0xFB01, 0xFB03, 0x3392, 0x2460,
                             0x1F0, 0x30C, 'J', 0xAC00, 0x1100, 0x1161, 0x11A8, 0x344, 0x1D15E, 0x10400};
    const uint32_t np = sizeof pool / sizeof pool[0];
    for (int it = 0; it < 30000; ++it) {
        Cps x, y;
        for (uint32_t i = rng() % 6; i > 0; --i) x.push_back(pool[rng() % np]);
        if (rng() % 2) {
            y = x;   // a near copy: change the case of some characters
            for (uint32_t& c : y) {
                if (rng() % 3 == 0) c = exp_upper(c, false)[0];
            }
        } else {
            for (uint32_t i = rng() % 6; i > 0; --i) y.push_back(pool[rng() % np]);
        }
        const std::string a = enc(x);
        std::string b = enc(y);
        if (rng() % 4 == 0) b = nfs(rng() % 2 ? NormForm::kNFD : NormForm::kNFC, b);
        ASSERT_EQ(ceq_nf(a, b, Caseless::kCanonical), ref145(a) == ref145(b)) << a << " | " << b;
        ASSERT_EQ(ceq_nf(a, b, Caseless::kCompatibility), ref146(a) == ref146(b)) << a << " | " << b;
        ASSERT_EQ(ceq_nf(a, b, Caseless::kDefault), folds(a) == folds(b)) << a << " | " << b;
    }
}

TEST(UnicodeCase, CaselessNfFoldStableSegments) {
    // Precomposed letters whose NFD folds code point by code point (the
    // nf_fold_stable_image shortcut) and their neighbours that do not.
    const char* const pl[] = {"Zażółć gęślą jaźń", "ZAŻÓŁĆ GĘŚLĄ JAŹŃ", "zażółć gęślą jaźń",
                              "Za\xC5\xBC" "o\xCC\x81\xC5\x82" "c\xCC\x81 "                 // mixed NFD
                              "ge\xCC\xA8s\xCC\x81la\xCC\xA8 jaz\xCC\x81n\xCC\x81",
                              "Ǆ ǅ ǆ ǰ ΐ ᾼ ᾳ Ǻ ǻ Ḱ ḱ ḝ Ḝ Ḝ ḝ", "Ǆ ǅ ǆ J̌ ΐ αι αι Ǻ ǻ Ḱ Ḱ Ḝ Ḝ Ḝ Ḝ"};
    for (const char* a : pl) {
        for (const char* b : pl) {
            EXPECT_EQ(ceq_nf(a, b, Caseless::kCanonical), ref145(a) == ref145(b)) << a << " | " << b;
            EXPECT_EQ(ceq_nf(a, b, Caseless::kCompatibility), ref146(a) == ref146(b)) << a << " | " << b;
        }
    }
    EXPECT_TRUE(ceq_nf(pl[0], pl[1], Caseless::kCanonical));
    EXPECT_TRUE(ceq_nf(pl[0], pl[3], Caseless::kCanonical));
    EXPECT_TRUE(ceq_nf(pl[1], pl[3], Caseless::kCompatibility));
    // Every code point against its own D145/D146 image and the image's
    // upper-case form: the shortcut must give the pipeline's image.
    for (uint32_t cp = 0x80; cp < kN; ++cp) {
        if (is_surrogate(cp)) continue;
        const std::string x = enc1(cp);
        const std::string r145 = ref145(x), r146 = ref146(x);
        for (const std::string& y : {r145, r146, run(upper_f(CaseMapping::kFull), r145)}) {
            ASSERT_EQ(caseless_equal_nf(x.data(), uint32_t(x.size()), y.data(), uint32_t(y.size()),
                                        Caseless::kCanonical),
                      r145 == ref145(y))
                << std::hex << "D145 U+" << cp;
            ASSERT_EQ(caseless_equal_nf(x.data(), uint32_t(x.size()), y.data(), uint32_t(y.size()),
                                        Caseless::kCompatibility),
                      r146 == ref146(y))
                << std::hex << "D146 U+" << cp;
        }
    }
}

TEST(UnicodeCase, CaselessNfSegmentSplitAtEveryPosition) {
    // X composed; Y = NFD of a prefix of X + the uppercased suffix, so the
    // caseless segments of the two sides fall in different places.
    const Cps x = {0x1F88, 'a', 0x323, 0x301, 0x390, 0xC5, 0x1E69, 0x345, 'q', 0x1FB3, 0xDF, 0xAC00, 0x3A3, 0xFB01};
    const std::string xs = enc(x);
    for (size_t i = 0; i <= x.size(); ++i) {
        const std::string pre = nfs(NormForm::kNFD, enc(Cps(x.begin(), x.begin() + long(i))));
        const std::string suf = run(upper_f(CaseMapping::kFull), enc(Cps(x.begin() + long(i), x.end())));
        const std::string y = pre + suf;
        EXPECT_EQ(ceq_nf(xs, y, Caseless::kCanonical), ref145(xs) == ref145(y)) << i;
        EXPECT_EQ(ceq_nf(xs, y, Caseless::kCompatibility), ref146(xs) == ref146(y)) << i;
        EXPECT_TRUE(ceq_nf(xs, y, Caseless::kCompatibility)) << i;
        const std::string z = pre + "\xEF\xBF\xBD" + suf;   // one extra character at the split
        EXPECT_FALSE(ceq_nf(xs, z, Caseless::kCanonical)) << i;
    }
}

TEST(UnicodeCase, CaselessNfLongAsciiRuns) {
    // ASCII runs longer than kCaselessSegCp, ASCII queued behind a segment
    // that looked for its end, and marks right after ASCII (a segment that
    // starts with a non-starter), against the whole-string reference.
    std::mt19937 rng(1361);
    const uint32_t rare[] = {0x301, 0x323, 0x345, 0x344, 0xDF, 0x130, 0xC5, 0x212B, 0x3A3, 0xFB01, 0x3392, 0x390};
    const uint32_t nr = sizeof rare / sizeof rare[0];
    for (int it = 0; it < 400; ++it) {
        Cps x;
        const uint32_t n = 1 + rng() % (3 * kCaselessSegCp);
        for (uint32_t i = 0; i < n; ++i) {
            x.push_back(rng() % 64 == 0 ? rare[rng() % nr] : uint32_t('A' + rng() % 58));
        }
        Cps y = x;
        for (uint32_t& c : y) {
            if (rng() % 2 == 0) c = exp_upper(c, false)[0];
        }
        if (rng() % 8 == 0) y[rng() % y.size()] = uint32_t('0' + rng() % 10);
        const std::string a = enc(x), b = enc(y);
        ASSERT_EQ(ceq_nf(a, b, Caseless::kCanonical), ref145(a) == ref145(b)) << it;
        ASSERT_EQ(ceq_nf(a, b, Caseless::kCompatibility), ref146(a) == ref146(b)) << it;
    }
    std::string p(3 * kCaselessSegCp + 7, 'q'), q(3 * kCaselessSegCp + 7, 'Q');
    for (Caseless k : {Caseless::kDefault, Caseless::kCanonical, Caseless::kCompatibility}) {
        EXPECT_TRUE(ceq_nf(p, q, k));
        EXPECT_FALSE(ceq_nf(p, q.substr(1), k));
        EXPECT_FALSE(ceq_nf(p + "\xCC\x81", q, k));
        EXPECT_TRUE(ceq_nf(p + "\xCC\x81" + p, q + "\xCC\x81" + q, k));
    }
}

TEST(UnicodeCase, CaselessNfLongMarkRuns) {
    std::string a = "a", b = "A", c = "a", d = "A", e = "a";
    for (int i = 0; i < 40; ++i) a += "\xCC\x81", b += "\xCC\x81";   // 40 x U+0301
    for (int i = 0; i < 39; ++i) c += "\xCC\x81";
    for (int i = 0; i < 20; ++i) d += "\xCC\xA3\xCC\x81";            // (0323 0301) x 20
    for (int i = 0; i < 20; ++i) e += "\xCC\x81\xCC\xA3";            // (0301 0323) x 20
    for (Caseless k : {Caseless::kCanonical, Caseless::kCompatibility}) {
        EXPECT_TRUE(ceq_nf(a, b, k));
        EXPECT_FALSE(ceq_nf(a, c, k));
        EXPECT_TRUE(ceq_nf(d, e, k));   // each stream-safe run of 30 holds 15 of each mark on both sides
    }
    // 15 x U+0344 (30 non-starters, no CGJ) vs its decomposition.
    std::string f = "ι", g = "Ι";
    for (int i = 0; i < 15; ++i) f += "\xCD\x84", g += "\xCC\x88\xCC\x81";
    EXPECT_TRUE(ceq_nf(f, g, Caseless::kCanonical));
    EXPECT_EQ(ceq_nf(f, g, Caseless::kCanonical), ref145(f) == ref145(g));
    // 300 marks after a letter: many CGJ-separated segments.
    std::string h = "Ǆ", j = "ǆ";
    for (int i = 0; i < 300; ++i) h += "\xCC\x81", j += "\xCC\x81";
    EXPECT_TRUE(ceq_nf(h, j, Caseless::kCanonical));
    EXPECT_TRUE(ceq_nf(h, "DŽ" + j.substr(2), Caseless::kCompatibility));
    EXPECT_FALSE(ceq_nf(h, "DŽ" + j.substr(2), Caseless::kCanonical));

    // Documented stream-safe deviations (header comment): strict D145/D146
    // (the whole-string reference, no stream-safe step) says equal, and
    // caseless_equal_nf says not equal, because the CGJ goes only into one
    // side's stream or lands in different places on the two sides.
    std::string ypo, iota;   // U+0345 x40 vs U+03B9 x40: only the U+0345 side has non-starters
    for (int i = 0; i < 40; ++i) ypo += "\xCD\x85", iota += "\xCE\xB9";
    std::string dia = "a", dec = "A";   // canonically equivalent up to case
    for (int i = 0; i < 29; ++i) dia += "\xCC\x81", dec += "\xCC\x81";
    dia += "\xCD\x84";          // U+0344 = U+0308 U+0301
    dec += "\xCC\x88\xCC\x81";  // U+0308 U+0301
    std::string um1 = "\xC2\xA8", um2 = "\xC2\xA8";   // U+00A8: NFD starter, NFKD 0020 0308
    for (int i = 0; i < 15; ++i) um1 += "\xCC\xA3\xCC\x81", um2 += "\xCC\x81\xCC\xA3";
    EXPECT_EQ(strict_nfd(false, dia), strict_nfd(false, "a" + dec.substr(1)));
    for (Caseless k : {Caseless::kCanonical, Caseless::kCompatibility}) {
        const bool cmp = k == Caseless::kCompatibility;
        EXPECT_EQ(cmp ? strict146(ypo) : strict145(ypo), cmp ? strict146(iota) : strict145(iota));
        EXPECT_FALSE(ceq_nf(ypo, iota, k));
        EXPECT_EQ(cmp ? strict146(dia) : strict145(dia), cmp ? strict146(dec) : strict145(dec));
        EXPECT_FALSE(ceq_nf(dia, dec, k));
        // The stream-safe answer is the whole-string stream-safe reference's.
        EXPECT_EQ(ceq_nf(ypo, iota, k), cmp ? ref146(ypo) == ref146(iota) : ref145(ypo) == ref145(iota));
        EXPECT_EQ(ceq_nf(dia, dec, k), cmp ? ref146(dia) == ref146(dec) : ref145(dia) == ref145(dec));
    }
    EXPECT_EQ(strict145(um1), strict145(um2));   // strict NFD run is 30: A8 + 0323 x15 + 0301 x15
    EXPECT_NE(ref145(um1), ref145(um2));         // but NFKD(A8) adds a trailing non-starter: a CGJ
    EXPECT_FALSE(ceq_nf(um1, um2, Caseless::kCanonical));
}

TEST(UnicodeCase, CaselessDefaultAsciiShortcut) {
    // caseless_equal (and caseless_equal_nf kDefault) on two all-ASCII
    // inputs is the byte fold compare; a non-ASCII side still folds (U+212A
    // KELVIN SIGN folds to 'k').
    EXPECT_TRUE(caseless_equal("Hello, World", 12, "hELLO, wORLD", 12));
    EXPECT_FALSE(caseless_equal("Hello", 5, "Hellp", 5));
    EXPECT_FALSE(caseless_equal("Hello", 5, "Hello!", 6));
    EXPECT_TRUE(caseless_equal("k", 1, "\xE2\x84\xAA", 3));
    EXPECT_TRUE(ceq_nf("[@`{]", "[@`{]", Caseless::kDefault));
    EXPECT_FALSE(ceq_nf("@", "`", Caseless::kDefault));   // 0x40 vs 0x60: not letters
    EXPECT_TRUE(ceq_nf("MiXeD_42", "mIxEd_42", Caseless::kDefault));
}

}  // namespace
