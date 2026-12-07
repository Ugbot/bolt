// test_bolt_unicode_case.cpp — bolt::unicode case mapping, folding and D144
// caseless matching (G2CHK-1361; contract §8, §12).
//
// An independent reader of the pinned UnicodeData.txt, CaseFolding.txt and
// SpecialCasing.txt (BOLT_UNICODE_DATA_DIR) builds the expected mappings and
// checks every code point 0..0x10FFFF through the public string API. It shares
// no code with tools/gen_unicode.py. A missing data file fails the test.
// Test code may use std::string / std::vector / std::ifstream (contract §0).
//
// Slice 1: to_upper, to_lower, case_fold, caseless_equal. The to_title (needs
// G2CHK-1359) and caseless_equal_nf (needs G2CHK-1360) tests land with them.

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
        // Title: checked through the 1350 accessor until to_title (G2CHK-1359 slice) lands.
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

}  // namespace
