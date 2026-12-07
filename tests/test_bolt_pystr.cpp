// test_bolt_pystr.cpp — Python str.lower / str.upper / str.isspace / str.strip
// over the bolt::unicode core (G2CHK-1370).
//
// The CPython-derived pycase tables (Unicode 15.1.0, tag
// before-removal/2026-12-07/pycase) are gone: utf8_case_map_python and
// py_isspace keep CPython's rules and read the UCD 16.0.0 core. This test
//   - diffs utf8_case_map_python over every scalar value against the core
//     full mappings (bolt::unicode::full_upper / full_lower);
//   - checks py_isspace over every code point against an independent reader
//     of the pinned UnicodeData.txt (CPython's rule: Bidi_Class WS/B/S or
//     General_Category Zs);
//   - checks lower()'s Final_Sigma choice over every scalar X in 'A'+X+'Σ',
//     'A'+'Σ'+X and X+'A'+'Σ' against CPython's handle_capital_sigma rule over
//     an independent DerivedCoreProperties.txt reader (Cased, Case_Ignorable);
//   - pins the Python examples (SpecialCasing expansions, Final_Sigma as
//     CPython's handle_capital_sigma applies it, invalid-unit copy-through,
//     strip) and the answers that changed with Unicode 16.0.
// test_bolt_unicode_cpython_oracle checks the same kernels against CPython 3.14
// itself (tests/oracle/cpython-3.14-unicode-16.0.0-str.tsv).
// Test code may use std::string / std::vector / std::ifstream (contract §0).

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "bolt/kernels/bolt_pystr.h"
#include "bolt/kernels/bolt_utf8_pycase.h"
#include "bolt/unicode/bolt_unicode.h"

namespace {

namespace u8 = bolt::kernels::utf8;
namespace uc = bolt::unicode;

std::string enc(uint32_t cp) {
    char b[4];
    const uint32_t n = uc::utf8_encode(cp, b);
    return std::string(b, n);
}

std::string enc(const std::vector<uint32_t>& cps) {
    std::string s;
    for (uint32_t cp : cps) s += enc(cp);
    return s;
}

std::string py_case(const std::string& s, bool upper) {
    const uint32_t len = static_cast<uint32_t>(s.size());
    const uint32_t measured = u8::utf8_case_map_python(s.data(), len, upper, nullptr);
    EXPECT_LE(measured, u8::utf8_pycase_bound(len));
    std::string out(u8::utf8_pycase_bound(len) + 1u, '\0');
    const uint32_t w = u8::utf8_case_map_python(s.data(), len, upper, out.data());
    EXPECT_EQ(w, measured);
    out.resize(w);
    return out;
}

std::string lower(const std::string& s) { return py_case(s, false); }
std::string upper(const std::string& s) { return py_case(s, true); }

std::string strip(const std::string& s, u8::PyStrip mode, const char* chars = nullptr) {
    uint32_t lo = 0, hi = 0;
    u8::py_strip(s.data(), static_cast<uint32_t>(s.size()), mode, chars,
                 chars == nullptr ? 0u : static_cast<uint32_t>(std::strlen(chars)), &lo, &hi);
    EXPECT_LE(lo, hi);
    return s.substr(lo, hi - lo);
}

std::string data_path(const char* rel) { return std::string(BOLT_UNICODE_DATA_DIR) + "/" + rel; }

// ---- every scalar value against the core full mappings ----

TEST(PyCase, EveryScalarMatchesCoreFullMappings) {
    uint32_t checked = 0, expanded = 0;
    for (uint32_t cp = 0; cp <= uc::kLastCodePoint; ++cp) {
        if (cp >= 0xD800 && cp <= 0xDFFF) continue;
        const std::string s = enc(cp);
        uint32_t m[uc::kCaseFullCp];
        const uint32_t nu = uc::full_upper(cp, m);
        const std::string want_u = enc(std::vector<uint32_t>(m, m + nu));
        const uint32_t nl = uc::full_lower(cp, m);
        // A lone U+03A3 has no cased letter before it: not final, U+03C3 = full_lower.
        const std::string want_l = enc(std::vector<uint32_t>(m, m + nl));
        ASSERT_EQ(upper(s), want_u) << std::hex << "U+" << cp;
        ASSERT_EQ(lower(s), want_l) << std::hex << "U+" << cp;
        expanded += (nu > 1) + (nl > 1);
        ++checked;
    }
    EXPECT_EQ(checked, 0x110000u - 0x800u);
    EXPECT_GT(expanded, 100u);   // SpecialCasing expansions are reached
}

// ---- Python examples ----

TEST(PyCase, SpecialCasingExpansions) {
    EXPECT_EQ(upper("stra\xC3\x9F" "e"), "STRASSE");                     // ß -> SS
    EXPECT_EQ(upper("\xEF\xAC\x81"), "FI");                              // ﬁ -> FI
    EXPECT_EQ(lower("\xC4\xB0"), "i\xCC\x87");                           // İ -> i̇
    EXPECT_EQ(upper("\xC5\x89"), "\xCA\xBC" "N");                        // ŉ -> ʼN
    EXPECT_EQ(upper(enc(0x0390)), enc({0x0399, 0x0308, 0x0301}));        // ΐ -> 3 code points
    EXPECT_EQ(lower("\xE1\xBA\x9E"), "\xC3\x9F");                        // ẞ -> ß
    EXPECT_EQ(upper("\xC3\x9F"), "SS");                                  // not ẞ
    EXPECT_EQ(lower("Hello, World"), "hello, world");
    EXPECT_EQ(upper("Hello, World"), "HELLO, WORLD");
    EXPECT_EQ(upper(""), "");
    // Conditional (language) SpecialCasing entries are not applied, as in CPython.
    EXPECT_EQ(lower("I"), "i");
    EXPECT_EQ(upper("i"), "I");
    EXPECT_EQ(lower(enc(0x00CC)), enc(0x00EC));                          // Ì: no Lithuanian i̇
}

TEST(PyCase, FinalSigmaAsCPython) {
    const std::string S = enc(0x03A3), s = enc(0x03C3), fs = enc(0x03C2);
    EXPECT_EQ(lower(enc({0x039F, 0x0394, 0x039F, 0x03A3})), enc({0x03BF, 0x03B4, 0x03BF, 0x03C2}));  // ΟΔΟΣ
    EXPECT_EQ(lower(S), s);                          // nothing cased before
    EXPECT_EQ(lower("A" + S), "a" + fs);
    EXPECT_EQ(lower("A" + S + "B"), "a" + s + "b");
    EXPECT_EQ(lower("A" + S + " B"), "a" + fs + " b");      // space is not case-ignorable
    EXPECT_EQ(lower("A'" + S), "a'" + fs);                  // ' is case-ignorable: skipped
    EXPECT_EQ(lower("A" + S + "'B"), "a" + s + "'b");       // skipped forwards too
    EXPECT_EQ(lower("A" + S + "."), "a" + fs + ".");
    EXPECT_EQ(lower("1" + S), "1" + s);                     // digit is not cased
    EXPECT_EQ(lower(S + S), s + fs);
    // CPython skips every case-ignorable code point before looking for a cased
    // one, so U+0345 (Cased and Case_Ignorable) before Σ at the start is skipped:
    // not final (Unicode's regex form of the context would say final).
    EXPECT_EQ(lower(enc(0x0345) + S), enc(0x0345) + s);
    EXPECT_EQ(lower("A" + enc(0x0345) + S), "a" + enc(0x0345) + fs);
    // upper() has no context.
    EXPECT_EQ(upper("a" + fs), "A" + S);
    EXPECT_EQ(upper("a" + s + "b"), "A" + S + "B");
}

TEST(PyCase, InvalidUnitsCopiedThrough) {
    EXPECT_EQ(upper("\xFF" "a"), "\xFF" "A");
    EXPECT_EQ(lower("A\xC3"), "a\xC3");                          // truncated sequence at the end
    EXPECT_EQ(lower("\xED\xA0\x80" "A"), "\xED\xA0\x80" "a");    // surrogate encoding
    EXPECT_EQ(upper("a\x80" "b"), "A\x80" "B");                    // stray continuation
    // utf8_cp_decode takes a lead and all its continuation bytes as one unit:
    // ß plus an extra continuation byte is one invalid 3-byte unit, copied as is.
    EXPECT_EQ(upper("\xC3\x9F\x80"), "\xC3\x9F\x80");
    const std::string S = enc(0x03A3);
    EXPECT_EQ(lower("\xFF" + S), "\xFF" + enc(0x03C3));          // invalid is not cased
    EXPECT_EQ(lower("A" + S + "\xFF"), "a" + enc(0x03C2) + "\xFF");   // invalid is not cased after
    // A stray continuation byte after an ASCII letter is its own invalid unit
    // looking back too (CPython with surrogateescape): not cased, so not final.
    EXPECT_EQ(lower("A\x80" + S), "a\x80" + enc(0x03C3));
    EXPECT_EQ(lower("A\x85\xCC\x81" + S), "a\x85\xCC\x81" + enc(0x03C3));   // U+0301 skipped, then 0x85
    EXPECT_EQ(lower("\xC3\xA9\x80" + S), "\xC3\xA9\x80" + enc(0x03C3));       // é plus extra cont: one invalid unit
    EXPECT_EQ(lower("\x80" + S), "\x80" + enc(0x03C3));
    EXPECT_EQ(lower("A\xCC\x81" + S), "a\xCC\x81" + enc(0x03C2));             // valid control case
}

// ---- Final_Sigma: CPython's rule over every scalar, from the UCD ----

// Independent reader of DerivedCoreProperties.txt: the code points with
// property `name` (ranges expanded; @missing defaults are No for binary
// properties).
std::vector<bool> derived_core(const char* name) {
    std::vector<bool> out(uc::kLastCodePoint + 1u, false);
    std::ifstream in(data_path("DerivedCoreProperties.txt"));
    EXPECT_TRUE(in.good()) << "missing " << data_path("DerivedCoreProperties.txt");
    std::string line;
    uint32_t hits = 0;
    while (std::getline(in, line)) {
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        const size_t semi = line.find(';');
        if (semi == std::string::npos) continue;
        std::string range = line.substr(0, semi), prop = line.substr(semi + 1);
        prop.erase(0, prop.find_first_not_of(' '));
        prop.erase(prop.find_last_not_of(' ') + 1);
        if (prop != name) continue;
        const size_t dots = range.find("..");
        const uint32_t lo = static_cast<uint32_t>(std::stoul(range.substr(0, dots), nullptr, 16));
        const uint32_t hi = dots == std::string::npos
                                ? lo : static_cast<uint32_t>(std::stoul(range.substr(dots + 2), nullptr, 16));
        for (uint32_t c = lo; c <= hi; ++c) out[c] = true;
        ++hits;
    }
    EXPECT_GT(hits, 100u) << name;
    return out;
}

// CPython's handle_capital_sigma (Objects/unicodeobject.c) on a code point
// sequence: skip case-ignorable code points backwards from i; final iff that
// stops on a cased one and, skipping forwards from i+1, it does not.
bool cpython_final_sigma(const std::vector<uint32_t>& s, size_t i, const std::vector<bool>& cased,
                         const std::vector<bool>& ignorable) {
    size_t j = i;
    uint32_t c = 0;
    bool any = false;
    while (j > 0) {
        c = s[--j];
        if (!ignorable[c]) { any = true; break; }
    }
    if (!any || !cased[c]) return false;
    for (j = i + 1; j < s.size(); ++j) {
        if (!ignorable[s[j]]) return !cased[s[j]];
    }
    return true;
}

TEST(PyCase, FinalSigmaRuleEveryScalarInThreeContexts) {
    const std::vector<bool> cased = derived_core("Cased");
    const std::vector<bool> ignorable = derived_core("Case_Ignorable");
    uint32_t finals = 0;
    for (uint32_t slot = 0; slot < 3; ++slot) {   // X+'A'+Σ, 'A'+X+Σ, 'A'+Σ+X
        for (uint32_t x = 0; x <= uc::kLastCodePoint; ++x) {
            if (x >= 0xD800 && x <= 0xDFFF) continue;
            std::vector<uint32_t> in = slot == 0 ? std::vector<uint32_t>{x, 'A', 0x03A3}
                                     : slot == 1 ? std::vector<uint32_t>{'A', x, 0x03A3}
                                                 : std::vector<uint32_t>{'A', 0x03A3, x};
            std::string want;
            for (size_t i = 0; i < in.size(); ++i) {
                if (in[i] == 0x03A3) {
                    const bool fin = cpython_final_sigma(in, i, cased, ignorable);
                    finals += fin;
                    want += enc(fin ? 0x03C2u : 0x03C3u);
                } else {
                    uint32_t m[uc::kCaseFullCp];
                    want += enc(std::vector<uint32_t>(m, m + uc::full_lower(in[i], m)));
                }
            }
            ASSERT_EQ(lower(enc(in)), want) << "slot " << slot << std::hex << " X=U+" << x;
        }
    }
    EXPECT_GT(finals, 1000000u);
}

TEST(PyCase, BoundHoldsForWorstExpansions) {
    // ΐ (2 bytes) -> 3 code points / 6 bytes; ŉ -> 3 bytes; the 6x bound covers all.
    uint32_t worst_num = 0, worst_den = 1;
    for (uint32_t cp = 0x80; cp <= uc::kLastCodePoint; ++cp) {
        if (cp >= 0xD800 && cp <= 0xDFFF) continue;
        const std::string s = enc(cp);
        for (bool up : {false, true}) {
            const uint32_t w = u8::utf8_case_map_python(s.data(), static_cast<uint32_t>(s.size()), up, nullptr);
            if (w * worst_den > worst_num * s.size()) { worst_num = w; worst_den = static_cast<uint32_t>(s.size()); }
        }
    }
    EXPECT_LE(worst_num, 6u * worst_den);
}

// Unicode 16.0 additions: these answers are new relative to the removed
// Unicode 15.1.0 pycase tables, which mapped every one to itself.
TEST(PyCase, Unicode16Additions) {
    const struct { uint32_t up, lo; } pairs[] = {
        {0x1C89, 0x1C8A},   // CYRILLIC TJE
        {0xA7CB, 0x0264},   // LATIN RAMS HORN
        {0xA7CC, 0xA7CD},   // LATIN S WITH DIAGONAL STROKE
        {0xA7DA, 0xA7DB},   // LATIN LAMBDA
        {0xA7DC, 0x019B},   // LATIN LAMBDA WITH STROKE
        {0x10D50, 0x10D70},   // GARAY
        {0x10D65, 0x10D85},
    };
    for (const auto& p : pairs) {
        EXPECT_EQ(lower(enc(p.up)), enc(p.lo)) << std::hex << p.up;
        EXPECT_EQ(upper(enc(p.lo)), enc(p.up)) << std::hex << p.lo;
    }
    EXPECT_STREQ(uc::kUnicodeVersion, "16.0.0");
}

// ---- str.isspace / str.strip ----

// Independent reader: UnicodeData.txt fields 2 (gc) and 4 (Bidi_Class),
// First/Last ranges expanded.
std::set<uint32_t> python_space_from_ucd() {
    std::ifstream in(data_path("UnicodeData.txt"));
    EXPECT_TRUE(in.good()) << "missing " << data_path("UnicodeData.txt");
    std::set<uint32_t> out;
    std::string line;
    uint32_t first = 0;
    while (std::getline(in, line)) {
        std::vector<std::string> f;
        std::stringstream ss(line);
        std::string x;
        while (std::getline(ss, x, ';')) f.push_back(x);
        if (f.size() < 5) continue;
        const uint32_t cp = static_cast<uint32_t>(std::stoul(f[0], nullptr, 16));
        if (f[1].find(", First>") != std::string::npos) { first = cp; continue; }
        const uint32_t lo = f[1].find(", Last>") != std::string::npos ? first : cp;
        const bool space = f[2] == "Zs" || f[4] == "WS" || f[4] == "B" || f[4] == "S";
        for (uint32_t c = lo; space && c <= cp; ++c) out.insert(c);
    }
    return out;
}

TEST(PyStr, IsspaceMatchesUnicodeDataEverywhere) {
    const std::set<uint32_t> want = python_space_from_ucd();
    ASSERT_EQ(want.size(), uc::kPySpaceCount);
    for (uint32_t cp = 0; cp <= uc::kLastCodePoint; ++cp) {
        ASSERT_EQ(u8::py_isspace(cp), want.count(cp) == 1) << std::hex << "U+" << cp;
    }
    // Python's set, unchanged from Unicode 15.1: the 25 White_Space code points
    // plus U+001C..U+001F (Bidi B/S); not U+200B, U+180E or U+FEFF.
    for (uint32_t cp : {0x1Cu, 0x1Fu, 0x85u, 0xA0u, 0x1680u, 0x2028u, 0x3000u}) EXPECT_TRUE(u8::py_isspace(cp));
    for (uint32_t cp : {0x200Bu, 0x180Eu, 0xFEFFu, 0x0u, 0x7Fu}) EXPECT_FALSE(u8::py_isspace(cp));
}

TEST(PyStr, Strip) {
    using u8::PyStrip;
    const std::string ideo = enc(0x3000), nbsp = enc(0x00A0);
    EXPECT_EQ(strip(ideo + " x y\t" + nbsp, PyStrip::Both), "x y");
    EXPECT_EQ(strip(ideo + " x" + nbsp, PyStrip::Left), "x" + nbsp);
    EXPECT_EQ(strip(ideo + " x" + nbsp, PyStrip::Right), ideo + " x");
    EXPECT_EQ(strip("\x1C\x1Dx\x1E\x1F", PyStrip::Both), "x");   // Python: \x1c..\x1f are whitespace
    EXPECT_EQ(strip(enc(0x200B) + "x", PyStrip::Both), enc(0x200B) + "x");
    EXPECT_EQ(strip(" \t\n ", PyStrip::Both), "");
    EXPECT_EQ(strip("", PyStrip::Both), "");
    EXPECT_EQ(strip("xyxhixyx", PyStrip::Both, "xy"), "hi");
    EXPECT_EQ(strip("\xC3\xA9" "a\xC3\xA9", PyStrip::Both, "\xC3\xA9"), "a");
    EXPECT_EQ(strip(" \xFF ", PyStrip::Both), "\xFF");            // invalid units stop the strip
    // Both ends see the forward units: a stray continuation byte after a
    // space is its own invalid unit, so it stops the strip from either side.
    EXPECT_EQ(strip("a \x85", PyStrip::Both), "a \x85");
    EXPECT_EQ(strip("a \x85", PyStrip::Right), "a \x85");
    EXPECT_EQ(strip("\x85 a", PyStrip::Left), "\x85 a");
    // A lead takes every continuation byte after it (bolt_utf8_cp.h units), so
    // U+2028 plus 0x85 is one invalid 4-byte unit and nothing strips; CPython's
    // surrogateescape would strip U+2028 and keep 0x85.
    EXPECT_EQ(strip(enc(0x2028) + "\x85" "aa", PyStrip::Left), enc(0x2028) + "\x85" "aa");
    EXPECT_EQ(strip("a\x85 \t", PyStrip::Right), "a\x85");
    // nbsp plus an extra continuation byte is one invalid 3-byte unit from both sides.
    EXPECT_EQ(strip(" " + nbsp + "\x80" + nbsp + " ", PyStrip::Both), nbsp + "\x80");
}

}  // namespace
