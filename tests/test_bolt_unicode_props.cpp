// test_bolt_unicode_props.cpp — bolt::unicode data and UTF-8 (G2CHK-1350).
//
// An independent C++ reader of the pinned UCD 16.0.0 files (BOLT_UNICODE_DATA_DIR)
// checks every accessor of bolt_unicode_props.h for every code point
// 0..0x10FFFF. The reader follows the contract §2 parsing rules (each
// `# @missing:` line applied in file order before the file's explicit entries;
// UnicodeData First/Last pairs expanded) and shares no code with
// tools/gen_unicode.py. A missing data file fails the test; it never skips.
// Test code may use std::string / std::vector / std::ifstream (contract §0).

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "bolt/unicode/bolt_unicode.h"

namespace {

using namespace bolt::unicode;

constexpr uint32_t kN = 0x110000;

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

uint32_t hex(const std::string& s) {
    EXPECT_FALSE(s.empty());
    EXPECT_LE(s.size(), 6u) << s;
    return static_cast<uint32_t>(std::stoul(s, nullptr, 16));
}

std::vector<uint32_t> hex_list(const std::string& s) {
    std::vector<uint32_t> out;
    std::istringstream in(s);
    std::string w;
    while (in >> w) out.push_back(hex(w));
    return out;
}

struct Range {
    uint32_t lo, hi;
};

Range range_of(const std::string& s) {
    const size_t dots = s.find("..");
    if (dots == std::string::npos) {
        const uint32_t v = hex(s);
        return {v, v};
    }
    const Range r{hex(s.substr(0, dots)), hex(s.substr(dots + 2))};
    EXPECT_LE(r.lo, r.hi) << s;
    EXPECT_LT(r.hi, kN) << s;
    return r;
}

struct Line {
    Range r;
    std::vector<std::string> f;   // fields after the range
};

struct UcdFile {
    std::vector<Line> missing;
    std::vector<Line> entries;
    bool ok = false;
};

std::string data_path(const std::string& rel) { return std::string(BOLT_UNICODE_DATA_DIR) + "/" + rel; }

std::vector<std::string> read_lines(const std::string& rel, bool* ok) {
    std::ifstream in(data_path(rel), std::ios::binary);
    std::vector<std::string> lines;
    *ok = static_cast<bool>(in);
    if (!in) {
        ADD_FAILURE() << "missing UCD file " << data_path(rel);
        return lines;
    }
    std::string line;
    while (std::getline(in, line)) lines.push_back(line);
    return lines;
}

UcdFile read_ucd(const std::string& rel) {
    UcdFile u;
    const std::string tag = "# @missing:";
    for (const std::string& line : read_lines(rel, &u.ok)) {
        if (line.compare(0, tag.size(), tag) == 0) {
            std::string body = line.substr(tag.size());
            body = body.substr(0, body.find('#'));
            std::vector<std::string> f = split(body, ';');
            const Range r = range_of(f[0]);
            f.erase(f.begin());
            u.missing.push_back({r, f});
            continue;
        }
        const std::string data = trim(line.substr(0, line.find('#')));
        if (data.empty()) continue;
        std::vector<std::string> f = split(data, ';');
        const Range r = range_of(f[0]);
        f.erase(f.begin());
        u.entries.push_back({r, f});
    }
    return u;
}

// Enumerated property values: @missing lines in file order first, then entries.
// prop empty = single-property file.
std::vector<std::string> enum_values(const UcdFile& u, const std::string& prop, const std::string& def) {
    std::vector<std::string> v(kN, def);
    for (const Line& l : u.missing) {
        if (prop.empty() && l.f.size() == 1) {
            for (uint32_t c = l.r.lo; c <= l.r.hi; ++c) v[c] = l.f[0];
        } else if (!prop.empty() && l.f.size() == 2 && l.f[0] == prop) {
            for (uint32_t c = l.r.lo; c <= l.r.hi; ++c) v[c] = l.f[1];
        }
    }
    for (const Line& l : u.entries) {
        if (prop.empty()) {
            for (uint32_t c = l.r.lo; c <= l.r.hi; ++c) v[c] = l.f[0];
        } else if (l.f.size() >= 2 && l.f[0] == prop) {
            for (uint32_t c = l.r.lo; c <= l.r.hi; ++c) v[c] = l.f[1];
        }
    }
    return v;
}

bool binary_values(const UcdFile& u, const std::string& prop, std::vector<uint8_t>* out) {
    bool seen = false;
    for (const Line& l : u.entries) {
        if (l.f.size() == 1 && l.f[0] == prop) {
            for (uint32_t c = l.r.lo; c <= l.r.hi; ++c) (*out)[c] = 1;
            seen = true;
        }
    }
    return seen;
}

struct Ucd {
    // UnicodeData
    std::vector<std::string> gc;
    std::vector<uint8_t> ccc;
    std::vector<int> digit;
    std::map<uint32_t, std::pair<bool, std::vector<uint32_t>>> dm;   // cp -> (compat, mapping)
    std::vector<uint32_t> up, lo, ti;
    // CaseFolding / SpecialCasing
    std::map<uint32_t, uint32_t> fold_c, fold_s, fold_t;
    std::map<uint32_t, std::vector<uint32_t>> fold_f;
    std::map<uint32_t, std::vector<std::vector<uint32_t>>> special;   // lower, title, upper
    UcdFile scripts, scx, gcb, wb, sb, eaw, dcp, dnp, proplist, emoji;
    std::vector<uint8_t> variation_base;
    std::vector<std::vector<std::string>> pva_sc;   // short, long
    bool ok = true;
};

void read_unicode_data(Ucd* u) {
    bool ok = false;
    const std::vector<std::string> lines = read_lines("UnicodeData.txt", &ok);
    u->ok &= ok;
    u->gc.assign(kN, "Cn");
    u->ccc.assign(kN, 0);
    u->digit.assign(kN, -1);
    u->up.resize(kN);
    u->lo.resize(kN);
    u->ti.resize(kN);
    for (uint32_t c = 0; c < kN; ++c) u->up[c] = u->lo[c] = u->ti[c] = c;
    bool pending = false;
    uint32_t first = 0;
    for (const std::string& line : lines) {
        const std::vector<std::string> f = split(line, ';');
        ASSERT_EQ(f.size(), 15u) << line;
        const uint32_t cp = hex(f[0]);
        const std::string& name = f[1];
        if (name.size() > 8 && name.compare(name.size() - 8, 8, ", First>") == 0) {
            ASSERT_FALSE(pending);
            pending = true;
            first = cp;
            continue;
        }
        if (name.size() > 7 && name.compare(name.size() - 7, 7, ", Last>") == 0) {
            ASSERT_TRUE(pending) << line;
            for (uint32_t c = first; c <= cp; ++c) {
                u->gc[c] = f[2];
                u->ccc[c] = static_cast<uint8_t>(std::stoi(f[3]));
            }
            pending = false;
            continue;
        }
        ASSERT_FALSE(pending) << line;
        u->gc[cp] = f[2];
        u->ccc[cp] = static_cast<uint8_t>(std::stoi(f[3]));
        if (!f[6].empty()) u->digit[cp] = std::stoi(f[6]);
        if (!f[5].empty()) {
            std::string m = f[5];
            const bool compat = m[0] == '<';
            if (compat) m = m.substr(m.find('>') + 1);
            u->dm[cp] = {compat, hex_list(m)};
        }
        if (!f[12].empty()) u->up[cp] = hex(f[12]);
        if (!f[13].empty()) u->lo[cp] = hex(f[13]);
        u->ti[cp] = f[14].empty() ? u->up[cp] : hex(f[14]);
    }
    ASSERT_FALSE(pending);
}

void read_case(Ucd* u) {
    UcdFile cf = read_ucd("CaseFolding.txt");
    u->ok &= cf.ok;
    for (const Line& l : cf.entries) {
        const std::vector<uint32_t> m = hex_list(l.f[1]);
        if (l.f[0] == "C") u->fold_c[l.r.lo] = m[0];
        else if (l.f[0] == "S") u->fold_s[l.r.lo] = m[0];
        else if (l.f[0] == "T") u->fold_t[l.r.lo] = m[0];
        else if (l.f[0] == "F") u->fold_f[l.r.lo] = m;
        else ADD_FAILURE() << "unknown CaseFolding status " << l.f[0];
    }
    UcdFile sc = read_ucd("SpecialCasing.txt");
    u->ok &= sc.ok;
    for (const Line& l : sc.entries) {
        if (l.f.size() >= 4 && !l.f[3].empty()) continue;   // conditional
        u->special[l.r.lo] = {hex_list(l.f[0]), hex_list(l.f[1]), hex_list(l.f[2])};
    }
}

const Ucd& ucd() {
    static Ucd* u = [] {
        Ucd* x = new Ucd();
        read_unicode_data(x);
        read_case(x);
        x->scripts = read_ucd("Scripts.txt");
        x->scx = read_ucd("ScriptExtensions.txt");
        x->gcb = read_ucd("auxiliary/GraphemeBreakProperty.txt");
        x->wb = read_ucd("auxiliary/WordBreakProperty.txt");
        x->sb = read_ucd("auxiliary/SentenceBreakProperty.txt");
        x->eaw = read_ucd("EastAsianWidth.txt");
        x->dcp = read_ucd("DerivedCoreProperties.txt");
        x->dnp = read_ucd("DerivedNormalizationProps.txt");
        x->proplist = read_ucd("PropList.txt");
        x->emoji = read_ucd("emoji/emoji-data.txt");
        for (const UcdFile* f : {&x->scripts, &x->scx, &x->gcb, &x->wb, &x->sb, &x->eaw, &x->dcp, &x->dnp,
                                 &x->proplist, &x->emoji}) {
            x->ok &= f->ok;
        }
        bool ok = false;
        x->variation_base.assign(kN, 0);
        for (const std::string& line : read_lines("emoji/emoji-variation-sequences.txt", &ok)) {
            const std::string data = trim(line.substr(0, line.find('#')));
            if (data.empty()) continue;
            x->variation_base[hex_list(split(data, ';')[0])[0]] = 1;
        }
        x->ok &= ok;
        for (const std::string& line : read_lines("PropertyValueAliases.txt", &ok)) {
            if (line.compare(0, 3, "sc ") != 0) continue;
            std::vector<std::string> f = split(line.substr(0, line.find('#')), ';');
            x->pva_sc.push_back({f[1], f[2]});
        }
        x->ok &= ok;
        return x;
    }();
    return *u;
}

template <typename E>
std::map<std::string, uint32_t> name_map(const std::vector<std::string>& names) {
    std::map<std::string, uint32_t> m;
    for (uint32_t i = 0; i < names.size(); ++i) m[names[i]] = i;
    return m;
}

// ---- independent normalisation / folding helpers ----

bool is_hangul(uint32_t c) { return c >= 0xAC00 && c < 0xAC00 + 11172; }

void full_decomp(const Ucd& u, uint32_t c, bool compat, std::vector<uint32_t>* out) {
    if (is_hangul(c)) {
        const uint32_t s = c - 0xAC00;
        out->push_back(0x1100 + s / 588);
        out->push_back(0x1161 + (s % 588) / 28);
        if (s % 28) out->push_back(0x11A7 + s % 28);
        return;
    }
    auto it = u.dm.find(c);
    if (it == u.dm.end() || (it->second.first && !compat)) {
        out->push_back(c);
        return;
    }
    for (uint32_t x : it->second.second) full_decomp(u, x, compat, out);
}

std::vector<uint32_t> normalize_d(const Ucd& u, const std::vector<uint32_t>& in, bool compat) {
    std::vector<uint32_t> out;
    for (uint32_t c : in) full_decomp(u, c, compat, &out);
    // canonical ordering: stable sort of every non-starter run by ccc
    size_t i = 0;
    while (i < out.size()) {
        if (u.ccc[out[i]] == 0) {
            ++i;
            continue;
        }
        size_t j = i;
        while (j < out.size() && u.ccc[out[j]] != 0) ++j;
        std::stable_sort(out.begin() + static_cast<long>(i), out.begin() + static_cast<long>(j),
                         [&](uint32_t a, uint32_t b) { return u.ccc[a] < u.ccc[b]; });
        i = j;
    }
    return out;
}

std::vector<uint32_t> fold_full(const Ucd& u, uint32_t c) {
    auto f = u.fold_f.find(c);
    if (f != u.fold_f.end()) return f->second;
    auto cc = u.fold_c.find(c);
    return {cc != u.fold_c.end() ? cc->second : c};
}

uint32_t fold_simple(const Ucd& u, uint32_t c) {
    auto s = u.fold_s.find(c);
    if (s != u.fold_s.end()) return s->second;
    auto cc = u.fold_c.find(c);
    return cc != u.fold_c.end() ? cc->second : c;
}

std::vector<uint32_t> fold_seq(const Ucd& u, const std::vector<uint32_t>& in) {
    std::vector<uint32_t> out;
    for (uint32_t c : in) {
        const std::vector<uint32_t> f = fold_full(u, c);
        out.insert(out.end(), f.begin(), f.end());
    }
    return out;
}

std::vector<uint32_t> got_seq(const uint32_t* p, uint32_t n) { return std::vector<uint32_t>(p, p + n); }

// ---------------------------------------------------------------------------
// Constants and layout
// ---------------------------------------------------------------------------

TEST(UnicodeData, VersionConstants) {
    EXPECT_STREQ(kUnicodeVersion, "16.0.0");
    EXPECT_EQ(kUnicodeVersionMajor, 16u);
    EXPECT_EQ(kUnicodeVersionMinor, 0u);
    EXPECT_EQ(kUnicodeVersionUpdate, 0u);
    EXPECT_GE(kUnicodeTableVersion, 1u);
    EXPECT_EQ(std::strlen(kUnicodeManifestSha256), 64u);
    EXPECT_EQ(kLastCodePoint, 0x10FFFFu);
    EXPECT_EQ(kReplacementChar, 0xFFFDu);
    EXPECT_EQ(kLongestDecompositionCp, 18u);
    EXPECT_EQ(kLongestLeadingNonStarters, 2u);
    EXPECT_EQ(kLongestTrailingNonStarters, 3u);
    EXPECT_EQ(sizeof(CharProps), 16u);
}

TEST(UnicodeData, FilesPresent) { ASSERT_TRUE(ucd().ok) << "a pinned UCD file is missing"; }

TEST(UnicodeData, ScriptOrderMatchesPropertyValueAliases) {
    const Ucd& u = ucd();
    ASSERT_EQ(u.pva_sc.size(), kScriptCount);
    for (uint32_t i = 0; i < kScriptCount; ++i) {
        EXPECT_STREQ(script_code(static_cast<Script>(i)), u.pva_sc[i][0].c_str());
        EXPECT_STREQ(script_name(static_cast<Script>(i)), u.pva_sc[i][1].c_str());
    }
}

// ---------------------------------------------------------------------------
// Every code point, every accessor
// ---------------------------------------------------------------------------

TEST(UnicodeProps, GeneralCategoryCccDigitAllCodePoints) {
    const Ucd& u = ucd();
    const auto gc = name_map<GeneralCategory>({"Lu", "Ll", "Lt", "Lm", "Lo", "Mn", "Mc", "Me", "Nd", "Nl",
                                               "No", "Pc", "Pd", "Ps", "Pe", "Pi", "Pf", "Po", "Sm", "Sc",
                                               "Sk", "So", "Zs", "Zl", "Zp", "Cc", "Cf", "Cs", "Co", "Cn"});
    ASSERT_EQ(gc.size(), kGeneralCategoryCount);
    uint32_t bad = 0;
    for (uint32_t c = 0; c < kN && bad < 20; ++c) {
        const uint32_t want = gc.at(u.gc[c]);
        if (static_cast<uint32_t>(general_category(c)) != want || combining_class(c) != u.ccc[c] ||
            decimal_digit_value(c) != u.digit[c]) {
            ADD_FAILURE() << std::hex << "U+" << c;
            ++bad;
        }
        if (gc_in(c, kGcL) != (u.gc[c][0] == 'L')) ++bad;
        if (gc_in(c, kGcC) != (u.gc[c][0] == 'C')) ++bad;
    }
    EXPECT_EQ(bad, 0u);
}

TEST(UnicodeProps, ScriptAndExtensionsAllCodePoints) {
    const Ucd& u = ucd();
    std::map<std::string, uint32_t> by_long, by_code;
    for (uint32_t i = 0; i < u.pva_sc.size(); ++i) {
        by_code[u.pva_sc[i][0]] = i;
        by_long[u.pva_sc[i][1]] = i;
    }
    const std::vector<std::string> sc = enum_values(u.scripts, "", "Unknown");
    const std::vector<std::string> sx = enum_values(u.scx, "", "<script>");
    uint32_t bad = 0;
    Script buf[kScriptExtCap];
    for (uint32_t c = 0; c < kN && bad < 20; ++c) {
        const uint32_t want = by_long.at(sc[c]);
        if (static_cast<uint32_t>(script(c)) != want) {
            ADD_FAILURE() << std::hex << "script U+" << c;
            ++bad;
        }
        std::vector<uint32_t> ws;
        if (sx[c] == "<script>") {
            ws.push_back(want);
        } else {
            std::istringstream in(sx[c]);
            std::string w;
            while (in >> w) ws.push_back(by_code.at(w));
            std::sort(ws.begin(), ws.end());
        }
        const uint32_t n = script_extensions(c, buf, kScriptExtCap);
        std::vector<uint32_t> gs;
        for (uint32_t i = 0; i < n; ++i) gs.push_back(static_cast<uint32_t>(buf[i]));
        std::sort(gs.begin(), gs.end());
        if (gs != ws) {
            ADD_FAILURE() << std::hex << "scx U+" << c;
            ++bad;
        }
    }
    EXPECT_EQ(bad, 0u);
}

TEST(UnicodeProps, BreakPropertiesAndWidthAllCodePoints) {
    const Ucd& u = ucd();
    const auto gcbm = name_map<GraphemeBreak>({"Other", "CR", "LF", "Control", "Extend", "ZWJ",
                                               "Regional_Indicator", "Prepend", "SpacingMark", "L", "V", "T",
                                               "LV", "LVT"});
    const auto incbm = name_map<IndicConjunctBreak>({"None", "Consonant", "Extend", "Linker"});
    const auto wbm = name_map<WordBreak>({"Other", "CR", "LF", "Newline", "Extend", "ZWJ", "Regional_Indicator",
                                          "Format", "Katakana", "Hebrew_Letter", "ALetter", "Single_Quote",
                                          "Double_Quote", "MidNumLet", "MidLetter", "MidNum", "Numeric",
                                          "ExtendNumLet", "WSegSpace"});
    const auto sbm = name_map<SentenceBreak>({"Other", "CR", "LF", "Extend", "Sep", "Format", "Sp", "Lower",
                                              "Upper", "OLetter", "Numeric", "ATerm", "SContinue", "STerm",
                                              "Close"});
    const auto eam = name_map<EastAsianWidth>({"N", "A", "H", "F", "Na", "W"});
    const std::vector<std::string> gcb = enum_values(u.gcb, "", "?");
    const std::vector<std::string> incb = enum_values(u.dcp, "InCB", "?");
    const std::vector<std::string> wb = enum_values(u.wb, "", "?");
    const std::vector<std::string> sb = enum_values(u.sb, "", "?");
    const std::vector<std::string> ea = enum_values(u.eaw, "", "?");
    uint32_t bad = 0;
    for (uint32_t c = 0; c < kN && bad < 20; ++c) {
        const bool ok = static_cast<uint32_t>(grapheme_break(c)) == gcbm.at(gcb[c]) &&
                        static_cast<uint32_t>(indic_conjunct_break(c)) == incbm.at(incb[c]) &&
                        static_cast<uint32_t>(word_break(c)) == wbm.at(wb[c]) &&
                        static_cast<uint32_t>(sentence_break(c)) == sbm.at(sb[c]) &&
                        static_cast<uint32_t>(east_asian_width(c)) == eam.at(ea[c]);
        if (!ok) {
            ADD_FAILURE() << std::hex << "U+" << c;
            ++bad;
        }
    }
    EXPECT_EQ(bad, 0u);
}

TEST(UnicodeProps, BinaryPropertiesAllCodePoints) {
    const Ucd& u = ucd();
    const char* names[] = {
        "Alphabetic", "Lowercase", "Uppercase", "Cased", "Case_Ignorable", "Default_Ignorable_Code_Point",
        "White_Space", "Math", "Hex_Digit", "ASCII_Hex_Digit", "Dash", "Quotation_Mark",
        "Terminal_Punctuation", "Sentence_Terminal", "Diacritic", "Extender", "Ideographic",
        "Noncharacter_Code_Point", "ID_Start", "ID_Continue", "XID_Start", "XID_Continue",
        "Changes_When_Lowercased", "Changes_When_Uppercased", "Changes_When_Titlecased",
        "Changes_When_Casefolded", "Changes_When_Casemapped", "Full_Composition_Exclusion",
        "Extended_Pictographic", "Emoji", "Emoji_Presentation", "Emoji_Modifier", "Emoji_Modifier_Base",
        "Emoji_Component", "Regional_Indicator", "Emoji_Variation_Base"};
    ASSERT_EQ(sizeof(names) / sizeof(names[0]), kBinPropCount);
    for (uint32_t p = 0; p < kBinPropCount; ++p) {
        std::vector<uint8_t> want(kN, 0);
        if (std::strcmp(names[p], "Emoji_Variation_Base") == 0) {
            want = u.variation_base;
        } else {
            int sources = 0;
            for (const UcdFile* f : {&u.dcp, &u.proplist, &u.dnp, &u.emoji}) sources += binary_values(*f, names[p], &want);
            ASSERT_EQ(sources, 1) << names[p];
        }
        uint32_t bad = 0;
        for (uint32_t c = 0; c < kN; ++c) bad += has(c, static_cast<BinProp>(p)) != (want[c] != 0);
        EXPECT_EQ(bad, 0u) << names[p];
    }
}

TEST(UnicodeProps, QuickCheckAllCodePoints) {
    const Ucd& u = ucd();
    const std::map<std::string, uint32_t> qc = {{"Y", 0}, {"Yes", 0}, {"N", 1}, {"No", 1}, {"M", 2}, {"Maybe", 2}};
    const std::vector<std::string> c_ = enum_values(u.dnp, "NFC_QC", "?");
    const std::vector<std::string> d_ = enum_values(u.dnp, "NFD_QC", "?");
    const std::vector<std::string> kc = enum_values(u.dnp, "NFKC_QC", "?");
    const std::vector<std::string> kd = enum_values(u.dnp, "NFKD_QC", "?");
    uint32_t bad = 0;
    for (uint32_t c = 0; c < kN && bad < 20; ++c) {
        const bool ok = static_cast<uint32_t>(nfc_qc(c)) == qc.at(c_[c]) &&
                        static_cast<uint32_t>(nfd_qc(c)) == qc.at(d_[c]) &&
                        static_cast<uint32_t>(nfkc_qc(c)) == qc.at(kc[c]) &&
                        static_cast<uint32_t>(nfkd_qc(c)) == qc.at(kd[c]);
        if (!ok) {
            ADD_FAILURE() << std::hex << "U+" << c;
            ++bad;
        }
    }
    EXPECT_EQ(bad, 0u);
}

TEST(UnicodeProps, DecompositionAndNonStartersAllCodePoints) {
    const Ucd& u = ucd();
    uint32_t buf[kNfDecompCp];
    uint32_t bad = 0;
    for (uint32_t c = 0; c < kN && bad < 20; ++c) {
        const auto it = u.dm.find(c);
        const bool has_any = it != u.dm.end() || is_hangul(c);
        const bool has_canon = is_hangul(c) || (it != u.dm.end() && !it->second.first);
        std::vector<uint32_t> canon, compat;
        if (has_canon) full_decomp(u, c, false, &canon);
        if (has_any) full_decomp(u, c, true, &compat);
        if (got_seq(buf, decompose(c, false, buf)) != canon || got_seq(buf, decompose(c, true, buf)) != compat) {
            ADD_FAILURE() << std::hex << "decompose U+" << c;
            ++bad;
        }
        const std::vector<uint32_t> nfkd = normalize_d(u, {c}, true);
        uint32_t lead = 0, trail = 0;
        while (lead < nfkd.size() && u.ccc[nfkd[lead]] != 0) ++lead;
        while (trail < nfkd.size() && u.ccc[nfkd[nfkd.size() - 1 - trail]] != 0) ++trail;
        if (nfkd_leading_nonstarters(c) != lead || nfkd_trailing_nonstarters(c) != trail) {
            ADD_FAILURE() << std::hex << "non-starters U+" << c;
            ++bad;
        }
    }
    EXPECT_EQ(bad, 0u);
}

TEST(UnicodeProps, CompositionPairs) {
    const Ucd& u = ucd();
    std::vector<uint8_t> fce(kN, 0);
    ASSERT_TRUE(binary_values(u.dnp, "Full_Composition_Exclusion", &fce));
    uint32_t primaries = 0;
    for (const auto& kv : u.dm) {
        if (kv.second.first || kv.second.second.size() != 2) continue;
        const uint32_t a = kv.second.second[0], b = kv.second.second[1];
        if (fce[kv.first]) {
            EXPECT_EQ(compose_pair(a, b), kNoComposite) << std::hex << "excluded U+" << kv.first;
        } else {
            EXPECT_EQ(compose_pair(a, b), kv.first) << std::hex << "U+" << kv.first;
            ++primaries;
        }
    }
    EXPECT_EQ(primaries, kCompCount);
    for (uint32_t l = 0; l < 19; ++l) {
        for (uint32_t v = 0; v < 21; ++v) {
            const uint32_t lv = 0xAC00 + (l * 21 + v) * 28;
            ASSERT_EQ(compose_pair(0x1100 + l, 0x1161 + v), lv);
            EXPECT_EQ(compose_pair(lv, 0x11A7), kNoComposite);
            for (uint32_t t = 1; t < 28; ++t) {
                ASSERT_EQ(compose_pair(lv, 0x11A7 + t), lv + t);
                ASSERT_EQ(compose_pair(lv + t, 0x11A8), kNoComposite);
            }
        }
    }
    EXPECT_EQ(compose_pair(0x41, 0x42), kNoComposite);
}

TEST(UnicodeProps, CaseMappingsAllCodePoints) {
    const Ucd& u = ucd();
    uint32_t buf[kCaseFullCp];
    uint32_t bad = 0;
    for (uint32_t c = 0; c < kN && bad < 20; ++c) {
        bool ok = simple_upper(c) == u.up[c] && simple_lower(c) == u.lo[c] && simple_title(c) == u.ti[c] &&
                  simple_fold(c) == fold_simple(u, c);
        const auto sp = u.special.find(c);
        const std::vector<uint32_t> fl = sp != u.special.end() ? sp->second[0] : std::vector<uint32_t>{u.lo[c]};
        const std::vector<uint32_t> ft = sp != u.special.end() ? sp->second[1] : std::vector<uint32_t>{u.ti[c]};
        const std::vector<uint32_t> fu = sp != u.special.end() ? sp->second[2] : std::vector<uint32_t>{u.up[c]};
        ok = ok && got_seq(buf, full_lower(c, buf)) == fl && got_seq(buf, full_title(c, buf)) == ft &&
             got_seq(buf, full_upper(c, buf)) == fu && got_seq(buf, full_fold(c, buf)) == fold_full(u, c);
        const auto t = u.fold_t.find(c);
        const uint32_t ts = t != u.fold_t.end() ? t->second : fold_simple(u, c);
        const std::vector<uint32_t> tf = t != u.fold_t.end() ? std::vector<uint32_t>{t->second} : fold_full(u, c);
        ok = ok && fold_turkic_simple(c) == ts && got_seq(buf, fold_turkic_full(c, buf)) == tf;
        if (!ok) {
            ADD_FAILURE() << std::hex << "case U+" << c;
            ++bad;
        }
    }
    EXPECT_EQ(bad, 0u);
}

// caseless_boundary: every stage of D145 and D146 applied to cp alone starts with ccc 0.
TEST(UnicodeProps, CaselessBoundaryAllCodePoints) {
    const Ucd& u = ucd();
    uint32_t bad = 0;
    for (uint32_t c = 0; c < kN && bad < 20; ++c) {
        const std::vector<uint32_t> s1 = normalize_d(u, {c}, false);
        const std::vector<uint32_t> s2 = fold_seq(u, s1);
        const std::vector<uint32_t> d145 = normalize_d(u, s2, false);
        const std::vector<uint32_t> s3 = normalize_d(u, s2, true);
        const std::vector<uint32_t> s4 = fold_seq(u, s3);
        const std::vector<uint32_t> s5 = normalize_d(u, s4, true);
        bool want = true;
        for (const std::vector<uint32_t>* s : {&s1, &s2, &d145, &s3, &s4, &s5}) want = want && u.ccc[(*s)[0]] == 0;
        if (caseless_boundary(c) != want) {
            ADD_FAILURE() << std::hex << "U+" << c;
            ++bad;
        }
    }
    EXPECT_EQ(bad, 0u);
}

// ---------------------------------------------------------------------------
// Spot tests across scripts and planes
// ---------------------------------------------------------------------------

TEST(UnicodeSpot, LatinGreekPolish) {
    uint32_t b[kCaseFullCp];
    EXPECT_EQ(general_category('A'), GeneralCategory::Lu);
    EXPECT_EQ(script('A'), Script::Latin);
    EXPECT_EQ(simple_lower('A'), uint32_t('a'));
    EXPECT_EQ(simple_upper(0x0105), 0x0104u);   // ą
    EXPECT_EQ(simple_upper(0x0142), 0x0141u);   // ł
    EXPECT_EQ(decompose(0x0142, true, b), 0u);  // ł has no decomposition
    EXPECT_EQ(simple_lower(0x03A3), 0x03C3u);   // Σ -> σ
    EXPECT_EQ(simple_upper(0x03C2), 0x03A3u);   // ς -> Σ
    EXPECT_EQ(simple_fold(0x03C2), 0x03C3u);
    ASSERT_EQ(full_lower(0x03A3, b), 1u);
    EXPECT_EQ(b[0], 0x03C3u);                   // Final_Sigma is not applied here
    EXPECT_TRUE(has(0x03A3, BinProp::Cased));
    EXPECT_EQ(script(0x03A3), Script::Greek);
}

TEST(UnicodeSpot, DottedAndDotlessI) {
    uint32_t b[kCaseFullCp];
    EXPECT_EQ(simple_lower(0x0130), 0x69u);
    ASSERT_EQ(full_lower(0x0130, b), 2u);
    EXPECT_EQ(b[0], 0x69u);
    EXPECT_EQ(b[1], 0x307u);
    EXPECT_EQ(simple_upper(0x0131), 0x49u);
    EXPECT_EQ(simple_fold(0x0130), 0x0130u);    // no C/S entry
    ASSERT_EQ(full_fold(0x0130, b), 2u);
    EXPECT_EQ(b[0], 0x69u);
    EXPECT_EQ(b[1], 0x307u);
    EXPECT_EQ(fold_turkic_simple(0x0130), 0x69u);
    EXPECT_EQ(fold_turkic_simple(0x49), 0x131u);
    ASSERT_EQ(fold_turkic_full(0x0130, b), 1u);
    EXPECT_EQ(b[0], 0x69u);
    EXPECT_EQ(fold_turkic_simple('A'), uint32_t('a'));
}

TEST(UnicodeSpot, SharpS) {
    uint32_t b[kCaseFullCp];
    ASSERT_EQ(full_upper(0x00DF, b), 2u);
    EXPECT_EQ(b[0], uint32_t('S'));
    EXPECT_EQ(b[1], uint32_t('S'));
    ASSERT_EQ(full_title(0x00DF, b), 2u);
    EXPECT_EQ(b[1], uint32_t('s'));
    EXPECT_EQ(simple_upper(0x00DF), 0x00DFu);
    ASSERT_EQ(full_fold(0x00DF, b), 2u);
    EXPECT_EQ(b[0], uint32_t('s'));
    EXPECT_EQ(simple_fold(0x1E9E), 0x00DFu);
}

TEST(UnicodeSpot, HanHangulComposition) {
    uint32_t b[kNfDecompCp];
    EXPECT_EQ(general_category(0x4E00), GeneralCategory::Lo);
    EXPECT_EQ(script(0x4E00), Script::Han);
    EXPECT_EQ(east_asian_width(0x4E00), EastAsianWidth::W);
    EXPECT_TRUE(has(0x4E00, BinProp::Ideographic));
    ASSERT_EQ(decompose(0xAC00, false, b), 2u);
    EXPECT_EQ(b[0], 0x1100u);
    EXPECT_EQ(b[1], 0x1161u);
    EXPECT_EQ(grapheme_break(0xAC00), GraphemeBreak::LV);
    EXPECT_EQ(grapheme_break(0xAC01), GraphemeBreak::LVT);
    ASSERT_EQ(decompose(0x00C5, false, b), 2u);
    EXPECT_EQ(b[0], uint32_t('A'));
    EXPECT_EQ(b[1], 0x030Au);
    EXPECT_EQ(compose_pair('A', 0x030A), 0x00C5u);
    EXPECT_TRUE(has(0x0958, BinProp::Full_Composition_Exclusion));
    EXPECT_EQ(compose_pair(0x0915, 0x093C), kNoComposite);   // U+0958 is not recomposed
    EXPECT_EQ(nfc_qc(0x0958), QcValue::No);
    EXPECT_EQ(nfc_qc(0x1161), QcValue::Maybe);
}

TEST(UnicodeSpot, LongestDecompositionAndNonStarters) {
    uint32_t b[kNfDecompCp];
    EXPECT_EQ(decompose(0xFDFA, true, b), 18u);
    EXPECT_EQ(decompose(0xFDFA, false, b), 0u);
    EXPECT_EQ(nfkd_leading_nonstarters(0x0344), 2u);
    EXPECT_EQ(nfkd_trailing_nonstarters(0x0344), 2u);
    EXPECT_EQ(nfkd_leading_nonstarters('a'), 0u);
    EXPECT_EQ(nfkd_leading_nonstarters(0x0301), 1u);
    EXPECT_FALSE(caseless_boundary(0x0301));
    EXPECT_FALSE(caseless_boundary(0x0345));
    EXPECT_TRUE(caseless_boundary('a'));
    EXPECT_TRUE(caseless_boundary(0xFFFD));
    EXPECT_TRUE(caseless_boundary(0x034F));
}

TEST(UnicodeSpot, ScriptExtensionsDigitsDeseret) {
    Script s[kScriptExtCap];
    const uint32_t n = script_extensions(0x0951, s, kScriptExtCap);
    EXPECT_GT(n, 1u);
    EXPECT_NE(std::find(s, s + n, Script::Devanagari), s + n);
    EXPECT_EQ(script(0x0951), Script::Inherited);
    EXPECT_EQ(script_extensions('A', s, kScriptExtCap), 1u);
    EXPECT_EQ(s[0], Script::Latin);
    EXPECT_EQ(decimal_digit_value(0x0660), 0);
    EXPECT_EQ(decimal_digit_value(0x1D7CE), 0);
    EXPECT_EQ(decimal_digit_value('7'), 7);
    EXPECT_EQ(decimal_digit_value(0x00B2), -1);   // superscript two: digit, not decimal
    EXPECT_EQ(simple_lower(0x10400), 0x10428u);
    EXPECT_EQ(simple_upper(0x10428), 0x10400u);
}

TEST(UnicodeSpot, EmojiAndSpecialPlanes) {
    EXPECT_TRUE(has(0x1F600, BinProp::Extended_Pictographic));
    EXPECT_TRUE(has(0x1F600, BinProp::Emoji_Presentation));
    EXPECT_TRUE(has(0x2764, BinProp::Emoji_Variation_Base));
    EXPECT_EQ(general_category(0xE0001), GeneralCategory::Cf);
    EXPECT_EQ(general_category(0xF0000), GeneralCategory::Co);
    EXPECT_EQ(general_category(0x10FFFF), GeneralCategory::Cn);
    EXPECT_TRUE(has(0x10FFFF, BinProp::Noncharacter_Code_Point));
    EXPECT_EQ(general_category(0xD800), GeneralCategory::Cs);
    EXPECT_EQ(script(0x0378), Script::Unknown);
    EXPECT_EQ(east_asian_width(0x2FFFD), EastAsianWidth::W);   // @missing / explicit W ranges
    EXPECT_EQ(east_asian_width(0x0378), EastAsianWidth::N);
}

TEST(UnicodeSpot, Unicode16NewGaray) {
    EXPECT_EQ(script(0x10D40), Script::Garay);
    EXPECT_EQ(general_category(0x10D40), GeneralCategory::Nd);   // GARAY DIGIT ZERO
    EXPECT_EQ(decimal_digit_value(0x10D40), 0);
    EXPECT_EQ(simple_lower(0x10D50), 0x10D70u);                  // GARAY CAPITAL LETTER A
}

TEST(UnicodeSpot, WordSentenceBreakClasses) {
    EXPECT_EQ(word_break('a'), WordBreak::ALetter);
    EXPECT_EQ(word_break('\''), WordBreak::Single_Quote);
    EXPECT_EQ(word_break('"'), WordBreak::Double_Quote);
    EXPECT_EQ(word_break('.'), WordBreak::MidNumLet);
    EXPECT_EQ(word_break('_'), WordBreak::ExtendNumLet);
    EXPECT_EQ(word_break(0x05D0), WordBreak::Hebrew_Letter);
    EXPECT_EQ(word_break(0x30A2), WordBreak::Katakana);
    EXPECT_EQ(sentence_break('.'), SentenceBreak::ATerm);
    EXPECT_EQ(sentence_break('?'), SentenceBreak::STerm);
    EXPECT_EQ(indic_conjunct_break(0x094D), IndicConjunctBreak::Linker);
    EXPECT_EQ(indic_conjunct_break(0x0915), IndicConjunctBreak::Consonant);
}

// ---------------------------------------------------------------------------
// UTF-8 decode (Unicode ch. 3 §3.9, maximal subparts)
// ---------------------------------------------------------------------------

// Reference: Table 3-7 well-formed byte sequences, matched independently of the decoder.
struct Row {
    uint8_t lo[4], hi[4];
    uint32_t n;
};
const Row kTable37[] = {
    {{0x00}, {0x7F}, 1},
    {{0xC2, 0x80}, {0xDF, 0xBF}, 2},
    {{0xE0, 0xA0, 0x80}, {0xE0, 0xBF, 0xBF}, 3},
    {{0xE1, 0x80, 0x80}, {0xEC, 0xBF, 0xBF}, 3},
    {{0xED, 0x80, 0x80}, {0xED, 0x9F, 0xBF}, 3},
    {{0xEE, 0x80, 0x80}, {0xEF, 0xBF, 0xBF}, 3},
    {{0xF0, 0x90, 0x80, 0x80}, {0xF0, 0xBF, 0xBF, 0xBF}, 4},
    {{0xF1, 0x80, 0x80, 0x80}, {0xF3, 0xBF, 0xBF, 0xBF}, 4},
    {{0xF4, 0x80, 0x80, 0x80}, {0xF4, 0x8F, 0xBF, 0xBF}, 4},
};

// Returns (cp, len, ok) for the unit at s[pos].
Decoded ref_decode(const uint8_t* s, uint32_t len, uint32_t pos) {
    uint32_t best = 0;
    for (const Row& r : kTable37) {
        uint32_t m = 0;
        while (m < r.n && pos + m < len && s[pos + m] >= r.lo[m] && s[pos + m] <= r.hi[m]) ++m;
        if (m == r.n) {
            uint32_t cp = r.n == 1 ? s[pos] : (s[pos] & (0xFFu >> (r.n + 1)));
            for (uint32_t i = 1; i < r.n; ++i) cp = (cp << 6) | (s[pos + i] & 0x3Fu);
            return Decoded{cp, static_cast<uint8_t>(r.n), 1, 0};
        }
        best = std::max(best, m);
    }
    return Decoded{0xFFFD, static_cast<uint8_t>(best == 0 ? 1 : best), 0, 0};
}

std::vector<Decoded> decode_all(const std::vector<uint8_t>& b, bool ref) {
    std::vector<Decoded> out;
    uint32_t pos = 0;
    const uint32_t n = static_cast<uint32_t>(b.size());
    while (pos < n) {
        const Decoded d = ref ? ref_decode(b.data(), n, pos)
                              : utf8_decode(reinterpret_cast<const char*>(b.data()), n, pos);
        out.push_back(d);
        pos += d.len;
    }
    return out;
}

bool same(const std::vector<Decoded>& a, const std::vector<Decoded>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].cp != b[i].cp || a[i].len != b[i].len || a[i].ok != b[i].ok) return false;
    }
    return true;
}

TEST(UnicodeUtf8, Table38Example) {
    const std::vector<uint8_t> in = {0x61, 0xF1, 0x80, 0x80, 0xE1, 0x80, 0xC2, 0x62, 0x80, 0x63, 0x80, 0xBF, 0x64};
    const std::vector<Decoded> d = decode_all(in, false);
    const uint32_t cps[] = {0x61, 0xFFFD, 0xFFFD, 0xFFFD, 0x62, 0xFFFD, 0x63, 0xFFFD, 0xFFFD, 0x64};
    const uint32_t lens[] = {1, 3, 2, 1, 1, 1, 1, 1, 1, 1};
    ASSERT_EQ(d.size(), 10u);
    for (size_t i = 0; i < 10; ++i) {
        EXPECT_EQ(d[i].cp, cps[i]) << i;
        EXPECT_EQ(d[i].len, lens[i]) << i;
    }
}

TEST(UnicodeUtf8, IllFormedClasses) {
    struct Case {
        std::vector<uint8_t> b;
        uint32_t first_len;
    };
    const Case cases[] = {
        {{0xC0, 0xAF}, 1},             // overlong lead
        {{0xC1, 0xBF}, 1},
        {{0xE0, 0x80, 0xAF}, 1},       // overlong 3-byte
        {{0xE0, 0x9F, 0xBF}, 1},
        {{0xF0, 0x80, 0x80, 0xAF}, 1}, // overlong 4-byte
        {{0xF0, 0x8F, 0xBF, 0xBF}, 1},
        {{0xED, 0xA0, 0x80}, 1},       // surrogate
        {{0xED, 0xBF, 0xBF}, 1},
        {{0xF4, 0x90, 0x80, 0x80}, 1}, // > U+10FFFF
        {{0xF5, 0x80, 0x80, 0x80}, 1},
        {{0xFF}, 1},
        {{0x80}, 1},                   // lone continuation
        {{0xBF}, 1},
        {{0xE2, 0x82}, 2},             // truncated
        {{0xF0, 0x9F, 0x98}, 3},
        {{0xC3}, 1},
    };
    for (const Case& c : cases) {
        const Decoded d = utf8_decode(reinterpret_cast<const char*>(c.b.data()), static_cast<uint32_t>(c.b.size()), 0);
        EXPECT_EQ(d.ok, 0);
        EXPECT_EQ(d.cp, 0xFFFDu);
        EXPECT_EQ(d.len, c.first_len) << std::hex << int(c.b[0]);
        EXPECT_FALSE(utf8_valid(reinterpret_cast<const char*>(c.b.data()), static_cast<uint32_t>(c.b.size())));
        EXPECT_TRUE(same(decode_all(c.b, false), decode_all(c.b, true)));
    }
}

TEST(UnicodeUtf8, ExhaustiveOneAndTwoBytes) {
    for (uint32_t a = 0; a < 256; ++a) {
        const std::vector<uint8_t> one = {static_cast<uint8_t>(a)};
        ASSERT_TRUE(same(decode_all(one, false), decode_all(one, true))) << a;
        for (uint32_t b = 0; b < 256; ++b) {
            const std::vector<uint8_t> two = {static_cast<uint8_t>(a), static_cast<uint8_t>(b)};
            ASSERT_TRUE(same(decode_all(two, false), decode_all(two, true))) << a << " " << b;
        }
    }
}

TEST(UnicodeUtf8, SampledThreeAndFourBytes) {
    std::mt19937 rng(1350);
    const uint8_t interesting[] = {0x00, 0x41, 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xC1, 0xC2,
                                   0xDF, 0xE0, 0xE1, 0xEC, 0xED, 0xEE, 0xEF, 0xF0, 0xF1, 0xF3, 0xF4, 0xF5, 0xFF};
    const uint32_t ni = sizeof(interesting);
    for (uint32_t i = 0; i < 400000; ++i) {
        const uint32_t n = 3 + (i & 1);
        std::vector<uint8_t> b(n);
        for (uint32_t k = 0; k < n; ++k) {
            b[k] = (rng() & 1) ? interesting[rng() % ni] : static_cast<uint8_t>(rng());
        }
        ASSERT_TRUE(same(decode_all(b, false), decode_all(b, true)));
        bool all_ok = true;
        for (const Decoded& d : decode_all(b, true)) all_ok = all_ok && d.ok;
        ASSERT_EQ(utf8_valid(reinterpret_cast<const char*>(b.data()), n), all_ok);
    }
}

TEST(UnicodeUtf8, EncodeRoundTripAllScalars) {
    char buf[4];
    for (uint32_t c = 0; c < kN; ++c) {
        if (c >= 0xD800 && c <= 0xDFFF) continue;
        const uint32_t n = utf8_encode(c, buf);
        ASSERT_EQ(n, c < 0x80 ? 1u : c < 0x800 ? 2u : c < 0x10000 ? 3u : 4u);
        const Decoded d = utf8_decode(buf, n, 0);
        ASSERT_EQ(d.ok, 1);
        ASSERT_EQ(d.cp, c);
        ASSERT_EQ(d.len, n);
        ASSERT_TRUE(utf8_valid(buf, n));
    }
}

TEST(UnicodeUtf8, IsAscii) {
    std::string s(100, 'a');
    EXPECT_TRUE(utf8_is_ascii(s.data(), static_cast<uint32_t>(s.size())));
    EXPECT_TRUE(utf8_is_ascii(nullptr, 0));
    for (size_t i = 0; i < s.size(); ++i) {
        std::string t = s;
        t[i] = static_cast<char>(0x80);
        EXPECT_FALSE(utf8_is_ascii(t.data(), static_cast<uint32_t>(t.size()))) << i;
        EXPECT_TRUE(utf8_is_ascii(t.data(), static_cast<uint32_t>(i)));
    }
}

// utf8_valid's 16-byte ASCII skip must agree with a byte-wise decode loop for
// every placement of a well-formed or ill-formed sequence inside ASCII,
// including sequences that straddle or end at a 16-byte block boundary.
bool utf8_valid_ref(const char* s, uint32_t len) {
    for (uint32_t pos = 0; pos < len;) {
        const Decoded d = utf8_decode(s, len, pos);
        if (!d.ok) return false;
        pos += d.len;
    }
    return true;
}

TEST(UnicodeUtf8, ValidAsciiSkipMatchesDecodeLoop) {
    const std::vector<std::vector<uint8_t>> pieces = {
        {0xC4, 0x85}, {0xE2, 0x82, 0xAC}, {0xF0, 0x9F, 0x98, 0x80}, {0x80}, {0xC0, 0xAF}, {0xE0, 0x80, 0x80},
        {0xED, 0xA0, 0x80}, {0xF4, 0x90, 0x80, 0x80}, {0xE2, 0x82}, {0xF0, 0x9F, 0x98}, {0xFF}, {0xC4}};
    for (const auto& p : pieces) {
        for (uint32_t total = 0; total <= 48; ++total) {
            for (uint32_t at = 0; at + p.size() <= total; ++at) {
                std::string t(total, 'x');
                for (size_t k = 0; k < p.size(); ++k) t[at + k] = static_cast<char>(p[k]);
                const uint32_t n = static_cast<uint32_t>(t.size());
                ASSERT_EQ(utf8_valid(t.data(), n), utf8_valid_ref(t.data(), n)) << total << " " << at;
                // Every prefix too: a truncated sequence at the very end.
                for (uint32_t cut = 0; cut <= n; ++cut) {
                    ASSERT_EQ(utf8_valid(t.data(), cut), utf8_valid_ref(t.data(), cut)) << total << " " << at << " " << cut;
                }
            }
        }
    }
    std::string big(4096, 'a');
    EXPECT_TRUE(utf8_valid(big.data(), static_cast<uint32_t>(big.size())));
    big[4095] = static_cast<char>(0xC4);
    EXPECT_FALSE(utf8_valid(big.data(), static_cast<uint32_t>(big.size())));
}

#ifdef NDEBUG
// Contract §4 release clamp: out-of-range input (asserted in debug) reads the
// default record; case accessors return U+FFFD, compose_pair kNoComposite and
// script_extensions never writes past cap.
TEST(UnicodeRelease, OutOfRangeClamp) {
    for (const uint32_t c : {0x110000u, 0x7FFFFFFFu, 0xFFFFFFFFu}) {
        EXPECT_EQ(general_category(c), GeneralCategory::Cn) << std::hex << c;
        EXPECT_EQ(script(c), script(0x0378)) << std::hex << c;   // Unknown, as an unassigned cp
        EXPECT_EQ(combining_class(c), 0u);
        EXPECT_EQ(simple_upper(c), kReplacementChar);
        EXPECT_EQ(simple_lower(c), kReplacementChar);
        EXPECT_EQ(simple_title(c), kReplacementChar);
        EXPECT_EQ(simple_fold(c), kReplacementChar);
        EXPECT_EQ(fold_turkic_simple(c), kReplacementChar);
        uint32_t b[kCaseFullCp];
        EXPECT_EQ(full_upper(c, b), 1u); EXPECT_EQ(b[0], kReplacementChar);
        EXPECT_EQ(full_lower(c, b), 1u); EXPECT_EQ(b[0], kReplacementChar);
        EXPECT_EQ(full_title(c, b), 1u); EXPECT_EQ(b[0], kReplacementChar);
        EXPECT_EQ(full_fold(c, b), 1u); EXPECT_EQ(b[0], kReplacementChar);
        EXPECT_EQ(fold_turkic_full(c, b), 1u); EXPECT_EQ(b[0], kReplacementChar);
        uint32_t d[kNfDecompCp];
        EXPECT_EQ(decompose(c, false, d), 0u);
        EXPECT_EQ(decompose(c, true, d), 0u);
        Script sx[kScriptExtCap];
        EXPECT_EQ(script_extensions(c, sx, kScriptExtCap), 1u);
        EXPECT_EQ(compose_pair(c, 0x0301), kNoComposite);
        EXPECT_EQ(compose_pair(0x0041, c), kNoComposite);
    }
    // (0x41 << 21) | 0x30A would alias the key of (A, ring above) -> U+00C5.
    EXPECT_EQ(compose_pair(0, (0x41u << 21) | 0x30Au), kNoComposite);
    EXPECT_EQ(compose_pair(0x41, 0x30A), 0xC5u);
    // script_extensions truncates to cap in release.
    Script two[2] = {};
    Script full[kScriptExtCap];
    const uint32_t nfull = script_extensions(0x0951, full, kScriptExtCap);
    ASSERT_GT(nfull, 2u);
    EXPECT_EQ(script_extensions(0x0951, two, 2), 2u);
    EXPECT_EQ(two[0], full[0]);
    EXPECT_EQ(two[1], full[1]);
    EXPECT_EQ(script_extensions(0x0041, two, 0), 0u);
}
#endif

}  // namespace
