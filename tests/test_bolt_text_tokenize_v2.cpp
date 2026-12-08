// test_bolt_text_tokenize_v2.cpp — word rule 2, "uax29-16.0.0-nfkccf-v2" (G2CHK-1393):
// toNFKC_Casefold before UAX #29 word segmentation, the default for new indexes.
//
// - nfkc_casefold conformance over every scalar value against an independent
//   reader of DerivedNormalizationProps.txt (NFKC_CF field): the expected value
//   is NFC(concat NFKC_CF(d) for d in NFD(c)) (UAX #44 §5.7.5), built here from
//   the file and nf_normalize; plus random strings against the same formula,
//   idempotence, exact bound, measure == write, overflow and invalid UTF-8.
// - nfkc_cf_restart soundness: cutting a string at every restart point and
//   mapping the pieces gives the whole-string result.
// - Tokenizer: the ticket's examples (ﬁ/fi, full-width, ², soft hyphen inside
//   Polish words, ZWJ emoji, Hangul, Turkish İ), WordBreakTest on
//   NFKC_CF-stable lines (100%), ASCII byte-identity with rule 1, a reference
//   model (unit walk + nfkc_casefold + segment_boundaries + a gc table from
//   UnicodeData.txt) on random text, chunk-split invariance (window size 1..256),
//   forced unit cuts, truncation, invalid UTF-8 and option validation.
// Official files are read from BOLT_UNICODE_DATA_DIR; a missing file fails.
// Test code may use std::string / std::vector / std::ifstream (contract §0).

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "bolt/kernels/bolt_text_tokenize.h"
#include "bolt/unicode/bolt_unicode.h"

namespace {

namespace uc = ::bolt::unicode;
using namespace bolt::kernels::text;

// ---- helpers ----------------------------------------------------------------------------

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

std::vector<uint32_t> decode(const std::string& s) {
    std::vector<uint32_t> r;
    for (uint32_t i = 0; i < s.size();) {
        const uc::Decoded d = uc::utf8_decode(s.data(), static_cast<uint32_t>(s.size()), i);
        r.push_back(d.cp);
        i += d.len;
    }
    return r;
}

std::string hex(const std::string& s) {
    std::ostringstream o;
    for (uint32_t c : decode(s)) o << std::hex << "U+" << c << ' ';
    return o.str();
}

std::string ucd_path(const char* rel) { return std::string(BOLT_UNICODE_DATA_DIR) + "/" + rel; }

std::string nf(uc::NormForm f, const std::string& s) {
    const int64_t n = uc::nf_normalize(f, s.data(), static_cast<uint32_t>(s.size()), nullptr, 0);
    EXPECT_GE(n, 0);
    std::string r(static_cast<size_t>(n), '\0');
    if (n > 0) EXPECT_EQ(uc::nf_normalize(f, s.data(), static_cast<uint32_t>(s.size()), &r[0], static_cast<uint32_t>(n)), n);
    return r;
}

// nfkc_casefold into a buffer of exactly nfkc_casefold_bound bytes plus guards.
std::string cf(const std::string& s, uc::InvalidUtf8 inv = uc::InvalidUtf8::kReplace) {
    const uint32_t len = static_cast<uint32_t>(s.size());
    const uint64_t bound = uc::nfkc_casefold_bound(len);
    std::vector<char> b(static_cast<size_t>(bound) + 16u, '\x5A');
    const int64_t n = uc::nfkc_casefold(s.data(), len, b.data(), static_cast<uint32_t>(bound), inv);
    EXPECT_GE(n, 0) << hex(s);
    EXPECT_LE(static_cast<uint64_t>(n < 0 ? 0 : n), bound);
    for (int i = 0; i < 16; ++i) EXPECT_EQ(b[bound + i], '\x5A') << "nfkc_casefold wrote past its bound";
    EXPECT_EQ(uc::nfkc_casefold(s.data(), len, nullptr, 0, inv), n) << "measure != write";
    return n < 0 ? std::string() : std::string(b.data(), static_cast<size_t>(n));
}

// ---- independent UCD readers ------------------------------------------------------------

// NFKC_CF from DerivedNormalizationProps.txt: absent = identity (the @missing line).
const std::map<uint32_t, std::vector<uint32_t>>& nfkc_cf_file() {
    static std::map<uint32_t, std::vector<uint32_t>> m;
    if (!m.empty()) return m;
    std::ifstream f(ucd_path("DerivedNormalizationProps.txt"), std::ios::binary);
    EXPECT_TRUE(f.good()) << "missing pinned DerivedNormalizationProps.txt";
    std::string line;
    bool saw_missing = false;
    while (std::getline(f, line)) {
        if (line.rfind("# @missing:", 0) == 0 && line.find("; NFKC_CF;") != std::string::npos) {
            EXPECT_NE(line.find("0000..10FFFF; NFKC_CF; <code point>"), std::string::npos) << line;
            saw_missing = true;
        }
        const std::string body = line.substr(0, line.find('#'));
        std::vector<std::string> fld;
        std::stringstream ss(body);
        std::string x;
        while (std::getline(ss, x, ';')) fld.push_back(x);
        if (fld.size() < 2) continue;
        std::string prop = fld[1];
        prop.erase(0, prop.find_first_not_of(' '));
        prop.erase(prop.find_last_not_of(' ') + 1);
        if (prop != "NFKC_CF") continue;
        std::vector<uint32_t> map;
        if (fld.size() >= 3) {
            std::istringstream ms(fld[2]);
            std::string h;
            while (ms >> h) map.push_back(static_cast<uint32_t>(std::stoul(h, nullptr, 16)));
        }
        const std::string range = fld[0];
        const size_t dots = range.find("..");
        const uint32_t lo = static_cast<uint32_t>(std::stoul(range, nullptr, 16));
        const uint32_t hi = dots == std::string::npos ? lo : static_cast<uint32_t>(std::stoul(range.substr(dots + 2), nullptr, 16));
        for (uint32_t c = lo; c <= hi; ++c) m[c] = map;
    }
    EXPECT_TRUE(saw_missing);
    EXPECT_GT(m.size(), 5000u);
    return m;
}

// UAX #44: toNFKC_Casefold(X) = NFC(NFKC_CF mapping of each code point of NFD(X)).
std::string ref_cf(const std::string& s) {
    const auto& m = nfkc_cf_file();
    std::string mapped;
    for (uint32_t c : decode(nf(uc::NormForm::kNFD, s))) {
        const auto it = m.find(c);
        if (it == m.end()) mapped += u(c);
        else for (uint32_t x : it->second) mapped += u(x);
    }
    return nf(uc::NormForm::kNFC, mapped);
}

// gc per code point from UnicodeData.txt; word = L*, Nd, Nl, No, Pc.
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

// ---- tokenizer drivers ------------------------------------------------------------------

struct Tok {
    std::string text;
    uint32_t b = 0, e = 0;
    int trunc = 0;
    bool operator==(const Tok& o) const { return text == o.text && b == o.b && e == o.e && trunc == o.trunc; }
};

std::ostream& operator<<(std::ostream& os, const Tok& t) {
    return os << "{" << hex(t.text) << "[" << t.b << "," << t.e << ") t=" << t.trunc << "}";
}

TokenizerOptions v2(uint32_t max = 255) {
    TokenizerOptions o;
    o.max_token_bytes = max;
    return o;
}

// mode 0: as a consumer calls it; 1: general path forced; 2: general path, window chunk.
std::vector<Tok> run(const std::string& s, const TokenizerOptions& o, int mode = 0, uint32_t chunk = 0) {
    TokenCursor c;
    std::memset(&c, 0xA5, sizeof c);   // a dirty cursor: init and bind must set what is read
    token_cursor_init(&c);
    const uint32_t len = static_cast<uint32_t>(s.size());
    const uint32_t cap = static_cast<uint32_t>(token_scratch_bound(o));
    if (mode == 1) tokenize_detail::bind(&c, s.data(), len, o, cap, true);
    if (mode == 2) tokenize_detail::bind(&c, s.data(), len, o, cap, true, chunk);
    std::vector<char> buf(cap + 32, '\x5A');
    std::vector<Tok> out;
    Token t{};
    uint32_t prev = 0;
    for (size_t guard = 0; guard <= 16 * s.size() + 2; ++guard) {
        if (!tokenize_next(&c, s.data(), len, o, &t, buf.data(), cap)) break;
        EXPECT_GE(t.len, 1u);
        EXPECT_LE(t.len, o.max_token_bytes);
        EXPECT_LT(t.src_begin, t.src_end);
        EXPECT_LE(t.src_end, len);
        // Non-decreasing; tokens produced by one unit share its range ("½").
        EXPECT_GE(t.src_begin, prev);
        EXPECT_TRUE(uc::utf8_valid(buf.data(), t.len));
        prev = t.src_begin;
        out.push_back(Tok{std::string(buf.data(), t.len), t.src_begin, t.src_end, t.truncated});
    }
    EXPECT_EQ(tokenize_next(&c, s.data(), len, o, &t, buf.data(), cap), 0u);
    EXPECT_EQ(tokenize_next(&c, s.data(), len, o, &t, buf.data(), cap), 0u);
    for (uint32_t i = 0; i < 32; ++i) EXPECT_EQ(buf[cap + i], '\x5A') << "scratch written past bound";
    return out;
}

std::vector<std::string> texts(const std::vector<Tok>& v) {
    std::vector<std::string> r;
    for (const Tok& t : v) r.push_back(t.text);
    return r;
}

std::vector<std::string> toks(const std::string& s, uint32_t max = 255) {
    const std::vector<Tok> a = run(s, v2(max), 0);
    EXPECT_EQ(a, run(s, v2(max), 1)) << "path choice changed the tokens";
    return texts(a);
}

// ---- reference model of rule 2 (public core entry points only) ---------------------------

struct RefUnit {
    uint32_t src_b, src_e;
    uint64_t m_b, m_e;
};

// The documented unit walk: each unit runs to the next restart point (ASCII,
// an invalid subpart, nfkc_cf_restart) or is cut before the first code point
// that would take it past kTokenCfUnitBytes. *forced = some unit was cut so.
std::vector<RefUnit> ref_units(const std::string& s, std::string* mapped, bool* forced) {
    std::vector<RefUnit> us;
    const uint32_t len = static_cast<uint32_t>(s.size());
    mapped->clear();
    *forced = false;
    for (uint32_t pos = 0; pos < len;) {
        uint32_t i = pos + uc::utf8_decode(s.data(), len, pos).len;
        while (i < len) {
            const uc::Decoded d = uc::utf8_decode(s.data(), len, i);
            if (static_cast<uint8_t>(s[i]) < 0x80 || !d.ok || uc::nfkc_cf_restart(d.cp)) break;
            if (i + d.len - pos > uc::kTokenCfUnitBytes) { *forced = true; break; }
            i += d.len;
        }
        RefUnit r{pos, i, mapped->size(), 0};
        *mapped += cf(s.substr(pos, i - pos));
        r.m_e = mapped->size();
        us.push_back(r);
        pos = i;
    }
    return us;
}

std::vector<Tok> reference(const std::string& s, uint32_t max) {
    std::string m;
    bool forced = false;
    const std::vector<RefUnit> us = ref_units(s, &m, &forced);
    std::vector<uint32_t> bnd(m.size() + 1);
    const uint32_t nb = uc::segment_boundaries(uc::BreakKind::kWord, &kSearchWordTailoringV1, m.data(),
                                               static_cast<uint32_t>(m.size()), bnd.data(),
                                               static_cast<uint32_t>(bnd.size()));
    std::vector<Tok> r;
    uint32_t beg = 0;
    for (uint32_t i = 0; i < nb; ++i) {
        const uint32_t e = bnd[i];
        const std::string seg = m.substr(beg, e - beg);
        bool word = false;
        for (uint32_t c : decode(seg)) word = word || gc_word(c);
        if (word) {
            Tok t;
            for (const RefUnit& x : us) if (x.m_e > beg) { t.b = x.src_b; break; }
            for (const RefUnit& x : us) if (x.m_e >= e) { t.e = x.src_e; break; }
            size_t k = 0;
            for (uint32_t c : decode(seg)) {
                if (k + u(c).size() > max) break;
                k += u(c).size();
            }
            t.text = seg.substr(0, k);
            t.trunc = k < seg.size() ? 1 : 0;
            if (!t.text.empty()) r.push_back(t);
        }
        beg = e;
    }
    return r;
}

// Random text from classes that stress the mapping and the segmenter.
std::string gen(std::mt19937_64& g, size_t n_cp) {
    static const uint32_t kPool[] = {
        'a', 'Z', 'k', '0', '9', '_', ' ', '.', '\'', '-', 0x00AD, 0x200B, 0x200C, 0x200D, 0x2060, 0xFE0F, 0xFE0E,
        0x034F, 0x0301, 0x0300, 0x0308, 0x0327, 0x0345, 0x0344, 0x0340, 0x0105, 0x0104, 0x017C, 0x017B, 0x0142,
        0x0141, 0x00DF, 0x1E9E, 0x0130, 0x0131, 0x03A3, 0x03C2, 0x00C5, 0x212B, 0x2126, 0xFB01, 0xFB00, 0xFF21,
        0xFF41, 0xFF10, 0x00B2, 0x00BD, 0x2474, 0x2460, 0x3300, 0xFDFA, 0x1100, 0x1161, 0x11A8, 0xAC00, 0xD55C,
        0x3131, 0x0E01, 0x0E31, 0x05D0, 0x05B4, 0x0022, 0x0915, 0x094D, 0x093F, 0x1F468, 0x1F469, 0x1F3FB,
        0x1F1F5, 0x1F1F1, 0x4E2D, 0x3042, 0x30A2, 0xFF71, 0xFF9E, 0x1D400, 0x00B5, 0x01C4, 0x01C5, 0x0049, 0x0069,
        0x0307, 0xE0001, 0xE0041, 0x1D173, 0x180B, 0x115F, 0x3164, 0xFFFD};
    std::string s;
    for (size_t i = 0; i < n_cp; ++i) {
        const uint64_t r = g();
        if (r % 23 == 0) { s += static_cast<char>(0x80 + (r >> 8) % 64); continue; }   // stray continuation
        if (r % 29 == 0) {   // any scalar of planes 0-2
            const uint32_t c = static_cast<uint32_t>((r >> 8) % 0x2FFFF);
            s += u(c >= 0xD800 && c <= 0xDFFF ? 0xFFFD : c);
            continue;
        }
        s += u(kPool[(r >> 8) % (sizeof kPool / sizeof kPool[0])]);
    }
    return s;
}

}  // namespace

// ---- nfkc_casefold ----------------------------------------------------------------------

TEST(NfkcCasefold, ConformanceEveryScalar) {
    // Every scalar value against the file, through the UAX #44 definition.
    const auto& m = nfkc_cf_file();
    uint64_t changed = 0, removed = 0;
    for (uint32_t c = 0; c <= uc::kLastCodePoint; ++c) {
        if (c >= 0xD800 && c <= 0xDFFF) continue;
        const std::string s = u(c);
        const std::string got = cf(s);
        const std::string want = ref_cf(s);
        ASSERT_EQ(got, want) << "U+" << std::hex << c;
        changed += got != s ? 1 : 0;
        removed += got.empty() ? 1 : 0;
        // A single code point's result is the file's mapping, up to NFC.
        const auto it = m.find(c);
        if (it != m.end()) {
            std::string fm;
            for (uint32_t x : it->second) fm += u(x);
            ASSERT_EQ(got, nf(uc::NormForm::kNFC, fm)) << "U+" << std::hex << c;
        }
    }
    EXPECT_GT(changed, 5000u);
    EXPECT_GT(removed, 4000u);   // Default_Ignorable_Code_Point and friends
}

TEST(NfkcCasefold, Examples) {
    EXPECT_EQ(cf(u(0xFB01)), "fi");
    EXPECT_EQ(cf(cps({0xFF26, 0xFF4F, 0xFF4F})), "foo");
    EXPECT_EQ(cf(u(0x00B2)), "2");
    EXPECT_EQ(cf("kra" + u(0x00AD) + "dzie" + u(0x017C)), "kradzie" + u(0x017C));
    EXPECT_EQ(cf(u(0x0130)), "i" + u(0x0307));
    EXPECT_EQ(cf("Stra" + u(0x00DF) + "e"), "strasse");
    EXPECT_EQ(cf(u(0x212B)), u(0x00E5));                 // ANGSTROM SIGN -> å
    EXPECT_EQ(cf("e" + u(0x00AD) + u(0x0301)), u(0x00E9));   // removing the soft hyphen lets é compose
    EXPECT_EQ(cf("a" + u(0x0345) + u(0x0301)), u(0x00E1) + u(0x03B9));   // NFD order before mapping U+0345
    EXPECT_EQ(cf(u(0x1100) + u(0x1161) + u(0x11A8)), u(0xAC01));          // Hangul composes
    EXPECT_EQ(cf(cps({0x1F468, 0x200D, 0x1F469})), cps({0x1F468, 0x1F469}));
    EXPECT_EQ(cf(""), "");
}

TEST(NfkcCasefold, RandomStringsMatchDefinition) {
    std::mt19937_64 g(1393);
    const int iters = 20000;
    for (int i = 0; i < iters; ++i) {
        std::string s = gen(g, 1 + g() % 24);
        // The definition is for valid text without a stream-safe CGJ; replace
        // invalid subparts first, and skip runs of > 30 non-starters (none at
        // 24 code points).
        std::string v;
        for (uint32_t c : decode(s)) v += u(c);
        const std::string got = cf(v);
        ASSERT_EQ(got, ref_cf(v)) << hex(v);
        ASSERT_EQ(cf(got), got) << "not idempotent: " << hex(v);
        ASSERT_EQ(cf(s), got) << "invalid subparts are U+FFFD: " << hex(s);
    }
}

TEST(NfkcCasefold, RestartPointsCutSafely) {
    std::mt19937_64 g(0x1393);
    for (int i = 0; i < 20000; ++i) {
        const std::string s = gen(g, 1 + g() % 40);
        const uint32_t len = static_cast<uint32_t>(s.size());
        std::string pieces;
        uint32_t from = 0;
        for (uint32_t pos = 0; pos < len;) {
            const uc::Decoded d = uc::utf8_decode(s.data(), len, pos);
            const bool restart = static_cast<uint8_t>(s[pos]) < 0x80 || !d.ok || uc::nfkc_cf_restart(d.cp);
            if (pos > from && restart) {
                pieces += cf(s.substr(from, pos - from));
                from = pos;
            }
            pos += d.len;
        }
        pieces += cf(s.substr(from));
        ASSERT_EQ(pieces, cf(s)) << hex(s);
    }
    for (uint32_t c : {0x41u, 0x7Au, 0xFFFDu, 0x1100u, 0xAC00u, 0x0105u, 0xFB01u})
        EXPECT_TRUE(uc::nfkc_cf_restart(c)) << std::hex << c;
    for (uint32_t c : {0x0301u, 0x00ADu, 0x200Du, 0x200Cu, 0xFE0Fu, 0x1161u, 0x11A8u, 0x034Fu, 0x0345u})
        EXPECT_FALSE(uc::nfkc_cf_restart(c)) << std::hex << c;
}

TEST(NfkcCasefold, BoundsOverflowAndInvalid) {
    // Worst cases for the bound: U+FDFA (3 -> 33 bytes), long mark runs with
    // removed starters between them (stage B stream-safe), long DI runs.
    std::vector<std::string> v;
    std::string fdfa;
    for (int i = 0; i < 300; ++i) fdfa += u(0xFDFA);
    v.push_back(fdfa);
    std::string marks = "a";
    for (int k = 0; k < 40; ++k) {
        for (int i = 0; i < 29; ++i) marks += u(0x0301);
        marks += u(0x00AD);   // a starter NFKC_CF removes: the runs join in stage B
    }
    v.push_back(marks);
    std::string marks2 = "a";
    for (int i = 0; i < 2000; ++i) marks2 += u(i % 3 == 0 ? 0x0344 : 0x0301);
    v.push_back(marks2);
    std::string di;
    for (int i = 0; i < 2000; ++i) di += u(0xE0041);
    v.push_back(di);
    for (const std::string& s : v) {
        const std::string out = cf(s);   // checks the exact bound with guards and measure == write
        EXPECT_TRUE(uc::utf8_valid(out.data(), static_cast<uint32_t>(out.size())));
        const uint32_t len = static_cast<uint32_t>(s.size());
        if (!out.empty()) {
            const size_t cap = out.size() - 1;
            std::vector<char> b(cap + 8, '\x5A');
            EXPECT_EQ(uc::nfkc_casefold(s.data(), len, b.data(), static_cast<uint32_t>(cap)), uc::kUnicodeOverflow);
            for (size_t i = 0; i < 8; ++i) EXPECT_EQ(b[cap + i], '\x5A') << "written past cap";
        }
    }
    EXPECT_TRUE(cf(di).empty());
    // Stage B inserts a CGJ in the joined run; the output stays canonically ordered and stream-safe.
    EXPECT_NE(cf(marks).find(u(0x034F)), std::string::npos);
    // Invalid UTF-8 policies.
    const std::string bad = "A\x80" "B\xE2\x82";
    EXPECT_EQ(cf(bad), "a" + u(0xFFFD) + "b" + u(0xFFFD));
    EXPECT_EQ(cf(bad, uc::InvalidUtf8::kCopy), "a\x80" "b\xE2\x82");
    EXPECT_EQ(uc::nfkc_casefold(bad.data(), static_cast<uint32_t>(bad.size()), nullptr, 0, uc::InvalidUtf8::kReject),
              uc::kUnicodeInvalid);
}

// ---- word rule 2 tokenizer ------------------------------------------------------------

TEST(TextTokenizeV2, RuleIdentityAndOptions) {
    const TokenizerOptions d;
    EXPECT_EQ(d.word_rule, kWordRuleVersionV2);
    EXPECT_EQ(kWordRuleVersion, 2u);
    EXPECT_STREQ(kWordRuleName, "uax29-16.0.0-nfkccf-v2");
    EXPECT_LE(sizeof(kWordRuleName), 24u);
    EXPECT_TRUE(tokenizer_options_valid(d, token_scratch_bound(d)));
    EXPECT_FALSE(tokenizer_options_valid(d, token_scratch_bound(d) - 1));
    EXPECT_EQ(token_scratch_bound(v2(kBloomWordMaxBytes)), kBloomWordMaxBytes + uc::nfkc_casefold_bound(uc::kTokenCfUnitBytes));
    EXPECT_LE(sizeof(TokenCursor) + token_scratch_bound(v2(kBloomWordMaxBytes)), uc::kTokenStackScratchBytes);
    const uint64_t big = 1u << 30;
    // Rule 2 fixes fold, norm and strip: any other tuple is a different rule.
    for (TokenFold f : {TokenFold::kNone, TokenFold::kSimple}) {
        TokenizerOptions o = d;
        o.fold = f;
        EXPECT_FALSE(tokenizer_options_valid(o, big));
    }
    for (TokenNorm n : {TokenNorm::kNFC, TokenNorm::kNFKC}) {
        TokenizerOptions o = d;
        o.norm = n;
        EXPECT_FALSE(tokenizer_options_valid(o, big));
    }
    TokenizerOptions o = d;
    o.strip_diacritics = 1;
    EXPECT_FALSE(tokenizer_options_valid(o, big));
    for (uint32_t r : {0u, 3u, 0xFFFFFFFFu}) {   // rule 0 is the legacy kernels; 3+ is unknown here
        o = d;
        o.word_rule = r;
        EXPECT_FALSE(tokenizer_options_valid(o, big)) << r;
    }
    o = d;
    o.word_rule = kWordRuleVersionV1;   // rule 1 stays valid and readable
    EXPECT_TRUE(tokenizer_options_valid(o, token_scratch_bound(o)));
    o = d;
    o.max_token_bytes = 0;
    EXPECT_FALSE(tokenizer_options_valid(o, big));
    o.max_token_bytes = uc::kTokenMaxBytesCap + 1;
    EXPECT_FALSE(tokenizer_options_valid(o, big));
}

TEST(TextTokenizeV2, TicketExamples) {
    // Compatibility variants match their plain forms.
    EXPECT_EQ(toks(u(0xFB01) + "nanse"), (std::vector<std::string>{"finanse"}));
    EXPECT_EQ(toks(u(0xFB01) + "nanse"), toks("finanse"));
    EXPECT_EQ(toks(cps({0xFF2B, 0xFF52, 0xFF41, 0xFF44}) + u(0x3000) + cps({0xFF11, 0xFF12})),
              (std::vector<std::string>{"krad", "12"}));
    EXPECT_EQ(toks("x" + u(0x00B2) + "x m" + u(0x00B2)), (std::vector<std::string>{"x2x", "m2"}));
    EXPECT_EQ(toks("x" + u(0x00B2) + "x"), toks("x2x"));
    // Soft hyphen (and other default-ignorables) inside Polish words vanish.
    const std::string kradziez = "kradzie" + u(0x017C);
    EXPECT_EQ(toks("Kra" + u(0x00AD) + "dzie" + u(0x017C) + " mie" + u(0x00AD) + "nia"),
              (std::vector<std::string>{kradziez, "mienia"}));
    EXPECT_EQ(toks("pra" + u(0x00AD) + "wo"), toks("prawo"));
    EXPECT_EQ(toks("pra" + u(0x200B) + "wo"), toks("prawo"));   // ZERO WIDTH SPACE is default-ignorable too
    EXPECT_EQ(toks("pra" + u(0x2060) + "wo"), toks("prawo"));   // WORD JOINER
    EXPECT_EQ(toks("pra" + u(0xFEFF) + "wo"), toks("prawo"));   // ZWNBSP / BOM
    EXPECT_EQ(toks(u(0x0141) + u(0x00F3) + "d" + u(0x017A)), (std::vector<std::string>{u(0x0142) + u(0x00F3) + "d" + u(0x017A)}));
    EXPECT_EQ(toks("Z" + u(0x0307) + u(0x00F3) + u(0x0142) + u(0x0107)), (std::vector<std::string>{u(0x017C) + u(0x00F3) + u(0x0142) + u(0x0107)}));
    // ZWJ emoji: ZWJ is default-ignorable and removed; emoji are not word characters.
    EXPECT_TRUE(toks(cps({0x1F468, 0x200D, 0x1F469, 0x200D, 0x1F467})).empty());
    EXPECT_EQ(toks("ab" + u(0x200D) + "cd"), toks("abcd"));
    EXPECT_EQ(toks("a" + u(0x200C) + "b"), (std::vector<std::string>{"ab"}));
    EXPECT_EQ(toks(u(0x2764) + u(0xFE0F) + " ok"), (std::vector<std::string>{"ok"}));
    // Hangul: conjoining jamo compose to the syllable, which is one token.
    EXPECT_EQ(toks(cps({0x1112, 0x1161, 0x11AB, 0x1100, 0x1173, 0x11AF})), (std::vector<std::string>{cps({0xD55C, 0xAE00})}));
    EXPECT_EQ(toks(cps({0xD55C, 0xAE00})), toks(cps({0x1112, 0x1161, 0x11AB, 0x1100, 0x1173, 0x11AF})));
    EXPECT_EQ(toks(u(0x3131)), (std::vector<std::string>{u(0x1100)}));   // compatibility jamo -> conjoining
    // Turkish İ: full fold (no Turkic tailoring), so İ -> i + U+0307 and ı stays.
    EXPECT_EQ(toks(u(0x0130) + "stanbul"), (std::vector<std::string>{"i" + u(0x0307) + "stanbul"}));
    EXPECT_EQ(toks(u(0x0131) + "s"), (std::vector<std::string>{u(0x0131) + "s"}));
    // Case and sharp s.
    EXPECT_EQ(toks("STRASSE Stra" + u(0x00DF) + "e stra" + u(0x1E9E) + "e"),
              (std::vector<std::string>{"strasse", "strasse", "strasse"}));
    // Fractions and enclosed numbers map before segmentation.
    EXPECT_EQ(toks(u(0x00BD)), (std::vector<std::string>{"1", "2"}));
    EXPECT_EQ(toks(u(0x2474)), (std::vector<std::string>{"1"}));
    // Rule 2 does not strip diacritics.
    EXPECT_NE(toks(kradziez), toks("kradziez"));
}

TEST(TextTokenizeV2, AsciiByteIdenticalToRule1) {
    TokenizerOptions v1 = v2();
    v1.word_rule = kWordRuleVersionV1;
    std::mt19937_64 g(7);
    const char alpha[] = "aZq09_ .:,;'\"-=/\t\nAbC";
    const int iters = 50000;
    for (int i = 0; i < iters; ++i) {
        std::string s;
        const size_t n = g() % 80;
        for (size_t k = 0; k < n; ++k) s += alpha[g() % (sizeof alpha - 1)];
        for (uint32_t max : {1u, 3u, 8u, 255u}) {
            TokenizerOptions a = v2(max), b = v1;
            b.max_token_bytes = max;
            for (int mode : {0, 1}) {
                ASSERT_EQ(run(s, a, mode), run(s, b, mode)) << "\"" << s << "\" max=" << max << " mode=" << mode;
            }
        }
    }
    std::string long_ascii;
    for (int i = 0; i < 3000; ++i) long_ascii += (i % 7 == 0) ? ' ' : static_cast<char>('A' + i % 26);
    TokenizerOptions b = v1;
    EXPECT_EQ(run(long_ascii, v2(), 1), run(long_ascii, b, 1));
    EXPECT_EQ(run(long_ascii, v2(), 2, 1), run(long_ascii, b, 0));
}

TEST(TextTokenizeV2, WordBreakTestOnStableLines) {
    // UCD WordBreakTest.txt lines whose text is NFKC_CF-stable: (a) the word
    // segmenter over the rule-2 mapped text gives exactly the ÷ positions
    // (untailored); (b) on lines that also hold no MidLetter/MidNum/MidNumLet/
    // Single_Quote code point (the search tailoring leaves them alone), the
    // rule-2 tokens are exactly the line's segments that hold a word character.
    std::ifstream f(ucd_path("auxiliary/WordBreakTest.txt"), std::ios::binary);
    ASSERT_TRUE(f.good()) << "missing pinned WordBreakTest.txt";
    std::string line;
    int stable = 0, tokens_checked = 0, total = 0;
    while (std::getline(f, line)) {
        std::istringstream in(line.substr(0, line.find('#')));
        std::string tok, text;
        std::vector<uint32_t> want, cpv;
        while (in >> tok) {
            if (tok == "\xC3\xB7") {
                if (!text.empty()) want.push_back(static_cast<uint32_t>(text.size()));
            } else if (tok != "\xC3\x97") {
                const uint32_t cp = static_cast<uint32_t>(std::stoul(tok, nullptr, 16));
                cpv.push_back(cp);
                text += u(cp);
            }
        }
        if (cpv.empty()) continue;
        ++total;
        if (cf(text) != text) continue;
        ++stable;
        std::vector<uint32_t> got(text.size() + 1);
        const uint32_t n = uc::segment_boundaries(uc::BreakKind::kWord, nullptr, text.data(),
                                                  static_cast<uint32_t>(text.size()), got.data(),
                                                  static_cast<uint32_t>(got.size()));
        got.resize(n);
        ASSERT_EQ(got, want) << line;
        bool tailored = false;
        for (uint32_t c : cpv) {
            const std::string& w = wb_table()[c];
            tailored = tailored || w == "MidLetter" || w == "MidNum" || w == "MidNumLet" || w == "Single_Quote";
        }
        if (tailored) continue;
        std::vector<std::string> expect;
        uint32_t beg = 0;
        for (uint32_t e : want) {
            const std::string seg = text.substr(beg, e - beg);
            bool word = false;
            for (uint32_t c : decode(seg)) word = word || gc_word(c);
            if (word) expect.push_back(seg);
            beg = e;
        }
        ASSERT_EQ(toks(text), expect) << line;
        ++tokens_checked;
    }
    // UCD 16.0.0: 1,826 cases, 1,182 of them NFKC_CF-stable, 351 also untailored.
    EXPECT_GT(total, 1800);
    EXPECT_GT(stable, 900);
    EXPECT_GT(tokens_checked, 300);
    std::printf("WordBreakTest: %d lines, %d NFKC_CF-stable (100%% pass), %d token-checked\n", total, stable,
                tokens_checked);
}

TEST(TextTokenizeV2, RandomTextMatchesReference) {
    std::mt19937_64 g(0xC0FFEE);
    const int iters = 6000;
    for (int i = 0; i < iters; ++i) {
        const std::string s = gen(g, g() % 60);
        const uint32_t max = (g() % 4 == 0) ? 1 + static_cast<uint32_t>(g() % 12) : 255u;
        const std::vector<Tok> want = reference(s, max);
        ASSERT_EQ(run(s, v2(max), 0), want) << hex(s) << " max=" << max;
    }
}

TEST(TextTokenizeV2, ChunkSplitInvariance) {
    // The output does not depend on the window size: tiny windows force every
    // segment that crosses a window to be rebuilt by re-mapping its units.
    std::mt19937_64 g(0xBEEF);
    for (int i = 0; i < 1500; ++i) {
        std::string s = gen(g, g() % 120);
        if (i % 10 == 0) {   // long words and long runs across many windows
            s += " Kradzie" + u(0x017C);
            for (int k = 0; k < 300; ++k) s += u(k % 5 == 0 ? 0x00AD : 0x0301);
            s += "x" + std::string(700, 'y') + u(0xFB01) + " end";
        }
        const uint32_t max = (i % 3 == 0) ? 64u : 255u;
        const std::vector<Tok> base = run(s, v2(max), 1);
        for (uint32_t chunk : {1u, 2u, 3u, 5u, 17u, 64u, 255u, 256u})
            ASSERT_EQ(run(s, v2(max), 2, chunk), base) << hex(s) << " chunk=" << chunk;
        if (i < 300) ASSERT_EQ(base, reference(s, max)) << hex(s);
    }
}

TEST(TextTokenizeV2, ForcedUnitCutsAndLongRuns) {
    // More than kTokenCfUnitBytes of non-restart code points: units are cut,
    // the result is deterministic, chunk-invariant and as the reference says.
    std::vector<std::string> v;
    std::string a = "a";
    for (int i = 0; i < 400; ++i) a += u(0x0301);
    v.push_back(a + " b");
    std::string z = "x";
    for (int i = 0; i < 300; ++i) z += u(0x00AD);
    v.push_back(z + "y z");
    std::string w = "q";
    for (int i = 0; i < 100; ++i) w += u(0xE0041) + u(0x0301);
    v.push_back(w + "q");
    for (const std::string& s : v) {
        std::string m;
        bool forced = false;
        ref_units(s, &m, &forced);
        EXPECT_TRUE(forced);
        const std::vector<Tok> base = run(s, v2(), 0);
        EXPECT_EQ(base, reference(s, 255)) << hex(s);
        for (uint32_t chunk : {1u, 7u, 256u}) EXPECT_EQ(run(s, v2(), 2, chunk), base);
    }
    // 300 soft hyphens inside a word: still one token (the hyphens map to nothing).
    EXPECT_EQ(toks(z + "y z"), (std::vector<std::string>{"xy", "z"}));
}

TEST(TextTokenizeV2, SourceRangesAndTruncation) {
    // src ranges cover the units that produce the token.
    const std::string s = "  " + u(0xFB01) + "x " + u(0x00AD) + "ab" + u(0x00AD) + " " + u(0x00BD);
    const std::vector<Tok> t = run(s, v2(), 0);
    ASSERT_EQ(texts(t), (std::vector<std::string>{"fix", "ab", "1", "2"}));
    EXPECT_EQ(t[0].b, 2u);
    EXPECT_EQ(t[0].e, 2u + 3u + 1u);
    // The soft hyphen before "ab" belongs to the space's unit (it is not a
    // restart point); the one after it to "b"'s unit, so it is in the range.
    EXPECT_EQ(s.substr(t[1].b, t[1].e - t[1].b), "ab" + u(0x00AD));
    const uint32_t half = static_cast<uint32_t>(s.size() - 2);
    EXPECT_EQ(t[2].b, half);   // both halves of "½" come from its one unit
    EXPECT_EQ(t[3].b, half);
    EXPECT_EQ(t[3].e, static_cast<uint32_t>(s.size()));
    // Truncation at a code-point boundary of the mapped text.
    const std::vector<Tok> tr = run(u(0x3300), v2(8), 0);   // SQUARE APAATO -> 4 katakana, 12 bytes
    ASSERT_EQ(tr.size(), 1u);
    EXPECT_EQ(tr[0].trunc, 1);
    EXPECT_EQ(tr[0].text, cps({0x30A2, 0x30D1}));
    const std::vector<Tok> tr2 = run("ab" + u(0x0105), v2(3), 0);
    ASSERT_EQ(tr2.size(), 1u);
    EXPECT_EQ(tr2[0].text, "ab");
    EXPECT_EQ(tr2[0].trunc, 1);
    EXPECT_TRUE(run(u(0x0105), v2(1), 0).empty());   // first code point wider than max: dropped
    std::string longw = "x";
    for (int i = 0; i < 5000; ++i) longw += u(0x0105);
    const std::vector<Tok> lw = run(longw + " k", v2(64), 2, 1);
    ASSERT_EQ(lw.size(), 2u);
    EXPECT_EQ(lw[0].text.size(), 63u);
    EXPECT_EQ(lw[0].e, static_cast<uint32_t>(longw.size()));
    EXPECT_EQ(lw, run(longw + " k", v2(64), 0));
}

TEST(TextTokenizeV2, InvalidUtf8AndEdges) {
    EXPECT_TRUE(toks("").empty());
    EXPECT_TRUE(toks(u(0x00AD) + u(0x200D) + u(0xFE0F)).empty());   // maps to nothing at all
    EXPECT_TRUE(toks(" .,;:!? " + u(0x3000)).empty());
    const std::string bad = "Ab\x80" "cd \xE2\x82 x";
    const std::vector<Tok> t = run(bad, v2(), 0);
    EXPECT_EQ(texts(t), (std::vector<std::string>{"ab", "cd", "x"}));
    EXPECT_EQ(t, reference(bad, 255));
}

TEST(TextTokenizeV2, DirtyCursorAndReuse) {
    const std::string s = std::string(300, 'q') + " Kra" + u(0x00AD) + "dzie" + u(0x017C) + " " + u(0x65E5);
    for (int k = 0; k < 3; ++k) EXPECT_EQ(texts(run(s, v2(), k == 2 ? 2 : k, 9)),
                                          (std::vector<std::string>{std::string(255, 'q'), "kradzie" + u(0x017C), u(0x65E5)}));
}

TEST(TextTokenizeV2DeathTest, InvalidRuleTupleRefused) {
    TokenizerOptions o = v2();
    o.norm = TokenNorm::kNFKC;   // a rule-1 option under rule 2
    std::vector<char> buf(1u << 20);
    TokenCursor c;
    token_cursor_init(&c);
    Token t{};
    EXPECT_DEBUG_DEATH(tokenize_next(&c, "Ab", 2, o, &t, buf.data(), static_cast<uint32_t>(buf.size())), "");
#ifdef NDEBUG
    EXPECT_EQ(tokenize_next(&c, "Ab", 2, o, &t, buf.data(), static_cast<uint32_t>(buf.size())), 0u);
#endif
}
