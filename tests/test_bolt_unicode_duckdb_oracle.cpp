// test_bolt_unicode_duckdb_oracle.cpp — bolt's kernel case mapping against
// DuckDB 1.5.5 as a differential test oracle (G2CHK-1362; contract §9, §12).
//
// Gestalt2 never runs DuckDB. Bolt's case mapping is the UCD 16.0.0 core;
// DuckDB 1.5.5's upper()/lower() survive only as checked-in test data
// (tests/oracle/duckdb-1.5.5-case.tsv, dumped by hand with
// tools/gen_unicode_duckdb_oracle.py). This test recomputes, for every
// Unicode scalar value, where the kernels (utf8_case_map / utf8_cp_upper /
// utf8_cp_lower) disagree with DuckDB, and requires that set to equal the
// reviewed tests/oracle/duckdb-1.5.5-case-expected-diff.tsv exactly. A new
// difference, or a reviewed one that disappears, fails the test. A missing
// data file fails it too.
//
// It also pins the kernel forwards to the core: utf8_cp_upper/lower equal the
// core simple mappings for all code points, and utf8_cp_has_special_casing is
// the core has_special_casing set, whose difference from the retired 94-entry
// DuckDB/Python kSpecialCasing list is spelled out below.
//
// Test code may use std::string / std::vector / std::ifstream (contract §0).

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "bolt/kernels/bolt_utf8_cp.h"
#include "bolt/unicode/bolt_unicode.h"

namespace {

namespace u8 = bolt::kernels::utf8;
namespace uc = bolt::unicode;

constexpr uint32_t kN = 0x110000;

bool is_surrogate(uint32_t cp) { return cp >= 0xD800 && cp <= 0xDFFF; }

std::string hex(uint32_t cp) {
    char b[16];
    std::snprintf(b, sizeof b, "%04X", cp);
    return b;
}

// UTF-8 string -> "XXXX YYYY" (space-separated hex scalar values).
std::string hex_seq(const std::string& s) {
    std::string out;
    for (uint32_t i = 0; i < s.size();) {
        uint32_t cp = 0;
        const uint32_t n = u8::utf8_cp_decode(s.data(), static_cast<uint32_t>(s.size()), i, &cp);
        EXPECT_NE(cp, u8::kUtf8Invalid);
        if (!out.empty()) out += ' ';
        out += hex(cp);
        i += n;
    }
    return out;
}

std::string encode(uint32_t cp) {
    char b[4];
    const uint32_t n = u8::utf8_cp_encode(cp, b);
    return std::string(b, n);
}

std::string kernel_map(uint32_t cp, bool upper) {
    const std::string in = encode(cp);
    std::string out(u8::utf8_case_map_bound(static_cast<uint32_t>(in.size())), '\0');
    const uint32_t n = u8::utf8_case_map(in.data(), static_cast<uint32_t>(in.size()), upper, out.data());
    out.resize(n);
    return out;
}

std::vector<std::string> split_tab(const std::string& line) {
    std::vector<std::string> f;
    std::stringstream ss(line);
    std::string x;
    while (std::getline(ss, x, '\t')) f.push_back(x);
    return f;
}

std::vector<std::vector<std::string>> read_tsv(const std::string& name, size_t fields) {
    const std::string path = std::string(BOLT_ORACLE_DIR) + "/" + name;
    std::ifstream in(path);
    EXPECT_TRUE(in.good()) << "missing oracle file " << path;
    std::vector<std::vector<std::string>> rows;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        auto f = split_tab(line);
        EXPECT_EQ(f.size(), fields) << path << ": " << line;
        if (f.size() == fields) rows.push_back(f);
    }
    return rows;
}

TEST(BoltUnicodeDuckdbOracle, KernelDiffEqualsReviewedList) {
    const auto oracle = read_tsv("duckdb-1.5.5-case.tsv", 3);
    ASSERT_GT(oracle.size(), 2000u);
    std::map<uint32_t, std::pair<std::string, std::string>> duck;
    for (const auto& r : oracle) duck[static_cast<uint32_t>(std::stoul(r[0], nullptr, 16))] = {r[1], r[2]};

    std::set<std::string> got;
    uint32_t scalars = 0;
    for (uint32_t cp = 0; cp < kN; ++cp) {
        if (is_surrogate(cp)) continue;
        ++scalars;
        const auto it = duck.find(cp);
        const std::string me = hex(cp);
        const std::string d_up = it == duck.end() ? me : it->second.first;
        const std::string d_lo = it == duck.end() ? me : it->second.second;
        const std::string b_up = hex_seq(kernel_map(cp, true));
        const std::string b_lo = hex_seq(kernel_map(cp, false));
        if (d_up != b_up) got.insert(me + "\tupper\t" + d_up + "\t" + b_up);
        if (d_lo != b_lo) got.insert(me + "\tlower\t" + d_lo + "\t" + b_lo);
    }
    EXPECT_EQ(scalars, 0x110000u - 0x800u);

    std::set<std::string> want;
    for (const auto& r : read_tsv("duckdb-1.5.5-case-expected-diff.tsv", 4)) {
        want.insert(r[0] + "\t" + r[1] + "\t" + r[2] + "\t" + r[3]);
    }
    ASSERT_FALSE(want.empty());
    for (const auto& s : got) EXPECT_TRUE(want.count(s)) << "new difference from DuckDB 1.5.5: " << s;
    for (const auto& s : want) EXPECT_TRUE(got.count(s)) << "reviewed difference no longer occurs: " << s;
}

// The kernels are thin forwards: same answer as the core for every code point.
TEST(BoltUnicodeDuckdbOracle, KernelCaseForwardsToCore) {
    for (uint32_t cp = 0; cp < kN; ++cp) {
        ASSERT_EQ(u8::utf8_cp_upper(cp), uc::simple_upper(cp)) << hex(cp);
        ASSERT_EQ(u8::utf8_cp_lower(cp), uc::simple_lower(cp)) << hex(cp);
        ASSERT_EQ(u8::utf8_cp_has_special_casing(cp), uc::has_special_casing(cp)) << hex(cp);
    }
    EXPECT_EQ(u8::utf8_cp_upper(0x110000u), 0x110000u);
    EXPECT_EQ(u8::utf8_cp_lower(0xFFFFFFFFu), 0xFFFFFFFFu);
    EXPECT_FALSE(u8::utf8_cp_has_special_casing(0x110000u));
}

// has_special_casing = full upper or full lower differs from simple, or U+03A3.
TEST(BoltUnicodeDuckdbOracle, HasSpecialCasingDefinition) {
    uint32_t count = 0;
    for (uint32_t cp = 0; cp < kN; ++cp) {
        uint32_t up[uc::kCaseFullCp], lo[uc::kCaseFullCp];
        const uint32_t nu = uc::full_upper(cp, up);
        const uint32_t nl = uc::full_lower(cp, lo);
        const bool want = !(nu == 1 && up[0] == uc::simple_upper(cp)) ||
                          !(nl == 1 && lo[0] == uc::simple_lower(cp)) || cp == 0x03A3u;
        ASSERT_EQ(uc::has_special_casing(cp), want) << hex(cp);
        count += want ? 1u : 0u;
    }
    EXPECT_EQ(count, uc::kSpecialCasingCount);
    EXPECT_EQ(count, 104u);
}

// The retired kSpecialCasing (94 entries, DuckDB dense ranges vs Python full mapping)
// against the core set: +12 (Latin and Armenian ligatures U+FB00..FB06, U+FB13..FB17,
// outside the old dense ranges), -2 (U+019B, U+0264: Unicode 16 gave them simple
// upper-case mappings U+A7DC and U+A7CB, so they are no longer special).
TEST(BoltUnicodeDuckdbOracle, SpecialCasingDiffAgainstRetiredList) {
    for (uint32_t cp : {0xFB00u, 0xFB01u, 0xFB02u, 0xFB03u, 0xFB04u, 0xFB05u, 0xFB06u,
                        0xFB13u, 0xFB14u, 0xFB15u, 0xFB16u, 0xFB17u}) {
        EXPECT_TRUE(u8::utf8_cp_has_special_casing(cp)) << hex(cp);
    }
    EXPECT_FALSE(u8::utf8_cp_has_special_casing(0x019Bu));
    EXPECT_FALSE(u8::utf8_cp_has_special_casing(0x0264u));
    for (uint32_t cp : {0x00DFu, 0x0130u, 0x0149u, 0x01F0u, 0x0390u, 0x03A3u, 0x03B0u, 0x0587u,
                        0x1E96u, 0x1F50u, 0x1F80u, 0x1FFCu}) {
        EXPECT_TRUE(u8::utf8_cp_has_special_casing(cp)) << hex(cp);
    }
    EXPECT_FALSE(u8::utf8_cp_has_special_casing('A'));
    EXPECT_FALSE(u8::utf8_cp_has_special_casing(0x03C3u));
}

}  // namespace
