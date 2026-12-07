// test_bolt_unicode_cpython_oracle.cpp — Python str kernels against a real
// CPython (G2CHK-1370).
//
// tests/oracle/cpython-3.14-unicode-16.0.0-str.tsv is CPython 3.14's own
// str.upper / str.lower / str.isspace over every scalar value, plus lower()'s
// Final_Sigma choice in the contexts 'A'+X+'Σ', 'A'+'Σ'+X and X+'A'+'Σ' for
// every scalar X (tools/gen_unicode_cpython_oracle.py, run by hand with
// python3.14 -I). test_bolt_pystr checks the kernels against the core they
// read; this test checks them against the interpreter they imitate, so a
// drift in either the core or the kernels' rules shows up here. There is no
// expected-diff list: CPython 3.14 uses Unicode 16.0.0, the core's version,
// and every answer must match.
// Test code may use std::string / std::vector / std::ifstream (contract §0).

#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>
#include <map>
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

constexpr uint32_t kSigma = 0x03A3, kSmall = 0x03C3, kFinal = 0x03C2;

std::string enc(uint32_t cp) {
    char b[4];
    const uint32_t n = uc::utf8_encode(cp, b);
    return std::string(b, n);
}

std::vector<uint32_t> parse_seq(const std::string& s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string x;
    while (ss >> x) out.push_back(static_cast<uint32_t>(std::stoul(x, nullptr, 16)));
    return out;
}

std::string enc(const std::vector<uint32_t>& cps) {
    std::string s;
    for (uint32_t cp : cps) s += enc(cp);
    return s;
}

struct SigmaRun {
    uint32_t lo, hi;
    std::set<uint32_t> positions;
};

struct Oracle {
    std::string header;
    std::map<uint32_t, std::pair<std::vector<uint32_t>, std::vector<uint32_t>>> cases;
    std::set<uint32_t> spaces;
    std::map<std::string, std::vector<SigmaRun>> sigma;
};

const Oracle& oracle() {
    static const Oracle o = [] {
        Oracle r;
        const std::string path = std::string(BOLT_ORACLE_DIR) + "/cpython-3.14-unicode-16.0.0-str.tsv";
        std::ifstream in(path);
        EXPECT_TRUE(in.good()) << "missing " << path;
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            if (line[0] == '#') { r.header += line + "\n"; continue; }
            std::vector<std::string> f;
            std::stringstream ss(line);
            std::string x;
            while (std::getline(ss, x, '\t')) f.push_back(x);
            if (f[0] == "case" && f.size() == 4) {
                r.cases[static_cast<uint32_t>(std::stoul(f[1], nullptr, 16))] = {parse_seq(f[2]), parse_seq(f[3])};
            } else if (f[0] == "space" && f.size() == 2) {
                r.spaces.insert(static_cast<uint32_t>(std::stoul(f[1], nullptr, 16)));
            } else if (f[0] == "sigma" && f.size() == 5) {
                SigmaRun run{static_cast<uint32_t>(std::stoul(f[2], nullptr, 16)),
                             static_cast<uint32_t>(std::stoul(f[3], nullptr, 16)), {}};
                std::stringstream ps(f[4]);
                while (std::getline(ps, x, ',')) run.positions.insert(static_cast<uint32_t>(std::stoul(x)));
                r.sigma[f[1]].push_back(run);
            } else {
                ADD_FAILURE() << "bad oracle row: " << line;
            }
        }
        return r;
    }();
    return o;
}

std::string py_case(const std::string& s, bool upper) {
    const uint32_t len = static_cast<uint32_t>(s.size());
    std::string out(u8::utf8_pycase_bound(len) + 1u, '\0');
    out.resize(u8::utf8_case_map_python(s.data(), len, upper, out.data()));
    return out;
}

std::vector<uint32_t> oracle_map(uint32_t cp, bool upper) {
    const auto it = oracle().cases.find(cp);
    if (it == oracle().cases.end()) return {cp};
    return upper ? it->second.first : it->second.second;
}

TEST(CPythonOracle, HeaderNamesTheCoreVersion) {
    const std::string want = std::string("(unicodedata ") + uc::kUnicodeVersion + ")";
    EXPECT_NE(oracle().header.find(want), std::string::npos) << oracle().header;
    EXPECT_GT(oracle().cases.size(), 2800u);
    EXPECT_EQ(oracle().sigma.size(), 3u);
}

TEST(CPythonOracle, UpperLowerEveryScalar) {
    uint32_t checked = 0;
    for (uint32_t cp = 0; cp <= uc::kLastCodePoint; ++cp) {
        if (cp >= 0xD800 && cp <= 0xDFFF) continue;
        const std::string s = enc(cp);
        ASSERT_EQ(py_case(s, true), enc(oracle_map(cp, true))) << std::hex << "upper U+" << cp;
        ASSERT_EQ(py_case(s, false), enc(oracle_map(cp, false))) << std::hex << "lower U+" << cp;
        ++checked;
    }
    EXPECT_EQ(checked, 0x110000u - 0x800u);
}

TEST(CPythonOracle, IsspaceEveryCodePoint) {
    ASSERT_EQ(oracle().spaces.size(), uc::kPySpaceCount);
    for (uint32_t cp = 0; cp <= uc::kLastCodePoint; ++cp) {
        ASSERT_EQ(u8::py_isspace(cp), oracle().spaces.count(cp) == 1) << std::hex << "U+" << cp;
    }
}

// lower() of a 3-code-point input: every code point maps by its own case row,
// except that U+03A3 maps to U+03C2 at the oracle's final positions and to
// U+03C3 elsewhere.
std::string expected_lower(const uint32_t (&in)[3], const std::set<uint32_t>& final_pos) {
    std::string out;
    for (uint32_t i = 0; i < 3; ++i) {
        if (in[i] == kSigma) out += enc(final_pos.count(i) ? kFinal : kSmall);
        else out += enc(oracle_map(in[i], false));
    }
    return out;
}

TEST(CPythonOracle, FinalSigmaEveryScalarInThreeContexts) {
    const std::set<uint32_t> none;
    const struct { const char* name; uint32_t slot; } ctxs[] = {{"AXS", 1}, {"ASX", 2}, {"XAS", 0}};
    uint32_t finals = 0;
    for (const auto& c : ctxs) {
        const auto found = oracle().sigma.find(c.name);
        ASSERT_NE(found, oracle().sigma.end()) << c.name;
        const std::vector<SigmaRun>& runs = found->second;
        size_t r = 0;
        for (uint32_t x = 0; x <= uc::kLastCodePoint; ++x) {
            if (x >= 0xD800 && x <= 0xDFFF) continue;
            while (r < runs.size() && runs[r].hi < x) ++r;
            const bool in_run = r < runs.size() && runs[r].lo <= x;
            const std::set<uint32_t>& pos = in_run ? runs[r].positions : none;
            uint32_t in[3];
            if (c.slot == 0) { in[0] = x; in[1] = 'A'; in[2] = kSigma; }
            else if (c.slot == 1) { in[0] = 'A'; in[1] = x; in[2] = kSigma; }
            else { in[0] = 'A'; in[1] = kSigma; in[2] = x; }
            const std::string s = enc(in[0]) + enc(in[1]) + enc(in[2]);
            ASSERT_EQ(py_case(s, false), expected_lower(in, pos)) << c.name << std::hex << " X=U+" << x;
            finals += pos.empty() ? 0u : 1u;
        }
    }
    EXPECT_GT(finals, 1000000u);   // 'A'+'Σ'+X is final for most X
}

}  // namespace
