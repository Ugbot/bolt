// test_bolt_unicode_fuzz.cpp — seeded, iteration-bounded fuzz of every
// bolt::unicode entry point (G2CHK-1363; contract §12).
//
// Drives the property checks in tests/fuzz/unicode_fuzz_checks.h (shared with
// the libFuzzer targets tests/fuzz/fuzz_unicode_*.cpp) with adversarial UTF-8
// from tests/fuzz/unicode_fuzz_gen.h, plus fixed long inputs (20k-mark runs,
// long ZWJ chains, RI runs, SB8 / WB6 lookahead over many chunks).
//
// Deterministic: BOLT_UNICODE_FUZZ_SEED (default 1363) and
// BOLT_UNICODE_FUZZ_ITERS (0 or unset = the per-test defaults; a number
// replaces every per-test count). The defaults fit the contract's 30 s budget
// in the CI sanitizer build (Debug at -O1, ASan + UBSan): 7-11 s measured on
// Apple M-series, 2026-12-08. A plain -O0 ASan build is about 5x slower
// (~44 s), so do not judge the budget there. A failure prints the seed, the
// iteration, the knob and the input bytes in hex; rerun with the same seed to
// replay.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "fuzz/unicode_fuzz_checks.h"
#include "fuzz/unicode_fuzz_gen.h"

namespace {

using namespace bolt_ufz;

uint64_t env_u64(const char* n, uint64_t d) {
    const char* v = std::getenv(n);
    return (v == nullptr || v[0] == '\0') ? d : std::strtoull(v, nullptr, 10);
}

uint64_t seed() { return env_u64("BOLT_UNICODE_FUZZ_SEED", 1363); }
uint64_t iters(uint64_t d) {
    const uint64_t n = env_u64("BOLT_UNICODE_FUZZ_ITERS", 0);
    return n == 0 ? d : n;
}

std::string hex(const std::string& s) {
    static const char* d = "0123456789ABCDEF";
    std::string o;
    for (size_t i = 0; i < s.size() && i < 2048; ++i) {
        const auto c = static_cast<unsigned char>(s[i]);
        o.push_back(d[c >> 4]);
        o.push_back(d[c & 15]);
        o.push_back(' ');
    }
    if (s.size() > 2048) o += "...";
    return o;
}

template <typename F>
void fuzz(const char* what, uint64_t salt, uint64_t n, uint32_t max_bytes, F check) {
    Rng r{seed() ^ salt};
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t knob = r.next();
        const std::string s = gen_input(&r, max_bytes);
        const std::string err = check(s, knob, &r);
        if (!err.empty()) {
            ADD_FAILURE() << what << " seed=" << seed() << " iter=" << i << " knob=" << knob << "\n  " << err
                          << "\n  input (" << s.size() << " B): " << hex(s);
            return;
        }
    }
}

TEST(UnicodeFuzz, Utf8) {
    fuzz("utf8", 0x11, iters(40000), 256, [](const std::string& s, uint64_t, Rng*) { return check_utf8(s); });
}

TEST(UnicodeFuzz, Segment) {
    fuzz("segment", 0x22, iters(3000), 512,
         [](const std::string& s, uint64_t k, Rng*) { return check_segment(s, k); });
}

TEST(UnicodeFuzz, Normalize) {
    fuzz("normalize", 0x33, iters(3000), 512,
         [](const std::string& s, uint64_t k, Rng*) { return check_normalize(s, k); });
}

TEST(UnicodeFuzz, Case) {
    fuzz("case", 0x44, iters(3000), 512,
         [](const std::string& s, uint64_t, Rng* r) { return check_case(s, gen_other(r, s)); });
}

TEST(UnicodeFuzz, Tokenize) {
    fuzz("tokenize", 0x55, iters(3000), 1024,
         [](const std::string& s, uint64_t k, Rng*) { return check_tokenize(s, k); });
}

TEST(UnicodeFuzz, Kernels) {
    fuzz("kernels", 0x77, iters(3000), 512, [](const std::string& s, uint64_t, Rng*) { return check_kernels(s); });
}

// Every scalar value, not sampled: the helpers are O(1) each.
TEST(UnicodeFuzz, PerCodePointHelpers) {
    const std::string err = check_codepoints(0, ::bolt::unicode::kLastCodePoint);
    EXPECT_TRUE(err.empty()) << err;
}

// Fixed long inputs: lookahead and runs spanning many kTokenizeChunkBytes chunks.
std::vector<std::string> long_inputs() {
    std::vector<std::string> v;
    std::string s = "a";
    put_rep(&s, 0x0301, 20000);
    v.push_back(s);   // 20k-mark combining run
    s = "x";
    put_rep(&s, 0x0344, 5000);
    v.push_back(s);   // U+0344 run (2 NFKD non-starters each)
    s = "\xCE\xA3";
    put_rep(&s, 0x0345, 3000);
    v.push_back(s);   // ypogegrammeni: ccc 240, folds to a starter
    s.clear();
    for (int i = 0; i < 3000; ++i) {
        put_cp(&s, 0x1F468);
        put_cp(&s, 0x200D);
    }
    v.push_back(s);   // 3000-link ZWJ chain
    s.clear();
    put_rep(&s, 0x1F1F5, 4001);
    v.push_back(s);   // odd RI run
    s = "etc. ))  ";
    put_rep(&s, 0x0308, 5000);
    s += "lower";
    v.push_back(s);   // SB8
    s = "a:";
    put_rep(&s, 0x0308, 5000);
    s += "b 3.";
    put_rep(&s, 0x00AD, 5000);
    s += "4";
    v.push_back(s);   // WB6/7, WB11/12
    s.clear();
    for (int i = 0; i < 4000; ++i) s.push_back(static_cast<char>(0x80 + (i % 0x80)));
    v.push_back(s);   // all continuation bytes
    s.clear();
    for (int i = 0; i < 2000; ++i) put_cp(&s, 0xFDFA);
    v.push_back(s);   // 18-cp compatibility decompositions
    s.clear();
    for (int i = 0; i < 6000; ++i) s += (i % 7 == 0) ? "_" : "Ab9";
    v.push_back(s);   // one long ASCII word
    return v;
}

TEST(UnicodeFuzz, LongInputs) {
    uint64_t knob = seed();
    int idx = 0;
    for (const std::string& s : long_inputs()) {
        knob = knob * 6364136223846793005ull + 1442695040888963407ull;
        const std::string err = check_all(s, s, knob);
        EXPECT_TRUE(err.empty()) << "long input " << idx << ": " << err << "\n  head: " << hex(s.substr(0, 64));
        ++idx;
    }
}

// Longer generated inputs: fewer of them, every check.
TEST(UnicodeFuzz, AllChecksLongGenerated) {
    fuzz("all", 0x66, iters(80), 8192,
         [](const std::string& s, uint64_t k, Rng* r) { return check_all(s, gen_other(r, s), k); });
}

}  // namespace
