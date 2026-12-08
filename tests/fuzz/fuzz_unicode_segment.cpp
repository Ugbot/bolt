// fuzz_unicode_segment.cpp — libFuzzer target (G2CHK-1363): UAX #29 grapheme/word/sentence segmentation (streaming and whole-buffer), grapheme_next/count, UTF-8 decode.
//
// Built only with -DBOLT_BUILD_FUZZERS=ON on Clang (tests/CMakeLists.txt).
// The first 8 bytes are the knob (chunk partitions / option choices), the
// rest is the text. The properties are those of unicode_fuzz_checks.h, which
// the seeded GTest test_bolt_unicode_fuzz also runs; a failure prints the
// property and aborts so libFuzzer saves the reproducer.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "unicode_fuzz_checks.h"


extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    using namespace bolt_ufz;
    if (size > (1u << 16)) return 0;   // nf_bound / case_bound harness caps; long inputs are the GTest's job
    uint64_t knob = 0;
    const size_t k = size < 8 ? size : 8;
    if (k) std::memcpy(&knob, data, k);
    const std::string s(reinterpret_cast<const char*>(data) + k, size - k);
    const std::string err = check_utf8(s).empty() ? check_segment(s, knob) : check_utf8(s);
    if (!err.empty()) {
        std::fprintf(stderr, "fuzz_unicode_segment: %s\n", err.c_str());
        std::abort();
    }
    return 0;
}
