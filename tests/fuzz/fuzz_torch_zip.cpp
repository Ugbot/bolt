// fuzz_torch_zip.cpp — libFuzzer target (MAXX-102): the restricted pickle
// reader, the STORED zip reader and the .boltw reader on arbitrary bytes.
//
// The first byte picks the reader (torch_zip_fuzz_checks.h, check_any); the
// rest is the input. Built only with -DBOLT_BUILD_FUZZERS=ON on Clang.

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "torch_zip_fuzz_checks.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size == 0) return 0;
    const char* bad = torch_fuzz::check_any(data[0], data + 1, size - 1);
    if (bad != nullptr) {
        std::fprintf(stderr, "fuzz_torch_zip: %s\n", bad);
        std::abort();
    }
    return 0;
}
