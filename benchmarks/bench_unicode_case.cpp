// bench_unicode_case.cpp — bolt::unicode case mapping / folding throughput (G2CHK-1361).
//
// 1 thread. MB/s of input for an ASCII buffer and a mixed-script buffer
// (Latin-1, Polish, Greek with sigmas, Cyrillic, CJK, Deseret), including
// to_title (D139) and caseless_equal_nf (D145/D146). The ASCII rows
// put to_upper / to_lower beside today's kernels::utf8::utf8_case_map (the
// regression reference, contract §12). Output goes to a case_bound buffer.
// The pycase rows time Python str.upper / str.lower (utf8_case_map_python,
// G2CHK-1370) on the same buffers, so changes to the core's case lookup show
// up for the Python path too.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "bolt/kernels/bolt_text_fn.h"
#include "bolt/kernels/bolt_utf8_cp.h"
#include "bolt/kernels/bolt_utf8_pycase.h"
#include "bolt/unicode/bolt_unicode.h"

namespace {

using namespace bolt::unicode;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kBufBytes = 1u << 20;
constexpr uint32_t kReps = 64;

char g_ascii[kBufBytes];
char g_mixed[kBufBytes];
char g_out[kBufBytes * kCaseExpansion];
char g_upper[kBufBytes * kCaseExpansion];
char g_ascii_lower[kBufBytes];
char g_py[kBufBytes * 6u];   // utf8_pycase_bound(kBufBytes)
char g_polish[kBufBytes];
char g_polish_upper[kBufBytes * kCaseExpansion];
uint32_t g_bounds[kBufBytes + 1];

template <typename F>
void run_bytes(const char* name, const char* buf, uint32_t len, F f) {
    uint64_t sink = 0;
    const char* volatile vbuf = buf;   // re-read each pass, so the call is not hoisted
    const Clock::time_point t0 = Clock::now();
    for (uint32_t r = 0; r < kReps; ++r) sink += static_cast<uint64_t>(f(vbuf, len));
    const double s = std::chrono::duration<double>(Clock::now() - t0).count();
    std::printf("%-44s %8.1f MB/s  (sink %llu)\n", name, double(len) * kReps / s / 1e6,
                static_cast<unsigned long long>(sink & 0xFF));
}

uint32_t fill_mixed(char* dst, uint32_t cap) {
    static const char* const kWords[] = {"Straße ", "Kradzież ", "ŁÓDŹ ", "ΌΣΟΣ ΣΑΣ ", "Москва ", "東京 ",
                                         "\xF0\x90\x90\x80\xF0\x90\x90\xA8 ", "Hello, World! "};
    uint32_t n = 0;
    for (uint32_t i = 0; n < cap; ++i) {
        const char* w = kWords[i % (sizeof kWords / sizeof kWords[0])];
        const uint32_t k = static_cast<uint32_t>(strlen(w));
        if (n + k > cap) break;
        memcpy(dst + n, w, k);
        n += k;
    }
    return n;
}

// Mostly ASCII with Polish diacritics (precomposed, so D145/D146 decompose them).
uint32_t fill_polish(char* dst, uint32_t cap) {
    static const char kText[] = "Zażółć gęślą jaźń. Kradzież w Łodzi, sąd orzekł karę grzywny. ";
    const uint32_t k = static_cast<uint32_t>(sizeof kText - 1);
    uint32_t n = 0;
    for (; n + k <= cap; n += k) memcpy(dst + n, kText, k);   // bounded: cap / k
    return n;
}

}  // namespace

int main() {
    for (uint32_t i = 0; i < kBufBytes; ++i) g_ascii[i] = static_cast<char>("The quick brown FOX, 123_"[i % 25]);
    const uint32_t mixed = fill_mixed(g_mixed, kBufBytes);
    constexpr uint32_t kOut = kBufBytes * kCaseExpansion;
    std::printf("bench_unicode_case (Unicode %s), %u-byte buffers, 1 thread\n", kUnicodeVersion, kBufBytes);

    run_bytes("ascii  kernels::utf8_case_map upper", g_ascii, kBufBytes, [](const char* s, uint32_t n) {
        return bolt::kernels::utf8::utf8_case_map(s, n, true, g_out);
    });
    run_bytes("ascii  unicode::to_upper full", g_ascii, kBufBytes,
              [](const char* s, uint32_t n) { return to_upper(s, n, g_out, kOut); });
    run_bytes("ascii  kernels::utf8_case_map lower", g_ascii, kBufBytes, [](const char* s, uint32_t n) {
        return bolt::kernels::utf8::utf8_case_map(s, n, false, g_out);
    });
    run_bytes("ascii  unicode::to_lower full", g_ascii, kBufBytes,
              [](const char* s, uint32_t n) { return to_lower(s, n, g_out, kOut); });
    run_bytes("ascii  pycase utf8_case_map_python upper", g_ascii, kBufBytes, [](const char* s, uint32_t n) {
        return bolt::kernels::utf8::utf8_case_map_python(s, n, true, g_py);
    });
    run_bytes("ascii  pycase utf8_case_map_python lower", g_ascii, kBufBytes, [](const char* s, uint32_t n) {
        return bolt::kernels::utf8::utf8_case_map_python(s, n, false, g_py);
    });
    run_bytes("ascii  unicode::case_fold full", g_ascii, kBufBytes,
              [](const char* s, uint32_t n) { return case_fold(s, n, g_out, kOut); });
    // Against a lower-cased copy: never byte-equal, so the fold stream runs
    // (comparing g_ascii with itself would only measure the memcmp shortcut).
    const int64_t ascii_lower_len = to_lower(g_ascii, kBufBytes, g_ascii_lower, kBufBytes);
    if (ascii_lower_len != int64_t(kBufBytes)) return 1;
    run_bytes("ascii  unicode::caseless_equal (vs lower)", g_ascii, kBufBytes,
              [](const char* s, uint32_t n) { return int64_t(caseless_equal(s, n, g_ascii_lower, n)); });
    run_bytes("ascii  kernels::text::utf8_initcap", g_ascii, kBufBytes,
              [](const char* s, uint32_t n) { return bolt::kernels::text::utf8_initcap(s, n, g_out); });
    run_bytes("ascii  unicode::segment_boundaries word", g_ascii, kBufBytes, [](const char* s, uint32_t n) {
        return segment_boundaries(BreakKind::kWord, nullptr, s, n, g_bounds, kBufBytes + 1);
    });
    run_bytes("ascii  unicode::to_title full", g_ascii, kBufBytes,
              [](const char* s, uint32_t n) { return to_title(s, n, g_out, kOut); });
    run_bytes("ascii  unicode::to_title simple", g_ascii, kBufBytes, [](const char* s, uint32_t n) {
        return to_title(s, n, g_out, kOut, CaseMapping::kSimple);
    });
    run_bytes("ascii  unicode::caseless_equal_nf D145 (vs lower)", g_ascii, kBufBytes, [](const char* s, uint32_t n) {
        return int64_t(caseless_equal_nf(s, n, g_ascii_lower, n, Caseless::kCanonical));
    });

    run_bytes("mixed  kernels::utf8_case_map upper", g_mixed, mixed, [](const char* s, uint32_t n) {
        return bolt::kernels::utf8::utf8_case_map(s, n, true, g_out);
    });
    run_bytes("mixed  unicode::to_upper full", g_mixed, mixed,
              [](const char* s, uint32_t n) { return to_upper(s, n, g_out, kOut); });
    run_bytes("mixed  unicode::to_upper simple", g_mixed, mixed, [](const char* s, uint32_t n) {
        return to_upper(s, n, g_out, kOut, CaseMapping::kSimple);
    });
    run_bytes("mixed  unicode::to_lower full (Final_Sigma)", g_mixed, mixed,
              [](const char* s, uint32_t n) { return to_lower(s, n, g_out, kOut); });
    run_bytes("mixed  pycase utf8_case_map_python upper", g_mixed, mixed, [](const char* s, uint32_t n) {
        return bolt::kernels::utf8::utf8_case_map_python(s, n, true, g_py);
    });
    run_bytes("mixed  pycase utf8_case_map_python lower", g_mixed, mixed, [](const char* s, uint32_t n) {
        return bolt::kernels::utf8::utf8_case_map_python(s, n, false, g_py);
    });
    run_bytes("mixed  unicode::case_fold full", g_mixed, mixed,
              [](const char* s, uint32_t n) { return case_fold(s, n, g_out, kOut); });
    run_bytes("mixed  unicode::case_fold simple turkic", g_mixed, mixed, [](const char* s, uint32_t n) {
        return case_fold(s, n, g_out, kOut, CaseFolding::kSimple, true);
    });
    const uint32_t upper_len = static_cast<uint32_t>(to_upper(g_mixed, mixed, g_upper, kOut));
    run_bytes("mixed  unicode::caseless_equal (vs upper)", g_mixed, mixed, [upper_len](const char* s, uint32_t n) {
        return int64_t(caseless_equal(s, n, g_upper, upper_len));
    });
    run_bytes("mixed  unicode::to_title full", g_mixed, mixed,
              [](const char* s, uint32_t n) { return to_title(s, n, g_out, kOut); });
    run_bytes("mixed  unicode::to_title simple", g_mixed, mixed, [](const char* s, uint32_t n) {
        return to_title(s, n, g_out, kOut, CaseMapping::kSimple);
    });
    run_bytes("mixed  unicode::caseless_equal_nf D145 (vs upper)", g_mixed, mixed,
              [upper_len](const char* s, uint32_t n) {
                  return int64_t(caseless_equal_nf(s, n, g_upper, upper_len, Caseless::kCanonical));
              });
    run_bytes("mixed  unicode::caseless_equal_nf D146 (vs upper)", g_mixed, mixed,
              [upper_len](const char* s, uint32_t n) {
                  return int64_t(caseless_equal_nf(s, n, g_upper, upper_len, Caseless::kCompatibility));
              });

    const uint32_t polish = fill_polish(g_polish, kBufBytes);
    const uint32_t polish_upper = static_cast<uint32_t>(to_upper(g_polish, polish, g_polish_upper, kOut));
    run_bytes("polish unicode::caseless_equal D144 (vs upper)", g_polish, polish,
              [polish_upper](const char* s, uint32_t n) {
                  return int64_t(caseless_equal(s, n, g_polish_upper, polish_upper));
              });
    run_bytes("polish unicode::caseless_equal_nf D145 (vs upper)", g_polish, polish,
              [polish_upper](const char* s, uint32_t n) {
                  return int64_t(caseless_equal_nf(s, n, g_polish_upper, polish_upper, Caseless::kCanonical));
              });
    run_bytes("polish unicode::caseless_equal_nf D146 (vs upper)", g_polish, polish,
              [polish_upper](const char* s, uint32_t n) {
                  return int64_t(caseless_equal_nf(s, n, g_polish_upper, polish_upper, Caseless::kCompatibility));
              });
    return 0;
}
