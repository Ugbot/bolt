// bench_unicode_props.cpp — bolt::unicode lookup and UTF-8 decode throughput (G2CHK-1350).
//
// 1 thread. Reports ns per lookup over every code point (all planes) and over
// an ASCII-heavy and a mixed-script code point stream, plus UTF-8 decode MB/s.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "bolt/unicode/bolt_unicode.h"

namespace {

using namespace bolt::unicode;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kReps = 8;
constexpr uint32_t kStreamCp = 1u << 20;

uint32_t g_ascii[kStreamCp];
uint32_t g_mixed[kStreamCp];
char g_utf8[kStreamCp * 4];

double ns_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
}

template <typename F>
void run(const char* name, const uint32_t* cps, uint32_t n, F f) {
    uint64_t sink = 0;
    const Clock::time_point t0 = Clock::now();
    for (uint32_t r = 0; r < kReps; ++r) {
        for (uint32_t i = 0; i < n; ++i) sink += f(cps[i]);
    }
    const double ns = ns_since(t0) / (double(n) * kReps);
    std::printf("%-34s %7.2f ns/lookup  (sink %llu)\n", name, ns, static_cast<unsigned long long>(sink & 0xFF));
}

}  // namespace

int main() {
    uint64_t x = 0x9E3779B97F4A7C15ull;
    const uint32_t mixed_src[] = {'a', 'Z', 0x0105, 0x03C3, 0x0416, 0x05D0, 0x0627, 0x0915, 0x0E01,
                                  0x4E00, 0xAC00, 0x1F600, 0x10D40, 0x0301};
    for (uint32_t i = 0; i < kStreamCp; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        g_ascii[i] = static_cast<uint32_t>(0x20 + (x % 95));
        g_mixed[i] = mixed_src[x % (sizeof(mixed_src) / sizeof(mixed_src[0]))];
    }
    static uint32_t all[0x110000];
    for (uint32_t c = 0; c < 0x110000; ++c) all[c] = c;

    std::printf("bolt::unicode %s, table bytes %u\n", kUnicodeVersion, kUnicodeTableBytes);
    run("general_category / all planes", all, 0x110000, [](uint32_t c) { return uint32_t(general_category(c)); });
    run("general_category / ascii", g_ascii, kStreamCp, [](uint32_t c) { return uint32_t(general_category(c)); });
    run("general_category / mixed", g_mixed, kStreamCp, [](uint32_t c) { return uint32_t(general_category(c)); });
    run("word_break / mixed", g_mixed, kStreamCp, [](uint32_t c) { return uint32_t(word_break(c)); });
    run("simple_fold / mixed", g_mixed, kStreamCp, [](uint32_t c) { return simple_fold(c); });
    run("full_fold / mixed", g_mixed, kStreamCp, [](uint32_t c) {
        uint32_t b[kCaseFullCp];
        return full_fold(c, b) + b[0];
    });
    run("decompose(compat) / mixed", g_mixed, kStreamCp, [](uint32_t c) {
        uint32_t b[kNfDecompCp];
        return decompose(c, true, b);
    });

    uint32_t len = 0;
    for (uint32_t i = 0; i < kStreamCp; ++i) len += utf8_encode(g_mixed[i], g_utf8 + len);
    uint64_t sink = 0;
    const Clock::time_point t0 = Clock::now();
    for (uint32_t r = 0; r < kReps; ++r) {
        for (uint32_t pos = 0; pos < len;) {
            const Decoded d = utf8_decode(g_utf8, len, pos);
            sink += d.cp;
            pos += d.len;
        }
    }
    const double s = ns_since(t0) / 1e9;
    std::printf("%-34s %7.1f MB/s  (sink %llu)\n", "utf8_decode / mixed", double(len) * kReps / s / 1e6,
                static_cast<unsigned long long>(sink & 0xFF));
    return 0;
}
