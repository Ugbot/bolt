// bench_unicode_props.cpp — bolt::unicode lookup and UTF-8 decode throughput (G2CHK-1350).
//
// 1 thread. Reports ns per lookup over every code point (all planes), an
// ASCII stream, a 14-code-point mixed-script stream (hot cache: every lookup
// hits L1-resident blocks, so it is the best case) and a uniform random draw
// over all assigned code points (gc not Cn/Cs/Co) across every plane (cold
// blocks). UTF-8 rows put each bolt::unicode function beside the existing
// kernels::utf8 / kernels::encx equivalent as the regression reference.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "bolt/kernels/bolt_encode_spark.h"
#include "bolt/kernels/bolt_utf8_cp.h"
#include "bolt/unicode/bolt_unicode.h"

namespace {

using namespace bolt::unicode;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kReps = 8;
constexpr uint32_t kStreamCp = 1u << 20;

uint32_t g_ascii[kStreamCp];
uint32_t g_mixed[kStreamCp];
uint32_t g_assigned[kStreamCp];
char g_utf8[kStreamCp * 4];
char g_ascii8[kStreamCp * 4];
uint32_t g_pool[0x110000];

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

// Throughput of f(buf, len) over the whole buffer, kReps * 8 passes.
template <typename F>
void run_bytes(const char* name, const char* buf, uint32_t len, F f) {
    uint64_t sink = 0;
    const uint32_t reps = kReps * 8;
    const char* volatile vbuf = buf;   // re-read each pass, so the call is not hoisted
    const Clock::time_point t0 = Clock::now();
    for (uint32_t r = 0; r < reps; ++r) sink += f(vbuf, len);
    const double s = ns_since(t0) / 1e9;
    std::printf("%-44s %8.1f MB/s  (sink %llu)\n", name, double(len) * reps / s / 1e6,
                static_cast<unsigned long long>(sink & 0xFF));
}

uint32_t decode_loop_unicode(const char* b, uint32_t len) {
    uint32_t sink = 0;
    for (uint32_t pos = 0; pos < len;) {
        const Decoded d = utf8_decode(b, len, pos);
        sink += d.cp;
        pos += d.len;
    }
    return sink;
}

uint32_t decode_loop_kernels(const char* b, uint32_t len) {
    uint32_t sink = 0;
    for (uint32_t pos = 0; pos < len;) {
        uint32_t cp;
        pos += bolt::kernels::utf8::utf8_cp_decode(b, len, pos, &cp);
        sink += cp;
    }
    return sink;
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
    uint32_t npool = 0;
    const GcMask unassigned = gc_bit(GeneralCategory::Cn) | gc_bit(GeneralCategory::Cs) | gc_bit(GeneralCategory::Co);
    for (uint32_t c = 0; c < 0x110000; ++c) {
        if (!gc_in(c, unassigned)) g_pool[npool++] = c;
    }
    for (uint32_t i = 0; i < kStreamCp; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        g_assigned[i] = g_pool[x % npool];
    }
    static uint32_t all[0x110000];
    for (uint32_t c = 0; c < 0x110000; ++c) all[c] = c;

    std::printf("bolt::unicode %s, table bytes %u\n", kUnicodeVersion, kUnicodeTableBytes);
    run("general_category / all planes", all, 0x110000, [](uint32_t c) { return uint32_t(general_category(c)); });
    run("general_category / ascii", g_ascii, kStreamCp, [](uint32_t c) { return uint32_t(general_category(c)); });
    run("general_category / mixed", g_mixed, kStreamCp, [](uint32_t c) { return uint32_t(general_category(c)); });
    run("general_category / assigned random", g_assigned, kStreamCp,
        [](uint32_t c) { return uint32_t(general_category(c)); });
    run("word_break / mixed", g_mixed, kStreamCp, [](uint32_t c) { return uint32_t(word_break(c)); });
    run("word_break / assigned random", g_assigned, kStreamCp, [](uint32_t c) { return uint32_t(word_break(c)); });
    run("simple_fold / mixed", g_mixed, kStreamCp, [](uint32_t c) { return simple_fold(c); });
    run("simple_fold / assigned random", g_assigned, kStreamCp, [](uint32_t c) { return simple_fold(c); });
    run("full_fold / mixed", g_mixed, kStreamCp, [](uint32_t c) {
        uint32_t b[kCaseFullCp];
        return full_fold(c, b) + b[0];
    });
    run("decompose(compat) / mixed", g_mixed, kStreamCp, [](uint32_t c) {
        uint32_t b[kNfDecompCp];
        return decompose(c, true, b);
    });
    run("decompose(compat) / assigned random", g_assigned, kStreamCp, [](uint32_t c) {
        uint32_t b[kNfDecompCp];
        return decompose(c, true, b);
    });

    uint32_t len = 0;
    for (uint32_t i = 0; i < kStreamCp; ++i) len += utf8_encode(g_mixed[i], g_utf8 + len);
    uint32_t alen = 0;
    for (uint32_t i = 0; i < kStreamCp; ++i) g_ascii8[alen++] = static_cast<char>(g_ascii[i]);

    namespace ku = bolt::kernels::utf8;
    namespace ke = bolt::kernels::encx;
    run_bytes("unicode::utf8_is_ascii / ascii", g_ascii8, alen,
              [](const char* b, uint32_t n) { return uint32_t(utf8_is_ascii(b, n)); });
    run_bytes("kernels::utf8::utf8_is_ascii / ascii (ref)", g_ascii8, alen,
              [](const char* b, uint32_t n) { return uint32_t(ku::utf8_is_ascii(b, n)); });
    run_bytes("unicode::utf8_valid / ascii", g_ascii8, alen,
              [](const char* b, uint32_t n) { return uint32_t(utf8_valid(b, n)); });
    run_bytes("kernels::encx::utf8_valid / ascii (ref)", g_ascii8, alen, [](const char* b, uint32_t n) {
        return uint32_t(ke::utf8_valid(reinterpret_cast<const uint8_t*>(b), n));
    });
    run_bytes("unicode::utf8_valid / mixed", g_utf8, len,
              [](const char* b, uint32_t n) { return uint32_t(utf8_valid(b, n)); });
    run_bytes("kernels::encx::utf8_valid / mixed (ref)", g_utf8, len, [](const char* b, uint32_t n) {
        return uint32_t(ke::utf8_valid(reinterpret_cast<const uint8_t*>(b), n));
    });
    run_bytes("unicode::utf8_decode loop / ascii", g_ascii8, alen, decode_loop_unicode);
    run_bytes("kernels::utf8::utf8_cp_decode loop / ascii (ref)", g_ascii8, alen, decode_loop_kernels);
    run_bytes("unicode::utf8_decode loop / mixed", g_utf8, len, decode_loop_unicode);
    run_bytes("kernels::utf8::utf8_cp_decode loop / mixed (ref)", g_utf8, len, decode_loop_kernels);
    return 0;
}
