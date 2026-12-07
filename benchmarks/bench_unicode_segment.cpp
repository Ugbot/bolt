// bench_unicode_segment.cpp — UAX #29 segmentation throughput (G2CHK-1359; contract §12).
//
// 1 thread. MB/s per kind (grapheme, word, sentence) over a 1 MiB ASCII prose
// buffer and a 1 MiB mixed-script buffer (Latin with diacritics, Greek,
// Cyrillic, Devanagari, Han, Hangul, Arabic, emoji ZWJ sequences and flags),
// whole-buffer (segment_boundaries) and streamed in 256-byte chunks
// (segment_feed, the tokenizer's kTokenizeChunkBytes), plus grapheme_count.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "bolt/unicode/bolt_unicode.h"

namespace {

using namespace bolt::unicode;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kBufBytes = 1u << 20;
constexpr uint32_t kReps = 16;

char g_ascii[kBufBytes];
char g_mixed[kBufBytes];
uint32_t g_out32[kBufBytes + 1];
uint64_t g_out64[kTokenizeChunkBytes + 2];

const char* const kAsciiText =
    "The quick brown fox jumps over the lazy dog. Mr. Smith paid $3.50 for it, didn't he? "
    "Yes: e.g. 1,000 items (approx.) were sold_out on 2026-12-07.\r\n";
const char* const kMixedText =
    "Kradzież łódź w Łodzi. Müller straße naïve café. Καλημέρα κόσμε! Привет, мир. "
    "नमस्ते क्षत्रिय। 中文字符测试。한국어 텍스트입니다. مرحبا بالعالم. "
    "\xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA7 \xF0\x9F\x87\xB5\xF0\x9F\x87\xB1 ok.\n";

// Fills buf with whole copies of text (no sequence split at the end); returns the length.
uint32_t fill(char* buf, const char* text) {
    const uint32_t t = static_cast<uint32_t>(std::strlen(text));
    uint32_t n = 0;
    while (n + t <= kBufBytes) {
        std::memcpy(buf + n, text, t);
        n += t;
    }
    return n;
}

double secs_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

void report(const char* what, const char* input, uint32_t len, double s, uint64_t sink) {
    std::printf("%-20s %-6s %9.1f MB/s  %6.2f ns/byte  (sink %llu)\n", what, input,
                double(len) * kReps / s / 1e6, s * 1e9 / (double(len) * kReps),
                static_cast<unsigned long long>(sink & 0xFF));
}

void bench_kind(BreakKind k, const char* name, const char* buf, uint32_t len, const char* input) {
    uint64_t sink = 0;
    const char* volatile vbuf = buf;
    Clock::time_point t0 = Clock::now();
    for (uint32_t r = 0; r < kReps; ++r) sink += segment_boundaries(k, nullptr, vbuf, len, g_out32, len + 1);
    report(name, input, len, secs_since(t0), sink);

    char label[64];
    std::snprintf(label, sizeof label, "%s/stream256", name);
    t0 = Clock::now();
    for (uint32_t r = 0; r < kReps; ++r) {
        SegmentState st;
        segment_init(&st, k, nullptr);
        const char* p = vbuf;
        for (uint32_t off = 0; off < len; off += kTokenizeChunkBytes) {   // bounded: len / 256 chunks
            const uint32_t n = len - off < kTokenizeChunkBytes ? len - off : kTokenizeChunkBytes;
            const uint32_t got = segment_feed(&st, p + off, n, g_out64, kTokenizeChunkBytes + 2);
            sink += got != 0 ? g_out64[got - 1] + got : 0;
        }
        sink += segment_finish(&st, g_out64, kTokenizeChunkBytes + 2);
    }
    report(label, input, len, secs_since(t0), sink);
}

}  // namespace

int main() {
    const uint32_t na = fill(g_ascii, kAsciiText);
    const uint32_t nm = fill(g_mixed, kMixedText);
    std::printf("bench_unicode_segment: Unicode %s, 1 thread, %u reps\n", kUnicodeVersion, kReps);
    const struct { BreakKind k; const char* name; } kinds[] = {
        {BreakKind::kGrapheme, "grapheme"}, {BreakKind::kWord, "word"}, {BreakKind::kSentence, "sentence"}};
    for (const auto& kd : kinds) {
        bench_kind(kd.k, kd.name, g_ascii, na, "ascii");
        bench_kind(kd.k, kd.name, g_mixed, nm, "mixed");
    }
    uint64_t sink = 0;
    Clock::time_point t0 = Clock::now();
    for (uint32_t r = 0; r < kReps; ++r) sink += grapheme_count(g_ascii, na);
    report("gcount", "ascii", na, secs_since(t0), sink);
    t0 = Clock::now();
    for (uint32_t r = 0; r < kReps; ++r) sink += grapheme_count(g_mixed, nm);
    report("gcount", "mixed", nm, secs_since(t0), sink);
    return 0;
}
