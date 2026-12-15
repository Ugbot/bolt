// bench_text_bloom.cpp — word-filter writer and query hash per Bloom tag (G2CHK-1353; BOLT_DECISION_LOG "word-filter
// tag 2 is word rule 2", Cost paragraph).
//
// 1 thread. The two hot paths a tag adds:
// - writer: words_add_offsets_algo over 4,096-row pages (the page a marbledb flush or compaction hands it), tag 1
//   (kBloomWordsAsciiV1) and tag 2 (kBloomWordsUnicodeV2), on ASCII log rows and on Polish rows. Reports ns/row and
//   MB/s of row bytes; the set is reset per page, as a writer does.
// - query: bloom_query_word_hash per tag for ASCII and Polish words (tag 1 cannot hash a non-ASCII word; reported as
//   "n/a").
// Every line is the best of kTrials runs, so the decision-log numbers can be reproduced and a regression in rule 2's
// NFKC_Casefold cost shows here.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "bolt/kernels/bolt_text_bloom.h"
#include "bolt/unicode/bolt_unicode.h"

namespace {

using namespace bolt::kernels::text;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kPageRows = 4096;
constexpr uint32_t kPages = 8;
constexpr uint32_t kRows = kPageRows * kPages;
constexpr uint32_t kRowBytes = 120;
constexpr uint32_t kTrials = 20;
constexpr uint32_t kSetSlots = 1u << 16;
constexpr uint32_t kQueryReps = 1u << 20;

uint8_t g_ascii[kRows * kRowBytes];
uint8_t g_polish[kRows * kRowBytes];
int32_t g_ascii_offs[kRows + 1];
int32_t g_polish_offs[kRows + 1];
uint64_t g_slots[kSetSlots];

// Packs rows of whole words (up to kRowBytes each) into one payload with Arrow-style offsets.
void fill(uint8_t* payload, int32_t* offs, const char* const* words, uint32_t nw) {
    uint32_t w = 0;
    int32_t at = 0;
    offs[0] = 0;
    for (uint32_t r = 0; r < kRows; ++r) {
        uint32_t n = 0;
        for (;;) {   // bounded: stops when the next word does not fit kRowBytes
            const char* x = words[(w++ * 7u + r) % nw];
            const uint32_t k = static_cast<uint32_t>(std::strlen(x));
            if (n + k > kRowBytes) break;
            std::memcpy(payload + at + n, x, k);
            n += k;
        }
        at += static_cast<int32_t>(n);
        offs[r + 1] = at;
    }
}

void writer(const char* name, uint8_t tag, const uint8_t* payload, const int32_t* offs) {
    double best = 1e30;
    uint32_t full = 0;
    uint64_t words = 0;
    for (uint32_t t = 0; t < kTrials; ++t) {
        const Clock::time_point t0 = Clock::now();
        for (uint32_t p = 0; p < kPages; ++p) {
            WordSet s;
            wordset_init(&s, g_slots, kSetSlots, kSetSlots / 2);
            if (!words_add_offsets_algo(tag, payload, offs + size_t(p) * kPageRows, nullptr, 0, kPageRows, &s)) ++full;
            words += s.count;
        }
        best = std::min(best, std::chrono::duration<double>(Clock::now() - t0).count());
    }
    const double bytes = double(offs[kRows] - offs[0]);
    std::printf("%-44s tag %u %8.1f ns/row %8.1f MB/s  (%llu words/page, %u full)\n", name, unsigned{tag},
                best * 1e9 / kRows, bytes / best / 1e6,
                static_cast<unsigned long long>(words / (uint64_t{kTrials} * kPages)), full);
}

void query(const char* word, uint8_t tag) {
    const auto* w = reinterpret_cast<const uint8_t*>(word);
    const uint32_t n = static_cast<uint32_t>(std::strlen(word));
    uint64_t h = 0;
    if (!bloom_query_word_hash(tag, w, n, &h)) {
        std::printf("query  %-24s tag %u      n/a (the tag cannot hold the word)\n", word, unsigned{tag});
        return;
    }
    double best = 1e30;
    uint64_t sink = 0;
    for (uint32_t t = 0; t < kTrials; ++t) {
        const uint8_t* volatile vw = w;
        const Clock::time_point t0 = Clock::now();
        for (uint32_t i = 0; i < kQueryReps; ++i) {
            (void)bloom_query_word_hash(tag, vw, n, &h);
            sink += h;
        }
        best = std::min(best, std::chrono::duration<double>(Clock::now() - t0).count());
    }
    std::printf("query  %-24s tag %u %8.1f ns/word  (sink %llu)\n", word, unsigned{tag}, best * 1e9 / kQueryReps,
                static_cast<unsigned long long>(sink & 0xFF));
}

}  // namespace

int main() {
    static const char* const kAscii[] = {"GET ", "/images/hm_bg.gif ", "HTTP/1.0 ", "200 ", "user_id=4711 ",
                                         "level=INFO ", "msg=\"request done\" ", "latency_ms=12 ", "host=web-03 ",
                                         "path=/api/v2/orders ", "status=ok ", "ERROR ", "retry=3 "};
    static const char* const kPolish[] = {"Kradzież ", "mienia ", "art. 278 § 1 ", "Łódź ", "żółw ", "KRADZIEŻ ",
                                          "ustawa z dnia ", "Kodeks karny ", "sąd ", "orzeczenie ", "właściciel ",
                                          "pozbawienia wolności ", "źródło "};
    fill(g_ascii, g_ascii_offs, kAscii, sizeof kAscii / sizeof kAscii[0]);
    fill(g_polish, g_polish_offs, kPolish, sizeof kPolish / sizeof kPolish[0]);
    std::printf("bench_text_bloom (Unicode %s), %u pages x %u rows x <= %u bytes, best of %u, 1 thread\n",
                bolt::unicode::kUnicodeVersion, kPages, kPageRows, kRowBytes, kTrials);

    for (uint8_t tag : {uint8_t{kBloomWordsAsciiV1}, uint8_t{kBloomWordsUnicodeV2}})
        writer("ascii  writer: words_add_offsets_algo", tag, g_ascii, g_ascii_offs);
    for (uint8_t tag : {uint8_t{kBloomWordsAsciiV1}, uint8_t{kBloomWordsUnicodeV2}})
        writer("polish writer: words_add_offsets_algo", tag, g_polish, g_polish_offs);

    for (const char* w : {"latency_ms", "GET", "kradzie\xc5\xbc", "KRADZIE\xc5\xbb", "\xc5\xbc\xc3\xb3\xc5\x82w"})
        for (uint8_t tag : {uint8_t{kBloomWordsAsciiV1}, uint8_t{kBloomWordsUnicodeV2}}) query(w, tag);
    return 0;
}
