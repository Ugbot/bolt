// bench_text_word_search.cpp — has_word / has_phrase per row under word rule 0
// ("ascii-word-v0", token_match_one) and word rule 2 ("uax29-16.0.0-nfkccf-v2",
// the default) (G2CHK-1352).
//
// 1 thread. ns/byte and ns/row over a column of rows, word_search_one per row,
// for ASCII log rows (rule 2 takes rule 0's SIMD path) and Polish legal rows
// (rule 2 tokenizes every row it cannot reject), case-sensitive and
// case-insensitive, word and phrase, with a needle most rows hold and one no
// row holds (where the case-sensitive prefilter of rule 2 rejects the row
// without tokenizing it), and Polish rows where the phrase occurs ("polish
// hit": the phrase hit path, separators re-mapped between tokens). Rule 0 answers Polish rows with its ASCII-only
// semantics (and refuses a non-ASCII word): a cost reference, not the same
// answers.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "bolt/kernels/bolt_text_word_search.h"

namespace {

using namespace bolt::kernels::text;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kRows = 1u << 14;
constexpr uint32_t kRowBytes = 96;
constexpr uint32_t kReps = 8;

char g_rows[kRows * kRowBytes];
uint32_t g_len[kRows];

void fill(const char* const* words, uint32_t nw) {
    uint32_t w = 0;
    for (uint32_t r = 0; r < kRows; ++r) {
        char* row = g_rows + size_t(r) * kRowBytes;
        uint32_t n = 0;
        for (uint32_t guard = 0; guard < kRowBytes; ++guard) {   // bounded: one word per step
            const char* x = words[(w++ * 7u + r) % nw];
            const uint32_t k = static_cast<uint32_t>(std::strlen(x));
            if (n + k > kRowBytes) break;
            std::memcpy(row + n, x, k);
            n += k;
        }
        g_len[r] = n;
    }
}

void run(const char* label, const char* pat, uint32_t rule, bool ci, bool phrase) {
    WordSearchPattern wp;
    WordSearchRefusal why;
    if (!word_search_compile(pat, static_cast<uint32_t>(std::strlen(pat)), rule, ci, phrase, &wp, &why)) {
        std::printf("%-44s refused: %s\n", label, word_search_refusal_name(why));
        return;
    }
    uint64_t bytes = 0, hits = 0;
    const auto t0 = Clock::now();
    for (uint32_t rep = 0; rep < kReps; ++rep)
        for (uint32_t r = 0; r < kRows; ++r) {
            hits += word_search_one(&wp, g_rows + size_t(r) * kRowBytes, g_len[r]) ? 1u : 0u;
            bytes += g_len[r];
        }
    const double ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
    std::printf("%-44s %7.3f ns/B %8.1f ns/row  hits/rep %llu\n", label, ns / double(bytes),
                ns / double(uint64_t(kRows) * kReps), static_cast<unsigned long long>(hits / kReps));
}

void suite(const char* rows, const char* word_cs, const char* word_ci, const char* phrase) {
    char label[96];
    const struct { uint32_t rule; const char* name; } rules[2] = {{kWordRuleVersionAsciiV0, "rule0"},
                                                                  {kWordRuleVersionV2, "rule2"}};
    for (const auto& r : rules) {
        std::snprintf(label, sizeof(label), "%s %s has_word", rows, r.name);
        run(label, word_cs, r.rule, false, false);
        std::snprintf(label, sizeof(label), "%s %s has_word_ci", rows, r.name);
        run(label, word_ci, r.rule, true, false);
        std::snprintf(label, sizeof(label), "%s %s has_phrase", rows, r.name);
        run(label, phrase, r.rule, false, true);
        std::snprintf(label, sizeof(label), "%s %s has_phrase_ci", rows, r.name);
        run(label, phrase, r.rule, true, true);
    }
}

}  // namespace

int main() {
    static const char* const kAscii[] = {"GET ", "/images/", "hm_bg.gif ", "status=200 ", "user=alice ", "POST ",
                                         "/api/v1/items ", "latency_ms=12 ", "error ", "timeout ", "retry=3 ",
                                         "host=web-01 ", "level=info ", "trace=ab12cd ", "msg=\"ok\" ", "status "};
    static const char* const kPolish[] = {"Kto ", "zabiera ", "w ", "celu ", "przyw\xC5\x82" "aszczenia ", "cudz\xC4\x85" " ",
                                          "rzecz ", "ruchom\xC4\x85" ", ", "podlega ", "karze ", "pozbawienia ",
                                          "wolno\xC5\x9B" "ci ", "art.\xC2\xA0" "278 ", "\xC2\xA7\xC2\xA0" "1 ",
                                          "kradzie\xC5\xBC ", "mienia ", "Kradzie\xC5\xBC ", "domu "};
    fill(kAscii, sizeof(kAscii) / sizeof(kAscii[0]));
    suite("ascii ", "status", "STATUS", "status=200");
    suite("ascii  miss", "nothere", "NOTHERE", "status=500");
    fill(kPolish, sizeof(kPolish) / sizeof(kPolish[0]));
    suite("polish", "kradzie\xC5\xBC", "KRADZIE\xC5\xBB", "kradzie\xC5\xBC mienia");
    suite("polish miss", "rozb\xC3\xB3j", "ROZB\xC3\x93J", "rozb\xC3\xB3j z\xC2\xA0" "broni\xC4\x85");
    // The phrase occurs (as one vocabulary entry, also with an NBSP and in
    // upper case), so has_phrase times the hit path: tokens compared, the
    // separator between them re-mapped (gap_eq) and the trailing one checked.
    static const char* const kPolishHit[] = {"Kto ", "zabiera ", "w ", "celu ", "cudz\xC4\x85" " ", "rzecz ",
                                             "podlega ", "karze ", "art.\xC2\xA0" "278 ", "kradzie\xC5\xBC mienia ",
                                             "Kradzie\xC5\xBC\xC2\xA0" "mienia ", "KRADZIE\xC5\xBB MIENIA ", "domu "};
    fill(kPolishHit, sizeof(kPolishHit) / sizeof(kPolishHit[0]));
    suite("polish hit", "kradzie\xC5\xBC", "KRADZIE\xC5\xBB", "kradzie\xC5\xBC mienia");
    return 0;
}
