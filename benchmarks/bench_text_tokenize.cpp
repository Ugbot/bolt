// bench_text_tokenize.cpp — search tokenizer, word rule 1 (G2CHK-1351; contract §10, §12).
//
// 1 thread. MB/s of input over a column of rows (one tokenizer cursor per
// row, as a Bloom writer or has_word scan uses it):
// - Bloom ingest: today's words_add_bytes (word rule 0) beside the rule-1
//   tokenizer's ASCII path and its forced general path, each hashing every
//   token with bloom_word_hash into the same WordSet;
// - has_word: today's token_compile + token_match_one beside a tokenizer scan
//   comparing each token with the folded needle. token_match_one is ASCII
//   case-insensitive only (rule 0): a cost reference, not the same semantics;
// - non-ASCII rows (Polish, German, Greek, Cyrillic, CJK) through the general
//   path with the default options and with NFC + strip_diacritics;
// - short ASCII rows (8, 16, 32 bytes) for words_add_bytes and the tokenizer's
//   ASCII path, where the per-row fixed cost (cursor init, bind) dominates.
// Every line reports ns/row as well as ns/byte.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "bolt/kernels/bolt_text_bloom.h"
#include "bolt/kernels/bolt_text_search.h"
#include "bolt/kernels/bolt_text_tokenize.h"
#include "bolt/unicode/bolt_unicode.h"

namespace {

using namespace bolt::kernels::text;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kRows = 1u << 14;
constexpr uint32_t kRowBytes = 96;
constexpr uint32_t kReps = 16;
constexpr uint32_t kSetSlots = 1u << 16;

char g_ascii[kRows * kRowBytes];
char g_mixed[kRows * kRowBytes];
uint32_t g_ascii_len[kRows];
uint32_t g_mixed_len[kRows];
char g_short[kRows * kRowBytes];
uint32_t g_short_len[kRows];
uint64_t g_slots[kSetSlots];
char g_scratch[1u << 20];

// Rows of whole words up to row_bytes (<= kRowBytes); a word longer than
// row_bytes is cut so that no row is empty.
void fill(char* dst, uint32_t* lens, const char* const* words, uint32_t nw, uint32_t row_bytes = kRowBytes) {
    uint32_t w = 0;
    for (uint32_t r = 0; r < kRows; ++r) {
        char* row = dst + size_t(r) * kRowBytes;
        uint32_t n = 0;
        for (;;) {   // bounded: stops when the next word does not fit row_bytes
            const char* x = words[(w++ * 7u + r) % nw];
            uint32_t k = static_cast<uint32_t>(std::strlen(x));
            if (n == 0 && k > row_bytes) k = row_bytes;
            if (n + k > row_bytes) break;
            std::memcpy(row + n, x, k);
            n += k;
        }
        lens[r] = n;
    }
}

uint64_t total(const uint32_t* lens) {
    uint64_t t = 0;
    for (uint32_t r = 0; r < kRows; ++r) t += lens[r];
    return t;
}

template <typename F>
void run_rows(const char* name, const char* col, const uint32_t* lens, F f) {
    uint64_t sink = 0;
    const char* volatile vcol = col;
    const Clock::time_point t0 = Clock::now();
    for (uint32_t rep = 0; rep < kReps; ++rep)
        for (uint32_t r = 0; r < kRows; ++r) sink += f(vcol + size_t(r) * kRowBytes, lens[r]);
    const double s = std::chrono::duration<double>(Clock::now() - t0).count();
    const double bytes = double(total(lens)) * kReps;
    const double rows = double(kRows) * kReps;
    std::printf("%-56s %8.1f MB/s %7.2f ns/byte %7.1f ns/row  (sink %llu)\n", name, bytes / s / 1e6,
                s * 1e9 / bytes, s * 1e9 / rows, static_cast<unsigned long long>(sink & 0xFF));
}

WordSet g_set;

void reset_set() { wordset_init(&g_set, g_slots, kSetSlots, kSetSlots / 2); }

// Tokens of one row (rule per o) into g_set; general forces the general path.
uint64_t tokenize_into_set(const char* s, uint32_t n, const TokenizerOptions& o, bool general) {
    TokenCursor c;
    token_cursor_init(&c);
    Token t;
    uint64_t k = 0;
    const uint32_t cap = static_cast<uint32_t>(token_scratch_bound(o));
    if (general) tokenize_detail::bind(&c, s, n, o, cap, true);
    while (tokenize_next(&c, s, n, o, &t, g_scratch, cap)) {   // bounded: tokens <= n
        (void)wordset_add(&g_set, bloom_word_hash(reinterpret_cast<const uint8_t*>(g_scratch), t.len));
        ++k;
    }
    return k;
}

// has_word through the tokenizer: some token equals the folded needle.
uint64_t tokenize_has(const char* s, uint32_t n, const char* needle, uint32_t nlen, bool general) {
    TokenCursor c;
    token_cursor_init(&c);
    TokenizerOptions o;
    o.word_rule = kWordRuleVersionV1;
    Token t;
    const uint32_t cap = static_cast<uint32_t>(token_scratch_bound(o));
    if (general) tokenize_detail::bind(&c, s, n, o, cap, true);
    while (tokenize_next(&c, s, n, o, &t, g_scratch, cap))     // bounded: tokens <= n
        if (t.len == nlen && std::memcmp(g_scratch, needle, nlen) == 0) return 1;
    return 0;
}

}  // namespace

int main() {
    static const char* const kAscii[] = {"GET ", "/images/hm_bg.gif ", "HTTP/1.0 ", "200 ", "user_id=4711 ",
                                         "The ", "quick ", "brown ", "FOX, ", "e.g. ", "can't ", "3.14 ",
                                         "level=INFO ", "msg=\"request done\" ", "latency_ms=12 "};
    static const char* const kMixed[] = {"Kradzież ", "mienia ", "art. 278 § 1 ", "Łódź ", "Straße ",
                                         "Müller ", "ΌΣΟΣ ", "Москва ", "東京都 ", "naïve café ", "żółć ",
                                         "ustawa z dnia ", "Kodeks karny "};
    fill(g_ascii, g_ascii_len, kAscii, sizeof kAscii / sizeof kAscii[0]);
    fill(g_mixed, g_mixed_len, kMixed, sizeof kMixed / sizeof kMixed[0]);
    std::printf("bench_text_tokenize (%s, Unicode %s), %u rows x <= %u bytes, 1 thread\n", kWordRuleName,
                bolt::unicode::kUnicodeVersion, kRows, kRowBytes);

    TokenizerOptions bloom;
    bloom.max_token_bytes = kBloomWordMaxBytes;
    bloom.word_rule = kWordRuleVersionV1;
    TokenizerOptions bloom2;   // word rule 2, the default (G2CHK-1393)
    bloom2.max_token_bytes = kBloomWordMaxBytes;
    reset_set();
    run_rows("ascii  bloom: words_add_bytes (rule 0)", g_ascii, g_ascii_len, [](const char* s, uint32_t n) {
        return uint64_t(words_add_bytes(reinterpret_cast<const uint8_t*>(s), n, &g_set));
    });
    reset_set();
    run_rows("ascii  bloom: tokenizer ASCII path + hash (rule 1)", g_ascii, g_ascii_len,
             [&](const char* s, uint32_t n) { return tokenize_into_set(s, n, bloom, false); });
    reset_set();
    run_rows("ascii  bloom: tokenizer general path + hash (rule 1)", g_ascii, g_ascii_len,
             [&](const char* s, uint32_t n) { return tokenize_into_set(s, n, bloom, true); });
    reset_set();
    run_rows("ascii  bloom: tokenizer ASCII path + hash (rule 2)", g_ascii, g_ascii_len,
             [&](const char* s, uint32_t n) { return tokenize_into_set(s, n, bloom2, false); });
    reset_set();
    run_rows("ascii  bloom: tokenizer general path + hash (rule 2)", g_ascii, g_ascii_len,
             [&](const char* s, uint32_t n) { return tokenize_into_set(s, n, bloom2, true); });

    TokenPattern pat;
    if (!token_compile("latency_ms", 10, true, &pat)) return 1;
    run_rows("ascii  has_word: token_match_one (ASCII-ci only, rule 0)", g_ascii, g_ascii_len,
             [&](const char* s, uint32_t n) { return uint64_t(token_match_one(&pat, s, n)); });
    run_rows("ascii  has_word: tokenizer ASCII path", g_ascii, g_ascii_len,
             [](const char* s, uint32_t n) { return tokenize_has(s, n, "latency_ms", 10, false); });
    run_rows("ascii  has_word: tokenizer general path", g_ascii, g_ascii_len,
             [](const char* s, uint32_t n) { return tokenize_has(s, n, "latency_ms", 10, true); });

    reset_set();
    run_rows("mixed  bloom: words_add_bytes (rule 0, splits at >= 0x80)", g_mixed, g_mixed_len,
             [](const char* s, uint32_t n) {
                 return uint64_t(words_add_bytes(reinterpret_cast<const uint8_t*>(s), n, &g_set));
             });
    reset_set();
    run_rows("mixed  bloom: tokenizer rule 1 (full fold)", g_mixed, g_mixed_len,
             [&](const char* s, uint32_t n) { return tokenize_into_set(s, n, bloom, false); });
    reset_set();
    run_rows("mixed  bloom: tokenizer rule 2 (NFKC_CF, default)", g_mixed, g_mixed_len,
             [&](const char* s, uint32_t n) { return tokenize_into_set(s, n, bloom2, false); });
    TokenizerOptions folded = bloom;
    folded.norm = TokenNorm::kNFC;
    folded.strip_diacritics = 1;
    reset_set();
    run_rows("mixed  bloom: tokenizer rule 1 NFC + strip_diacritics", g_mixed, g_mixed_len,
             [&](const char* s, uint32_t n) { return tokenize_into_set(s, n, folded, false); });

    static const char* const kShortWords[] = {"user_id=4711 ok ", "GET ", "200 ", "level=INFO ", "id ", "ok ",
                                              "latency_ms=12 ", "FOX, "};
    for (uint32_t rb : {8u, 16u, 32u}) {
        fill(g_short, g_short_len, kShortWords, sizeof kShortWords / sizeof kShortWords[0], rb);
        char name[64];
        std::snprintf(name, sizeof name, "short%-2u bloom: words_add_bytes (rule 0)", rb);
        reset_set();
        run_rows(name, g_short, g_short_len, [](const char* s, uint32_t n) {
            return uint64_t(words_add_bytes(reinterpret_cast<const uint8_t*>(s), n, &g_set));
        });
        std::snprintf(name, sizeof name, "short%-2u bloom: tokenizer ASCII path + hash (rule 1)", rb);
        reset_set();
        run_rows(name, g_short, g_short_len,
                 [&](const char* s, uint32_t n) { return tokenize_into_set(s, n, bloom, false); });
    }
    return 0;
}
