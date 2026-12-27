// bench_regex_backtrack.cpp — regex_search over a column of rows, the
// capture-group backtracking engine (G2CHK-1487).
//
// 1 thread. ns/row, best of kReps, over rows of about 8, 50 and 3,000 bytes:
// first patterns without a repeated group (the ClickBench Q29 host pattern,
// then those that give characters back or take them lazily up to `$`), then
// patterns with one. The hit count is printed so that two builds can be
// checked for the same answers.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "bolt/kernels/bolt_regex.h"

namespace {

using namespace bolt::kernels::regex;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kRows = 1u << 12;
constexpr uint32_t kLongRows = 24;
constexpr uint32_t kRowCap = 3200;
constexpr uint32_t kLongLen = 3000;
constexpr uint32_t kReps = 25;
constexpr uint32_t kSizes = 3;

char     g_rows[kSizes][kRows][kRowCap / 25u];
char     g_long[kLongRows][kRowCap];
uint32_t g_len[kSizes][kRows];

const char* const kShort[] = {"abc", "12.5", "a=b&c=d", "foo/bar", " x y ", "1.2.3.4", "u@h.com", "2024-01-02"};
const char* const kMedium[] = {
    "http://www.example.com/catalog/item?id=%u&ref=mail",
    "https://news.site%u.org/2013/07/politics/index.html",
    "http://video.yandex.ru/search?text=cats&p=%u",
    "error %u: connection to 10.0.0.12 refused",
    "https://%u.cdn.example.net/a/b/c/d/e.png",
    "user_%u@mail.example.com signed in",
    "id=%u&name=val&ref=mail&lang=en",
};

struct Pattern { const char* name; const char* pat; };
const Pattern kPatterns[] = {
    {"q29 host", "^https?://(?:www\\.)?([^/]+)/.*$"},
    {"literal", "example"},
    {"any", "."},
    {"^h", "^h"},
    {"class run", "[0-9]+"},
    {"key=value", "([a-z]+)=([^&]*)"},
    {"email", "(\\w+)@(\\w+)\\.com"},
    {"dot star", "^(.*)/(.*)$"},
    {"lazy", "://(.+?)/"},
    {"lazy to $", "^(.*?)$"},
    {"trim", "^\\s*(.*?)\\s*$"},
    {"[^.]+$", "([^.]+)$"},
    {"[^/]+$", "[^/]+$"},
    {"\\w+$", "(\\w+)$"},
    {"no match", "zz+top"},
    {"group ?", "^(https?://)?([^/]+)"},
    {"group +", "([a-z]+/)+"},
    {"group {3}", "([0-9]+\\.){3}[0-9]+"},
    {"pairs +", "^(\\w+=\\w+&?)+$"},
    {"words {}", "^(\\w+\\s?){1,200}$"},
};

void fill() noexcept {
    for (uint32_t r = 0; r < kRows; ++r) {
        const int a = std::snprintf(g_rows[0][r], sizeof(g_rows[0][r]), "%s", kShort[r % 8u]);
        const int b = std::snprintf(g_rows[1][r], sizeof(g_rows[1][r]), kMedium[r % 7u], r * 2654435761u % 100000u);
        g_len[0][r] = static_cast<uint32_t>(a);
        g_len[1][r] = static_cast<uint32_t>(b);
    }
    for (uint32_t r = 0; r < kLongRows; ++r) {
        uint32_t at = 0;
        for (uint32_t k = r * 37u; at < kLongLen; ++k) {   // each row adds 30 bytes or more
            at += static_cast<uint32_t>(std::snprintf(g_long[r] + at, kRowCap - at, "%s ", g_rows[1][k % kRows]));
        }
        g_len[2][r] = at;
    }
}

double pass(const CompiledPattern& cp, uint32_t size, uint64_t* hits) noexcept {
    const uint32_t rows = size == 2u ? kLongRows : kRows;
    *hits = 0;
    const auto t0 = Clock::now();
    for (uint32_t r = 0; r < rows; ++r) {
        MatchResult mr;
        const char* text = size == 2u ? g_long[r] : g_rows[size][r];
        *hits += regex_search(&cp, text, static_cast<int32_t>(g_len[size][r]), &mr) ? 1u : 0u;
    }
    return std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / rows;
}

void run(const Pattern& p) noexcept {
    CompiledPattern cp;
    if (!regex_compile(p.pat, static_cast<uint32_t>(std::strlen(p.pat)), &cp)) {
        std::printf("%-10s refused\n", p.name);
        return;
    }
    std::printf("%-10s", p.name);
    for (uint32_t size = 0; size < kSizes; ++size) {
        double best = 1e30;
        uint64_t hits = 0;
        for (uint32_t rep = 0; rep < kReps; ++rep) {
            const double ns = pass(cp, size, &hits);
            if (ns < best) best = ns;
        }
        std::printf("  %10.1f ns/row %4llu hits", best, static_cast<unsigned long long>(hits));
    }
    std::printf("\n");
}

}  // namespace

int main() {
    fill();
    for (const Pattern& p : kPatterns) run(p);
    return 0;
}
