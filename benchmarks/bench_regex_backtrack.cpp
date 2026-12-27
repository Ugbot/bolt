// bench_regex_backtrack.cpp — regex_search over a column of rows, the
// capture-group backtracking engine (G2CHK-1487).
//
// 1 thread. ns/row, best of kReps, for patterns without a repeated group (the
// ClickBench Q29 host pattern first), then for patterns with one. The hit
// count is printed so that two builds can be checked for the same answers.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "bolt/kernels/bolt_regex.h"

namespace {

using namespace bolt::kernels::regex;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kRows = 1u << 12;
constexpr uint32_t kRowCap = 128;
constexpr uint32_t kReps = 25;

char     g_rows[kRows][kRowCap];
uint32_t g_len[kRows];

const char* const kUrls[] = {
    "http://www.example.com/catalog/item?id=%u&ref=mail",
    "https://news.site%u.org/2013/07/politics/index.html",
    "http://video.yandex.ru/search?text=cats&p=%u",
    "error %u: connection to 10.0.0.12 refused",
    "https://%u.cdn.example.net/a/b/c/d/e.png",
    "user_%u@mail.example.com signed in",
};

struct Pattern { const char* name; const char* pat; };
const Pattern kPatterns[] = {
    {"q29 host", "^https?://(?:www\\.)?([^/]+)/.*$"},
    {"literal", "example"},
    {"class run", "[0-9]+"},
    {"key=value", "([a-z]+)=([^&]*)"},
    {"email", "(\\w+)@(\\w+)\\.com"},
    {"dot star", "^(.*)/(.*)$"},
    {"lazy", "://(.+?)/"},
    {"no match", "zz+top"},
    {"group ?", "^(https?://)?([^/]+)"},
    {"group +", "([a-z]+/)+"},
    {"group {3}", "([0-9]+\\.){3}[0-9]+"},
};

void fill() noexcept {
    for (uint32_t r = 0; r < kRows; ++r) {
        const int n = std::snprintf(g_rows[r], kRowCap, kUrls[r % 6u], r * 2654435761u % 100000u);
        g_len[r] = static_cast<uint32_t>(n);
    }
}

void run(const Pattern& p) noexcept {
    CompiledPattern cp;
    if (!regex_compile(p.pat, static_cast<uint32_t>(std::strlen(p.pat)), &cp)) {
        std::printf("%-10s refused\n", p.name);
        return;
    }
    double best = 1e30;
    uint64_t hits = 0;
    for (uint32_t rep = 0; rep < kReps; ++rep) {
        hits = 0;
        const auto t0 = Clock::now();
        for (uint32_t r = 0; r < kRows; ++r) {
            MatchResult mr;
            hits += regex_search(&cp, g_rows[r], static_cast<int32_t>(g_len[r]), &mr) ? 1u : 0u;
        }
        const double ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / kRows;
        if (ns < best) best = ns;
    }
    std::printf("%-10s %8.1f ns/row  hits %llu\n", p.name, best, static_cast<unsigned long long>(hits));
}

}  // namespace

int main() {
    fill();
    for (const Pattern& p : kPatterns) run(p);
    return 0;
}
