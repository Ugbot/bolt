// bench_unicode_normalize.cpp — bolt::unicode UAX #15 normalisation throughput (G2CHK-1360).
//
// 1 thread, MB/s of input. memcpy is the reference row: ASCII and
// already-normalised input take the fast paths (utf8_is_ascii + memcpy, or the
// quick-check scan + one prefix copy) and should sit close to it. The other
// rows are the slow path: decomposed Latin to NFC, precomposed Latin to NFD,
// Hangul syllables to NFD and back, and compatibility text to NFKC.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "bolt/unicode/bolt_unicode.h"

namespace {

using namespace bolt::unicode;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kInBytes = 1u << 20;
constexpr uint32_t kReps = 32;

char g_in[kInBytes + 64];
char g_out[kInBytes * 12 + 1024];

double ns_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
}

// Fills g_in by repeating the UTF-8 encoding of cps; returns the byte length
// (a whole number of repetitions, <= kInBytes).
uint32_t fill(const uint32_t* cps, uint32_t n) {
    char unit[256];
    uint32_t u = 0;
    for (uint32_t i = 0; i < n; ++i) u += utf8_encode(cps[i], unit + u);
    uint32_t len = 0;
    while (len + u <= kInBytes) {
        memcpy(g_in + len, unit, u);
        len += u;
    }
    return len;
}

template <typename F>
void run(const char* name, uint32_t len, F f) {
    uint64_t sink = 0;
    const char* volatile vin = g_in;   // re-read each pass, so the call is not hoisted
    const Clock::time_point t0 = Clock::now();
    for (uint32_t r = 0; r < kReps; ++r) sink += static_cast<uint64_t>(f(vin, len));
    const double s = ns_since(t0) / 1e9;
    std::printf("%-46s %9.1f MB/s  (out %llu B)\n", name, double(len) * kReps / s / 1e6,
                static_cast<unsigned long long>(sink / kReps));
}

void row(const char* name, NormForm f, uint32_t len) {
    run(name, len, [f](const char* in, uint32_t n) {
        return nf_normalize(f, in, n, g_out, static_cast<uint32_t>(sizeof g_out));
    });
}

void memcpy_row(const char* name, uint32_t len) {
    run(name, len, [](const char* in, uint32_t n) {
        memcpy(g_out, in, n);
        return int64_t(g_out[n / 2]) + n;
    });
}

}  // namespace

int main() {
    std::printf("bench_unicode_normalize (Unicode %s, %u KiB input, %u reps)\n", kUnicodeVersion, kInBytes >> 10,
                kReps);

    const uint32_t ascii[] = {'T', 'h', 'e', ' ', 'q', 'u', 'i', 'c', 'k', ' ', 'f', 'o', 'x', '.', ' '};
    uint32_t len = fill(ascii, sizeof ascii / sizeof ascii[0]);
    memcpy_row("memcpy (ASCII)", len);
    row("NFC  ASCII", NormForm::kNFC, len);
    row("NFKD ASCII", NormForm::kNFKD, len);

    // Polish, precomposed: already NFC.
    const uint32_t pl[] = {'Z', 0x0105, 'b', 0x0119, ' ', 0x0141, 0x00F3, 'd', 0x017A, ' ', 'k', 'r', 'a', 'd', 'z',
                           'i', 'e', 0x017C, ' '};
    len = fill(pl, sizeof pl / sizeof pl[0]);
    memcpy_row("memcpy (Polish NFC)", len);
    row("NFC  Polish, already NFC (fast path)", NormForm::kNFC, len);
    row("NFKC Polish, already NFC (fast path)", NormForm::kNFKC, len);
    row("NFD  Polish precomposed -> decomposed", NormForm::kNFD, len);

    // Same text decomposed: NFC has to compose it.
    const uint32_t pld[] = {'Z', 'a', 0x0328, 'b', 'e', 0x0328, ' ', 0x0141, 'o', 0x0301, 'd', 'z', 0x0301, ' ',
                            'k', 'r', 'a', 'd', 'z', 'i', 'e', 'z', 0x0307, ' '};
    len = fill(pld, sizeof pld / sizeof pld[0]);
    row("NFD  Polish decomposed, already NFD (fast path)", NormForm::kNFD, len);
    row("NFC  Polish decomposed -> composed", NormForm::kNFC, len);

    // Greek with tonos (precomposed) and Vietnamese stacked marks.
    const uint32_t vi[] = {'T', 0x1EBF, 'n', 'g', ' ', 'V', 'i', 0x1EC7, 't', ' ', 0x1F00, 0x0345, 0x0390, ' '};
    len = fill(vi, sizeof vi / sizeof vi[0]);
    row("NFC  Vietnamese/Greek", NormForm::kNFC, len);
    row("NFD  Vietnamese/Greek", NormForm::kNFD, len);

    // Hangul syllables (algorithmic).
    const uint32_t ko[] = {0xD55C, 0xAD6D, 0xC5B4, ' ', 0xAC00, 0xB098, 0xB2E4, ' '};
    len = fill(ko, sizeof ko / sizeof ko[0]);
    row("NFC  Hangul syllables (fast path)", NormForm::kNFC, len);
    row("NFD  Hangul syllables -> jamo", NormForm::kNFD, len);

    // Compatibility characters: full-width, ligatures, circled digits.
    const uint32_t cx[] = {0xFF21, 0xFF42, 0xFB01, 0x2460, 0x3392, 0x00BD, ' ', 'a', 'b', 'c', ' '};
    len = fill(cx, sizeof cx / sizeof cx[0]);
    row("NFC  compatibility chars (fast path)", NormForm::kNFC, len);
    row("NFKC compatibility chars", NormForm::kNFKC, len);
    row("NFKD compatibility chars", NormForm::kNFKD, len);
    return 0;
}
