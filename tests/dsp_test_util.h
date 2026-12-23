// dsp_test_util.h — shared by the kernels/dsp tests (MAXX-35, MAXX-63, MAXX-81): a seeded RNG, sine
// gain measurement, and an allocation counter. Include from exactly one translation unit per binary
// (it replaces the global operator new).
#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <vector>

inline std::atomic<uint64_t> g_new_calls{0};
void* operator new(std::size_t n) {
    g_new_calls.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(n == 0 ? 1 : n);
    if (p == nullptr) std::abort();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

// Marks a realtime section. Built with clang -fsanitize=realtime, any malloc, lock or blocking
// syscall inside aborts; everywhere else it is only the lambda.
#if defined(__clang__) && defined(__has_cpp_attribute)
#if __has_cpp_attribute(clang::nonblocking)
#define DSP_TEST_NONBLOCKING [[clang::nonblocking]]
#endif
#endif
#ifndef DSP_TEST_NONBLOCKING
#define DSP_TEST_NONBLOCKING
#endif

namespace dsp_test {

constexpr double kPi = 3.14159265358979323846;

// Platform-independent xorshift64*, uniform in [-1, 1).
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1ull) {}
    uint64_t bits() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    float next() { return static_cast<float>(bits() >> 40) / 8388608.0f - 1.0f; }
    float range(float lo, float hi) { return lo + (hi - lo) * 0.5f * (next() + 1.0f); }
};

// Magnitude of the component of y at hz over [from, y.size()), by projection on sin / cos.
inline double amplitude_at(const std::vector<float>& y, size_t from, double hz, double sr) {
    double c = 0.0, s = 0.0, w = 0.0;
    const double n = static_cast<double>(y.size() - from);
    for (size_t i = from; i < y.size(); ++i) {
        const double a = 2.0 * kPi * hz * static_cast<double>(i) / sr;
        const double h = 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i - from) / n);
        c += h * y[i] * std::cos(a);
        s += h * y[i] * std::sin(a);
        w += h;
    }
    return 2.0 * std::sqrt(c * c + s * s) / w;
}

inline double to_db(double v) { return 20.0 * std::log10(v > 1e-300 ? v : 1e-300); }

}  // namespace dsp_test
