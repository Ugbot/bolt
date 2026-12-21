// nn_test_util.h — shared helpers for the bolt::nn tests: a seeded RNG and a
// slot runner that runs every slot inline in reverse order (a stand-in for
// any thread interleaving).

#pragma once

#include "bolt/nn/nn_parallel.h"

#include <cstdint>
#include <vector>

namespace nn_test {

inline std::vector<float> rand_vec(uint64_t n, uint64_t seed, float lo = -1.0f, float hi = 1.0f) {
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1u;
    std::vector<float> v(n);
    for (auto& x : v) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const float u = static_cast<float>((s >> 40) & 0xFFFFFFu) / 16777216.0f;
        x = lo + (hi - lo) * u;
    }
    return v;
}

inline void reverse_run(void*, bolt::nn::NnSlotFn fn, void* ctx, uint32_t num_slots) noexcept {
    for (uint32_t s = num_slots; s-- > 0u;) fn(ctx, s, num_slots);
}

inline bolt::nn::NnParallel reverse_par(uint32_t slots) {
    return bolt::nn::NnParallel{nullptr, &reverse_run, slots};
}

}  // namespace nn_test
