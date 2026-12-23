// bolt/kernels/dsp/envelope.h — envelope follower with separate attack and release (MAXX-35).
// Moved from music-maxxing src/core/dsp, arithmetic unchanged.

#pragma once

#include "bolt/kernels/dsp/dsp_math.h"

#include <cassert>
#include <cmath>
#include <cstdint>

namespace bolt {
namespace dsp {

// Coefficient for a one-pole reaching 1 - 1/e in `seconds`.
inline float env_coef(float seconds, float sr) noexcept {
    assert(sr > 0.0f);
    if (!(seconds > 0.0f)) return 1.0f;
    return 1.0f - std::exp(-1.0f / (seconds * sr));
}

struct EnvFollower {
    float env = 0.0f;
    // x is a level (|x| or x^2); att / rel from env_coef.
    float tick(float x, float att, float rel) noexcept {
        assert(att >= 0.0f && att <= 1.0f);
        assert(rel >= 0.0f && rel <= 1.0f);
        env += (x > env ? att : rel) * (x - env);
        env = undenormal(env);
        return env;
    }
};

}  // namespace dsp
}  // namespace bolt
