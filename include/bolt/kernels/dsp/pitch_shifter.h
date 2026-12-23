// bolt/kernels/dsp/pitch_shifter.h — delay-line pitch shifter (MAXX-35).
//
// Two read heads half a window apart sweep the delay at slope (1 - ratio), crossfaded with
// complementary sin^2 windows that are zero where a head jumps. The read pointer moves at exactly
// `ratio`, so the pitch is exact; the price is a gentle flutter at the window rate on sustained tones
// (the classic "whammy" character). Causal and cheap, for use inside a loop such as a shimmer reverb;
// stretch.h is the clean one. Moved from music-maxxing src/core/dsp, arithmetic unchanged.

#pragma once

#include "bolt/kernels/dsp/delay_line.h"
#include "bolt/kernels/dsp/dsp_limits.h"
#include "bolt/kernels/dsp/dsp_math.h"

#include <cassert>
#include <cmath>
#include <cstdint>

namespace bolt {
namespace dsp {

class PitchShifter {
public:
    void attach(float* mem, uint32_t len) noexcept { line_.attach(mem, len); phase_ = 0.0f; }
    void reset() noexcept {
        line_.clear();
        phase_ = 0.0f;
    }
    uint32_t capacity() const noexcept { return line_.capacity(); }
    // ratio = 2^(semitones/12); window in frames (clamped to the line).
    float tick(float x, float ratio, float window) noexcept {
        assert(line_.capacity() >= 127u);  // room for the shortest window (64) and the interpolator
        assert(ratio > 0.0f);
        const float wmax = static_cast<float>(line_.capacity()) - 8.0f;
        const float w = clampf(window, 64.0f, wmax);
        line_.write(x);
        const float p1 = phase_;
        float p2 = phase_ + 0.5f;
        if (p2 >= 1.0f) p2 -= 1.0f;
        const float s1 = sin2pi(0.5f * p1);
        const float s2 = sin2pi(0.5f * p2);
        const float y = s1 * s1 * line_.read_hermite(3.0f + p1 * w) + s2 * s2 * line_.read_hermite(3.0f + p2 * w);
        phase_ += (1.0f - ratio) / w;
        phase_ -= std::floor(phase_);
        return y;
    }

private:
    DelayLine line_;
    float phase_ = 0.0f;
};

}  // namespace dsp
}  // namespace bolt
