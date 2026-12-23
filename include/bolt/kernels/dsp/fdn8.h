// bolt/kernels/dsp/fdn8.h — 8-line feedback delay network, the core of a hall reverb (MAXX-35).
//
// Mono in, stereo out: 4 Schroeder allpass diffusers, then 8 mutually prime delay lines mixed by a
// Hadamard matrix (orthogonal, so the loop's energy is set by the line gains alone). Each line's gain
// is 10^(-3 len / (sr rt60)), so every line decays 60 dB in rt60 seconds; a one-pole low-pass per line
// makes the highs die sooner. Even lines feed the left output, odd ones the right.
//
// Optionally the first two lines pass through pitch shifters inside the loop (shimmer): each pass
// round the loop shifts the tail once more.
//
// Memory: Fdn8::floats(sr) floats from the caller, given to init(). Nothing allocates after that.
// Moved from music-maxxing src/core/fx_space.cpp with its arithmetic unchanged (see dsp_math.h).

#pragma once

#include "bolt/kernels/dsp/delay_line.h"
#include "bolt/kernels/dsp/dsp_math.h"
#include "bolt/kernels/dsp/pitch_shifter.h"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace bolt {
namespace dsp {

// Orthonormal 8-point Hadamard transform in place.
inline void hadamard8(float* x) noexcept {
    assert(x != nullptr);
    for (uint32_t h = 1; h < 8; h <<= 1) {
        for (uint32_t i = 0; i < 8; i += h << 1) {
            for (uint32_t j = i; j < i + h; ++j) {
                const float a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
    }
    constexpr float kNorm = 0.35355339059f;  // 1 / sqrt(8)
    for (uint32_t i = 0; i < 8; ++i) x[i] *= kNorm;
}

struct Fdn8 {
    static constexpr uint32_t kLines = 8;
    static constexpr uint32_t kDiffusers = 4;
    static constexpr float kLineLen[kLines] = {2903, 3329, 3719, 4201, 4637, 5059, 5501, 5953};  // at 48 kHz, size 1
    static constexpr float kDiffuserLen[kDiffusers] = {211, 157, 563, 409};

    DelayLine line[kLines], diff[kDiffusers];
    float len[kLines] = {};
    float gain[kLines] = {};
    float lp[kLines] = {};
    float damp_a = 0.0f;
    float sr = 48000.0f;
    float cached_rt = -1.0f, cached_size = -1.0f, cached_damp = -1.0f;

    static uint32_t frames_for(float frames) noexcept {
        return pow2_at_least(static_cast<uint32_t>(frames) + 8);
    }

    // Floats of delay memory init() needs at this sample rate.
    static size_t floats(float rate) noexcept {
        assert(rate > 0.0f && rate <= 768000.0f);
        const float s = rate / 48000.0f;
        size_t used = 0;
        for (float l : kLineLen) used += frames_for(l * s);
        for (float l : kDiffuserLen) used += frames_for(l * s);
        return used;
    }

    // Carve the lines out of mem[0 .. floats(rate)). Build time.
    void init(float rate, float* mem) noexcept {
        assert(mem != nullptr);
        sr = rate;
        const float s = rate / 48000.0f;
        size_t used = 0;
        for (uint32_t i = 0; i < kLines; ++i) {
            const uint32_t n = frames_for(kLineLen[i] * s);
            line[i].attach(mem + used, n);
            used += n;
        }
        for (uint32_t i = 0; i < kDiffusers; ++i) {
            const uint32_t n = frames_for(kDiffuserLen[i] * s);
            diff[i].attach(mem + used, n);
            used += n;
        }
        assert(used == floats(rate));
        reset();  // a second init() at another rate must not keep the old line lengths and gains
    }

    void reset() noexcept {
        for (DelayLine& l : line) l.clear();
        for (DelayLine& l : diff) l.clear();
        for (float& v : lp) v = 0.0f;
        cached_rt = cached_size = cached_damp = -1.0f;
    }

    // rt60 in seconds, size in (0, 1], damp 0..1. Costs 8 exp2 when a value changed, else nothing.
    void set_decay(float rt60, float size, float damp) noexcept {
        assert(rt60 > 0.0f && size > 0.0f && size <= 1.0f);
        assert(damp >= 0.0f && damp <= 1.0f);
        if (rt60 == cached_rt && size == cached_size && damp == cached_damp) return;
        cached_rt = rt60;
        cached_size = size;
        cached_damp = damp;
        const float s = sr / 48000.0f;
        for (uint32_t i = 0; i < kLines; ++i) {
            len[i] = std::floor(kLineLen[i] * s * size);
            gain[i] = std::exp2(-3.0f * 3.32192809489f * len[i] / (sr * rt60));
        }
        damp_a = 0.85f * damp;
    }

    // One sample. With `shift` (two shifters, or nullptr) the first two lines are crossfaded towards
    // their pitch-shifted selves by `shimmer` (0..1) inside the loop; ratio and window as in
    // PitchShifter::tick.
    void tick(float x, float rt60, float size, float damp, float& out_l, float& out_r, PitchShifter* shift,
              float shimmer, float ratio, float window) noexcept {
        set_decay(rt60, size, damp);
        for (uint32_t k = 0; k < kDiffusers; ++k) {
            x = schroeder_allpass(diff[k], x, std::floor(kDiffuserLen[k] * sr / 48000.0f), 0.7f);
        }
        float y[kLines];
        for (uint32_t i = 0; i < kLines; ++i) {
            const float d = line[i].tap(static_cast<uint32_t>(len[i]));
            lp[i] = undenormal(d + damp_a * (lp[i] - d));
            y[i] = lp[i];
        }
        if (shift != nullptr && shimmer > 0.0f) {
            for (uint32_t i = 0; i < 2; ++i) y[i] += shimmer * (shift[i].tick(y[i], ratio, window) - y[i]);
        }
        out_l = 2.0f * (y[0] - y[2] + y[4] - y[6]);
        out_r = 2.0f * (y[1] - y[3] + y[5] - y[7]);
        float m[kLines];
        for (uint32_t i = 0; i < kLines; ++i) m[i] = y[i] * gain[i];
        hadamard8(m);
        for (uint32_t i = 0; i < kLines; ++i) line[i].write(undenormal(m[i] + ((i & 1u) != 0 ? -0.5f : 0.5f) * x));
    }
};

}  // namespace dsp
}  // namespace bolt
