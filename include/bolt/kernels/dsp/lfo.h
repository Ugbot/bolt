// bolt/kernels/dsp/lfo.h — low-frequency oscillator shapes and phase (MAXX-35).
//
// Phase is in cycles. A free-running LFO advances a Phasor by rate / sr per frame. A tempo-synced one
// is evaluated from the absolute beat position (beat_phase), so it locks to the grid and follows
// tempo changes with no drift. Moved from music-maxxing src/core/dsp, arithmetic unchanged.

#pragma once

#include "bolt/kernels/dsp/dsp_math.h"

#include <cassert>
#include <cmath>
#include <cstdint>

namespace bolt {
namespace dsp {

enum class LfoShape : uint8_t { Sine, Triangle, Square, SawUp, SawDown, Count };

// Unipolar 0..1 shapes; phase any real. Sine starts at 0 at phase 0 (cosine-shaped dip), so a
// tremolo at phase 0 starts quiet and rises: matches Sonic Pi's slicer/wobble "phase 0 = start".
inline float lfo_unipolar(LfoShape s, float phase, float pulse_width = 0.5f) noexcept {
    const float p = phase - std::floor(phase);
    switch (s) {
        case LfoShape::Sine: return 0.5f - 0.5f * cos2pi(p);
        case LfoShape::Triangle: return p < 0.5f ? 2.0f * p : 2.0f - 2.0f * p;
        case LfoShape::Square: return p < pulse_width ? 1.0f : 0.0f;
        case LfoShape::SawUp: return p;
        case LfoShape::SawDown: return 1.0f - p;
        case LfoShape::Count: break;
    }
    return 0.0f;
}

inline LfoShape lfo_shape_from(float v) noexcept {
    const float r = v + 0.5f;  // range first: casting NaN or a huge value to an integer is undefined
    if (!(r >= 1.0f)) return LfoShape::Sine;
    if (r >= static_cast<float>(LfoShape::Count)) return LfoShape::SawDown;
    return static_cast<LfoShape>(static_cast<uint8_t>(r));
}

// Phase of a beat-synced LFO with period `period_beats` at absolute beat `beat`, plus offset (cycles).
inline float beat_phase(double beat, float period_beats, float offset) noexcept {
    const double per = period_beats > 1e-4f ? static_cast<double>(period_beats) : 1e-4;
    // +1e-9 cycles: a boundary that falls exactly on a frame (0.25 beats at 120 bpm / 48 kHz) lands on
    // that frame despite the rounding in beat / per; far below one frame at any musical rate.
    double ph = beat / per + static_cast<double>(offset) + 1e-9;
    ph -= std::floor(ph);
    return static_cast<float>(ph);
}

struct Phasor {
    float phase = 0.0f;
    float tick(float inc) noexcept {
        assert(phase >= 0.0f && phase <= 1.0f);
        const float p = phase;
        phase += inc;
        phase -= std::floor(phase);
        return p;
    }
};

}  // namespace dsp
}  // namespace bolt
