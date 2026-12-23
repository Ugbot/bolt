// bolt/kernels/dsp/oversample.h — 2x and 4x oversampling around a nonlinearity (MAXX-35).
//
// Linear-phase 63-tap halfband FIR (Kaiser, beta 8.5). Up then down at 2x delays by exactly
// kHalfbandLatency base-rate frames; 4x (two cascaded stages) by 1.5 times that, a half-integer.
// Moved from music-maxxing src/core/dsp, arithmetic unchanged.

#pragma once

#include "bolt/kernels/dsp/dsp_math.h"

#include <cassert>
#include <cstdint>

namespace bolt {
namespace dsp {

inline constexpr uint32_t kHalfbandTaps = 16;  // nonzero odd taps per side (M)
inline constexpr uint32_t kHalfbandLatency = 2 * kHalfbandTaps - 1;
inline constexpr float kHalfbandCentre = 0.49999917808f;
inline constexpr float kHalfband[kHalfbandTaps] = {
    3.1698967054e-01f, -1.0220161516e-01f, 5.7346348635e-02f, -3.7007074047e-02f,
    2.5090007841e-02f, -1.7233183840e-02f, 1.1759318196e-02f, -7.8678177924e-03f,
    5.1064739903e-03f, -3.1812515238e-03f, 1.8792537370e-03f, -1.0357217318e-03f,
    5.1963893569e-04f, -2.2725664194e-04f, 7.8649998144e-05f, -1.5030175951e-05f,
};

class Oversampler2x {
public:
    void reset() noexcept { *this = Oversampler2x{}; }

    // One base-rate sample in, two 2x-rate samples out.
    void up(float x, float& y0, float& y1) noexcept {
        constexpr uint32_t L = 2 * kHalfbandTaps;
        ui_ = (ui_ + 1) % L;
        uh_[ui_] = x;
        uh_[ui_ + L] = x;
        assert(ui_ < L);
        const float* w = uh_ + ui_ + 1;  // w[0] oldest .. w[L-1] = x
        constexpr uint32_t M = kHalfbandTaps;
        float acc = 0.0f;
        for (uint32_t j = 1; j <= M; ++j) acc += kHalfband[j - 1] * (w[M - j] + w[M - 1 + j]);
        y0 = w[M - 1];
        y1 = 2.0f * acc;
    }

    // Two 2x-rate samples in, one base-rate sample out.
    float down(float v0, float v1) noexcept {
        constexpr uint32_t L = 4 * kHalfbandTaps;
        di_ = (di_ + 1) % L;
        dh_[di_] = v0;
        dh_[di_ + L] = v0;
        di_ = (di_ + 1) % L;
        dh_[di_] = v1;
        dh_[di_ + L] = v1;
        assert(di_ < L);
        const float* w = dh_ + di_ + 1;  // w[L-1] = v1
        constexpr uint32_t C = 2 * kHalfbandTaps;
        float acc = kHalfbandCentre * w[C];
        for (uint32_t j = 1; j <= kHalfbandTaps; ++j) acc += kHalfband[j - 1] * (w[C - (2 * j - 1)] + w[C + (2 * j - 1)]);
        return undenormal(acc);
    }

private:
    float uh_[4 * kHalfbandTaps] = {};
    float dh_[8 * kHalfbandTaps] = {};
    uint32_t ui_ = 0;
    uint32_t di_ = 0;
};

// 4x by two cascaded Oversampler2x stages (base <-> 2x <-> 4x). process() runs `f` on the four 4x-rate
// samples of one base-rate input, in time order, and returns the base-rate output. Latency: the outer
// stage's kHalfbandLatency plus half the inner stage's, in base frames. Shared by the guitar voices' amps.
class Oversampler4x {
public:
    void reset() noexcept {
        outer_.reset();
        inner_.reset();
    }
    template <class F>
    float process(float x, F&& f) noexcept {
        float u[2];
        outer_.up(x, u[0], u[1]);
        for (float& h : u) {
            float q[2];
            inner_.up(h, q[0], q[1]);
            for (float& v : q) v = f(v);
            h = inner_.down(q[0], q[1]);
        }
        return outer_.down(u[0], u[1]);
    }

private:
    Oversampler2x outer_;
    Oversampler2x inner_;
};

}  // namespace dsp
}  // namespace bolt
