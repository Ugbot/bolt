// bolt/kernels/dsp/hilbert.h — IIR Hilbert transformer (MAXX-35).
//
// Two chains of four 2nd-order allpasses whose outputs are about 90 degrees apart from 20 Hz to near
// 0.45 fs (Olli Niemitalo's published coefficients). Used for single-sideband frequency shifting:
// out = re cos(w t) - im sin(w t). Both outputs are allpassed, so only their relation is meaningful.
// Moved from music-maxxing src/core/dsp, arithmetic unchanged.

#pragma once

#include "bolt/kernels/dsp/dsp_math.h"

#include <cassert>
#include <cstdint>

namespace bolt {
namespace dsp {

class Hilbert {
public:
    // in -> (re, im): im lags re by 90 degrees (chain A delayed one sample; verified 20 Hz..20 kHz at
    // 48 kHz within +-2 degrees).
    void tick(float x, float& re, float& im) noexcept {
        float a = x, b = x;
        for (int i = 0; i < 4; ++i) a = stage(sa_[i], kA[i], a);
        for (int i = 0; i < 4; ++i) b = stage(sb_[i], kB[i], b);
        re = b;
        im = a_delay_;
        a_delay_ = a;
    }
    void reset() noexcept { *this = Hilbert{}; }

private:
    struct St {
        float x1 = 0.0f, x2 = 0.0f, y1 = 0.0f, y2 = 0.0f;
    };
    static float stage(St& s, float c, float x) noexcept {
        const float y = c * (x + s.y2) - s.x2;
        s.x2 = s.x1;
        s.x1 = x;
        s.y2 = s.y1;
        s.y1 = undenormal(y);
        return y;
    }
    // Squared coefficients of the published a values.
    static constexpr float kA[4] = {0.6923878f * 0.6923878f, 0.9360654322959f * 0.9360654322959f,
                                    0.9882295226860f * 0.9882295226860f, 0.9987488452737f * 0.9987488452737f};
    static constexpr float kB[4] = {0.4021921162426f * 0.4021921162426f, 0.8561710882420f * 0.8561710882420f,
                                    0.9722909545651f * 0.9722909545651f, 0.9952884791278f * 0.9952884791278f};
    St sa_[4], sb_[4];
    float a_delay_ = 0.0f;
};

}  // namespace dsp
}  // namespace bolt
