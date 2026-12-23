// bolt/kernels/dsp/delay_line.h — a mono delay line over caller-owned memory (MAXX-35).
//
// Power-of-two length, so the wrap is a mask. The memory is never cleared on the audio thread:
// `written_` makes history not written since the last clear() read as silence, so clear() is O(1).
//
// Convention: tap(k) is the sample written k writes ago (k >= 1). For a delay of D frames read
// before writing: y = tap(D); write(x).
//
// Moved from music-maxxing src/core/dsp with its arithmetic unchanged (see dsp_math.h). Methods, not
// free functions: this is one inline cell of a per-sample loop, ticked thousands of times a block.

#pragma once

#include "bolt/kernels/dsp/dsp_limits.h"
#include "bolt/kernels/dsp/dsp_math.h"

#include <cassert>
#include <cstdint>

namespace bolt {
namespace dsp {

// Smallest power of two >= n, 1 <= n <= kDelayMaxFrames.
inline uint32_t pow2_at_least(uint32_t n) noexcept {
    assert(n >= 1u && n <= kDelayMaxFrames);
    uint32_t p = 1;
    while (p < n && p < kDelayMaxFrames) p <<= 1;
    return p;
}

class DelayLine {
public:
    // mem must hold `len` floats; len a power of two.
    void attach(float* mem, uint32_t len) noexcept {
        assert(mem != nullptr);
        assert(len >= 8u && len <= kDelayMaxFrames && (len & (len - 1u)) == 0u);
        buf_ = mem;
        mask_ = len - 1;
        clear();
    }
    uint32_t capacity() const noexcept { return mask_; }  // longest valid tap
    void clear() noexcept {
        w_ = 0;
        written_ = 0;
    }
    void write(float x) noexcept {
        assert(buf_ != nullptr && w_ <= mask_);
        buf_[w_] = x;
        w_ = (w_ + 1) & mask_;
        if (written_ <= mask_) ++written_;
    }
    float tap(uint32_t k) const noexcept {
        if (k == 0 || k > written_) return 0.0f;
        return buf_[(w_ - k) & mask_];
    }
    // Linear interpolation; d clamped to [1, capacity - 1].
    float read(float d) const noexcept {
        assert(mask_ >= 7u);
        d = clampf(d, 1.0f, static_cast<float>(mask_ - 1));
        const auto i = static_cast<uint32_t>(d);
        const float f = d - static_cast<float>(i);
        const float a = tap(i);
        return f == 0.0f ? a : a + (tap(i + 1) - a) * f;
    }
    // 4-point Hermite interpolation (smoother for modulated delays); d clamped to [2, capacity - 2].
    float read_hermite(float d) const noexcept {
        assert(mask_ >= 7u);
        d = clampf(d, 2.0f, static_cast<float>(mask_ - 2));
        const auto i = static_cast<uint32_t>(d);
        const float f = d - static_cast<float>(i);
        const float xm1 = tap(i - 1), x0 = tap(i), x1 = tap(i + 1), x2 = tap(i + 2);
        const float c1 = 0.5f * (x1 - xm1);
        const float c2 = xm1 - 2.5f * x0 + 2.0f * x1 - 0.5f * x2;
        const float c3 = 0.5f * (x2 - xm1) + 1.5f * (x0 - x1);
        return ((c3 * f + c2) * f + c1) * f + x0;
    }

private:
    float* buf_ = nullptr;
    uint32_t mask_ = 0;
    uint32_t w_ = 0;
    uint32_t written_ = 0;
};

// Schroeder allpass around a delay line: y = -g x + tap(D); line <- x + g y.
inline float schroeder_allpass(DelayLine& dl, float x, float d, float g) noexcept {
    const float delayed = d == static_cast<float>(static_cast<uint32_t>(d))
                              ? dl.tap(static_cast<uint32_t>(d))
                              : dl.read(d);
    const float v = undenormal(x + g * delayed);
    dl.write(v);
    return delayed - g * v;
}

}  // namespace dsp
}  // namespace bolt
