// bolt/kernels/dsp/pair_hash.h — landmark pairs packed into 32 bits (MAXX-81).
//
// A. Wang, "An industrial-strength audio search algorithm", ISMIR 2003: each peak (anchor) is
// paired with a few later peaks in a target zone; (f1, f2, dt) is the hash and the anchor's frame
// the value. Fast and robust to noise, but tied to the tempo and pitch of the recording: for
// time- or pitch-scaled audio use quad_hash.h.
//
//   bits 31..22  f1    anchor bin        (10 bits)
//   bits 21..12  f2    target bin        (10 bits)
//   bits 11..0   dt    frames            (12 bits)
//
// Input: peaks as two parallel arrays, sorted by frame, then bin (peaks2d.h's order). Scalar and
// NEON paths are integer compares and give identical output. No allocation.

#pragma once

#include "bolt/kernels/dsp/dsp_isa.h"
#include "bolt/kernels/dsp/dsp_limits.h"

#include <cassert>
#include <cstdint>

#if BOLT_DSP_HAS_NEON
#include <arm_neon.h>
#endif

namespace bolt {
namespace dsp {

inline constexpr uint32_t kPairMaxBins = 1u << kPairFreqBits;

struct PairHashConfig {
    uint32_t dt_min = 1u;      // target zone, frames after the anchor, inclusive
    uint32_t dt_max = 200u;
    uint32_t df_max = 100u;    // |f2 - f1| in bins, inclusive
    uint32_t fan_out = 5u;     // targets per anchor, earliest first
};

struct PairHash {
    uint32_t hash;
    uint32_t frame;  // of the anchor
};

inline constexpr uint32_t pair_hash_pack(uint32_t f1, uint32_t f2, uint32_t dt) noexcept {
    return (f1 << (kPairFreqBits + kPairTimeBits)) | (f2 << kPairTimeBits) | dt;
}
inline constexpr uint32_t pair_hash_f1(uint32_t h) noexcept { return h >> (kPairFreqBits + kPairTimeBits); }
inline constexpr uint32_t pair_hash_f2(uint32_t h) noexcept { return (h >> kPairTimeBits) & ((1u << kPairFreqBits) - 1u); }
inline constexpr uint32_t pair_hash_dt(uint32_t h) noexcept { return h & ((1u << kPairTimeBits) - 1u); }

inline bool pair_hash_config_ok(const PairHashConfig& c) noexcept {
    return c.dt_min >= 1u && c.dt_min <= c.dt_max && c.dt_max < (1u << kPairTimeBits) &&
           c.fan_out >= 1u && c.fan_out <= kPairMaxFanOut;
}

template <class Isa>
struct PairHashOps;

// scan(): from peak j, collect up to `want` targets of an anchor at (t1, f1); returns the count.
template <>
struct PairHashOps<IsaScalar> {
    static uint32_t scan(const uint32_t* t, const uint32_t* f, uint32_t j, uint32_t n, uint32_t t1,
                         uint32_t f1, const PairHashConfig& c, uint32_t want, uint32_t* idx) noexcept {
        uint32_t got = 0u;
        for (; j < n && got < want && t[j] - t1 <= c.dt_max; ++j) {
            const uint32_t df = f[j] > f1 ? f[j] - f1 : f1 - f[j];
            if (t[j] - t1 >= c.dt_min && df <= c.df_max && f[j] < kPairMaxBins) idx[got++] = j;
        }
        return got;
    }
};

#if BOLT_DSP_HAS_NEON
template <>
struct PairHashOps<IsaNeon> {
    static uint32_t scan(const uint32_t* t, const uint32_t* f, uint32_t j, uint32_t n, uint32_t t1,
                         uint32_t f1, const PairHashConfig& c, uint32_t want, uint32_t* idx) noexcept {
        const uint32x4_t vt = vdupq_n_u32(t1), vf = vdupq_n_u32(f1), hi = vdupq_n_u32(c.dt_max);
        const uint32x4_t lo = vdupq_n_u32(c.dt_min), df = vdupq_n_u32(c.df_max);
        const uint32x4_t bins = vdupq_n_u32(kPairMaxBins);
        uint32_t got = 0u;
        for (; j + 4u <= n && got < want; j += 4u) {
            const uint32x4_t dt = vsubq_u32(vld1q_u32(t + j), vt);
            const uint32x4_t in = vcleq_u32(dt, hi);
            uint32x4_t ok = vandq_u32(in, vcgeq_u32(dt, lo));
            const uint32x4_t fj = vld1q_u32(f + j);
            ok = vandq_u32(ok, vcleq_u32(vabdq_u32(fj, vf), df));
            ok = vandq_u32(ok, vcltq_u32(fj, bins));
            if (vmaxvq_u32(ok) != 0u) {
                uint32_t lane[4];
                vst1q_u32(lane, ok);
                for (uint32_t k = 0; k < 4u && got < want; ++k) {
                    if (lane[k] != 0u) idx[got++] = j + k;
                }
            }
            if (vminvq_u32(in) == 0u) return got;  // sorted: the zone ended in this block
        }
        return got + PairHashOps<IsaScalar>::scan(t, f, j, n, t1, f1, c, want - got, idx + got);
    }
};
#endif  // BOLT_DSP_HAS_NEON

// Pairs of the anchors [begin, end) among n peaks into out[0..cap). Returns the count, stopping when
// `cap` is reached (cap = (end - begin) * fan_out always suffices), or 0 on a bad config. Streaming:
// call it for anchors whose zone is complete, i.e. frame[n - 1] > frame[end - 1] + dt_max. Peaks at
// bins past 1023 do not fit the hash: they are skipped and do not count towards fan_out.
template <class Isa = DefaultIsa>
inline uint32_t pair_hash_emit(const uint32_t* frame, const uint32_t* bin, uint32_t n, uint32_t begin,
                               uint32_t end, const PairHashConfig& c, PairHash* out,
                               uint32_t cap) noexcept {
    assert((frame != nullptr && bin != nullptr) || n == 0u);
    assert(begin <= end && end <= n && (out != nullptr || cap == 0u));
    if (!pair_hash_config_ok(c)) return 0u;
    uint32_t idx[kPairMaxFanOut];
    uint32_t count = 0u;
    for (uint32_t i = begin; i < end; ++i) {
        assert(i == 0u || frame[i] >= frame[i - 1u]);
        if (bin[i] >= kPairMaxBins) continue;
        const uint32_t got = PairHashOps<Isa>::scan(frame, bin, i + 1u, n, frame[i], bin[i], c, c.fan_out, idx);
        for (uint32_t k = 0; k < got; ++k) {
            assert(bin[idx[k]] < kPairMaxBins);
            if (count == cap) return count;
            out[count++] = PairHash{pair_hash_pack(bin[i], bin[idx[k]], frame[idx[k]] - frame[i]), frame[i]};
        }
    }
    return count;
}

}  // namespace dsp
}  // namespace bolt
