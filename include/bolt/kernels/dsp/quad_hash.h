// bolt/kernels/dsp/quad_hash.h — scale-invariant hashes of four peaks (MAXX-81).
//
// R. Sonnleitner, G. Widmer, "Quad-based audio fingerprinting robust to time and frequency
// scaling", DAFx 2014. Written from the paper. Peaks A (the root) and B span a box, A its earliest
// and lowest corner, B its latest and highest; C and D lie inside it, C not later than D. The hash
// is where C and D sit within the box, each coordinate in (0, 1]:
//
//   c_t = (C.t - A.t) / (B.t - A.t)    c_f = (C.f - A.f) / (B.f - A.f)    d_t, d_f likewise
//
// Playing the audio at another speed scales every t by one factor and another pitch scales every f by
// one factor, so the hash does not move. The record also keeps A and B - A: comparing B - A with the
// reference's gives the two scale factors, and A gives the position, for the verification step.
//
// The hash is four floats, meant for a range search with a tolerance (peaks move by a fraction of a
// frame or bin), not for an exact lookup. Use refined positions: frame + d_frame, bin + d_bin.
//
// Input: positions as two parallel float arrays sorted by time. The scalar and NEON paths do the
// same IEEE operations and give the same bits. The scalar one is the default on every platform: a box
// holds few candidates, and on an M5 Max it beat the NEON path by 5-20% from sparse to dense peaks
// (docs/research/2026-12-23-dsp-blocks-and-vocal-kernels.md). No allocation; work per root is bounded.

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

using QuadHashDefaultIsa = IsaScalar;  // measured, not an oversight: see the banner

struct QuadHashConfig {
    float    dt_min = 16.0f;     // box width B.t - A.t, frames, inclusive
    float    dt_max = 250.0f;
    float    df_min = 8.0f;      // box height B.f - A.f, bins, inclusive
    float    df_max = 160.0f;
    uint32_t per_box = 6u;       // quads taken from one (A, B)
    uint32_t per_root = 32u;     // quads taken from one A
};

struct QuadHash {
    float c_t, c_f, d_t, d_f;    // the hash
    float a_t, a_f;              // root position, frames and bins
    float b_dt, b_df;            // B - A, for scale recovery
};

inline bool quad_hash_config_ok(const QuadHashConfig& c) noexcept {
    return c.dt_min > 0.0f && c.dt_min <= c.dt_max && c.df_min > 0.0f && c.df_min <= c.df_max &&
           c.per_box >= 1u && c.per_root >= 1u && c.per_root <= kQuadMaxPerRoot;
}

template <class Isa>
struct QuadHashOps;

// inside(): of the candidates [0, n) at offsets (t, f) from A, those inside the box (0, 0)..(bt, bf];
// writes their normalised coordinates in order and returns the count.
template <>
struct QuadHashOps<IsaScalar> {
    static uint32_t inside(const float* t, const float* f, uint32_t from, uint32_t n, float bt, float bf,
                           float* u, float* v, uint32_t count) noexcept {
        for (uint32_t i = from; i < n; ++i) {
            u[count] = t[i] / bt;
            v[count] = f[i] / bf;
            count += static_cast<uint32_t>((t[i] > 0.0f) & (t[i] <= bt) & (f[i] > 0.0f) & (f[i] <= bf));
        }
        return count;
    }
};

#if BOLT_DSP_HAS_NEON
namespace quad_detail {

// Byte shuffle that moves the lanes set in a 4-bit mask to the front.
struct CompressTable {
    uint8_t b[16][16];
};
inline constexpr CompressTable make_compress_table() noexcept {
    CompressTable t{};
    for (uint32_t m = 0; m < 16u; ++m) {
        uint32_t to = 0u;
        for (uint32_t lane = 0; lane < 4u; ++lane) {
            if ((m >> lane & 1u) == 0u) continue;
            for (uint32_t k = 0; k < 4u; ++k) t.b[m][to++] = static_cast<uint8_t>(4u * lane + k);
        }
    }
    return t;
}
inline constexpr CompressTable kCompress = make_compress_table();

}  // namespace quad_detail

// Branchless: the inside test is a coin flip, and a skip-if-empty branch made this slower than the
// scalar loop. Works in whole blocks: reads up to 3 floats past n (masked out) and writes up to 3 past
// the count, hence the spare room in the caller's arrays.
template <>
struct QuadHashOps<IsaNeon> {
    static uint32_t inside(const float* t, const float* f, uint32_t from, uint32_t n, float bt, float bf,
                           float* u, float* v, uint32_t count) noexcept {
        static constexpr uint32_t kBit[4] = {1u, 2u, 4u, 8u}, kLane[4] = {0u, 1u, 2u, 3u};
        const float32x4_t vbt = vdupq_n_f32(bt), vbf = vdupq_n_f32(bf);
        const uint32x4_t end = vdupq_n_u32(n), step = vdupq_n_u32(4u);
        uint32x4_t index = vaddq_u32(vdupq_n_u32(from), vld1q_u32(kLane));
        for (uint32_t i = from; i < n; i += 4u) {
            const float32x4_t x = vld1q_f32(t + i), y = vld1q_f32(f + i);
            uint32x4_t in = vandq_u32(vcgtzq_f32(x), vcleq_f32(x, vbt));
            in = vandq_u32(in, vandq_u32(vcgtzq_f32(y), vcleq_f32(y, vbf)));
            in = vandq_u32(in, vcltq_u32(index, end));
            index = vaddq_u32(index, step);
            const uint32_t m = vaddvq_u32(vandq_u32(in, vld1q_u32(kBit)));
            const uint8x16_t shuffle = vld1q_u8(quad_detail::kCompress.b[m]);
            vst1q_f32(u + count, vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(vdivq_f32(x, vbt)), shuffle)));
            vst1q_f32(v + count, vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(vdivq_f32(y, vbf)), shuffle)));
            count += static_cast<uint32_t>(bolt_popcount64(m));
        }
        return count;
    }
};
#endif  // BOLT_DSP_HAS_NEON

namespace quad_detail {

// Offsets from peak `a` of the later peaks its boxes can use: 0 < dt <= dt_max, 0 < df <= df_max.
inline uint32_t gather(const float* t, const float* f, uint32_t n, uint32_t a, const QuadHashConfig& c,
                       float* ct, float* cf) noexcept {
    uint32_t m = 0u;
    for (uint32_t j = a + 1u; j < n && m < kQuadMaxCandidates; ++j) {
        const float dt = t[j] - t[a], df = f[j] - f[a];
        assert(dt >= 0.0f);
        if (dt > c.dt_max) break;
        ct[m] = dt;
        cf[m] = df;
        m += static_cast<uint32_t>((dt > 0.0f) & (df > 0.0f) & (df <= c.df_max));
    }
    return m;
}

}  // namespace quad_detail

// Quads rooted at peaks [begin, end) of n into out[0..cap). Order: by root, then B in time, then C
// and D in time. Returns the count, stopping at `cap` ((end - begin) * per_root always suffices), or
// 0 on a bad config. Streaming: hash a root once peaks up to its t + dt_max have arrived.
template <class Isa = QuadHashDefaultIsa>
inline uint32_t quad_hash_emit(const float* t, const float* f, uint32_t n, uint32_t begin, uint32_t end,
                               const QuadHashConfig& c, QuadHash* out, uint32_t cap) noexcept {
    assert((t != nullptr && f != nullptr) || n == 0u);
    assert(begin <= end && end <= n && (out != nullptr || cap == 0u));
    if (!quad_hash_config_ok(c)) return 0u;
    float ct[kQuadMaxCandidates + 4u], cf[kQuadMaxCandidates + 4u];  // + 4: whole-block reads and
    float u[kQuadMaxCandidates + 4u], v[kQuadMaxCandidates + 4u];    // branchless appends
    uint32_t count = 0u;
    for (uint32_t a = begin; a < end; ++a) {
        const uint32_t m = quad_detail::gather(t, f, n, a, c, ct, cf);
        for (uint32_t i = m; i < m + 4u; ++i) ct[i] = cf[i] = 0.0f;
        uint32_t of_root = 0u;
        for (uint32_t b = 2u; b < m && of_root < c.per_root; ++b) {
            if (ct[b] < c.dt_min || cf[b] < c.df_min) continue;
            const uint32_t in = QuadHashOps<Isa>::inside(ct, cf, 0u, b, ct[b], cf[b], u, v, 0u);
            uint32_t of_box = 0u;
            for (uint32_t i = 0; i + 1u < in; ++i) {
                for (uint32_t j = i + 1u; j < in && of_box < c.per_box && of_root < c.per_root; ++j) {
                    if (count == cap) return count;
                    out[count++] = QuadHash{u[i], v[i], u[j], v[j], t[a], f[a], ct[b], cf[b]};
                    ++of_box;
                    ++of_root;
                }
            }
        }
    }
    return count;
}

}  // namespace dsp
}  // namespace bolt
