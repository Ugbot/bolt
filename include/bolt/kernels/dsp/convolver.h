// bolt/kernels/dsp/convolver.h — partitioned FFT convolution with an impulse response, for realtime audio
// (MAXX-65): no added latency, fixed memory, even work.
//
// y[n] = sum_j h[j] * x[n - j], for a response h of up to block * (max_parts + 1) taps. The block length B
// is a power of two.
//
//   head   taps [0, B): summed directly, sample by sample. This is what makes the latency zero.
//   tail   taps [B, ...) in partitions of B, by overlap-save with real FFTs of 2B points (uniform
//          partitions, frequency-domain delay line: W. G. Gardner, "Efficient convolution without
//          input-output delay", JAES 43(3), 1995).
//
// Work. When a block of B input samples is complete, the tail of the next B outputs needs one forward FFT,
// the first partition's products and one inverse FFT. The products of every other partition only involve
// older blocks, so they are done during the block before, a share with each sample. Hence:
//   * a call of k * B frames does exactly the same work every time;
//   * a call that ends inside a block does its share of the products to within one partition, and the one
//     that completes a block adds one FFT pair of 2B points, whatever the length of the response.
// Until max_parts blocks have been heard there is less to do, never more.
//
// Changing the response. conv_set_ir() starts at the next block boundary and crossfades over fade_blocks
// blocks. Both responses run meanwhile (twice the products and inverse FFTs, one block to prepare and
// then the fade); the input's spectra are shared, so the new response sounds as if it had always been
// there. The old one must stay alive until conv_uses() says it is no longer read.
//
// Determinism: the output bits depend on the input and the response, and on where in the block a
// response was set; never on how the input is cut into calls.
//
// One channel per Convolver. Memory comes from a bolt::Arena in the make_ functions; conv_ir_load() is
// for the control side (one FFT per partition); the functions marked BOLT_DSP_NONBLOCKING never allocate,
// lock, log or make a syscall. A NaN or infinity in the input is gone from the output once the
// response's length has passed (rounded up to a block): there is no feedback anywhere.

#pragma once

#include "bolt/bolt_arena.h"
#include "bolt/bolt_port.h"
#include "bolt/kernels/dsp/dsp_isa.h"
#include "bolt/kernels/dsp/dsp_limits.h"
#include "bolt/kernels/dsp/dsp_rt.h"
#include "bolt/kernels/dsp/fft.h"

#if BOLT_DSP_HAS_NEON
#include <arm_neon.h>
#endif

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>

BOLT_DSP_RT_BEGIN

namespace bolt {
namespace dsp {

// A response, ready to run. Read-only while any Convolver uses it; any number may, on any threads.
struct ConvIr {
    uint32_t block;      // B
    uint32_t stride;     // floats per spectrum row: B + 1 bins, padded
    uint32_t max_parts;  // tail partitions there is room for
    uint32_t parts;      // tail partitions in use
    uint32_t taps;       // 0 = nothing loaded: silence
    float*   head;       // taps [0, B) backwards
    float*   re;         // max_parts rows
    float*   im;
};

struct Convolver {
    uint32_t     block;
    uint32_t     stride;
    uint32_t     max_parts;
    uint32_t     pos;       // samples of the current block taken, < block
    uint32_t     newest;    // row of the last complete block's spectrum
    uint32_t     heard;     // rows written since the reset, at most max_parts
    uint32_t     fade_len;  // samples of the running fade
    uint32_t     fade_pos;
    uint32_t     pending_blocks;
    enum class Fade : uint32_t { None, Preparing, Running } fade;
    RealFftPlan* plan;      // 2B points
    float*       in;        // the last block, then the current one
    float*       re;        // max_parts rows of input spectra, a ring
    float*       im;
    struct Voice {
        const ConvIr* ir;
        float*        acc_re;  // products for the next block
        float*        acc_im;
        float*        tail;    // the current block's tail: samples [B, 2B) of the inverse FFT
        uint32_t      done;    // partitions summed into acc so far, counted from partition 1
    } voice[2];             // [0] sounds; [1] is the one being faded to
    const ConvIr* pending;  // begins at the next block boundary with no change under way
    bool          has_pending;
};

namespace conv_detail {

inline constexpr uint32_t kPad = 16u;  // floats: a cache line

inline uint32_t row_floats(uint32_t block) noexcept { return block + kPad; }

inline bool size_ok(uint32_t block, uint32_t max_parts) noexcept {
    return fft_detail::is_pow2(block) && block >= kConvMinBlock && block <= kConvMaxBlock && max_parts > 0u &&
           (uint64_t{max_parts} + 1u) * block <= kConvMaxTaps;
}

inline float* zeroed(::bolt::Arena* arena, uint64_t n) noexcept {
    assert(n > 0u && n <= 2u * uint64_t{kConvMaxTaps} * kPad);
    float* p = static_cast<float*>(arena->allocate(sizeof(float) * static_cast<size_t>(n), 64));
    if (p != nullptr) std::memset(p, 0, sizeof(float) * static_cast<size_t>(n));
    return p;
}

template <class Isa>
struct Ops {
    // sum a[i] * b[i]; n is a multiple of 8.
    static float dot(const float* BOLT_RESTRICT a, const float* BOLT_RESTRICT b, uint32_t n) noexcept {
        float s[8] = {};
        for (uint32_t i = 0; i < n; i += 8u) {
            for (uint32_t k = 0; k < 8u; ++k) s[k] += a[i + k] * b[i + k];
        }
        return ((s[0] + s[4]) + (s[1] + s[5])) + ((s[2] + s[6]) + (s[3] + s[7]));
    }
    // acc += a * b, complex; n is a multiple of 4.
    static void mac(uint32_t n, const float* BOLT_RESTRICT ar, const float* BOLT_RESTRICT ai,
                    const float* BOLT_RESTRICT br, const float* BOLT_RESTRICT bi,
                    float* BOLT_RESTRICT yr, float* BOLT_RESTRICT yi) noexcept {
        for (uint32_t i = 0; i < n; ++i) {
            yr[i] += ar[i] * br[i] - ai[i] * bi[i];
            yi[i] += ar[i] * bi[i] + ai[i] * br[i];
        }
    }
};

#if BOLT_DSP_HAS_NEON
template <>
struct Ops<IsaNeon> {
    static float dot(const float* BOLT_RESTRICT a, const float* BOLT_RESTRICT b, uint32_t n) noexcept {
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0;
        for (uint32_t i = 0; i < n; i += 8u) {
            s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
            s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4u), vld1q_f32(b + i + 4u));
        }
        return vaddvq_f32(vaddq_f32(s0, s1));
    }
    static void mac(uint32_t n, const float* BOLT_RESTRICT ar, const float* BOLT_RESTRICT ai,
                    const float* BOLT_RESTRICT br, const float* BOLT_RESTRICT bi,
                    float* BOLT_RESTRICT yr, float* BOLT_RESTRICT yi) noexcept {
        for (uint32_t i = 0; i < n; i += 4u) {
            const float32x4_t a = vld1q_f32(ar + i), b = vld1q_f32(ai + i);
            const float32x4_t c = vld1q_f32(br + i), d = vld1q_f32(bi + i);
            vst1q_f32(yr + i, vfmsq_f32(vfmaq_f32(vld1q_f32(yr + i), a, c), b, d));
            vst1q_f32(yi + i, vfmaq_f32(vfmaq_f32(vld1q_f32(yi + i), a, d), b, c));
        }
    }
};
#endif

// Products of partition `p` (0 = the first of the tail) with the input block `age` blocks before the newest.
template <class Isa>
inline void add_part(Convolver* c, Convolver::Voice* v, uint32_t p, uint32_t age) noexcept {
    assert(p < v->ir->parts && age < c->max_parts);
    if (age >= c->heard) return;  // before the reset: silence
    const uint32_t row = c->newest >= age ? c->newest - age : c->newest + c->max_parts - age;
    const uint32_t bins = (c->block + 4u) & ~3u;  // B + 1, rounded up into the padding
    const size_t x = size_t{row} * c->stride, h = size_t{p} * c->stride;
    Ops<Isa>::mac(bins, c->re + x, c->im + x, v->ir->re + h, v->ir->im + h, v->acc_re, v->acc_im);
}

// Partitions 1.. of the next block, up to the share due at `pos` samples into this one.
template <class Isa>
inline void advance(Convolver* c, Convolver::Voice* v, uint32_t pos) noexcept {
    if (v->ir == nullptr || v->ir->parts < 2u) return;
    const uint32_t rest = v->ir->parts - 1u;
    const uint32_t due = static_cast<uint32_t>(uint64_t{rest} * pos / c->block);
    assert(due <= rest && v->done <= due);
    // In the next block partition 1 + i meets the input block that is i blocks older than the newest now.
    for (; v->done < due; ++v->done) add_part<Isa>(c, v, 1u + v->done, v->done);
}

// A complete block: the newest spectrum is in place, so finish acc and turn it into the next tail.
template <class Isa>
inline void finish(Convolver* c, Convolver::Voice* v) noexcept {
    const size_t row = sizeof(float) * c->stride;
    if (v->ir != nullptr && v->ir->parts > 0u) {
        add_part<Isa>(c, v, 0u, 0u);
        rfft_inverse_isa<Isa>(c->plan, v->acc_re, v->acc_im, v->tail);
    } else {
        std::memset(v->tail, 0, sizeof(float) * 2u * c->block);
    }
    std::memset(v->acc_re, 0, row);
    std::memset(v->acc_im, 0, row);
    v->done = 0u;
}

inline void begin_change(Convolver* c, const ConvIr* ir, uint32_t fade_blocks) noexcept {
    c->voice[1].ir = ir;
    c->voice[1].done = 0u;
    c->fade = Convolver::Fade::Preparing;
    c->fade_len = fade_blocks * c->block;
    c->fade_pos = 0u;
}

// Moves a change of response on, at a block boundary, after the voices' finish(). Only a boundary starts one: its
// products are then spread over a whole block like any other's.
inline void step_change(Convolver* c) noexcept {
    if (c->fade == Convolver::Fade::Preparing) {
        c->fade = Convolver::Fade::Running;
        return;
    }
    if (c->fade == Convolver::Fade::Running) {
        if (c->fade_pos < c->fade_len) return;
        const Convolver::Voice old = c->voice[0];
        c->voice[0] = c->voice[1];
        c->voice[1] = old;
        c->voice[1].ir = nullptr;
        c->fade = Convolver::Fade::None;
    }
    if (!c->has_pending) return;
    c->has_pending = false;
    begin_change(c, c->pending, c->pending_blocks);
}

template <class Isa>
inline void end_block(Convolver* c) noexcept {
    assert(c->pos == c->block);
    const bool two = c->fade != Convolver::Fade::None;
    c->newest = c->newest + 1u == c->max_parts ? 0u : c->newest + 1u;
    c->heard += c->heard < c->max_parts ? 1u : 0u;
    const size_t row = size_t{c->newest} * c->stride;
    rfft_forward_isa<Isa>(c->plan, c->in, c->re + row, c->im + row);
    finish<Isa>(c, &c->voice[0]);
    if (two) finish<Isa>(c, &c->voice[1]);
    std::memcpy(c->in, c->in + c->block, sizeof(float) * c->block);
    c->pos = 0u;
    step_change(c);
}

template <class Isa>
inline float sample(const Convolver* c, const Convolver::Voice& v, uint32_t at) noexcept {
    if (v.ir == nullptr || v.ir->taps == 0u) return 0.0f;
    // in[at + 1 .. at + B] is x[n - B + 1 .. n]; the head is stored backwards.
    return Ops<Isa>::dot(c->in + at + 1u, v.ir->head, c->block) + v.tail[c->block + at];
}

}  // namespace conv_detail

// ---- the response (control side) ---------------------------------------------------------------------------

// Tail partitions a response of `taps` needs.
inline uint32_t conv_parts(uint32_t block, uint32_t taps) noexcept {
    assert(block > 0u);
    return taps <= block ? 0u : (taps - 1u) / block;
}

// Room for block * (max_parts + 1) taps. nullptr: a bad size (block a power of two in kConvMinBlock ..
// kConvMaxBlock, max_parts from 1, kConvMaxTaps in all) or no memory.
inline ConvIr* make_conv_ir(::bolt::Arena* arena, uint32_t block, uint32_t max_parts) noexcept {
    assert(arena != nullptr);
    if (!conv_detail::size_ok(block, max_parts)) return nullptr;
    ConvIr* ir = arena->allocate_array<ConvIr>(1);
    if (ir == nullptr) return nullptr;
    *ir = ConvIr{};
    ir->block = block;
    ir->stride = conv_detail::row_floats(block);
    ir->max_parts = max_parts;
    ir->head = conv_detail::zeroed(arena, block);
    ir->re = conv_detail::zeroed(arena, uint64_t{max_parts} * ir->stride);
    ir->im = conv_detail::zeroed(arena, uint64_t{max_parts} * ir->stride);
    if (ir->head == nullptr || ir->re == nullptr || ir->im == nullptr) return nullptr;
    return ir;
}

// Take `taps` taps of h, in place of what it held. Not while a Convolver uses it. `plan`: a real FFT plan of
// 2 * block points; `scratch`: 2 * block floats. False, and nothing changed: no taps, more than there is
// room for, or one that is not finite.
inline bool conv_ir_load(ConvIr* ir, RealFftPlan* plan, float* scratch, const float* h, uint32_t taps) noexcept {
    assert(ir != nullptr && plan != nullptr && scratch != nullptr && h != nullptr);
    assert(plan->n == 2u * ir->block);
    const uint32_t b = ir->block;
    if (taps == 0u || conv_parts(b, taps) > ir->max_parts) return false;
    for (uint32_t i = 0; i < taps; ++i) {
        if (!std::isfinite(h[i])) return false;
    }
    for (uint32_t j = 0; j < b; ++j) ir->head[b - 1u - j] = j < taps ? h[j] : 0.0f;
    ir->taps = taps;
    ir->parts = conv_parts(b, taps);
    for (uint32_t p = 0; p < ir->parts; ++p) {
        const uint32_t from = (p + 1u) * b, n = taps - from < b ? taps - from : b;
        std::memset(scratch, 0, sizeof(float) * 2u * b);
        std::memcpy(scratch, h + from, sizeof(float) * n);
        const size_t row = size_t{p} * ir->stride;
        rfft_forward(plan, scratch, ir->re + row, ir->im + row);
    }
    return true;
}

// ---- the convolver -------------------------------------------------------------------------------------------

// Silence behind it, and `ir` (or none) sounding from the first sample. Small and bounded: no spectrum is
// cleared.
inline void conv_reset(Convolver* c, const ConvIr* ir) noexcept BOLT_DSP_NONBLOCKING {
    assert(c != nullptr);
    assert(ir == nullptr || (ir->block == c->block && ir->parts <= c->max_parts));
    c->pos = c->heard = c->newest = 0u;
    c->fade = Convolver::Fade::None;
    c->fade_len = c->fade_pos = c->pending_blocks = 0u;
    c->pending = nullptr;
    c->has_pending = false;
    std::memset(c->in, 0, sizeof(float) * 2u * c->block);
    for (Convolver::Voice& v : c->voice) {
        std::memset(v.acc_re, 0, sizeof(float) * c->stride);
        std::memset(v.acc_im, 0, sizeof(float) * c->stride);
        std::memset(v.tail, 0, sizeof(float) * 2u * c->block);
        v.ir = nullptr;
        v.done = 0u;
    }
    c->voice[0].ir = ir;
}

// For responses of up to block * (max_parts + 1) taps. `plan`: a real FFT plan of 2 * block points; every
// convolver that runs on one thread may share it. nullptr as in make_conv_ir. Starts silent, with no response.
inline Convolver* make_convolver(::bolt::Arena* arena, RealFftPlan* plan, uint32_t max_parts) noexcept {
    assert(arena != nullptr && plan != nullptr);
    const uint32_t block = plan->n / 2u;
    if (!conv_detail::size_ok(block, max_parts)) return nullptr;
    Convolver* c = arena->allocate_array<Convolver>(1);
    if (c == nullptr) return nullptr;
    *c = Convolver{};
    c->block = block;
    c->stride = conv_detail::row_floats(block);
    c->max_parts = max_parts;
    c->plan = plan;
    c->in = conv_detail::zeroed(arena, 2u * block);
    c->re = conv_detail::zeroed(arena, uint64_t{max_parts} * c->stride);
    c->im = conv_detail::zeroed(arena, uint64_t{max_parts} * c->stride);
    bool ok = c->in != nullptr && c->re != nullptr && c->im != nullptr;
    for (Convolver::Voice& v : c->voice) {
        v.acc_re = conv_detail::zeroed(arena, c->stride);
        v.acc_im = conv_detail::zeroed(arena, c->stride);
        v.tail = conv_detail::zeroed(arena, 2u * block);
        ok = ok && v.acc_re != nullptr && v.acc_im != nullptr && v.tail != nullptr;
    }
    if (!ok) return nullptr;
    conv_reset(c, nullptr);
    return c;
}

// Change to `ir` (nullptr: to silence), crossfading over fade_blocks blocks (1 .. kConvMaxFadeBlocks). While a
// change is under way the last one asked for waits for it.
inline void conv_set_ir(Convolver* c, const ConvIr* ir, uint32_t fade_blocks) noexcept BOLT_DSP_NONBLOCKING {
    assert(c != nullptr && fade_blocks >= 1u && fade_blocks <= kConvMaxFadeBlocks);
    assert(ir == nullptr || (ir->block == c->block && ir->parts <= c->max_parts));
    if (c->fade == Convolver::Fade::None && c->pos == 0u) {
        conv_detail::begin_change(c, ir, fade_blocks);
        return;
    }
    c->pending = ir;
    c->pending_blocks = fade_blocks;
    c->has_pending = true;
}

// Whether `ir` may still be read, now or by a change that is waiting.
inline bool conv_uses(const Convolver* c, const ConvIr* ir) noexcept BOLT_DSP_NONBLOCKING {
    assert(c != nullptr && ir != nullptr);
    return c->voice[0].ir == ir || (c->fade != Convolver::Fade::None && c->voice[1].ir == ir) ||
           (c->has_pending && c->pending == ir);
}

// n frames of one channel. in == out is allowed.
template <class Isa>
inline void conv_process_isa(Convolver* c, const float* in, float* out, uint32_t n) noexcept BOLT_DSP_NONBLOCKING {
    assert(c != nullptr && c->pos < c->block);
    assert(n == 0u || (in != nullptr && out != nullptr));
    while (n > 0u) {
        const uint32_t b = c->block, left = b - c->pos, m = n < left ? n : left;
        std::memcpy(c->in + b + c->pos, in, sizeof(float) * m);
        if (c->fade != Convolver::Fade::Running) {
            for (uint32_t i = 0; i < m; ++i) out[i] = conv_detail::sample<Isa>(c, c->voice[0], c->pos + i);
        } else {
            const float step = 1.0f / static_cast<float>(c->fade_len);
            for (uint32_t i = 0; i < m; ++i) {
                const float from = conv_detail::sample<Isa>(c, c->voice[0], c->pos + i);
                const float to = conv_detail::sample<Isa>(c, c->voice[1], c->pos + i);
                out[i] = from + (to - from) * (static_cast<float>(++c->fade_pos) * step);
            }
        }
        c->pos += m;
        conv_detail::advance<Isa>(c, &c->voice[0], c->pos);
        if (c->fade != Convolver::Fade::None) conv_detail::advance<Isa>(c, &c->voice[1], c->pos);
        if (c->pos == b) conv_detail::end_block<Isa>(c);
        in += m;
        out += m;
        n -= m;
    }
}

inline void conv_process(Convolver* c, const float* in, float* out, uint32_t n) noexcept BOLT_DSP_NONBLOCKING {
    conv_process_isa<DefaultIsa>(c, in, out, n);
}

}  // namespace dsp
}  // namespace bolt

BOLT_DSP_RT_END
