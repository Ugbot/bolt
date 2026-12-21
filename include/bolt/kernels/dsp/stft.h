// bolt/kernels/dsp/stft.h — short-time Fourier transform and its inverse,
// with torch.stft / torch.istft semantics, plus the Demucs framing (MAXX-103).
//
// stft_forward = torch.stft(x, n_fft, hop, window=hann_window(n_fft),
//                           center=True, pad_mode="reflect",
//                           normalized=N, onesided=True)
// stft_inverse = torch.istft(z, n_fft, hop, window=hann_window(n_fft),
//                            center=True, normalized=N, length=...)
//
//   * window: periodic Hann (torch.hann_window default), from dsp_window.h.
//   * center: the signal is reflect-padded by n_fft/2 on both sides (needs
//     n_fft/2 < length, as torch does), frame t starts at padded sample t*hop,
//     frames = 1 + length / hop.
//   * normalized: forward X[k] = n_fft^-1/2 * sum_n w[n] x[n] e^-2pi i kn/N;
//     the inverse multiplies by n_fft^1/2 before its 1/N inverse FFT, so the
//     pair is an identity (torch's by_root_n on both sides). Unnormalized is
//     torch's default pair (forward unscaled, inverse 1/N).
//   * inverse: windowed overlap-add divided by the overlap-added squared
//     window; samples where that envelope is below 1e-11 come out 0 (torch
//     refuses such input). Bins not supplied are zero: the Demucs framing
//     drops the Nyquist bin and restores it as zero.
//
// Layout: split complex, bin-major, as torch returns it: bin b of frame t is
// re[b * ld + t], im[b * ld + t]. A planar [channel][bin][frame] tensor is
// just one call per channel with a pointer offset.
//
// No allocation after make_stft_plan; one plan serves one thread at a time
// (it owns the FFT's work buffers). Same ISA path => same bits.

#pragma once

#include "bolt/bolt_arena.h"
#include "bolt/kernels/dsp/dsp_limits.h"
#include "bolt/kernels/dsp/dsp_window.h"
#include "bolt/kernels/dsp/fft.h"

#include <cassert>
#include <cmath>
#include <cstdint>

namespace bolt {
namespace dsp {

struct StftPlan {
    uint32_t n_fft;
    uint32_t hop;
    uint32_t bins;        // n_fft / 2 + 1
    bool normalized;
    float fwd_scale;      // n_fft^-1/2 or 1
    float inv_scale;      // n_fft^1/2 or 1
    RealFftPlan* fft;
    float* window;        // n_fft
    float* frame;         // n_fft scratch
    float* spec_re;       // bins scratch
    float* spec_im;
};

struct StftOut {
    float* re;
    float* im;
    uint64_t ld;     // floats between bins (>= frames written)
    uint32_t bins;   // bins written, <= plan bins (lower bins first)
};

struct StftIn {
    const float* re;
    const float* im;
    uint64_t ld;
    uint32_t bins;   // bins supplied, <= plan bins; the rest are zero
};

// Build a plan (n_fft a power of two in the real-FFT range, 1 <= hop <=
// n_fft). Returns nullptr on bad sizes or OOM. Call at build time.
inline StftPlan* make_stft_plan(::bolt::Arena* arena, uint32_t n_fft, uint32_t hop,
                                bool normalized) noexcept {
    assert(arena != nullptr);
    if (hop == 0u || hop > n_fft || n_fft > kStftMaxNfft) return nullptr;
    StftPlan* p = arena->allocate_array<StftPlan>(1);
    if (p == nullptr) return nullptr;
    *p = StftPlan{};
    p->fft = make_real_fft_plan(arena, n_fft);
    if (p->fft == nullptr) return nullptr;
    p->n_fft = n_fft;
    p->hop = hop;
    p->bins = n_fft / 2u + 1u;
    p->normalized = normalized;
    const double root = std::sqrt(static_cast<double>(n_fft));
    p->fwd_scale = normalized ? static_cast<float>(1.0 / root) : 1.0f;
    p->inv_scale = normalized ? static_cast<float>(root) : 1.0f;
    p->window = fft_detail::alloc_floats(arena, n_fft);
    p->frame = fft_detail::alloc_floats(arena, n_fft);
    p->spec_re = fft_detail::alloc_floats(arena, p->bins);
    p->spec_im = fft_detail::alloc_floats(arena, p->bins);
    if (p->window == nullptr || p->frame == nullptr || p->spec_re == nullptr || p->spec_im == nullptr) {
        return nullptr;
    }
    make_window(WindowKind::Hann, WindowSymmetry::Periodic, p->window, n_fft);
    assert(p->bins >= 2u);
    return p;
}

// Frames of a centred STFT of `length` samples.
inline uint32_t stft_num_frames(uint32_t length, uint32_t hop) noexcept {
    assert(hop > 0u);
    return 1u + length / hop;
}

namespace stft_detail {

// Sample `i` of the centre-padded signal (reflect padding, no edge repeat).
inline float padded_sample(const float* x, uint32_t length, uint32_t half, uint64_t i) noexcept {
    int64_t j = static_cast<int64_t>(i) - static_cast<int64_t>(half);
    if (j < 0) j = -j;
    const int64_t last = static_cast<int64_t>(length) - 1;
    if (j > last) j = 2 * last - j;
    assert(j >= 0 && j <= last);
    return x[j];
}

}  // namespace stft_detail

// Frames [frame_begin, frame_begin + frame_count) of the centred STFT of x;
// frame t goes to column t - frame_begin. Requires n_fft / 2 < length.
template <class Isa = DefaultIsa>
inline bool stft_forward(StftPlan* p, const float* x, uint32_t length, uint32_t frame_begin,
                         uint32_t frame_count, StftOut out) noexcept {
    assert(p != nullptr && x != nullptr);
    assert(out.re != nullptr && out.im != nullptr);
    const uint32_t half = p->n_fft / 2u;
    if (length <= half || length > kStftMaxLength || out.bins > p->bins || out.ld < frame_count) return false;
    if (static_cast<uint64_t>(frame_begin) + frame_count > stft_num_frames(length, p->hop)) return false;
    for (uint32_t f = 0; f < frame_count; ++f) {
        const uint64_t start = static_cast<uint64_t>(frame_begin + f) * p->hop;
        for (uint32_t i = 0; i < p->n_fft; ++i) {
            p->frame[i] = stft_detail::padded_sample(x, length, half, start + i) * p->window[i];
        }
        rfft_forward_isa<Isa>(p->fft, p->frame, p->spec_re, p->spec_im);
        for (uint32_t b = 0; b < out.bins; ++b) {
            out.re[b * out.ld + f] = p->spec_re[b] * p->fwd_scale;
            out.im[b * out.ld + f] = p->spec_im[b] * p->fwd_scale;
        }
    }
    return true;
}

// Work floats stft_inverse needs for `total_frames` frames.
inline uint64_t stft_inverse_work_floats(uint32_t n_fft, uint32_t hop, uint32_t total_frames) noexcept {
    assert(total_frames >= 1u);
    return 2u * (static_cast<uint64_t>(n_fft) + static_cast<uint64_t>(hop) * (total_frames - 1u));
}

namespace stft_detail {

// Overlap-add the windowed inverse of every supplied frame into ola, and the
// squared window of every frame (supplied or zero) into env.
template <class Isa>
inline void overlap_add(StftPlan* p, const StftIn& in, uint32_t total_frames, uint32_t frame_begin,
                        uint32_t in_frames, float* ola, float* env) noexcept {
    assert(p != nullptr && ola != nullptr && env != nullptr);
    assert(frame_begin + in_frames <= total_frames);
    const uint64_t span = p->n_fft + static_cast<uint64_t>(p->hop) * (total_frames - 1u);
    for (uint64_t i = 0; i < span; ++i) ola[i] = 0.0f;
    for (uint64_t i = 0; i < span; ++i) env[i] = 0.0f;
    for (uint32_t t = 0; t < total_frames; ++t) {
        float* e = env + static_cast<uint64_t>(t) * p->hop;
        for (uint32_t i = 0; i < p->n_fft; ++i) e[i] += p->window[i] * p->window[i];
    }
    for (uint32_t f = 0; f < in_frames; ++f) {
        for (uint32_t b = 0; b < p->bins; ++b) {
            const bool have = b < in.bins;
            p->spec_re[b] = have ? in.re[b * in.ld + f] * p->inv_scale : 0.0f;
            p->spec_im[b] = have ? in.im[b * in.ld + f] * p->inv_scale : 0.0f;
        }
        // A C2R inverse (torch.fft.irfft) ignores the imaginary parts of the
        // DC and Nyquist bins; rfft_inverse does not, so clear them.
        p->spec_im[0] = 0.0f;
        p->spec_im[p->bins - 1u] = 0.0f;
        rfft_inverse_isa<Isa>(p->fft, p->spec_re, p->spec_im, p->frame);
        float* o = ola + static_cast<uint64_t>(frame_begin + f) * p->hop;
        for (uint32_t i = 0; i < p->n_fft; ++i) o[i] += p->frame[i] * p->window[i];
    }
}

}  // namespace stft_detail

// Inverse of a centred STFT of `total_frames` frames, of which frames
// [frame_begin, frame_begin + in_frames) are columns 0.. of `in` and the rest
// are zero. Writes samples [out_begin, out_begin + out_len) of the centred
// output (sample 0 = padded sample n_fft / 2); samples past the overlap-add
// span are 0, as torch.istft pads to `length`. `work` holds
// stft_inverse_work_floats(n_fft, hop, total_frames) floats.
template <class Isa = DefaultIsa>
inline bool stft_inverse(StftPlan* p, StftIn in, uint32_t total_frames, uint32_t frame_begin,
                         uint32_t in_frames, uint32_t out_begin, uint32_t out_len, float* out,
                         float* work) noexcept {
    assert(p != nullptr && out != nullptr && work != nullptr);
    assert(in_frames == 0u || (in.re != nullptr && in.im != nullptr));
    if (total_frames == 0u || total_frames > kStftMaxFrames || in.bins > p->bins) return false;
    if (static_cast<uint64_t>(frame_begin) + in_frames > total_frames || in.ld < in_frames) return false;
    const uint64_t span = p->n_fft + static_cast<uint64_t>(p->hop) * (total_frames - 1u);
    float* ola = work;
    float* env = work + span;
    stft_detail::overlap_add<Isa>(p, in, total_frames, frame_begin, in_frames, ola, env);
    const uint64_t half = p->n_fft / 2u;
    for (uint32_t i = 0; i < out_len; ++i) {
        const uint64_t at = half + out_begin + i;
        const bool inside = at < span && env[at < span ? at : 0u] > 1e-11f;
        out[i] = inside ? ola[at] / env[at] : 0.0f;
    }
    return true;
}

// ---- Demucs framing (HTDemucs._spec / _ispec) -------------------------------
//
// _spec(x): le = ceil(length / hop); x is reflect-padded by (3*hop/2) on the
// left and (3*hop/2 + le*hop - length) on the right (demucs pad1d: when the
// signal is not longer than the pad, it is zero-padded first so the reflect
// is legal); the centred STFT of that has le + 4 frames; the Nyquist bin and
// the first and last two frames are dropped. Output: n_fft/2 bins x le frames.
//
// _ispec(z, length): z gets a zero Nyquist bin and two zero frames on each
// side; the centred inverse of length hop*ceil(length/hop) + 2*pad is taken
// and samples [pad, pad + length) are kept, pad = 3*hop/2.
//
// Demucs uses hop = n_fft / 4 (4096 / 1024), which this asserts.

inline uint32_t demucs_spec_frames(uint32_t length, uint32_t hop) noexcept {
    assert(hop > 0u);
    return (length + hop - 1u) / hop;
}

// Work floats demucs_spec needs: the padded signal.
inline uint64_t demucs_spec_work_floats(uint32_t length, uint32_t hop) noexcept {
    return static_cast<uint64_t>(demucs_spec_frames(length, hop)) * hop + 2u * (hop / 2u * 3u);
}

namespace stft_detail {

// demucs pad1d(x, (left, right), mode="reflect") into xp; returns its length.
inline uint32_t demucs_pad_reflect(const float* x, uint32_t length, uint32_t left, uint32_t right,
                                   float* xp) noexcept {
    assert(x != nullptr && xp != nullptr && length >= 1u);
    const uint32_t max_pad = left > right ? left : right;
    uint32_t extra_l = 0u, extra_r = 0u;
    if (length <= max_pad) {
        const uint32_t extra = max_pad - length + 1u;
        extra_r = right < extra ? right : extra;
        extra_l = extra - extra_r;
    }
    const uint32_t inner = extra_l + length + extra_r;  // zero-extended signal
    const uint32_t pl = left - extra_l, pr = right - extra_r;
    assert(pl < inner && pr < inner);
    const uint32_t total = pl + inner + pr;
    for (uint32_t i = 0; i < total; ++i) {
        int64_t j = static_cast<int64_t>(i) - pl;
        if (j < 0) j = -j;
        if (j >= static_cast<int64_t>(inner)) j = 2 * (static_cast<int64_t>(inner) - 1) - j;
        const int64_t src = j - static_cast<int64_t>(extra_l);
        xp[i] = (src >= 0 && src < static_cast<int64_t>(length)) ? x[src] : 0.0f;
    }
    return total;
}

}  // namespace stft_detail

// out: n_fft/2 bins x demucs_spec_frames(length) frames (out.bins must be
// n_fft / 2). `work` holds demucs_spec_work_floats(length, hop) floats.
template <class Isa = DefaultIsa>
inline bool demucs_spec(StftPlan* p, const float* x, uint32_t length, StftOut out,
                        float* work) noexcept {
    assert(p != nullptr && x != nullptr && work != nullptr);
    assert(p->hop * 4u == p->n_fft);
    if (length == 0u || length > kStftMaxLength || out.bins != p->n_fft / 2u) return false;
    const uint32_t le = demucs_spec_frames(length, p->hop);
    const uint32_t pad = p->hop / 2u * 3u;
    const uint32_t plen = stft_detail::demucs_pad_reflect(x, length, pad, pad + le * p->hop - length, work);
    assert(stft_num_frames(plen, p->hop) == le + 4u);
    return stft_forward<Isa>(p, work, plen, 2u, le, out);
}

// Work floats demucs_ispec needs for `frames` (= demucs_spec_frames) frames.
inline uint64_t demucs_ispec_work_floats(uint32_t n_fft, uint32_t hop, uint32_t frames) noexcept {
    return stft_inverse_work_floats(n_fft, hop, frames + 4u);
}

// in: n_fft/2 bins x `frames` frames (as demucs_spec wrote them); out:
// `length` samples, frames == demucs_spec_frames(length, hop).
template <class Isa = DefaultIsa>
inline bool demucs_ispec(StftPlan* p, StftIn in, uint32_t frames, uint32_t length, float* out,
                         float* work) noexcept {
    assert(p != nullptr && out != nullptr && work != nullptr);
    assert(p->hop * 4u == p->n_fft);
    if (frames != demucs_spec_frames(length, p->hop) || in.bins > p->n_fft / 2u) return false;
    const uint32_t pad = p->hop / 2u * 3u;
    // torch.istft(length = hop*frames + 2*pad) then [pad, pad + length): the
    // requested range lies inside that length, so only the slice is formed.
    return stft_inverse<Isa>(p, in, frames + 4u, 2u, frames, pad, length, out, work);
}

}  // namespace dsp
}  // namespace bolt
