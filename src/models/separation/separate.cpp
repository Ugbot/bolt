// separate.cpp — chunked overlap-add around htdemucs_forward (MAXX-107).

#include "bolt/models/separation/separate.h"

#include <cassert>
#include <cmath>
#include <cstring>

namespace bolt {
namespace models {

namespace {

struct Job {
    Htdemucs* model;
    const float* const* mix;
    float* const* out;
    uint64_t frames, stride;
    uint32_t channels, planes, segment;
    float mean, dev;
};

// The track's mean and unbiased deviation of the mono mix.
void track_stats(Job* j) noexcept {
    const auto mono = [j](uint64_t i) noexcept {
        double s = 0.0;
        for (uint32_t c = 0; c < j->channels; ++c) s += j->mix[c][i];
        return s / j->channels;
    };
    double sum = 0.0, sq = 0.0;
    for (uint64_t i = 0; i < j->frames; ++i) sum += mono(i);
    const double mean = sum / static_cast<double>(j->frames);
    for (uint64_t i = 0; i < j->frames; ++i) sq += (mono(i) - mean) * (mono(i) - mean);
    const double n1 = j->frames > 1u ? static_cast<double>(j->frames - 1u) : 1.0;
    j->mean = static_cast<float>(mean);
    j->dev = static_cast<float>(std::sqrt(sq / n1) + 1e-8);
}

// Samples of the track before the chunk at `offset` inside its segment.
uint32_t lead_of(const Job& j, uint64_t length) noexcept {
    assert(length >= 1u && length <= j.segment);
    return (j.segment - static_cast<uint32_t>(length)) / 2u;
}

void fill_input(const Job& j, uint32_t lane, uint64_t offset, uint64_t length) noexcept {
    const int64_t start = static_cast<int64_t>(offset) - lead_of(j, length);
    float* in = htdemucs_input(j.model, lane);
    for (uint32_t c = 0; c < j.channels; ++c) {
        for (uint32_t i = 0; i < j.segment; ++i) {
            const int64_t at = start + i;
            const bool inside = at >= 0 && at < static_cast<int64_t>(j.frames);
            in[uint64_t{c} * j.segment + i] = inside ? (j.mix[c][at] - j.mean) / j.dev : 0.0f;
        }
    }
}

// Triangle 1 .. segment/2 .. 1 over its peak.
float weight_at(uint32_t segment, uint64_t i) noexcept {
    assert(i < segment);
    const uint64_t half = segment / 2u, peak = segment - half;
    return static_cast<float>(i < half ? i + 1u : segment - i) / static_cast<float>(peak);
}

void overlap_add(const Job& j, uint32_t lane, uint64_t offset, uint64_t length) noexcept {
    const uint32_t lead = lead_of(j, length);
    for (uint32_t p = 0; p < j.planes; ++p) {
        const float* y = htdemucs_output(j.model, lane) + uint64_t{p} * j.segment + lead;
        float* o = j.out[p] + offset;
        for (uint64_t i = 0; i < length; ++i) o[i] += weight_at(j.segment, i) * y[i];
    }
}

// Divides samples [begin, end) by the sum of the weights that reached them.
void finish(const Job& j, uint64_t begin, uint64_t end) noexcept {
    assert(begin <= end && end <= j.frames);
    for (uint64_t t = begin; t < end; ++t) {
        const uint64_t last = t / j.stride;
        const uint64_t first = t >= j.segment ? (t - j.segment) / j.stride + 1u : 0u;
        float sum = 0.0f;
        for (uint64_t k = first; k <= last; ++k) sum += weight_at(j.segment, t - k * j.stride);
        for (uint32_t p = 0; p < j.planes; ++p) j.out[p][t] = j.out[p][t] / sum * j.dev + j.mean;
    }
}

uint64_t length_at(const Job& j, uint64_t offset) noexcept {
    assert(offset < j.frames);
    return j.frames - offset < j.segment ? j.frames - offset : j.segment;
}

ModelStatus begin_chunk(const Job& j, uint32_t lane, uint64_t offset, ModelError* err) noexcept {
    fill_input(j, lane, offset, length_at(j, offset));
    return htdemucs_begin(j.model, lane, err);
}

// Chunks end in track order, so the sums do not depend on the lane count.
ModelStatus end_chunk(const Job& j, uint32_t lane, uint64_t offset, uint64_t* done, ModelError* err) noexcept {
    const ModelStatus st = htdemucs_end(j.model, lane, err);
    if (st != ModelStatus::Ok) return st;
    overlap_add(j, lane, offset, length_at(j, offset));
    *done = offset + j.stride < j.frames ? offset + j.stride : j.frames;
    finish(j, offset, *done);  // no later chunk reaches these
    return st;
}

ModelStatus fail(ModelError* err, ModelStatus status, const char* text) noexcept {
    if (err != nullptr) {
        err->status = status;
        std::strncpy(err->text, text, sizeof(err->text) - 1u);
    }
    return status;
}

}  // namespace

ModelStatus separate(Htdemucs* model, const float* const* mix, uint64_t frames, float* const* out,
                     const SeparateOptions& options, ModelError* err) noexcept {
    if (model == nullptr || mix == nullptr || out == nullptr || frames == 0u || frames > (1ull << 40)) {
        return fail(err, ModelStatus::InvalidArg, "separate: bad argument");
    }
    if (!(options.overlap >= 0.0f && options.overlap < 1.0f)) return fail(err, ModelStatus::InvalidArg, "separate: overlap must be in [0, 1)");
    const HtdemucsConfig& c = htdemucs_config(model);
    Job j{model, mix, out, frames, 0, c.audio_channels, c.sources * c.audio_channels, c.segment, 0.0f, 1.0f};
    j.stride = static_cast<uint64_t>((1.0 - double{options.overlap}) * c.segment);
    if (j.stride == 0u) return fail(err, ModelStatus::InvalidArg, "separate: overlap is too close to 1");
    if (options.normalize) track_stats(&j);
    for (uint32_t p = 0; p < j.planes; ++p) std::memset(out[p], 0, static_cast<size_t>(frames * sizeof(float)));
    // Up to `lanes` chunks are in flight: [ended, begun).
    const uint64_t chunks = (frames + j.stride - 1u) / j.stride;
    const uint32_t lanes = htdemucs_lanes(model);
    uint64_t begun = 0, ended = 0;
    ModelStatus st = ModelStatus::Ok;
    while (st == ModelStatus::Ok && ended < chunks) {
        if (begun < chunks && begun - ended < lanes) {
            st = begin_chunk(j, static_cast<uint32_t>(begun % lanes), begun * j.stride, err);
            if (st == ModelStatus::Ok) ++begun;
            continue;
        }
        uint64_t done = 0;
        st = end_chunk(j, static_cast<uint32_t>(ended % lanes), ended * j.stride, &done, err);
        ++ended;
        if (st == ModelStatus::Ok && options.progress != nullptr && !options.progress(options.user, done, frames)) {
            st = fail(err, ModelStatus::Cancelled, "separate: cancelled");
        }
    }
    for (; ended < begun; ++ended) (void)htdemucs_end(model, static_cast<uint32_t>(ended % lanes), nullptr);  // after a failure
    return st;
}

}  // namespace models
}  // namespace bolt
