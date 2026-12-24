// separate.cpp — chunked overlap-add around htdemucs_forward (MAXX-107).

#include "bolt/models/separation/separate.h"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstring>

#include "bolt/bolt_scheduler.h"

namespace bolt {
namespace models {

namespace {

struct Job {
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

uint64_t chunk_length(const Job& j, uint64_t offset) noexcept {
    return j.frames - offset < j.segment ? j.frames - offset : j.segment;
}

uint64_t chunk_count(const Job& j) noexcept { return (j.frames + j.stride - 1u) / j.stride; }

// Samples of the track before the chunk at `offset` inside its segment.
uint32_t lead_of(const Job& j, uint64_t length) noexcept {
    assert(length >= 1u && length <= j.segment);
    return (j.segment - static_cast<uint32_t>(length)) / 2u;
}

void fill_input(const Job& j, Htdemucs* model, uint32_t lane, uint64_t offset, uint64_t length) noexcept {
    const int64_t start = static_cast<int64_t>(offset) - lead_of(j, length);
    float* in = htdemucs_input(model, lane);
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

void overlap_add(const Job& j, const Htdemucs* model, uint32_t lane, uint64_t offset, uint64_t length) noexcept {
    const uint32_t lead = lead_of(j, length);
    for (uint32_t p = 0; p < j.planes; ++p) {
        const float* y = htdemucs_output(model, lane) + uint64_t{p} * j.segment + lead;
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

ModelStatus fail(ModelError* err, ModelStatus status, const char* text) noexcept {
    if (err != nullptr) {
        err->status = status;
        std::strncpy(err->text, text, sizeof(err->text) - 1u);
    }
    return status;
}

// Starts the chunk at `offset` on one of the model's lanes.
ModelStatus begin_chunk(const Job& j, Htdemucs* model, uint32_t lane, uint64_t offset, ModelError* err) noexcept {
    assert(offset < j.frames);
    fill_input(j, model, lane, offset, chunk_length(j, offset));
    return htdemucs_begin(model, lane, err);
}

// Adds a finished chunk to the output. Chunks must come in track order.
ModelStatus commit_chunk(const Job& j, const Htdemucs* model, uint32_t lane, uint64_t offset, const SeparateOptions& options,
                         ModelError* err) noexcept {
    assert(offset < j.frames);
    overlap_add(j, model, lane, offset, chunk_length(j, offset));
    const uint64_t done = offset + j.stride < j.frames ? offset + j.stride : j.frames;
    finish(j, offset, done);  // no later chunk reaches these
    if (options.progress != nullptr && !options.progress(options.user, done, j.frames)) {
        return fail(err, ModelStatus::Cancelled, "separate: cancelled");
    }
    return ModelStatus::Ok;
}

// Checks the arguments, measures the track and clears the output.
ModelStatus begin(Htdemucs* model, const float* const* mix, uint64_t frames, float* const* out, const SeparateOptions& options, Job* j,
                  ModelError* err) noexcept {
    if (model == nullptr || mix == nullptr || out == nullptr || frames == 0u || frames > (1ull << 40)) {
        return fail(err, ModelStatus::InvalidArg, "separate: bad argument");
    }
    if (!(options.overlap >= 0.0f && options.overlap < 1.0f)) return fail(err, ModelStatus::InvalidArg, "separate: overlap must be in [0, 1)");
    const HtdemucsConfig& c = htdemucs_config(model);
    *j = Job{mix, out, frames, 0, c.audio_channels, c.sources * c.audio_channels, c.segment, 0.0f, 1.0f};
    j->stride = static_cast<uint64_t>((1.0 - double{options.overlap}) * c.segment);
    if (j->stride == 0u) return fail(err, ModelStatus::InvalidArg, "separate: overlap is too close to 1");
    if (options.normalize) track_stats(j);
    for (uint32_t p = 0; p < j->planes; ++p) std::memset(out[p], 0, static_cast<size_t>(frames * sizeof(float)));
    return ModelStatus::Ok;
}

// Chunks shared out over models. `turn` is the next chunk to commit; a lane
// waits for it only behind lanes that are already running theirs.
struct Lanes {
    const Job* j;
    Htdemucs* const* models;
    const SeparateOptions* options;
    ModelError* err;
    uint64_t chunks;
    std::atomic<uint64_t> next{0};
    std::atomic<uint64_t> turn{0};
    std::atomic<bool> stop{false};
    ModelStatus status = ModelStatus::Ok;  // written by the lane whose turn it is
};

void lane_task(void* user, uint32_t begin, uint32_t end, uint32_t) noexcept {
    Lanes& l = *static_cast<Lanes*>(user);
    assert(end == begin + 1u);
    (void)end;
    Htdemucs* model = l.models[begin];
    for (uint64_t k = l.next.fetch_add(1u); k < l.chunks; k = l.next.fetch_add(1u)) {
        const uint64_t offset = k * l.j->stride;
        ModelError why;
        ModelStatus st = l.stop.load() ? ModelStatus::Cancelled : begin_chunk(*l.j, model, 0u, offset, &why);
        if (st == ModelStatus::Ok) st = htdemucs_end(model, 0u, &why);
        for (uint64_t t = l.turn.load(std::memory_order_acquire); t != k; t = l.turn.load(std::memory_order_acquire)) {
            l.turn.wait(t, std::memory_order_acquire);
        }
        if (!l.stop.load()) {
            if (st == ModelStatus::Ok) st = commit_chunk(*l.j, model, 0u, offset, *l.options, &why);
            if (st != ModelStatus::Ok) {
                l.status = st;
                if (l.err != nullptr) *l.err = why;
                l.stop.store(true);
            }
        }
        l.turn.store(k + 1u, std::memory_order_release);
        l.turn.notify_all();
    }
}

}  // namespace

ModelStatus separate(Htdemucs* model, const float* const* mix, uint64_t frames, float* const* out,
                     const SeparateOptions& options, ModelError* err) noexcept {
    Job j{};
    ModelStatus st = begin(model, mix, frames, out, options, &j, err);
    if (st != ModelStatus::Ok) return st;
    // Up to `lanes` chunks are in flight: [ended, begun). They end in track
    // order, so the sums do not depend on the lane count.
    const uint64_t chunks = chunk_count(j);
    const uint32_t lanes = htdemucs_lanes(model);
    uint64_t begun = 0, ended = 0;
    while (st == ModelStatus::Ok && ended < chunks) {
        if (begun < chunks && begun - ended < lanes) {
            st = begin_chunk(j, model, static_cast<uint32_t>(begun % lanes), begun * j.stride, err);
            if (st == ModelStatus::Ok) ++begun;
            continue;
        }
        const uint32_t lane = static_cast<uint32_t>(ended % lanes);
        st = htdemucs_end(model, lane, err);
        if (st == ModelStatus::Ok) st = commit_chunk(j, model, lane, ended * j.stride, options, err);
        ++ended;
    }
    for (; ended < begun; ++ended) (void)htdemucs_end(model, static_cast<uint32_t>(ended % lanes), nullptr);  // after a failure
    return st;
}

ModelStatus separate_lanes(Htdemucs* const* models, uint32_t lanes, Scheduler* pool, const float* const* mix, uint64_t frames,
                           float* const* out, const SeparateOptions& options, ModelError* err) noexcept {
    if (models == nullptr || pool == nullptr || lanes == 0u) return fail(err, ModelStatus::InvalidArg, "separate_lanes: bad argument");
    for (uint32_t i = 0; i < lanes; ++i) {
        if (models[i] == nullptr) return fail(err, ModelStatus::InvalidArg, "separate_lanes: a model is null");
        const HtdemucsConfig &a = htdemucs_config(models[0]), &b = htdemucs_config(models[i]);
        if (a.segment != b.segment || a.sources != b.sources || a.audio_channels != b.audio_channels) {
            return fail(err, ModelStatus::InvalidArg, "separate_lanes: the models differ");
        }
        for (uint32_t k = 0; k < i; ++k) {  // a shared model would be two lanes in one arena
            if (models[k] == models[i]) return fail(err, ModelStatus::InvalidArg, "separate_lanes: a model is given twice");
        }
    }
    Job j{};
    const ModelStatus st = begin(models[0], mix, frames, out, options, &j, err);
    if (st != ModelStatus::Ok) return st;
    Lanes l{&j, models, &options, err, chunk_count(j)};
    pool->submit_range(&lane_task, &l, lanes < l.chunks ? lanes : static_cast<uint32_t>(l.chunks), 1u);
    pool->wait_all();
    assert(l.turn.load() == l.chunks);
    return l.status;
}

}  // namespace models
}  // namespace bolt
