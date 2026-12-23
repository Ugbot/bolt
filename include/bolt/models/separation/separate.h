// bolt/models/separation/separate.h — a whole track through HTDemucs in
// overlapping chunks (MAXX-107): demucs' apply_model(split=True, shifts=0,
// overlap=0.25) with the track normalisation of its command line.
//
// Chunks start every (1 - overlap) * segment samples, are weighted by a
// triangle and divided by the summed weights. A short last chunk is centred
// in its segment with real audio before it, as demucs does. Memory is the
// caller's output planes plus the model's arena; nothing is allocated.

#pragma once

#include <cstdint>

#include "bolt/models/separation/htdemucs.h"

namespace bolt {
namespace models {

struct SeparateOptions {
    float overlap = 0.25f;   // 0 <= overlap < 1
    bool normalize = true;   // zero mean, unit deviation of the mono mix; undone on output
    // Called after each chunk; samples before `final_frames` of every output
    // plane are finished. Return false to stop (ModelStatus::Cancelled).
    bool (*progress)(void* user, uint64_t final_frames, uint64_t frames) noexcept = nullptr;
    void* user = nullptr;
};

// mix: audio_channels planes of `frames` samples at the model's sample rate.
// out: sources * audio_channels planes (source-major) of `frames` samples,
// overlapping neither each other nor the input.
ModelStatus separate(Htdemucs* model, const float* const* mix, uint64_t frames, float* const* out,
                     const SeparateOptions& options, ModelError* err) noexcept;

}  // namespace models
}  // namespace bolt
