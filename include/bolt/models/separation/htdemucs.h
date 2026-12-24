// bolt/models/separation/htdemucs.h — the HTDemucs forward pass on
// bolt::compute (MAXX-107).
//
// htdemucs_load maps a .boltw file (bolt/io/bolt_weights.h), checks every
// tensor's shape against the configuration, and sizes one arena: a single
// device buffer holding the widened vectors, the positional embeddings, the
// input and output of a chunk, the STFT work, every activation and the op
// scratch. The layout comes from running the graph once without a device, so
// it is exact, and htdemucs_forward allocates nothing.
//
// Weight matrices stay in the mapped file at their stored precision (F16 for
// the published checkpoint) when the device can wrap host memory; otherwise
// they are uploaded once.
//
// Licence: the published HTDemucs weights were trained on data that does not
// allow commercial use. A file tagged so (weights_licence_is_research) loads
// only with allow_research_weights.
//
// One model serves one thread at a time. Same build, device and input give
// the same bits at any worker count.

#pragma once

#include <cstdint>

#include "bolt/compute/device.h"
#include "bolt/models/separation/htdemucs_config.h"

namespace bolt {
namespace models {

struct HtdemucsLoadOptions {
    bool allow_research_weights = false;
    bool verify_weights = false;  // check every tensor's CRC (reads the whole file)
};

struct Htdemucs;

// `ctx` must outlive the model. Only a device with every NN op can run it:
// today the CPU (MAXX-108 / MAXX-109 add the GPUs).
ModelStatus htdemucs_load(const char* path, compute::DeviceCtx* ctx, const HtdemucsLoadOptions& options, Htdemucs** out,
                          ModelError* err) noexcept;
void htdemucs_destroy(Htdemucs* model) noexcept;

const HtdemucsConfig& htdemucs_config(const Htdemucs* model) noexcept;
uint64_t htdemucs_arena_bytes(const Htdemucs* model) noexcept;

// The chunk buffers, inside the arena: fill input (planar
// [audio_channels][segment]), call htdemucs_forward, read output (planar
// [sources][audio_channels][segment]). The input is left unchanged.
float* htdemucs_input(Htdemucs* model) noexcept;
const float* htdemucs_output(const Htdemucs* model) noexcept;
ModelStatus htdemucs_forward(Htdemucs* model, ModelError* err) noexcept;

// Shows each layer's result to `fn` during htdemucs_forward, to compare the
// network with another implementation. Names, all [channels][bins][length]
// (the time branch, prefix "t", has no bins): x, tx (normalised inputs),
// enc<i>, tenc<i> (enc0 with the frequency embedding), cross, tcross (after
// the channel downsamplers), dec<i>, tdec<i>. `data` is valid during the call
// and must not be changed. The output bits do not depend on a tap; null
// removes it.
using HtdemucsTapFn = void (*)(void* user, const char* name, const float* data, uint64_t count) noexcept;
void htdemucs_set_tap(Htdemucs* model, HtdemucsTapFn fn, void* user) noexcept;

}  // namespace models
}  // namespace bolt
