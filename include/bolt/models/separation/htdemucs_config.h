// bolt/models/separation/htdemucs_config.h — hyperparameters of an HTDemucs
// checkpoint, read from the .boltw config table (MAXX-107).
//
// The Demucs constructor has about 70 parameters; most published values are
// the defaults. This reads the ones that size the network and refuses any
// value that would change the graph htdemucs.cpp builds, rather than run a
// network the checkpoint was not trained as.

#pragma once

#include <cstdint>

#include "bolt/io/bolt_weights.h"
#include "bolt/models/separation/htdemucs_limits.h"

namespace bolt {
namespace models {

enum class ModelStatus : uint8_t {
    Ok = 0,
    InvalidArg,
    IoError,
    BadWeights,    // not a .boltw, or a tensor is missing or has the wrong shape
    Licence,       // research-only weights without the caller's opt-in
    Unsupported,   // a configuration or device this code does not run
    OutOfMemory,
    DeviceError,
    Cancelled,
};
const char* model_status_name(ModelStatus status) noexcept;

struct ModelError {
    ModelStatus status = ModelStatus::Ok;
    char text[192] = {};
};

struct HtdemucsConfig {
    uint32_t audio_channels = 0, sources = 0;
    uint32_t channels = 0, growth = 0, depth = 0;
    uint32_t nfft = 0, hop = 0;  // hop = nfft / 4
    uint32_t kernel = 0, stride = 0;
    uint32_t dconv_depth = 0, dconv_comp = 0;
    uint32_t bottom_channels = 0, t_layers = 0, t_heads = 0, t_hidden = 0;
    uint32_t samplerate = 0, segment = 0;  // segment in samples
    float freq_emb = 0.0f;                 // freq_emb * emb_scale: factor on the stored embedding
    float max_period = 0.0f, weight_pos_embed = 0.0f;
    char source_names[kHtdemucsMaxSources][kHtdemucsSourceNameBytes] = {};
};

// Channels of layer `index` of either branch; bins entering it.
inline uint32_t htdemucs_layer_channels(const HtdemucsConfig& c, uint32_t index) noexcept {
    uint32_t v = c.channels;
    for (uint32_t i = 0; i < index; ++i) v *= c.growth;
    return v;
}

// False with err->status Unsupported or BadWeights.
bool htdemucs_config_parse(const io::WeightsView& view, HtdemucsConfig* out, ModelError* err) noexcept;

}  // namespace models
}  // namespace bolt
