// htdemucs_config.cpp — reads and vets an HTDemucs configuration (MAXX-107).

#include "bolt/models/separation/htdemucs_config.h"

#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace bolt {
namespace models {

const char* model_status_name(ModelStatus s) noexcept {
    switch (s) {
        case ModelStatus::Ok: return "ok";
        case ModelStatus::InvalidArg: return "invalid argument";
        case ModelStatus::IoError: return "io error";
        case ModelStatus::BadWeights: return "bad weights";
        case ModelStatus::Licence: return "licence";
        case ModelStatus::Unsupported: return "unsupported";
        case ModelStatus::OutOfMemory: return "out of memory";
        case ModelStatus::DeviceError: return "device error";
        case ModelStatus::Cancelled: return "cancelled";
    }
    return "unknown";
}

namespace {

struct Reader {
    const io::WeightsView* v;
    ModelError* err;
    bool ok = true;

    void refuse(ModelStatus st, const char* key, const char* why) noexcept {
        if (!ok) return;
        ok = false;
        err->status = st;
        std::snprintf(err->text, sizeof(err->text), "htdemucs config: %s: %s", key, why);
    }
    uint32_t count(const char* key, uint32_t lo, uint32_t hi) noexcept {
        int64_t x = 0;
        if (!io::weights_config_int(*v, key, &x)) refuse(ModelStatus::BadWeights, key, "missing or not an integer");
        else if (x < int64_t{lo} || x > int64_t{hi}) refuse(ModelStatus::Unsupported, key, "out of range");
        return ok ? static_cast<uint32_t>(x) : lo;
    }
    // Finite and in float range, so a caller may narrow it.
    double real(const char* key) noexcept {
        double x = 0.0;
        int64_t i = 0;
        if (io::weights_config_int(*v, key, &i)) x = static_cast<double>(i);
        else if (!io::weights_config_float(*v, key, &x) || !(std::fabs(x) <= double{FLT_MAX})) {
            refuse(ModelStatus::BadWeights, key, "missing or not a number");
            x = 0.0;
        }
        return x;
    }
    void flag(const char* key, bool want) noexcept {
        bool x = false;
        if (!io::weights_config_bool(*v, key, &x)) refuse(ModelStatus::BadWeights, key, "missing or not a boolean");
        else if (x != want) refuse(ModelStatus::Unsupported, key, "this variant is not implemented");
    }
    void exactly(const char* key, int64_t want) noexcept {
        int64_t x = 0;
        if (!io::weights_config_int(*v, key, &x)) refuse(ModelStatus::BadWeights, key, "missing or not an integer");
        else if (x != want) refuse(ModelStatus::Unsupported, key, "this variant is not implemented");
    }
    void text(const char* key, const char* want) noexcept {
        const io::WeightsConfigEntry* e = io::weights_config(*v, key);
        if (e == nullptr || std::strcmp(e->str, want) != 0) refuse(ModelStatus::Unsupported, key, "not an HTDemucs this code runs");
    }
};

void read_segment(Reader* r, HtdemucsConfig* c) noexcept {
    const io::WeightsConfigEntry* e = io::weights_config(*r->v, "segment");
    double samples = 0.0;
    if (e != nullptr && e->type == static_cast<uint32_t>(io::WeightsConfigType::Fraction) && e->i[1] > 0) {
        samples = static_cast<double>(e->i[0]) * c->samplerate / static_cast<double>(e->i[1]);
    } else {
        samples = std::floor(r->real("segment") * c->samplerate);  // Python: int(segment * samplerate)
    }
    if (!(samples >= c->nfft && samples <= kHtdemucsMaxSegment)) return r->refuse(ModelStatus::Unsupported, "segment", "out of range");
    c->segment = static_cast<uint32_t>(samples);
}

void read_sources(Reader* r, HtdemucsConfig* c) noexcept {
    const io::WeightsConfigEntry* list = io::weights_config(*r->v, "sources");
    if (list == nullptr || list->i[0] < 1 || list->i[0] > int64_t{kHtdemucsMaxSources}) {
        return r->refuse(ModelStatus::BadWeights, "sources", "missing or too many");
    }
    c->sources = static_cast<uint32_t>(list->i[0]);
    for (uint32_t s = 0; s < c->sources; ++s) {
        char key[32];
        std::snprintf(key, sizeof(key), "sources.%u", s);
        const io::WeightsConfigEntry* e = io::weights_config(*r->v, key);
        if (e == nullptr) return r->refuse(ModelStatus::BadWeights, key, "missing");
        std::snprintf(c->source_names[s], kHtdemucsSourceNameBytes, "%s", e->str);
    }
}

// Anything here with another value means another graph.
void check_variant(Reader* r, const HtdemucsConfig& c) noexcept {
    r->text("klass", "demucs.htdemucs HTDemucs");
    r->text("t_emb", "sin");
    for (const char* key : {"cac", "rewrite", "t_norm_first", "t_norm_in", "t_norm_out", "t_layer_scale", "t_gelu"}) r->flag(key, true);
    for (const char* key : {"t_cross_first", "t_norm_in_group", "t_group_norm", "t_sparse_self_attn", "t_sparse_cross_attn"}) r->flag(key, false);
    r->exactly("context", 1);
    r->exactly("context_enc", 0);
    r->exactly("dconv_mode", 3);
    r->exactly("t_sin_random_shift", 0);
    int64_t norm_starts = 0;
    if (!io::weights_config_int(*r->v, "norm_starts", &norm_starts) || norm_starts < int64_t{c.depth}) {
        r->refuse(ModelStatus::Unsupported, "norm_starts", "group norm in the encoder is not implemented");
    }
    const io::WeightsConfigEntry* bands = io::weights_config(*r->v, "multi_freqs");
    if (bands != nullptr && bands->i[0] != 0) r->refuse(ModelStatus::Unsupported, "multi_freqs", "band-split layers are not implemented");
    const io::WeightsConfigEntry* ct = io::weights_config(*r->v, "channels_time");
    if (ct != nullptr && ct->type != static_cast<uint32_t>(io::WeightsConfigType::None)) {
        r->refuse(ModelStatus::Unsupported, "channels_time", "a separate time width is not implemented");
    }
}

// Sizes that individually fit but do not make a network.
void check_shape(Reader* r, const HtdemucsConfig& c) noexcept {
    if ((c.nfft & (c.nfft - 1u)) != 0u) return r->refuse(ModelStatus::Unsupported, "nfft", "not a power of two");
    uint64_t width = c.channels, bins = c.nfft / 2u;
    for (uint32_t i = 0; i < c.depth; ++i) {
        // At or below one kernel of bins, Demucs merges the two branches.
        if (bins <= c.kernel || bins % c.stride != 0u) return r->refuse(ModelStatus::Unsupported, "depth", "the frequency axis runs out");
        if (width > kHtdemucsMaxChannels || width < c.dconv_comp) return r->refuse(ModelStatus::Unsupported, "channels", "layer width out of range");
        width *= c.growth;
        bins /= c.stride;
    }
    if (c.kernel != 2u * c.stride) return r->refuse(ModelStatus::Unsupported, "kernel_size", "must be twice the stride");
    if (c.bottom_channels % 4u != 0u || c.bottom_channels % c.t_heads != 0u) r->refuse(ModelStatus::Unsupported, "bottom_channels", "not divisible by 4 and the heads");
}

}  // namespace

bool htdemucs_config_parse(const io::WeightsView& view, HtdemucsConfig* out, ModelError* err) noexcept {
    assert(out != nullptr && err != nullptr);
    *out = HtdemucsConfig{};
    if (view.header == nullptr) {
        err->status = ModelStatus::InvalidArg;
        return false;
    }
    Reader r{&view, err};
    HtdemucsConfig c;
    c.audio_channels = r.count("audio_channels", 1, kHtdemucsMaxAudioChannels);
    c.channels = r.count("channels", 1, kHtdemucsMaxChannels);
    c.growth = r.count("growth", 1, 8);
    c.depth = r.count("depth", 1, kHtdemucsMaxDepth);
    c.nfft = r.count("nfft", 64, kHtdemucsMaxNfft);
    c.hop = c.nfft / 4u;
    c.kernel = r.count("kernel_size", 2, 64);
    c.stride = r.count("stride", 2, 32);  // 1 would leave no padding (kernel / 4)
    c.dconv_depth = r.count("dconv_depth", 1, kHtdemucsMaxDconvDepth);
    c.dconv_comp = r.count("dconv_comp", 1, 64);
    c.bottom_channels = r.count("bottom_channels", 4, kHtdemucsMaxChannels);
    c.t_layers = r.count("t_layers", 1, kHtdemucsMaxTransformer);
    c.t_heads = r.count("t_heads", 1, 64);
    c.samplerate = r.count("samplerate", 1, 1u << 20);
    c.freq_emb = static_cast<float>(r.real("freq_emb")) * static_cast<float>(r.real("emb_scale"));
    c.max_period = static_cast<float>(r.real("t_max_period"));
    c.weight_pos_embed = static_cast<float>(r.real("t_weight_pos_embed"));
    const double hidden = r.real("t_hidden_scale") * c.bottom_channels;  // Python: int(dim * hidden_scale)
    if (!(hidden >= 1.0 && hidden <= 65536.0)) r.refuse(ModelStatus::Unsupported, "t_hidden_scale", "out of range");
    c.t_hidden = r.ok ? static_cast<uint32_t>(hidden) : 0u;
    if (!(c.max_period > 1.0f)) r.refuse(ModelStatus::Unsupported, "t_max_period", "out of range");
    if (r.ok) check_variant(&r, c);
    if (r.ok) check_shape(&r, c);
    if (r.ok) read_segment(&r, &c);
    if (r.ok) read_sources(&r, &c);
    if (r.ok) *out = c;
    return r.ok;
}

}  // namespace models
}  // namespace bolt
