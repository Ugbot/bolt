// bolt_torch_convert.cpp — checkpoint nodes -> .boltw (MAXX-102). See
// torch_convert() in bolt/io/bolt_torch_zip.h.

#include "bolt/io/bolt_torch_zip.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "bolt/bolt_port.h"

namespace bolt {
namespace io {

namespace {

struct Build {
    const PickleDoc* doc;
    TorchError* err;
    WeightsConfigEntry* config;
    uint32_t config_count;
    WeightsTensorSrc* tensors;
    uint32_t tensor_count;
};

bool refuse(Build* b, TorchStatus status, const char* why, const char* what) noexcept {
    return torch_fail(b->err, status, 0, "%s: %.120s", why, what);
}

// Copies a Str node into a NUL-terminated field. Printable ASCII only, so
// the name survives the .boltw rules and is safe to print.
bool copy_text(const PickleDoc& doc, uint32_t node, char* out, uint32_t cap) noexcept {
    assert(out != nullptr && cap > 1u);
    const PickleNode& n = doc.nodes[node];
    if (n.kind != PickleKind::Str || n.b >= cap) return false;
    for (uint32_t i = 0; i < n.b; ++i) {
        const uint8_t c = doc.bytes[n.a + i];
        if (c < 0x20 || c > 0x7E) return false;
        out[i] = static_cast<char>(c);
    }
    std::memset(out + n.b, 0, cap - n.b);
    return true;
}

// ---- config ----------------------------------------------------------------

// Fills type and value from a scalar node.
bool scalar_value(const PickleDoc& doc, uint32_t node, WeightsConfigEntry* e) noexcept {
    const PickleNode& n = doc.nodes[node];
    const auto type = [e](WeightsConfigType t) noexcept { e->type = static_cast<uint32_t>(t); };
    switch (n.kind) {
        case PickleKind::None: type(WeightsConfigType::None); return true;
        case PickleKind::Bool: type(WeightsConfigType::Bool); e->i[0] = n.i; return true;
        case PickleKind::Int: type(WeightsConfigType::Int); e->i[0] = n.i; return true;
        case PickleKind::Float: type(WeightsConfigType::Float); e->f = n.f; return std::isfinite(n.f);
        case PickleKind::Str: type(WeightsConfigType::Str); return copy_text(doc, node, e->str, kWeightsStrBytes);
        case PickleKind::Fraction:
            type(WeightsConfigType::Fraction);
            e->i[0] = n.i;
            e->i[1] = n.den;
            return true;
        default: return false;
    }
}

WeightsConfigEntry* next_config(Build* b, const char* key) noexcept {
    if (b->config_count >= kWeightsMaxConfig) {
        (void)refuse(b, TorchStatus::TooLarge, "too many config values", key);
        return nullptr;
    }
    WeightsConfigEntry* e = &b->config[b->config_count++];
    *e = WeightsConfigEntry{};
    std::snprintf(e->key, sizeof(e->key), "%s", key);
    return e;
}

bool add_config(Build* b, const char* key, uint32_t node) noexcept {
    const PickleNode& n = b->doc->nodes[node];
    const bool list = n.kind == PickleKind::List || n.kind == PickleKind::Tuple;
    WeightsConfigEntry* e = next_config(b, key);
    if (e == nullptr) return false;
    if (!list) return scalar_value(*b->doc, node, e) || refuse(b, TorchStatus::Unsupported, "config value cannot be stored", key);
    e->type = static_cast<uint32_t>(WeightsConfigType::List);
    e->i[0] = n.b;
    uint32_t c = n.a;
    for (uint32_t i = 0; i < n.b; ++i) {
        char item[kWeightsKeyBytes];
        const int len = std::snprintf(item, sizeof(item), "%s.%u", key, i);
        if (len < 0 || static_cast<uint32_t>(len) >= sizeof(item)) return refuse(b, TorchStatus::Unsupported, "config key is too long", key);
        WeightsConfigEntry* x = next_config(b, item);
        if (x == nullptr) return false;
        if (!scalar_value(*b->doc, b->doc->cells[c].node, x)) return refuse(b, TorchStatus::Unsupported, "config value cannot be stored", item);
        c = b->doc->cells[c].next;
    }
    return true;
}

// kwargs and the class of a Demucs package.
bool add_package(Build* b, uint32_t klass, uint32_t args, uint32_t kwargs) noexcept {
    const PickleDoc& doc = *b->doc;
    if (args == kPickleNil || doc.nodes[args].kind != PickleKind::Tuple || doc.nodes[args].b != 0u) {
        return refuse(b, TorchStatus::BadCheckpoint, "package has positional arguments", "args");
    }
    if (kwargs == kPickleNil || doc.nodes[kwargs].kind != PickleKind::Dict) {
        return refuse(b, TorchStatus::BadCheckpoint, "package has no dict of arguments", "kwargs");
    }
    if (doc.nodes[klass].kind != PickleKind::Global) return refuse(b, TorchStatus::BadCheckpoint, "not a class", "klass");
    WeightsConfigEntry* e = next_config(b, "klass");
    assert(e != nullptr);
    e->type = static_cast<uint32_t>(WeightsConfigType::Str);
    std::snprintf(e->str, sizeof(e->str), "%s", pickle_global_name(doc, klass));
    uint32_t c = doc.nodes[kwargs].a;
    for (uint32_t i = 0; i < doc.nodes[kwargs].b; i += 2u) {
        const uint32_t v = doc.cells[c].next;
        char key[kWeightsKeyBytes];
        if (!copy_text(doc, doc.cells[c].node, key, sizeof(key))) return refuse(b, TorchStatus::Unsupported, "bad config key", "kwargs");
        if (!add_config(b, key, doc.cells[v].node)) return false;
        c = doc.cells[v].next;
    }
    return true;
}

// ---- tensors ---------------------------------------------------------------

bool boltw_dtype(TorchDType in, DType* out) noexcept {
    switch (in) {
        case TorchDType::F16: *out = DType::F16; return true;
        case TorchDType::F32: *out = DType::F32; return true;
        case TorchDType::BF16: *out = DType::BF16; return true;
        case TorchDType::I8: *out = DType::Int8; return true;
        default: return false;
    }
}

bool is_dense(const TorchTensor& t) noexcept {
    uint64_t expect = 1;
    for (uint32_t d = t.rank; d-- > 0u;) {
        if (t.dims[d] > 1u && t.strides[d] != expect) return false;
        expect *= t.dims[d];
    }
    return t.elems > 0u;
}

bool add_tensors(Build* b, uint32_t state) noexcept {
    const PickleDoc& doc = *b->doc;
    uint32_t c = doc.nodes[state].a;
    for (uint32_t i = 0; i < doc.nodes[state].b; i += 2u) {
        const uint32_t v = doc.cells[c].next;
        const PickleNode& n = doc.nodes[doc.cells[v].node];
        WeightsTensorSrc& t = b->tensors[b->tensor_count];
        t = WeightsTensorSrc{};
        if (!copy_text(doc, doc.cells[c].node, t.name, kWeightsNameBytes)) {
            return refuse(b, TorchStatus::Unsupported, "tensor name is too long or not ASCII", "state");
        }
        if (n.kind != PickleKind::Tensor) return refuse(b, TorchStatus::BadCheckpoint, "state value is not a tensor", t.name);
        const TorchTensor& src = doc.tensors[n.a];
        if (!boltw_dtype(src.dtype, &t.dtype)) return refuse(b, TorchStatus::Unsupported, torch_dtype_name(src.dtype), t.name);
        if (!is_dense(src)) return refuse(b, TorchStatus::Unsupported, "tensor is empty or not dense C order", t.name);
        assert(src.data != nullptr);
        t.rank = src.rank;
        std::memcpy(t.dims, src.dims, sizeof(t.dims));
        t.data = src.data;
        b->tensor_count++;
        c = doc.cells[v].next;
    }
    return true;
}

// The state dict node, with the package's config added when there is one.
bool find_state(Build* b, uint32_t* state) noexcept {
    const PickleDoc& doc = *b->doc;
    if (doc.nodes[doc.root].kind != PickleKind::Dict) return refuse(b, TorchStatus::BadCheckpoint, "top level is not a dict", "root");
    *state = doc.root;
    const uint32_t klass = pickle_dict_get(doc, doc.root, "klass");
    const uint32_t wrapped = pickle_dict_get(doc, doc.root, "state_dict");
    if (klass != kPickleNil) {
        *state = pickle_dict_get(doc, doc.root, "state");
        if (!add_package(b, klass, pickle_dict_get(doc, doc.root, "args"), pickle_dict_get(doc, doc.root, "kwargs"))) return false;
    } else if (wrapped != kPickleNil) {
        *state = wrapped;
    }
    if (*state == kPickleNil || doc.nodes[*state].kind != PickleKind::Dict || doc.nodes[*state].b == 0u) {
        return refuse(b, TorchStatus::BadCheckpoint, "no state dict", "state");
    }
    if (doc.nodes[*state].b / 2u > kWeightsMaxTensors) return refuse(b, TorchStatus::TooLarge, "too many tensors", "state");
    return true;
}

bool write_out(Build* b, const TorchConvertOptions& o, const char* path, TorchConvertStats* stats) noexcept {
    WeightsWriteDesc d;
    d.model = o.model;
    d.licence = o.licence;
    std::memcpy(d.source_sha256, o.source_sha256, sizeof(d.source_sha256));
    d.config = b->config;
    d.config_count = b->config_count;
    d.tensors = b->tensors;
    d.tensor_count = b->tensor_count;
    const WeightsStatus st = weights_write(path, d);
    if (st != WeightsStatus::Ok) return refuse(b, TorchStatus::WriteFailed, "cannot write .boltw", weights_status_name(st));
    if (stats == nullptr) return true;
    *stats = TorchConvertStats{b->tensor_count, b->config_count, 0};
    for (uint32_t i = 0; i < b->tensor_count; ++i) {
        const WeightsTensorSrc& t = b->tensors[i];
        stats->tensor_bytes += t.dims[0] * t.dims[1] * t.dims[2] * t.dims[3] * static_cast<uint64_t>(dtype_element_bytes(t.dtype));
    }
    return true;
}

template <class T>
T* alloc_array(uint64_t n) noexcept {
    return static_cast<T*>(bolt_aligned_alloc(64, static_cast<size_t>((n * sizeof(T) + 63u) / 64u * 64u)));
}

}  // namespace

bool torch_convert(const TorchArchive& archive, const TorchConvertOptions& options, const char* out_path,
                   TorchConvertStats* stats, TorchError* err) noexcept {
    assert(archive.doc.block != nullptr);
    if (options.model == nullptr || out_path == nullptr || options.licence == WeightsLicence::Invalid) {
        return torch_fail(err, TorchStatus::BadCheckpoint, 0, "model, licence and output path are required");
    }
    Build b{&archive.doc, err, alloc_array<WeightsConfigEntry>(kWeightsMaxConfig), 0u, nullptr, 0u};
    uint32_t state = kPickleNil;
    bool ok = b.config != nullptr || torch_fail(err, TorchStatus::NoMemory, 0, "no memory for the config");
    ok = ok && find_state(&b, &state);
    if (ok) {
        b.tensors = alloc_array<WeightsTensorSrc>(archive.doc.nodes[state].b / 2u);
        ok = b.tensors != nullptr || torch_fail(err, TorchStatus::NoMemory, 0, "no memory for the tensor table");
    }
    ok = ok && add_tensors(&b, state) && write_out(&b, options, out_path, stats);
    if (b.tensors != nullptr) bolt_aligned_free(b.tensors);
    if (b.config != nullptr) bolt_aligned_free(b.config);
    return ok;
}

}  // namespace io
}  // namespace bolt
