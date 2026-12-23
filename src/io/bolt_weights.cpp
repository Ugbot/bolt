// bolt_weights.cpp — reader and writer of the .boltw weight file (MAXX-102).

#include "bolt/io/bolt_weights.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <system_error>

#include "bolt/bolt_port.h"
#include "bolt/io/bolt_crc32c.h"

namespace bolt {
namespace io {

namespace {

static_assert(std::endian::native == std::endian::little, ".boltw is little-endian and read in place");

constexpr char kMagic[8] = {'B', 'O', 'L', 'T', 'W', 'T', '0', '1'};
constexpr uint32_t kEndianTag = 0x01020304u;

constexpr uint64_t round_up(uint64_t v, uint64_t align) noexcept { return (v + align - 1u) / align * align; }

// A NUL-terminated, printable-ASCII, zero-padded name; may be empty only if
// `empty_ok`.
bool text_ok(const char* s, uint32_t cap, bool empty_ok) noexcept {
    assert(s != nullptr && cap > 0u);
    uint32_t n = 0;
    while (n < cap && s[n] != '\0') {
        if (s[n] < 0x20 || s[n] > 0x7E) return false;
        ++n;
    }
    if (n == cap || (n == 0u && !empty_ok)) return false;
    for (uint32_t i = n; i < cap; ++i) {
        if (s[i] != '\0') return false;
    }
    return true;
}

bool all_zero(const uint8_t* p, uint64_t n) noexcept {
    assert(p != nullptr || n == 0u);
    uint8_t acc = 0;
    for (uint64_t i = 0; i < n; ++i) acc |= p[i];
    return acc == 0u;
}

uint64_t dtype_bytes(uint32_t dtype) noexcept {
    switch (dtype) {
        case static_cast<uint32_t>(DType::F32): return 4;
        case static_cast<uint32_t>(DType::F16): return 2;
        case static_cast<uint32_t>(DType::BF16): return 2;
        case static_cast<uint32_t>(DType::Int8): return 1;
        default: return 0;
    }
}

// Bytes of a dense tensor; 0 when the shape or dtype is not allowed.
uint64_t tensor_bytes(uint32_t dtype, uint32_t rank, const uint64_t* dims) noexcept {
    assert(dims != nullptr);
    uint64_t bytes = dtype_bytes(dtype);
    if (bytes == 0u || rank > kWeightsMaxRank) return 0;
    for (uint32_t d = 0; d < kWeightsMaxRank; ++d) {
        if (dims[d] == 0u || dims[d] > kWeightsMaxFileBytes / bytes) return 0;
        if (d >= rank && dims[d] != 1u) return 0;
        bytes *= dims[d];
    }
    return bytes;
}

bool config_ok(const WeightsConfigEntry& e) noexcept {
    if (!text_ok(e.key, kWeightsKeyBytes, false) || !text_ok(e.str, kWeightsStrBytes, true)) return false;
    if (e.reserved != 0u || !std::isfinite(e.f)) return false;
    const bool no_f = std::bit_cast<uint64_t>(e.f) == 0u;
    const bool no_i = e.i[0] == 0 && e.i[1] == 0;
    const bool no_s = e.str[0] == '\0';
    switch (static_cast<WeightsConfigType>(e.type)) {
        case WeightsConfigType::None: return no_f && no_i && no_s;
        case WeightsConfigType::Bool: return no_f && no_s && e.i[1] == 0 && (e.i[0] == 0 || e.i[0] == 1);
        case WeightsConfigType::Int: return no_f && no_s && e.i[1] == 0;
        case WeightsConfigType::Float: return no_i && no_s;
        case WeightsConfigType::Str: return no_f && no_i;
        case WeightsConfigType::Fraction: return no_f && no_s && e.i[1] > 0;
        case WeightsConfigType::List:
            return no_f && no_s && e.i[1] == 0 && e.i[0] >= 0 && e.i[0] <= int64_t{kWeightsMaxConfig};
    }
    return false;
}

bool licence_ok(uint32_t tag) noexcept {
    return tag >= static_cast<uint32_t>(WeightsLicence::ResearchOnly) &&
           tag <= static_cast<uint32_t>(WeightsLicence::Own);
}

uint32_t meta_crc(const WeightsHeader& header, const uint8_t* tables, uint64_t bytes) noexcept {
    WeightsHeader h = header;
    h.meta_crc32c = 0u;
    return crc32c_update(crc32c(&h, sizeof(h)), tables, static_cast<size_t>(bytes));
}

// Header fields and the table layout they imply.
WeightsStatus check_header(const WeightsHeader& h, uint64_t size) noexcept {
    if (std::memcmp(h.magic, kMagic, sizeof(kMagic)) != 0) return WeightsStatus::BadMagic;
    if (h.version != kWeightsVersion) return WeightsStatus::BadVersion;
    if (h.header_bytes != sizeof(WeightsHeader) || h.endian != kEndianTag) return WeightsStatus::Corrupt;
    if (h.tensor_count == 0u || h.tensor_count > kWeightsMaxTensors) return WeightsStatus::Corrupt;
    if (h.config_count > kWeightsMaxConfig || !licence_ok(h.licence)) return WeightsStatus::Corrupt;
    if (!text_ok(h.model, kWeightsModelBytes, false)) return WeightsStatus::Corrupt;
    if (!all_zero(h.reserved, sizeof(h.reserved))) return WeightsStatus::Corrupt;
    const uint64_t tensor_off = sizeof(WeightsHeader) + uint64_t{h.config_count} * sizeof(WeightsConfigEntry);
    const uint64_t end = tensor_off + uint64_t{h.tensor_count} * sizeof(WeightsTensorEntry);
    if (h.config_off != sizeof(WeightsHeader) || h.tensor_off != tensor_off) return WeightsStatus::Corrupt;
    if (h.data_off != round_up(end, kWeightsPageBytes)) return WeightsStatus::Corrupt;
    if (h.file_bytes != size || h.data_off >= size) return WeightsStatus::Corrupt;
    if (size % kWeightsPageBytes != 0u) return WeightsStatus::Corrupt;
    return WeightsStatus::Ok;
}

WeightsStatus check_tables(const WeightsView& v) noexcept {
    const WeightsHeader& h = *v.header;
    for (uint32_t i = 0; i < h.config_count; ++i) {
        if (!config_ok(v.config[i])) return WeightsStatus::Corrupt;
        if (i > 0u && std::strcmp(v.config[i - 1u].key, v.config[i].key) >= 0) return WeightsStatus::Corrupt;
    }
    uint64_t at = h.data_off;
    for (uint32_t i = 0; i < h.tensor_count; ++i) {
        const WeightsTensorEntry& t = v.tensors[i];
        if (!text_ok(t.name, kWeightsNameBytes, false) || t.reserved != 0u) return WeightsStatus::Corrupt;
        if (i > 0u && std::strcmp(v.tensors[i - 1u].name, t.name) >= 0) return WeightsStatus::Corrupt;
        const uint64_t bytes = tensor_bytes(t.dtype, t.rank, t.dims);
        if (bytes == 0u || t.nbytes != bytes) return WeightsStatus::Corrupt;
        if (t.offset != at || bytes > h.file_bytes - at) return WeightsStatus::Corrupt;
        at = round_up(at + bytes, kWeightsTensorAlign);
        // check_header: file_bytes is a multiple of 16 KiB, so rounding never
        // passes it.
        assert(at <= h.file_bytes);
    }
    return round_up(at, kWeightsPageBytes) == h.file_bytes ? WeightsStatus::Ok : WeightsStatus::Corrupt;
}

}  // namespace

const char* weights_status_name(WeightsStatus status) noexcept {
    switch (status) {
        case WeightsStatus::Ok: return "Ok";
        case WeightsStatus::IoError: return "IoError";
        case WeightsStatus::BadMagic: return "BadMagic";
        case WeightsStatus::BadVersion: return "BadVersion";
        case WeightsStatus::Corrupt: return "Corrupt";
        case WeightsStatus::BadTensorCrc: return "BadTensorCrc";
        case WeightsStatus::InvalidArg: return "InvalidArg";
        case WeightsStatus::TooLarge: return "TooLarge";
        case WeightsStatus::NoMemory: return "NoMemory";
    }
    return "Unknown";
}

const char* weights_licence_name(WeightsLicence licence) noexcept {
    switch (licence) {
        case WeightsLicence::Invalid: return "invalid";
        case WeightsLicence::ResearchOnly: return "research_only";
        case WeightsLicence::AuthorDeclaredMit: return "author_declared_mit";
        case WeightsLicence::MitVerified: return "mit_verified";
        case WeightsLicence::Own: return "own";
    }
    return "invalid";
}

bool weights_licence_parse(const char* name, WeightsLicence* out) noexcept {
    assert(out != nullptr);
    if (name == nullptr) return false;
    for (uint32_t t = 1; licence_ok(t); ++t) {
        if (std::strcmp(name, weights_licence_name(static_cast<WeightsLicence>(t))) != 0) continue;
        *out = static_cast<WeightsLicence>(t);
        return true;
    }
    return false;
}

bool weights_licence_is_research(WeightsLicence licence) noexcept {
    return licence != WeightsLicence::MitVerified && licence != WeightsLicence::Own;
}

// ---- reading ---------------------------------------------------------------

WeightsStatus weights_parse(const uint8_t* base, uint64_t size, WeightsView* out) noexcept {
    assert(out != nullptr);
    *out = WeightsView{};
    if (base == nullptr || reinterpret_cast<uintptr_t>(base) % alignof(WeightsHeader) != 0u) {
        return WeightsStatus::InvalidArg;
    }
    if (size < sizeof(kMagic) || std::memcmp(base, kMagic, sizeof(kMagic)) != 0) return WeightsStatus::BadMagic;
    if (size < sizeof(WeightsHeader)) return WeightsStatus::Corrupt;
    if (size > kWeightsMaxFileBytes) return WeightsStatus::TooLarge;
    WeightsView v;
    v.base = base;
    v.size = size;
    v.header = reinterpret_cast<const WeightsHeader*>(base);
    const WeightsStatus hs = check_header(*v.header, size);
    if (hs != WeightsStatus::Ok) return hs;
    const uint8_t* tables = base + sizeof(WeightsHeader);
    if (meta_crc(*v.header, tables, v.header->data_off - sizeof(WeightsHeader)) != v.header->meta_crc32c) {
        return WeightsStatus::Corrupt;
    }
    v.config = reinterpret_cast<const WeightsConfigEntry*>(base + v.header->config_off);
    v.tensors = reinterpret_cast<const WeightsTensorEntry*>(base + v.header->tensor_off);
    const uint64_t end = v.header->tensor_off + uint64_t{v.header->tensor_count} * sizeof(WeightsTensorEntry);
    if (!all_zero(base + end, v.header->data_off - end)) return WeightsStatus::Corrupt;
    const WeightsStatus ts = check_tables(v);
    if (ts != WeightsStatus::Ok) return ts;
    *out = v;
    return WeightsStatus::Ok;
}

WeightsStatus weights_open(const char* path, WeightsFile* out) noexcept {
    assert(out != nullptr && out->view.base == nullptr);
    if (path == nullptr) return WeightsStatus::InvalidArg;
    MappedFile map{};
    const FileIoStatus io = mapped_file_open_bounded(path, 1u, kWeightsMaxFileBytes, &map);
    if (io == FileIoStatus::kTooLarge) return WeightsStatus::TooLarge;
    if (io != FileIoStatus::kOk) return WeightsStatus::IoError;
    WeightsView view;
    const WeightsStatus st = weights_parse(map.base, map.size, &view);
    if (st != WeightsStatus::Ok) {
        mapped_file_close(&map);
        return st;
    }
    mapped_file_release_handle(&map);
    out->map = map;
    out->view = view;
    return WeightsStatus::Ok;
}

void weights_close(WeightsFile* file) noexcept {
    if (file == nullptr || file->view.base == nullptr) return;
    mapped_file_close(&file->map);
    file->map = MappedFile{};
    file->view = WeightsView{};
}

WeightsStatus weights_verify(const WeightsView& view) noexcept {
    assert(view.header != nullptr);
    uint64_t at = view.header->data_off;
    for (uint32_t i = 0; i < view.header->tensor_count; ++i) {
        const WeightsTensorEntry& t = view.tensors[i];
        assert(t.offset >= at);
        if (!all_zero(view.base + at, t.offset - at)) return WeightsStatus::Corrupt;
        if (crc32c(view.base + t.offset, static_cast<size_t>(t.nbytes)) != t.crc32c) {
            return WeightsStatus::BadTensorCrc;
        }
        at = t.offset + t.nbytes;
    }
    return all_zero(view.base + at, view.size - at) ? WeightsStatus::Ok : WeightsStatus::Corrupt;
}

const WeightsTensorEntry* weights_find(const WeightsView& view, const char* name) noexcept {
    assert(view.header != nullptr && name != nullptr);
    const WeightsTensorEntry* end = view.tensors + view.header->tensor_count;
    const WeightsTensorEntry* it =
        std::lower_bound(view.tensors, end, name, [](const WeightsTensorEntry& t, const char* n) noexcept {
            return std::strcmp(t.name, n) < 0;
        });
    return it != end && std::strcmp(it->name, name) == 0 ? it : nullptr;
}

const void* weights_data(const WeightsView& view, const WeightsTensorEntry* tensor) noexcept {
    assert(tensor >= view.tensors && tensor < view.tensors + view.header->tensor_count);
    assert(tensor->offset + tensor->nbytes <= view.size);
    return view.base + tensor->offset;
}

const WeightsConfigEntry* weights_config(const WeightsView& view, const char* key) noexcept {
    assert(view.header != nullptr && key != nullptr);
    const WeightsConfigEntry* end = view.config + view.header->config_count;
    const WeightsConfigEntry* it =
        std::lower_bound(view.config, end, key, [](const WeightsConfigEntry& e, const char* k) noexcept {
            return std::strcmp(e.key, k) < 0;
        });
    return it != end && std::strcmp(it->key, key) == 0 ? it : nullptr;
}

namespace {
const WeightsConfigEntry* typed(const WeightsView& view, const char* key, WeightsConfigType type) noexcept {
    const WeightsConfigEntry* e = weights_config(view, key);
    return e != nullptr && e->type == static_cast<uint32_t>(type) ? e : nullptr;
}
}  // namespace

bool weights_config_int(const WeightsView& view, const char* key, int64_t* out) noexcept {
    assert(out != nullptr);
    const WeightsConfigEntry* e = typed(view, key, WeightsConfigType::Int);
    if (e != nullptr) *out = e->i[0];
    return e != nullptr;
}

bool weights_config_bool(const WeightsView& view, const char* key, bool* out) noexcept {
    assert(out != nullptr);
    const WeightsConfigEntry* e = typed(view, key, WeightsConfigType::Bool);
    if (e != nullptr) *out = e->i[0] != 0;
    return e != nullptr;
}

bool weights_config_float(const WeightsView& view, const char* key, double* out) noexcept {
    assert(out != nullptr);
    const WeightsConfigEntry* e = typed(view, key, WeightsConfigType::Float);
    if (e != nullptr) *out = e->f;
    return e != nullptr;
}

// ---- writing ---------------------------------------------------------------

namespace {

// One metadata block (header, tables, gap) plus the source index per tensor.
struct Plan {
    uint8_t* meta;
    uint64_t meta_bytes;
    uint32_t* order;
    WeightsHeader* header;
    WeightsConfigEntry* config;
    WeightsTensorEntry* tensors;
};

bool desc_ok(const WeightsWriteDesc& d) noexcept {
    if (d.model == nullptr || !licence_ok(static_cast<uint32_t>(d.licence))) return false;
    if (d.tensors == nullptr || d.tensor_count == 0u || d.tensor_count > kWeightsMaxTensors) return false;
    if (d.config_count > kWeightsMaxConfig || (d.config_count > 0u && d.config == nullptr)) return false;
    const size_t n = std::strlen(d.model);
    if (n == 0u || n >= kWeightsModelBytes) return false;
    for (uint32_t i = 0; i < d.config_count; ++i) {
        if (!config_ok(d.config[i])) return false;
    }
    for (uint32_t i = 0; i < d.tensor_count; ++i) {
        const WeightsTensorSrc& t = d.tensors[i];
        if (t.data == nullptr || !text_ok(t.name, kWeightsNameBytes, false)) return false;
        if (tensor_bytes(static_cast<uint32_t>(t.dtype), t.rank, t.dims) == 0u) return false;
    }
    return true;
}

bool plan_alloc(const WeightsWriteDesc& d, Plan* p) noexcept {
    const uint64_t tensor_off = sizeof(WeightsHeader) + uint64_t{d.config_count} * sizeof(WeightsConfigEntry);
    p->meta_bytes = round_up(tensor_off + uint64_t{d.tensor_count} * sizeof(WeightsTensorEntry), kWeightsPageBytes);
    p->meta = static_cast<uint8_t*>(bolt_aligned_alloc(64, static_cast<size_t>(p->meta_bytes)));
    p->order = static_cast<uint32_t*>(
        bolt_aligned_alloc(64, static_cast<size_t>(round_up(uint64_t{d.tensor_count} * 4u, 64u))));
    if (p->meta == nullptr || p->order == nullptr) return false;
    std::memset(p->meta, 0, static_cast<size_t>(p->meta_bytes));
    p->header = reinterpret_cast<WeightsHeader*>(p->meta);
    p->config = reinterpret_cast<WeightsConfigEntry*>(p->meta + sizeof(WeightsHeader));
    p->tensors = reinterpret_cast<WeightsTensorEntry*>(p->meta + tensor_off);
    p->header->config_off = sizeof(WeightsHeader);
    p->header->tensor_off = tensor_off;
    p->header->data_off = p->meta_bytes;
    return true;
}

void plan_free(Plan* p) noexcept {
    if (p->meta != nullptr) bolt_aligned_free(p->meta);
    if (p->order != nullptr) bolt_aligned_free(p->order);
}

void fill_tensors(const WeightsWriteDesc& d, Plan* p) noexcept {
    for (uint32_t i = 0; i < d.tensor_count; ++i) p->order[i] = i;
    std::sort(p->order, p->order + d.tensor_count, [&d](uint32_t a, uint32_t b) noexcept {
        return std::strcmp(d.tensors[a].name, d.tensors[b].name) < 0;
    });
    uint64_t at = p->header->data_off;
    for (uint32_t i = 0; i < d.tensor_count; ++i) {
        const WeightsTensorSrc& s = d.tensors[p->order[i]];
        WeightsTensorEntry& t = p->tensors[i];
        std::memcpy(t.name, s.name, sizeof(t.name));
        t.dtype = static_cast<uint32_t>(s.dtype);
        t.rank = s.rank;
        std::memcpy(t.dims, s.dims, sizeof(t.dims));
        t.nbytes = tensor_bytes(t.dtype, t.rank, t.dims);
        t.offset = at;
        t.crc32c = crc32c(s.data, static_cast<size_t>(t.nbytes));
        at = round_up(at + t.nbytes, kWeightsTensorAlign);
        if (at > kWeightsMaxFileBytes) break;  // reported by the caller through file_bytes
    }
    p->header->file_bytes = round_up(at, kWeightsPageBytes);
}

WeightsStatus plan_fill(const WeightsWriteDesc& d, Plan* p) noexcept {
    WeightsHeader* h = p->header;
    std::memcpy(h->magic, kMagic, sizeof(kMagic));
    h->version = kWeightsVersion;
    h->header_bytes = sizeof(WeightsHeader);
    h->endian = kEndianTag;
    h->tensor_count = d.tensor_count;
    h->config_count = d.config_count;
    h->licence = static_cast<uint32_t>(d.licence);
    std::memcpy(h->source_sha256, d.source_sha256, sizeof(h->source_sha256));
    std::memcpy(h->model, d.model, std::strlen(d.model));
    if (d.config_count > 0u) std::memcpy(p->config, d.config, d.config_count * sizeof(WeightsConfigEntry));
    std::sort(p->config, p->config + d.config_count,
              [](const WeightsConfigEntry& a, const WeightsConfigEntry& b) noexcept {
                  return std::strcmp(a.key, b.key) < 0;
              });
    fill_tensors(d, p);
    if (h->file_bytes > kWeightsMaxFileBytes) return WeightsStatus::TooLarge;
    h->meta_crc32c = meta_crc(*h, p->meta + sizeof(*h), p->meta_bytes - sizeof(*h));
    // The reader's own rules: refuses duplicate names and keys.
    WeightsView v;
    v.header = h;
    v.config = p->config;
    v.tensors = p->tensors;
    const WeightsStatus hs = check_header(*h, h->file_bytes);
    const WeightsStatus ts = hs == WeightsStatus::Ok ? check_tables(v) : hs;
    return ts == WeightsStatus::Ok ? WeightsStatus::Ok : WeightsStatus::InvalidArg;
}

bool put(std::FILE* f, const void* p, uint64_t n) noexcept {
    return n == 0u || std::fwrite(p, 1, static_cast<size_t>(n), f) == n;
}

bool write_all(std::FILE* f, const WeightsWriteDesc& d, const Plan& p) noexcept {
    static constexpr uint8_t kZeros[kWeightsPageBytes] = {};
    if (!put(f, p.meta, p.meta_bytes)) return false;
    uint64_t at = p.meta_bytes;
    for (uint32_t i = 0; i < d.tensor_count; ++i) {
        const WeightsTensorEntry& t = p.tensors[i];
        assert(t.offset >= at && t.offset - at < kWeightsTensorAlign);
        if (!put(f, kZeros, t.offset - at) || !put(f, d.tensors[p.order[i]].data, t.nbytes)) return false;
        at = t.offset + t.nbytes;
    }
    assert(p.header->file_bytes - at < kWeightsPageBytes);
    return put(f, kZeros, p.header->file_bytes - at) && std::fflush(f) == 0;
}

WeightsStatus write_file(const char* path, const WeightsWriteDesc& d, const Plan& p) noexcept {
    char tmp[kWeightsMaxPathBytes];
    const int n = std::snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    if (n <= 0 || static_cast<uint32_t>(n) >= sizeof(tmp)) return WeightsStatus::InvalidArg;
    std::FILE* f = std::fopen(tmp, "wbx");
    if (f == nullptr) return WeightsStatus::IoError;
    const bool wrote = write_all(f, d, p);
    const bool closed = std::fclose(f) == 0;
    bool ok = wrote && closed;
    if (ok) {
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        ok = !ec;
    }
    if (!ok) (void)std::remove(tmp);
    return ok ? WeightsStatus::Ok : WeightsStatus::IoError;
}

}  // namespace

WeightsStatus weights_write(const char* path, const WeightsWriteDesc& desc) noexcept {
    if (path == nullptr || path[0] == '\0' || !desc_ok(desc)) return WeightsStatus::InvalidArg;
    Plan plan{};
    if (!plan_alloc(desc, &plan)) {
        plan_free(&plan);
        return WeightsStatus::NoMemory;
    }
    WeightsStatus st = plan_fill(desc, &plan);
    if (st == WeightsStatus::Ok) st = write_file(path, desc, plan);
    plan_free(&plan);
    return st;
}

}  // namespace io
}  // namespace bolt
