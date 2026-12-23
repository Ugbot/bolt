// bolt/io/bolt_weights.h — .boltw, Bolt's memory-mapped weight file (MAXX-102).
//
// Layout (little-endian; every struct below is the on-disk record):
//
//   0                 WeightsHeader (256 bytes)
//   256               config_count x WeightsConfigEntry (128 bytes), by key
//   256 + 128 * cc    tensor_count x WeightsTensorEntry (160 bytes), by name
//   data_off          tensor bytes; data_off is the next 16 KiB boundary
//   file_bytes        a multiple of 16 KiB
//
// Tensors lie in table order, each at the next 64-byte boundary, gaps are
// zero. So a set of tensors has exactly one encoding, and the reader checks
// every offset for equality instead of for plausibility: overlaps, holes and
// trailing bytes cannot be expressed.
//
// The data region starts and ends on a 16 KiB boundary, so a page-aligned
// mapping of the file can be handed to buf_wrap_host() (compute/device.h) as
// it is, on the CPU and on Metal, and each tensor is an offset into that one
// buffer.
//
// Integrity: meta_crc32c covers the header (with that field zero), both
// tables and the gap before the data, and is always checked. Each tensor
// carries its own crc32c, checked by weights_verify() (it reads every page).
// source_sha256 names the checkpoint the file was converted from.
//
// Licence: the tag is mandatory. The reader reports it; whether a model may
// load research-only weights is the model loader's decision, helped by
// weights_licence_is_research().
//
// No allocation on open: the view points into the mapping. The caller must
// not truncate the file while it is mapped.

#pragma once

#include <cstdint>

#include "bolt/bolt_tensor.h"
#include "bolt/io/bolt_file_io.h"
#include "bolt/io/bolt_weights_limits.h"

namespace bolt {
namespace io {

enum class WeightsStatus : uint8_t {
    Ok = 0,
    IoError = 1,       // open, map, write or rename failed
    BadMagic = 2,      // not a .boltw file
    BadVersion = 3,    // written by another format version
    Corrupt = 4,       // metadata CRC, layout or field check failed
    BadTensorCrc = 5,  // weights_verify: tensor bytes differ
    InvalidArg = 6,    // writer: a field that the format cannot hold
    TooLarge = 7,
    NoMemory = 8,
};
const char* weights_status_name(WeightsStatus status) noexcept;

// Tags of music-maxxing docs/research/2026-12-21-stems-pure-cpp.md section 7.
enum class WeightsLicence : uint32_t {
    Invalid = 0,
    ResearchOnly = 1,
    AuthorDeclaredMit = 2,  // author says MIT, training data undisclosed
    MitVerified = 3,
    Own = 4,                // trained by us on data we may use
};
const char* weights_licence_name(WeightsLicence licence) noexcept;  // "research_only", ...
bool weights_licence_parse(const char* name, WeightsLicence* out) noexcept;
// True for tags that need an explicit opt-in to load. AuthorDeclaredMit is
// one of them until the owner decides otherwise (same document).
bool weights_licence_is_research(WeightsLicence licence) noexcept;

enum class WeightsConfigType : uint32_t {
    None = 0,
    Bool = 1,      // i[0] is 0 or 1
    Int = 2,       // i[0]
    Float = 3,     // f
    Str = 4,       // str
    Fraction = 5,  // i[0] / i[1], i[1] > 0
    List = 6,      // i[0] elements, stored as "<key>.0", "<key>.1", ...
};

struct WeightsHeader {
    char magic[8];           // "BOLTWT01"
    uint32_t version;
    uint32_t header_bytes;   // 256
    uint32_t endian;         // 0x01020304 as written by a little-endian host
    uint32_t tensor_count;
    uint32_t config_count;
    uint32_t licence;        // WeightsLicence
    uint64_t config_off;
    uint64_t tensor_off;
    uint64_t data_off;
    uint64_t file_bytes;
    uint8_t source_sha256[32];
    char model[kWeightsModelBytes];
    uint32_t meta_crc32c;
    uint8_t reserved[92];    // zero
};
static_assert(sizeof(WeightsHeader) == 256, "on-disk header");

struct WeightsConfigEntry {
    char key[kWeightsKeyBytes];
    uint32_t type;           // WeightsConfigType
    uint32_t reserved;       // zero
    int64_t i[2];
    double f;
    char str[kWeightsStrBytes];
};
static_assert(sizeof(WeightsConfigEntry) == 128, "on-disk config entry");

struct WeightsTensorEntry {
    char name[kWeightsNameBytes];
    uint32_t dtype;          // bolt::DType: F32, F16, BF16 or Int8
    uint32_t rank;           // 0..4
    uint64_t dims[kWeightsMaxRank];  // row-major, >= 1; 1 past the rank
    uint64_t offset;         // from the start of the file
    uint64_t nbytes;
    uint32_t crc32c;
    uint32_t reserved;       // zero
};
static_assert(sizeof(WeightsTensorEntry) == 160, "on-disk tensor entry");

// ---- reading ---------------------------------------------------------------

struct WeightsView {
    const uint8_t* base = nullptr;
    uint64_t size = 0;
    const WeightsHeader* header = nullptr;
    const WeightsConfigEntry* config = nullptr;
    const WeightsTensorEntry* tensors = nullptr;
};

struct WeightsFile {
    MappedFile map{};
    WeightsView view;
};

// Validates `size` bytes at `base` (8-byte aligned) as a whole .boltw image.
// Safe on hostile input; leaves *out empty on failure.
WeightsStatus weights_parse(const uint8_t* base, uint64_t size, WeightsView* out) noexcept;

// Maps and parses. `out` must be fresh or closed. Metadata pages are read;
// tensor pages are not until they are used.
WeightsStatus weights_open(const char* path, WeightsFile* out) noexcept;
void weights_close(WeightsFile* file) noexcept;  // idempotent

// Checks every tensor's crc32c and that the gaps are zero (reads the file).
WeightsStatus weights_verify(const WeightsView& view) noexcept;

// Null when absent.
const WeightsTensorEntry* weights_find(const WeightsView& view, const char* name) noexcept;
const void* weights_data(const WeightsView& view, const WeightsTensorEntry* tensor) noexcept;
const WeightsConfigEntry* weights_config(const WeightsView& view, const char* key) noexcept;
// Typed lookups: false when the key is absent or has another type.
bool weights_config_int(const WeightsView& view, const char* key, int64_t* out) noexcept;
bool weights_config_bool(const WeightsView& view, const char* key, bool* out) noexcept;
bool weights_config_float(const WeightsView& view, const char* key, double* out) noexcept;

// ---- writing (offline tools) -----------------------------------------------

struct WeightsTensorSrc {
    char name[kWeightsNameBytes] = {};
    DType dtype = DType::F32;
    uint32_t rank = 0;
    uint64_t dims[kWeightsMaxRank] = {1, 1, 1, 1};
    const void* data = nullptr;
};

struct WeightsWriteDesc {
    const char* model = nullptr;
    WeightsLicence licence = WeightsLicence::Invalid;
    uint8_t source_sha256[32] = {};
    const WeightsConfigEntry* config = nullptr;  // any order, unique keys
    uint32_t config_count = 0;
    const WeightsTensorSrc* tensors = nullptr;   // any order, unique names
    uint32_t tensor_count = 0;
};

// Writes `<path>.tmp` (which must not exist), then renames it over `path`.
// The bytes depend only on `desc`. On failure the temporary is removed and
// `path` is untouched. Not fsynced: weights_verify() the result if it matters.
WeightsStatus weights_write(const char* path, const WeightsWriteDesc& desc) noexcept;

}  // namespace io
}  // namespace bolt
