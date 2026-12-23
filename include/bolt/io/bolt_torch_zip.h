// bolt/io/bolt_torch_zip.h — reads a PyTorch checkpoint (.th / .pt / .ckpt)
// without PyTorch and without running anything in it (MAXX-102).
//
// A checkpoint written by torch.save() is a zip of STORED entries: one
// pickle, `<root>/data.pkl`, and one raw little-endian storage per tensor,
// `<root>/data/<key>`. A pickle is a program, and Python's unpickler will
// call whatever it names. The reader here is not an unpickler: it is a small
// stack machine that builds inert, bounded nodes.
//
//   * Opcodes: the protocol-2 subset torch emits for a state dict (the
//     switch in bolt_torch_pickle.cpp). Any other byte is refused.
//   * Globals: a fixed allowlist, matched exactly (kGlobals in the same
//     file): OrderedDict, _rebuild_tensor_v2, the torch.*Storage classes,
//     Fraction, and a few names that become opaque markers (the Demucs model
//     classes and the numpy scalar constructors in its training log).
//     Any other name is refused before it reaches the stack.
//   * REDUCE on an allowed global checks the argument shapes and makes a
//     node. Nothing is imported, constructed or called.
//   * Every stack, memo, node and tensor count is capped
//     (bolt_weights_limits.h) and total memory is a small multiple of the
//     input size. Nodes are shared, never expanded.
//
// Zip rules: STORED only, no encryption, one disk, no archive comment, no
// central extra fields, local headers that agree with the directory, entries
// in file order without overlap, CRC-32 checked. The zip64 end record torch
// always writes is accepted when it repeats the classic one; archives that
// need zip64 (4 GiB and more) are refused.
//
// All functions are safe on hostile input. Offline and tool use only: the
// runtime loads .boltw (bolt_weights.h) and does not link this.

#pragma once

#include <cstdint>

#include "bolt/io/bolt_weights.h"
#include "bolt/io/bolt_weights_limits.h"

namespace bolt {
namespace io {

enum class TorchStatus : uint8_t {
    Ok = 0,
    NotZip = 1,
    ZipUnsupported = 2,   // compression, encryption, zip64 sizes, comments
    ZipCorrupt = 3,       // records that disagree, overlap or run out of bounds
    ZipBadCrc = 4,
    TooLarge = 5,         // over a cap in bolt_weights_limits.h
    NoMemory = 6,
    BadOpcode = 7,        // opcode outside the allowed subset
    ForbiddenGlobal = 8,  // GLOBAL outside the allowlist
    BadPickle = 9,        // truncated, stack misuse, wrong argument shapes
    BadCheckpoint = 10,   // parses, but is not a state dict we understand
    Unsupported = 11,     // dtype, rank or strides .boltw does not hold
    WriteFailed = 12,
};
const char* torch_status_name(TorchStatus status) noexcept;

// The first failure: where (byte offset in the zip or in the pickle) and why.
struct TorchError {
    TorchStatus status = TorchStatus::Ok;
    uint64_t offset = 0;
    char text[kTorchErrorBytes] = {};
};

// ---- zip -------------------------------------------------------------------

struct ZipEntry {
    const char* name;  // into the archive, not NUL-terminated
    uint32_t name_len;
    uint32_t crc32;
    const uint8_t* data;
    uint64_t size;
};

struct ZipArchive {
    const uint8_t* base = nullptr;
    uint64_t size = 0;
    ZipEntry* entries = nullptr;  // sorted by name; owned
    uint32_t count = 0;
};

bool zip_open(const uint8_t* base, uint64_t size, ZipArchive* out, TorchError* err) noexcept;
void zip_close(ZipArchive* zip) noexcept;  // idempotent
const ZipEntry* zip_find(const ZipArchive& zip, const char* name, uint32_t name_len) noexcept;

// ---- pickle ----------------------------------------------------------------

enum class PickleKind : uint8_t {
    None = 0,
    Bool,        // i
    Int,         // i
    Float,       // f
    Str,         // a = offset in the pickle, b = bytes (UTF-8, unchecked)
    Tuple,       // a = first cell, b = items
    List,
    Dict,        // key and value cells alternate; b counts both
    Global,      // a = index for pickle_global_name(); sub = its class
    Fraction,    // i / f_den
    Storage,     // sub = TorchDType, a = key Str node, i = elements
    Tensor,      // a = index into PickleDoc::tensors
    Opaque,      // result of calling an opaque marker
};

enum class TorchDType : uint8_t { F16 = 0, F32, BF16, F64, I64, I32, I16, I8, U8, Bool };
uint32_t torch_dtype_bytes(TorchDType dtype) noexcept;
const char* torch_dtype_name(TorchDType dtype) noexcept;

inline constexpr uint32_t kPickleNil = 0xFFFFFFFFu;

struct PickleNode {
    PickleKind kind;
    uint8_t sub;
    uint32_t a;
    uint32_t b;
    uint32_t tail;  // containers: last cell
    union {
        int64_t i;
        double f;
    };
    int64_t den;    // Fraction
};

struct PickleCell {
    uint32_t node;
    uint32_t next;
};

struct TorchTensor {
    TorchDType dtype;
    uint32_t rank;
    uint32_t key_node;        // Str node of the storage key
    uint64_t storage_elems;
    uint64_t offset;          // elements into the storage
    uint64_t elems;           // product of dims
    uint64_t dims[kWeightsMaxRank];     // 1 past the rank
    uint64_t strides[kWeightsMaxRank];  // elements; 0 past the rank
    const uint8_t* data;      // first element; set by torch_open, else null
};

struct PickleDoc {
    const uint8_t* bytes = nullptr;
    uint64_t size = 0;
    void* block = nullptr;  // owns everything below
    PickleNode* nodes = nullptr;
    PickleCell* cells = nullptr;
    TorchTensor* tensors = nullptr;
    uint32_t node_count = 0;
    uint32_t cell_count = 0;
    uint32_t tensor_count = 0;
    uint32_t root = 0;
};

bool pickle_parse(const uint8_t* bytes, uint64_t size, PickleDoc* out, TorchError* err) noexcept;
void pickle_close(PickleDoc* doc) noexcept;  // idempotent

// "module name" of a Global node.
const char* pickle_global_name(const PickleDoc& doc, uint32_t node) noexcept;
bool pickle_str_equals(const PickleDoc& doc, uint32_t node, const char* text) noexcept;
// Value node of a string key in a Dict node; the last one wins, as in
// Python. kPickleNil when absent.
uint32_t pickle_dict_get(const PickleDoc& doc, uint32_t dict, const char* key) noexcept;

// ---- checkpoint ------------------------------------------------------------

struct TorchArchive {
    ZipArchive zip;
    PickleDoc doc;
};

// zip_open + pickle_parse + every tensor bound to its storage entry (exact
// size, in range). `base` must outlive the archive.
bool torch_open(const uint8_t* base, uint64_t size, TorchArchive* out, TorchError* err) noexcept;
void torch_close(TorchArchive* archive) noexcept;  // idempotent

struct TorchConvertOptions {
    const char* model = nullptr;  // WeightsHeader::model
    WeightsLicence licence = WeightsLicence::Invalid;
    uint8_t source_sha256[32] = {};
};

struct TorchConvertStats {
    uint32_t tensors = 0;
    uint32_t config = 0;
    uint64_t tensor_bytes = 0;
};

// Writes a .boltw. Accepts a Demucs package ({klass, args, kwargs, state,
// ...}: kwargs and klass become the config), {"state_dict": {...}}, or a
// bare state dict. Tensors must be dense C-order F32 / F16 / BF16 / I8 of
// rank <= 4 and keep their dtype; anything else is refused, never dropped.
bool torch_convert(const TorchArchive& archive, const TorchConvertOptions& options, const char* out_path,
                   TorchConvertStats* stats, TorchError* err) noexcept;

// Fills *err (first failure wins) and returns false. Used by the readers.
bool torch_fail(TorchError* err, TorchStatus status, uint64_t offset, const char* fmt, ...) noexcept;

}  // namespace io
}  // namespace bolt
