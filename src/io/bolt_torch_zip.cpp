// bolt_torch_zip.cpp — the STORED-only zip reader and the checkpoint front
// end of bolt/io/bolt_torch_zip.h (MAXX-102).

#include "bolt/io/bolt_torch_zip.h"

#include <algorithm>
#include <cassert>
#include <cstdarg>
#include <cstdio>
#include <cstring>

#include "bolt/bolt_port.h"
#include "bolt/kernels/bolt_hash_spark.h"

namespace bolt {
namespace io {

const char* torch_status_name(TorchStatus status) noexcept {
    switch (status) {
        case TorchStatus::Ok: return "Ok";
        case TorchStatus::NotZip: return "NotZip";
        case TorchStatus::ZipUnsupported: return "ZipUnsupported";
        case TorchStatus::ZipCorrupt: return "ZipCorrupt";
        case TorchStatus::ZipBadCrc: return "ZipBadCrc";
        case TorchStatus::TooLarge: return "TooLarge";
        case TorchStatus::NoMemory: return "NoMemory";
        case TorchStatus::BadOpcode: return "BadOpcode";
        case TorchStatus::ForbiddenGlobal: return "ForbiddenGlobal";
        case TorchStatus::BadPickle: return "BadPickle";
        case TorchStatus::BadCheckpoint: return "BadCheckpoint";
        case TorchStatus::Unsupported: return "Unsupported";
        case TorchStatus::WriteFailed: return "WriteFailed";
    }
    return "Unknown";
}

bool torch_fail(TorchError* err, TorchStatus status, uint64_t offset, const char* fmt, ...) noexcept {
    assert(fmt != nullptr && status != TorchStatus::Ok);
    if (err == nullptr || err->status != TorchStatus::Ok) return false;
    err->status = status;
    err->offset = offset;
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(err->text, sizeof(err->text), fmt, args);
    va_end(args);
    return false;
}

namespace {

constexpr uint64_t kEocdBytes = 22;
constexpr uint64_t kLocatorBytes = 20;
constexpr uint64_t kEocd64Bytes = 56;
constexpr uint64_t kCentralBytes = 46;
constexpr uint64_t kLocalBytes = 30;
constexpr uint32_t kFlagDescriptor = 0x0008u;
constexpr uint32_t kFlagUtf8 = 0x0800u;

uint32_t le16(const uint8_t* p) noexcept { return static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8; }
uint32_t le32(const uint8_t* p) noexcept { return le16(p) | le16(p + 2) << 16; }
uint64_t le64(const uint8_t* p) noexcept { return le32(p) | static_cast<uint64_t>(le32(p + 4)) << 32; }

int name_compare(const char* a, uint32_t an, const char* b, uint32_t bn) noexcept {
    const int c = std::memcmp(a, b, an < bn ? an : bn);
    if (c != 0) return c;
    return an == bn ? 0 : (an < bn ? -1 : 1);
}

struct Directory {
    uint64_t offset;
    uint64_t bytes;
    uint32_t count;
};

// The zip64 end record and locator between the directory and the classic end
// record must repeat what the classic one says.
bool check_zip64(const uint8_t* base, const Directory& d, uint64_t eocd, TorchError* err) noexcept {
    const uint64_t at = d.offset + d.bytes;
    if (eocd - at != kEocd64Bytes + kLocatorBytes) {
        return torch_fail(err, TorchStatus::ZipCorrupt, at, "bytes between the directory and the end record");
    }
    const uint8_t* r = base + at;
    const uint8_t* l = r + kEocd64Bytes;
    const bool record = le32(r) == 0x06064b50u && le64(r + 4) == kEocd64Bytes - 12u && le32(r + 16) == 0u &&
                        le32(r + 20) == 0u && le64(r + 24) == d.count && le64(r + 32) == d.count &&
                        le64(r + 40) == d.bytes && le64(r + 48) == d.offset;
    const bool locator = le32(l) == 0x07064b50u && le32(l + 4) == 0u && le64(l + 8) == at && le32(l + 16) == 1u;
    if (!record || !locator) {
        return torch_fail(err, TorchStatus::ZipCorrupt, at, "zip64 end record disagrees with the end record");
    }
    return true;
}

bool find_directory(const uint8_t* base, uint64_t size, Directory* d, TorchError* err) noexcept {
    if (base == nullptr || size < kEocdBytes || le32(base) != 0x04034b50u) {
        return torch_fail(err, TorchStatus::NotZip, 0, "not a zip archive");
    }
    if (size > kTorchZipMaxBytes) return torch_fail(err, TorchStatus::TooLarge, 0, "archive needs zip64 offsets");
    const uint64_t at = size - kEocdBytes;
    const uint8_t* e = base + at;
    if (le32(e) != 0x06054b50u) {
        return torch_fail(err, TorchStatus::ZipUnsupported, at, "no end record at the end (truncated, or a comment)");
    }
    if (le16(e + 4) != 0u || le16(e + 6) != 0u || le16(e + 8) != le16(e + 10) || le16(e + 20) != 0u) {
        return torch_fail(err, TorchStatus::ZipUnsupported, at, "multi-disk archive or archive comment");
    }
    d->count = le16(e + 10);
    d->bytes = le32(e + 12);
    d->offset = le32(e + 16);
    if (d->count > kTorchZipMaxEntries || d->bytes == 0xFFFFFFFFu || d->offset == 0xFFFFFFFFu) {
        return torch_fail(err, TorchStatus::ZipUnsupported, at, "archive needs zip64 counts or offsets");
    }
    if (d->count == 0u || d->offset > at || d->bytes > at - d->offset || d->bytes / kCentralBytes < d->count) {
        return torch_fail(err, TorchStatus::ZipCorrupt, at, "directory is out of bounds");
    }
    return d->offset + d->bytes == at || check_zip64(base, *d, at, err);
}

// The local header at `lo` must agree with central record `c`; sets the data
// pointer. `limit` is where the directory starts.
bool check_local(const uint8_t* base, const uint8_t* c, uint64_t lo, uint64_t limit, ZipEntry* out,
                 TorchError* err) noexcept {
    if (lo > limit || limit - lo < kLocalBytes) {
        return torch_fail(err, TorchStatus::ZipCorrupt, lo, "local header is out of bounds");
    }
    const uint8_t* l = base + lo;
    const bool descriptor = (le16(l + 6) & kFlagDescriptor) != 0u;
    const auto agrees = [&](uint32_t local, uint32_t central) noexcept {
        return local == central || (descriptor && local == 0u);
    };
    if (le32(l) != 0x04034b50u || le16(l + 6) != le16(c + 8) || le16(l + 8) != 0u ||
        !agrees(le32(l + 14), le32(c + 16)) || !agrees(le32(l + 18), le32(c + 20)) ||
        !agrees(le32(l + 22), le32(c + 24)) || le16(l + 26) != out->name_len) {
        return torch_fail(err, TorchStatus::ZipCorrupt, lo, "local header disagrees with the directory");
    }
    const uint64_t head = kLocalBytes + out->name_len + le16(l + 28);
    if (head > limit - lo || out->size > limit - lo - head) {
        return torch_fail(err, TorchStatus::ZipCorrupt, lo, "entry data is out of bounds");
    }
    if (std::memcmp(l + kLocalBytes, out->name, out->name_len) != 0) {
        return torch_fail(err, TorchStatus::ZipCorrupt, lo, "local name disagrees with the directory");
    }
    out->data = l + head;
    return true;
}

// One central record at base + *at; advances *at past it.
bool read_central(const uint8_t* base, const Directory& d, uint64_t* at, uint64_t* prev_end, ZipEntry* out,
                  TorchError* err) noexcept {
    const uint64_t end = d.offset + d.bytes;
    if (end - *at < kCentralBytes || le32(base + *at) != 0x02014b50u) {
        return torch_fail(err, TorchStatus::ZipCorrupt, *at, "bad directory record");
    }
    const uint8_t* c = base + *at;
    if ((le16(c + 8) & ~(kFlagDescriptor | kFlagUtf8)) != 0u || le16(c + 10) != 0u) {
        return torch_fail(err, TorchStatus::ZipUnsupported, *at, "entry is compressed or encrypted (method %u, flags 0x%x)",
                          le16(c + 10), le16(c + 8));
    }
    if (le32(c + 20) == 0xFFFFFFFFu || le32(c + 24) == 0xFFFFFFFFu || le32(c + 42) == 0xFFFFFFFFu ||
        le16(c + 30) != 0u || le16(c + 32) != 0u || le16(c + 34) != 0u) {
        return torch_fail(err, TorchStatus::ZipUnsupported, *at, "entry has zip64, extra or comment fields");
    }
    out->name = reinterpret_cast<const char*>(c + kCentralBytes);
    out->name_len = le16(c + 28);
    out->crc32 = le32(c + 16);
    out->size = le32(c + 24);
    if (le32(c + 20) != out->size || out->name_len == 0u || out->name_len > kTorchZipMaxNameBytes ||
        out->name_len > end - *at - kCentralBytes || std::memchr(out->name, 0, out->name_len) != nullptr) {
        return torch_fail(err, TorchStatus::ZipCorrupt, *at, "bad entry name or size");
    }
    const uint64_t lo = le32(c + 42);
    if (lo < *prev_end) return torch_fail(err, TorchStatus::ZipCorrupt, *at, "entries overlap or are out of order");
    if (!check_local(base, c, lo, d.offset, out, err)) return false;
    *prev_end = static_cast<uint64_t>(out->data - base) + out->size;
    *at += kCentralBytes + out->name_len;
    return true;
}

bool read_entries(const uint8_t* base, const Directory& d, ZipEntry* entries, TorchError* err) noexcept {
    uint64_t at = d.offset, prev_end = 0;
    for (uint32_t i = 0; i < d.count; ++i) {
        if (!read_central(base, d, &at, &prev_end, &entries[i], err)) return false;
        const ZipEntry& e = entries[i];
        if (kernels::hashx::crc32(e.data, e.size) != e.crc32) {
            return torch_fail(err, TorchStatus::ZipBadCrc, static_cast<uint64_t>(e.data - base), "entry CRC-32 mismatch");
        }
    }
    if (at != d.offset + d.bytes) return torch_fail(err, TorchStatus::ZipCorrupt, at, "bytes after the last directory record");
    std::sort(entries, entries + d.count, [](const ZipEntry& a, const ZipEntry& b) noexcept {
        return name_compare(a.name, a.name_len, b.name, b.name_len) < 0;
    });
    for (uint32_t i = 1; i < d.count; ++i) {
        const ZipEntry &a = entries[i - 1u], &b = entries[i];
        if (name_compare(a.name, a.name_len, b.name, b.name_len) == 0) {
            return torch_fail(err, TorchStatus::ZipCorrupt, static_cast<uint64_t>(b.data - base), "duplicate entry name");
        }
    }
    return true;
}

}  // namespace

bool zip_open(const uint8_t* base, uint64_t size, ZipArchive* out, TorchError* err) noexcept {
    assert(out != nullptr && out->entries == nullptr);
    Directory d{};
    if (!find_directory(base, size, &d, err)) return false;
    ZipEntry* entries = static_cast<ZipEntry*>(bolt_aligned_alloc(64, (d.count * sizeof(ZipEntry) + 63u) / 64u * 64u));
    if (entries == nullptr) return torch_fail(err, TorchStatus::NoMemory, 0, "no memory for the zip directory");
    if (!read_entries(base, d, entries, err)) {
        bolt_aligned_free(entries);
        return false;
    }
    out->base = base;
    out->size = size;
    out->entries = entries;
    out->count = d.count;
    return true;
}

void zip_close(ZipArchive* zip) noexcept {
    if (zip == nullptr) return;
    if (zip->entries != nullptr) bolt_aligned_free(zip->entries);
    *zip = ZipArchive{};
}

const ZipEntry* zip_find(const ZipArchive& zip, const char* name, uint32_t name_len) noexcept {
    assert(name != nullptr && (zip.entries != nullptr || zip.count == 0u));
    uint32_t lo = 0, hi = zip.count;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2u;
        const int c = name_compare(zip.entries[mid].name, zip.entries[mid].name_len, name, name_len);
        if (c == 0) return &zip.entries[mid];
        if (c < 0) lo = mid + 1u;
        else hi = mid;
    }
    return nullptr;
}

// ---- checkpoint ------------------------------------------------------------

namespace {

constexpr char kPklSuffix[] = "/data.pkl";
constexpr uint32_t kPklSuffixLen = sizeof(kPklSuffix) - 1u;

// The single `<root>/data.pkl` with a one-component root.
const ZipEntry* find_pickle(const ZipArchive& zip, uint32_t* root_len, TorchError* err) noexcept {
    const ZipEntry* found = nullptr;
    for (uint32_t i = 0; i < zip.count; ++i) {
        const ZipEntry& e = zip.entries[i];
        if (e.name_len <= kPklSuffixLen) continue;
        const uint32_t root = e.name_len - kPklSuffixLen;
        if (std::memcmp(e.name + root, kPklSuffix, kPklSuffixLen) != 0 || std::memchr(e.name, '/', root) != nullptr) continue;
        if (found != nullptr) {
            (void)torch_fail(err, TorchStatus::BadCheckpoint, 0, "more than one data.pkl");
            return nullptr;
        }
        found = &e;
        *root_len = root;
    }
    if (found == nullptr) (void)torch_fail(err, TorchStatus::BadCheckpoint, 0, "no <root>/data.pkl entry");
    return found;
}

bool check_byteorder(const ZipArchive& zip, const char* root, uint32_t root_len, TorchError* err) noexcept {
    char name[kTorchZipMaxNameBytes + 16u];
    const int n = std::snprintf(name, sizeof(name), "%.*s/byteorder", static_cast<int>(root_len), root);
    assert(n > 0 && static_cast<uint32_t>(n) < sizeof(name));
    const ZipEntry* e = zip_find(zip, name, static_cast<uint32_t>(n));
    if (e == nullptr || (e->size == 6u && std::memcmp(e->data, "little", 6) == 0)) return true;
    return torch_fail(err, TorchStatus::Unsupported, 0, "checkpoint is not little-endian");
}

bool bind_tensor(const ZipArchive& zip, const PickleDoc& doc, const char* root, uint32_t root_len, TorchTensor* t,
                 TorchError* err) noexcept {
    const PickleNode& key = doc.nodes[t->key_node];
    assert(key.kind == PickleKind::Str);
    char name[kTorchZipMaxNameBytes + 64u];
    const int n = std::snprintf(name, sizeof(name), "%.*s/data/", static_cast<int>(root_len), root);
    assert(n > 0 && static_cast<uint32_t>(n) < sizeof(name));
    if (key.b == 0u || key.b > sizeof(name) - static_cast<uint32_t>(n)) {
        return torch_fail(err, TorchStatus::BadCheckpoint, key.a, "bad storage key");
    }
    std::memcpy(name + n, doc.bytes + key.a, key.b);
    const ZipEntry* e = zip_find(zip, name, static_cast<uint32_t>(n) + key.b);
    if (e == nullptr) return torch_fail(err, TorchStatus::BadCheckpoint, key.a, "tensor storage has no zip entry");
    const uint64_t esize = torch_dtype_bytes(t->dtype);
    if (e->size / esize != t->storage_elems || e->size % esize != 0u) {
        return torch_fail(err, TorchStatus::BadCheckpoint, key.a, "storage size disagrees with its zip entry");
    }
    // The pickle reader checked offset + extent <= storage_elems.
    assert(t->offset <= t->storage_elems);
    t->data = e->data + t->offset * esize;
    return true;
}

}  // namespace

bool torch_open(const uint8_t* base, uint64_t size, TorchArchive* out, TorchError* err) noexcept {
    assert(out != nullptr && out->zip.entries == nullptr && out->doc.block == nullptr);
    if (!zip_open(base, size, &out->zip, err)) return false;
    uint32_t root_len = 0;
    const ZipEntry* pkl = find_pickle(out->zip, &root_len, err);
    bool ok = pkl != nullptr && check_byteorder(out->zip, pkl->name, root_len, err) &&
              pickle_parse(pkl->data, pkl->size, &out->doc, err);
    for (uint32_t i = 0; ok && i < out->doc.tensor_count; ++i) {
        ok = bind_tensor(out->zip, out->doc, pkl->name, root_len, &out->doc.tensors[i], err);
    }
    if (!ok) torch_close(out);
    return ok;
}

void torch_close(TorchArchive* archive) noexcept {
    if (archive == nullptr) return;
    pickle_close(&archive->doc);
    zip_close(&archive->zip);
}

}  // namespace io
}  // namespace bolt
