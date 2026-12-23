// torch_zip_fuzz_checks.h — what must hold for ANY bytes given to the
// checkpoint and .boltw readers (MAXX-102). Run by the libFuzzer target
// fuzz_torch_zip and by the seeded mutation test in
// test_bolt_torch_unpickle.cpp. The sanitizers catch memory errors; these
// checks touch every byte a successful parse hands out, and assert that
// counts and views stay in range. Returns null when all is well.

#pragma once

#include <cstdint>
#include <cstring>

#include "../torch_zip_test_util.h"
#include "bolt/bolt_port.h"
#include "bolt/io/bolt_crc32c.h"
#include "bolt/io/bolt_torch_zip.h"

namespace torch_fuzz {

using namespace bolt::io;

inline volatile uint8_t g_sink;

inline void touch(const uint8_t* p, uint64_t n) {
    uint8_t acc = 0;
    for (uint64_t i = 0; i < n; ++i) acc ^= p[i];
    g_sink = acc;
}

inline const char* check_doc(const PickleDoc& d) {
    if (d.node_count > d.size || d.cell_count > d.size || d.root >= d.node_count) return "node counts out of range";
    for (uint32_t i = 0; i < d.node_count; ++i) {
        const PickleNode& n = d.nodes[i];
        if (n.kind == PickleKind::Str) {
            if (uint64_t{n.a} + n.b > d.size) return "string out of range";
            touch(d.bytes + n.a, n.b);
        }
        if (n.kind != PickleKind::Tuple && n.kind != PickleKind::List && n.kind != PickleKind::Dict) continue;
        uint32_t c = n.a, seen = 0;
        for (; seen < n.b; ++seen) {
            if (c >= d.cell_count || d.cells[c].node >= d.node_count) return "cell out of range";
            c = d.cells[c].next;
        }
        if (n.b > 0u && c != kPickleNil) return "container is longer than its count";
    }
    return nullptr;
}

inline const char* check_pickle(const uint8_t* p, uint64_t n) {
    PickleDoc doc;
    TorchError err;
    const bool ok = pickle_parse(p, n, &doc, &err);
    if (ok == (err.status != TorchStatus::Ok)) return "pickle: status and result disagree";
    const char* bad = ok ? check_doc(doc) : nullptr;
    pickle_close(&doc);
    return bad;
}

inline const char* check_checkpoint(const uint8_t* p, uint64_t n) {
    TorchArchive a;
    TorchError err;
    const bool ok = torch_open(p, n, &a, &err);
    if (ok == (err.status != TorchStatus::Ok)) return "checkpoint: status and result disagree";
    const char* bad = ok ? check_doc(a.doc) : nullptr;
    for (uint32_t i = 0; ok && bad == nullptr && i < a.doc.tensor_count; ++i) {
        const TorchTensor& t = a.doc.tensors[i];
        uint64_t last = 0;
        for (uint32_t d = 0; d < t.rank; ++d) last += t.dims[d] > 1u ? (t.dims[d] - 1u) * t.strides[d] : 0u;
        if (t.elems == 0u) continue;
        const uint64_t bytes = (last + 1u) * torch_dtype_bytes(t.dtype);
        if (t.data < p || bytes > static_cast<uint64_t>(p + n - t.data)) bad = "tensor out of range";
        else touch(t.data, bytes);
    }
    torch_close(&a);
    return bad;
}

// `p` as the data.pkl of an otherwise valid archive, so that mutations reach
// the pickle and the storage binding without having to forge a CRC-32.
inline const char* check_wrapped(const uint8_t* p, uint64_t n) {
    const std::string z = torch_test::checkpoint(std::string(reinterpret_cast<const char*>(p), n),
                                                 {{"0", std::string(24, 'a')}, {"1", std::string(8, 'b')}});
    return check_checkpoint(reinterpret_cast<const uint8_t*>(z.data()), z.size());
}

// A .boltw image with its metadata CRC repaired, for the same reason, and
// with `own_length` its file length too, so that lengths the writer never
// makes reach the table checks.
inline const char* check_weights_image(const uint8_t* p, uint64_t n, bool own_length) {
    uint8_t* copy = static_cast<uint8_t*>(bolt_aligned_alloc(64, (n + 64u) / 64u * 64u));
    if (copy == nullptr) return nullptr;
    std::memcpy(copy, p, n);
    if (n >= sizeof(WeightsHeader)) {
        WeightsHeader h;
        std::memcpy(&h, copy, sizeof(h));
        h.meta_crc32c = 0u;
        if (own_length) h.file_bytes = n;
        std::memcpy(copy, &h, sizeof(h));
        if (h.data_off >= sizeof(h) && h.data_off <= n) h.meta_crc32c = crc32c(copy, h.data_off);
        std::memcpy(copy, &h, sizeof(h));
    }
    WeightsView v;
    if (weights_parse(copy, n, &v) == WeightsStatus::Ok) {
        (void)weights_verify(v);
        for (uint32_t i = 0; i < v.header->tensor_count; ++i) {
            touch(static_cast<const uint8_t*>(weights_data(v, &v.tensors[i])), v.tensors[i].nbytes);
            if (weights_find(v, v.tensors[i].name) != &v.tensors[i]) { bolt_aligned_free(copy); return "tensor not found by name"; }
        }
    }
    bolt_aligned_free(copy);
    return nullptr;
}

inline const char* check_weights(const uint8_t* p, uint64_t n) {
    const char* bad = check_weights_image(p, n, false);
    return bad != nullptr ? bad : check_weights_image(p, n, true);
}

inline const char* check_any(uint8_t mode, const uint8_t* p, uint64_t n) {
    switch (mode & 3u) {
        case 0: return check_pickle(p, n);
        case 1: return check_wrapped(p, n);
        case 2: return check_checkpoint(p, n);
        default: return check_weights(p, n);
    }
}

}  // namespace torch_fuzz
