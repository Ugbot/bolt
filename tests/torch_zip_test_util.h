// torch_zip_test_util.h — hand-built pickles and STORED zips for the
// checkpoint reader's tests and fuzz target (MAXX-102). Nothing here comes
// from PyTorch: each opcode is written out.

#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "bolt/kernels/bolt_hash_spark.h"

namespace torch_test {

struct Pickle {
    std::string s = std::string("\x80\x02", 2);

    Pickle& op(int c) { s.push_back(static_cast<char>(c)); return *this; }
    Pickle& le(uint64_t v, int n) { for (int i = 0; i < n; ++i) op(static_cast<int>(v >> (8 * i) & 0xFF)); return *this; }
    Pickle& str(const std::string& t) { op('X').le(t.size(), 4); s += t; return *this; }
    Pickle& i(int64_t v) {
        if (v >= 0 && v < 256) return op('K').le(static_cast<uint64_t>(v), 1);
        return op('J').le(static_cast<uint64_t>(v), 4);
    }
    Pickle& f(double v) {
        uint64_t u = 0;
        std::memcpy(&u, &v, 8);
        op('G');
        for (int b = 7; b >= 0; --b) op(static_cast<int>(u >> (8 * b) & 0xFF));
        return *this;
    }
    Pickle& global(const std::string& module, const std::string& name) { op('c'); s += module + "\n" + name + "\n"; return *this; }
    Pickle& ints(const std::vector<int64_t>& v) {
        op('(');
        for (int64_t x : v) i(x);
        return op('t');
    }
    // One _rebuild_tensor_v2 call, as torch writes it.
    Pickle& tensor(const std::string& storage, const std::string& key, int64_t elems, int64_t offset,
                   const std::vector<int64_t>& size, const std::vector<int64_t>& stride) {
        global("torch._utils", "_rebuild_tensor_v2").op('(').op('(');
        str("storage").global("torch", storage).str(key).str("cpu").i(elems).op('t').op('Q');
        i(offset).ints(size).ints(stride).op(0x89);
        return global("collections", "OrderedDict").op(')').op('R').op('t').op('R');
    }
    std::string stop() const { return s + "."; }
};

struct Entry {
    std::string name;
    std::string data;
    uint32_t method = 0;
    uint32_t flags = 0x0800u;
    std::string local_extra = {};
};

inline void put(std::string* s, uint64_t v, int n) {
    for (int i = 0; i < n; ++i) s->push_back(static_cast<char>(v >> (8 * i) & 0xFF));
}

inline std::string zip(const std::vector<Entry>& entries, bool zip64_end = true) {
    std::string z, dir;
    for (const Entry& e : entries) {
        const uint32_t crc = bolt::kernels::hashx::crc32(reinterpret_cast<const uint8_t*>(e.data.data()), e.data.size());
        const uint64_t lo = z.size();
        put(&z, 0x04034b50u, 4); put(&z, 20, 2); put(&z, e.flags, 2); put(&z, e.method, 2); put(&z, 0, 4);
        put(&z, crc, 4); put(&z, e.data.size(), 4); put(&z, e.data.size(), 4);
        put(&z, e.name.size(), 2); put(&z, e.local_extra.size(), 2);
        z += e.name + e.local_extra + e.data;
        put(&dir, 0x02014b50u, 4); put(&dir, 20, 2); put(&dir, 20, 2); put(&dir, e.flags, 2); put(&dir, e.method, 2);
        put(&dir, 0, 4); put(&dir, crc, 4); put(&dir, e.data.size(), 4); put(&dir, e.data.size(), 4);
        put(&dir, e.name.size(), 2); put(&dir, 0, 2); put(&dir, 0, 2); put(&dir, 0, 2); put(&dir, 0, 2); put(&dir, 0, 4);
        put(&dir, lo, 4);
        dir += e.name;
    }
    const uint64_t at = z.size();
    z += dir;
    const uint64_t end = z.size();
    if (zip64_end) {
        put(&z, 0x06064b50u, 4); put(&z, 44, 8); put(&z, 0x031Eu, 2); put(&z, 45, 2); put(&z, 0, 4); put(&z, 0, 4);
        put(&z, entries.size(), 8); put(&z, entries.size(), 8); put(&z, dir.size(), 8); put(&z, at, 8);
        put(&z, 0x07064b50u, 4); put(&z, 0, 4); put(&z, end, 8); put(&z, 1, 4);
    }
    put(&z, 0x06054b50u, 4); put(&z, 0, 4); put(&z, entries.size(), 2); put(&z, entries.size(), 2);
    put(&z, dir.size(), 4); put(&z, at, 4); put(&z, 0, 2);
    return z;
}

inline std::string floats(const std::vector<float>& v) {
    return std::string(reinterpret_cast<const char*>(v.data()), v.size() * 4u);
}

inline std::string checkpoint(const std::string& pkl, const std::vector<std::pair<std::string, std::string>>& storages) {
    std::vector<Entry> e;
    e.push_back(Entry{"archive/data.pkl", pkl});
    for (const auto& s : storages) e.push_back(Entry{"archive/data/" + s.first, s.second});
    e.push_back(Entry{"archive/version", "3\n"});
    return zip(e);
}

// A small Demucs-style package using every construct the published
// checkpoints use: class marker, kwargs, tensors, a numpy scalar.
inline std::string package_pickle() {
    Pickle p;
    p.op('}').op('(');
    p.str("klass").global("demucs.htdemucs", "HTDemucs").op('q').le(0, 1);
    p.str("args").op(')');
    p.str("kwargs").op('}').op('(');
    p.str("sources").op(']').op('(').str("drums").str("bass").op('e');
    p.str("segment").global("fractions", "Fraction").str("39/5").op(0x85).op('R');
    p.str("channels").i(48).str("nfft").op('M').le(4096, 2).str("cac").op(0x88).str("freq_emb").f(0.2).str("t_lr").op('N');
    p.op('u');
    p.str("state").op('}').op('(');
    p.str("b.weight").tensor("FloatStorage", "0", 6, 0, {2, 3}, {3, 1});
    p.str("a.bias").tensor("HalfStorage", "1", 4, 1, {3}, {1});
    p.op('u');
    p.str("log").op('}').str("sdr").global("numpy.core.multiarray", "scalar");
    p.global("numpy", "dtype").str("f8").i(0).i(1).op(0x87).op('R').op('(').i(3).op('N').op('t').op('b');
    p.global("_codecs", "encode").str("raw").str("latin1").op(0x86).op('R').op(0x86).op('R').op('s');
    p.op('u');
    return p.stop();
}

inline std::string package_zip() {
    return checkpoint(package_pickle(), {{"0", floats({1, 2, 3, 4, 5, 6})}, {"1", std::string("\x00\x3c\x00\x40\x00\x42\x00\x44", 8)}});
}

}  // namespace torch_test
