// test_bolt_weights.cpp — the .boltw weight file (MAXX-102): round trip,
// canonical bytes, and refusal of every malformed image.

#include "bolt/io/bolt_weights.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "bolt/bolt_port.h"
#include "bolt/io/bolt_crc32c.h"
#ifdef BOLT_TEST_WITH_DEVICE
#include "bolt/compute/ops.h"
#endif

using namespace bolt::io;

namespace {

std::string temp_path(const char* name) {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    return (std::filesystem::temp_directory_path() / (std::string("bolt_weights_") + info->name() + "_" + name)).string();
}

struct TempFile {
    std::string path;
    explicit TempFile(const char* name) : path(temp_path(name)) { clear(); }
    ~TempFile() { clear(); }
    void clear() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        std::filesystem::remove(path + ".tmp", ec);
    }
};

std::vector<uint8_t> slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

WeightsTensorSrc src(const char* name, bolt::DType dtype, std::vector<uint64_t> dims, const void* data) {
    WeightsTensorSrc t;
    std::snprintf(t.name, sizeof(t.name), "%s", name);
    t.dtype = dtype;
    t.rank = static_cast<uint32_t>(dims.size());
    for (size_t d = 0; d < dims.size(); ++d) t.dims[d] = dims[d];
    t.data = data;
    return t;
}

WeightsConfigEntry conf(const char* key, WeightsConfigType type) {
    WeightsConfigEntry e{};
    std::snprintf(e.key, sizeof(e.key), "%s", key);
    e.type = static_cast<uint32_t>(type);
    return e;
}

struct Model {
    std::vector<float> a = std::vector<float>(5000);
    std::vector<uint16_t> b = std::vector<uint16_t>(21);
    std::vector<int8_t> c = std::vector<int8_t>(3);
    float scalar = 2.5f;
    std::vector<WeightsTensorSrc> tensors;
    std::vector<WeightsConfigEntry> config;
    WeightsWriteDesc desc;

    Model() {
        for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<float>(i) * 0.5f;
        for (size_t i = 0; i < b.size(); ++i) b[i] = static_cast<uint16_t>(0x3C00u + i);
        for (size_t i = 0; i < c.size(); ++i) c[i] = static_cast<int8_t>(-1 - static_cast<int>(i));
        tensors = {src("z.weight", bolt::DType::F32, {50, 100}, a.data()), src("b.weight", bolt::DType::F16, {3, 7, 1}, b.data()),
                   src("a.scale", bolt::DType::F32, {}, &scalar), src("m.q", bolt::DType::Int8, {3}, c.data())};
        config = {conf("nfft", WeightsConfigType::Int), conf("cac", WeightsConfigType::Bool), conf("emb", WeightsConfigType::Float),
                  conf("klass", WeightsConfigType::Str), conf("segment", WeightsConfigType::Fraction)};
        config[0].i[0] = 4096;
        config[1].i[0] = 1;
        config[2].f = 0.2;
        std::snprintf(config[3].str, sizeof(config[3].str), "HTDemucs");
        config[4].i[0] = 39;
        config[4].i[1] = 5;
        desc.model = "test";
        desc.licence = WeightsLicence::Own;
        for (int i = 0; i < 32; ++i) desc.source_sha256[i] = static_cast<uint8_t>(i);
        point();
    }
    void point() {
        desc.tensors = tensors.data();
        desc.tensor_count = static_cast<uint32_t>(tensors.size());
        desc.config = config.data();
        desc.config_count = static_cast<uint32_t>(config.size());
    }
};

// A mutable, aligned copy of a file image.
struct Image {
    uint8_t* p = nullptr;
    uint64_t n = 0;
    explicit Image(const std::vector<uint8_t>& v) : n(v.size()) {
        p = static_cast<uint8_t*>(bolt_aligned_alloc(16384, (v.size() + 16383u) / 16384u * 16384u));
        std::memcpy(p, v.data(), v.size());
    }
    ~Image() { bolt_aligned_free(p); }
    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;
    WeightsHeader* header() { return reinterpret_cast<WeightsHeader*>(p); }
    WeightsTensorEntry* tensor(uint32_t i) { return reinterpret_cast<WeightsTensorEntry*>(p + header()->tensor_off) + i; }
    WeightsConfigEntry* config(uint32_t i) { return reinterpret_cast<WeightsConfigEntry*>(p + header()->config_off) + i; }
    // Re-signs the metadata, so a test reaches the check behind the CRC.
    void sign(uint64_t meta_bytes) {
        header()->meta_crc32c = 0u;
        header()->meta_crc32c = crc32c(p, meta_bytes);
    }
    WeightsStatus parse() {
        WeightsView v;
        const WeightsStatus st = weights_parse(p, n, &v);
        if (st != WeightsStatus::Ok) EXPECT_EQ(v.base, nullptr);
        return st;
    }
};

std::vector<uint8_t> image_of(const Model& m, const char* name = "image") {
    TempFile f(name);
    EXPECT_EQ(weights_write(f.path.c_str(), m.desc), WeightsStatus::Ok);
    return slurp(f.path);
}

TEST(BoltWeights, RoundTrip) {
    const Model m;
    TempFile f("w.boltw");
    ASSERT_EQ(weights_write(f.path.c_str(), m.desc), WeightsStatus::Ok);
    EXPECT_FALSE(std::filesystem::exists(f.path + ".tmp"));
    WeightsFile w;
    ASSERT_EQ(weights_open(f.path.c_str(), &w), WeightsStatus::Ok);
    const WeightsHeader& h = *w.view.header;
    EXPECT_STREQ(h.model, "test");
    EXPECT_EQ(h.licence, static_cast<uint32_t>(WeightsLicence::Own));
    EXPECT_EQ(std::memcmp(h.source_sha256, m.desc.source_sha256, 32), 0);
    EXPECT_EQ(h.data_off % kWeightsPageBytes, 0u);
    EXPECT_EQ(h.file_bytes % kWeightsPageBytes, 0u);
    ASSERT_EQ(h.tensor_count, 4u);
    for (const WeightsTensorSrc& s : m.tensors) {
        const WeightsTensorEntry* t = weights_find(w.view, s.name);
        ASSERT_NE(t, nullptr) << s.name;
        EXPECT_EQ(t->dtype, static_cast<uint32_t>(s.dtype));
        EXPECT_EQ(t->rank, s.rank);
        EXPECT_EQ(std::memcmp(t->dims, s.dims, sizeof(s.dims)), 0);
        EXPECT_EQ(t->offset % kWeightsTensorAlign, 0u);
        EXPECT_EQ(std::memcmp(weights_data(w.view, t), s.data, t->nbytes), 0) << s.name;
    }
    EXPECT_EQ(weights_find(w.view, "missing"), nullptr);
    EXPECT_EQ(weights_verify(w.view), WeightsStatus::Ok);
    weights_close(&w);
    weights_close(&w);
    EXPECT_EQ(w.view.base, nullptr);
}

TEST(BoltWeights, ConfigLookupsAreTyped) {
    const Model m;
    Image im(image_of(m));
    WeightsView v;
    ASSERT_EQ(weights_parse(im.p, im.n, &v), WeightsStatus::Ok);
    int64_t i = 0;
    bool b = false;
    double d = 0;
    EXPECT_TRUE(weights_config_int(v, "nfft", &i) && i == 4096);
    EXPECT_TRUE(weights_config_bool(v, "cac", &b) && b);
    EXPECT_TRUE(weights_config_float(v, "emb", &d) && d == 0.2);
    EXPECT_FALSE(weights_config_int(v, "cac", &i));
    EXPECT_FALSE(weights_config_int(v, "absent", &i));
    EXPECT_STREQ(weights_config(v, "klass")->str, "HTDemucs");
    EXPECT_EQ(weights_config(v, "segment")->i[1], 5);
}

TEST(BoltWeights, BytesDoNotDependOnInputOrder) {
    Model m;
    const std::vector<uint8_t> first = image_of(m);
    std::swap(m.tensors[0], m.tensors[2]);
    std::swap(m.config[0], m.config[3]);
    m.point();
    EXPECT_EQ(image_of(m), first);
}

TEST(BoltWeights, WriterRefusesWhatTheFormatCannotHold) {
    TempFile f("bad.boltw");
    const auto refused = [&](auto change) {
        Model m;
        change(m);
        m.point();
        const WeightsStatus st = weights_write(f.path.c_str(), m.desc);
        return st == WeightsStatus::InvalidArg && !std::filesystem::exists(f.path);
    };
    EXPECT_TRUE(refused([](Model& m) { m.tensors[1] = m.tensors[0]; })) << "duplicate tensor";
    EXPECT_TRUE(refused([](Model& m) { m.config[1] = m.config[0]; })) << "duplicate key";
    EXPECT_TRUE(refused([](Model& m) { m.tensors[0].name[0] = '\0'; })) << "empty name";
    EXPECT_TRUE(refused([](Model& m) { std::memset(m.tensors[0].name, 'x', kWeightsNameBytes); })) << "unterminated";
    EXPECT_TRUE(refused([](Model& m) { m.tensors[0].dims[1] = 0; })) << "empty tensor";
    EXPECT_TRUE(refused([](Model& m) { m.tensors[0].dims[2] = 2; })) << "dim past the rank";
    EXPECT_TRUE(refused([](Model& m) { m.tensors[0].dims[0] = ~0ull; })) << "overflowing shape";
    EXPECT_TRUE(refused([](Model& m) { m.tensors[0].dtype = bolt::DType::Int4; })) << "packed dtype";
    EXPECT_TRUE(refused([](Model& m) { m.tensors[0].data = nullptr; })) << "no data";
    EXPECT_TRUE(refused([](Model& m) { m.tensors.clear(); })) << "no tensors";
    EXPECT_TRUE(refused([](Model& m) { m.desc.licence = WeightsLicence::Invalid; })) << "no licence";
    EXPECT_TRUE(refused([](Model& m) { m.desc.model = ""; })) << "no model";
    EXPECT_TRUE(refused([](Model& m) { m.config[2].f = std::nan(""); })) << "NaN config";
}

TEST(BoltWeights, FailedWriteLeavesTheOldFile) {
    const Model m;
    TempFile f("keep.boltw");
    std::ofstream(f.path) << "old";
    std::ofstream(f.path + ".tmp") << "someone else's";
    EXPECT_EQ(weights_write(f.path.c_str(), m.desc), WeightsStatus::IoError);
    EXPECT_EQ(slurp(f.path).size(), 3u);
    std::filesystem::remove(f.path + ".tmp");
    EXPECT_EQ(weights_write(f.path.c_str(), m.desc), WeightsStatus::Ok);  // replaces it
    EXPECT_GT(slurp(f.path).size(), 3u);
}

TEST(BoltWeights, EveryMetadataByteIsChecked) {
    const Model m;
    Image im(image_of(m));
    const uint64_t meta = im.header()->data_off;
    ASSERT_EQ(im.parse(), WeightsStatus::Ok);
    for (uint64_t at = 0; at < meta; ++at) {
        im.p[at] ^= 0x41u;
        ASSERT_NE(im.parse(), WeightsStatus::Ok) << "byte " << at;
        im.p[at] ^= 0x41u;
    }
    EXPECT_EQ(im.parse(), WeightsStatus::Ok);
}

TEST(BoltWeights, TruncatedAndForeignFilesAreRefused) {
    const Model m;
    Image im(image_of(m));
    const uint64_t full = im.n;
    for (uint64_t n : {uint64_t{0}, uint64_t{7}, uint64_t{8}, uint64_t{255}, uint64_t{256}, uint64_t{4096}, uint64_t{16384}, full - 16384u, full - 1u}) {
        im.n = n;
        EXPECT_NE(im.parse(), WeightsStatus::Ok) << n;
    }
    im.n = full;
    im.p[7] = '2';
    EXPECT_EQ(im.parse(), WeightsStatus::BadMagic);
    WeightsFile w;
    EXPECT_EQ(weights_open("/nonexistent/x.boltw", &w), WeightsStatus::IoError);
    TempFile f("foreign.boltw");
    std::ofstream(f.path) << "PK\x03\x04 not weights";
    EXPECT_EQ(weights_open(f.path.c_str(), &w), WeightsStatus::BadMagic);
}

// Hostile metadata with a valid CRC: the layout checks alone must hold.
TEST(BoltWeights, SignedButInconsistentMetadataIsRefused) {
    const Model m;
    const std::vector<uint8_t> good = image_of(m);
    const auto status = [&](auto change) {
        Image im(good);
        const uint64_t meta = im.header()->data_off;
        change(im);
        im.sign(meta);
        return im.parse();
    };
    EXPECT_EQ(status([](Image&) {}), WeightsStatus::Ok);  // sign() matches the writer
    EXPECT_EQ(status([](Image& i) { i.header()->version = 2; }), WeightsStatus::BadVersion);
    const auto corrupt = [&](auto change) { return status(change) == WeightsStatus::Corrupt; };
    EXPECT_TRUE(corrupt([](Image& i) { i.header()->licence = 0; }));
    EXPECT_TRUE(corrupt([](Image& i) { i.header()->licence = 99; }));
    EXPECT_TRUE(corrupt([](Image& i) { i.header()->endian = 0x04030201u; }));
    EXPECT_TRUE(corrupt([](Image& i) { i.header()->tensor_count = 3; }));
    EXPECT_TRUE(corrupt([](Image& i) { i.header()->tensor_count = ~0u; }));
    EXPECT_TRUE(corrupt([](Image& i) { i.header()->config_count = 4; }));
    EXPECT_TRUE(corrupt([](Image& i) { i.header()->data_off += 16384u; }));
    EXPECT_TRUE(corrupt([](Image& i) { i.header()->file_bytes += 16384u; }));
    EXPECT_TRUE(corrupt([](Image& i) { i.header()->reserved[91] = 1; }));
    EXPECT_TRUE(corrupt([](Image& i) { i.tensor(1)->offset = i.tensor(0)->offset; }));  // overlap
    EXPECT_TRUE(corrupt([](Image& i) { i.tensor(3)->offset += 64u; }));                 // hole
    EXPECT_TRUE(corrupt([](Image& i) { i.tensor(0)->nbytes = ~0ull; }));
    EXPECT_TRUE(corrupt([](Image& i) { i.tensor(3)->dims[0] = 1ull << 37; i.tensor(3)->nbytes = 1ull << 39; }));
    EXPECT_TRUE(corrupt([](Image& i) { i.tensor(0)->dtype = 77; }));
    EXPECT_TRUE(corrupt([](Image& i) { i.tensor(0)->rank = 5; }));
    EXPECT_TRUE(corrupt([](Image& i) { std::swap(i.tensor(0)->name, i.tensor(1)->name); }));
    EXPECT_TRUE(corrupt([](Image& i) { i.tensor(0)->name[95] = 'x'; }));
    EXPECT_TRUE(corrupt([](Image& i) { i.config(0)->type = 42; }));
    EXPECT_TRUE(corrupt([](Image& i) { std::memset(i.config(0)->key, 'k', kWeightsKeyBytes); }));
}

// A signed file that ends right after its last tensor: every other field is
// consistent, only the length is not whole pages. Must be refused, not assert.
TEST(BoltWeights, LengthThatIsNotWholePagesIsRefused) {
    const Model m;
    Image im(image_of(m));
    const WeightsTensorEntry* last = im.tensor(im.header()->tensor_count - 1u);
    const uint64_t end = last->offset + last->nbytes, meta = im.header()->data_off;
    ASSERT_NE(end % kWeightsTensorAlign, 0u);
    for (uint64_t n : {end, end + 1u, im.n - 1u}) {
        im.n = n;
        im.header()->file_bytes = n;
        im.sign(meta);
        EXPECT_EQ(im.parse(), WeightsStatus::Corrupt) << n;
    }
}

TEST(BoltWeights, VerifyFindsDamagedTensorBytesAndGaps) {
    const Model m;
    Image im(image_of(m));
    WeightsView v;
    ASSERT_EQ(weights_parse(im.p, im.n, &v), WeightsStatus::Ok);
    ASSERT_EQ(weights_verify(v), WeightsStatus::Ok);
    const WeightsTensorEntry* t = weights_find(v, "z.weight");
    im.p[t->offset + t->nbytes - 1u] ^= 1u;
    EXPECT_EQ(im.parse(), WeightsStatus::Ok);  // opening does not read tensor pages
    EXPECT_EQ(weights_verify(v), WeightsStatus::BadTensorCrc);
    im.p[t->offset + t->nbytes - 1u] ^= 1u;
    im.p[t->offset + t->nbytes] = 1u;
    EXPECT_EQ(weights_verify(v), WeightsStatus::Corrupt);
}

TEST(BoltWeights, LicenceTags) {
    for (uint32_t t = 1; t <= 4; ++t) {
        WeightsLicence l = WeightsLicence::Invalid;
        EXPECT_TRUE(weights_licence_parse(weights_licence_name(static_cast<WeightsLicence>(t)), &l));
        EXPECT_EQ(static_cast<uint32_t>(l), t);
    }
    WeightsLicence l = WeightsLicence::Invalid;
    EXPECT_FALSE(weights_licence_parse("mit", &l));
    EXPECT_FALSE(weights_licence_parse("invalid", &l));
    EXPECT_TRUE(weights_licence_is_research(WeightsLicence::ResearchOnly));
    EXPECT_TRUE(weights_licence_is_research(WeightsLicence::AuthorDeclaredMit));
    EXPECT_TRUE(weights_licence_is_research(WeightsLicence::Invalid));
    EXPECT_FALSE(weights_licence_is_research(WeightsLicence::Own));
}

#ifdef BOLT_TEST_WITH_DEVICE
// The point of the page alignment: a device reads the mapping in place.
TEST(BoltWeights, MappingWrapsAsADeviceBufferWithoutACopy) {
    using namespace bolt::compute;
    const Model m;
    TempFile f("wrap.boltw");
    ASSERT_EQ(weights_write(f.path.c_str(), m.desc), WeightsStatus::Ok);
    WeightsFile w;
    ASSERT_EQ(weights_open(f.path.c_str(), &w), WeightsStatus::Ok);
    const WeightsTensorEntry* t = weights_find(w.view, "z.weight");
    for (bolt::Device d : {bolt::Device::CPU, bolt::Device::Metal}) {
        DeviceCtx ctx;
        const DevStatus st = device_open(d, nullptr, &ctx);
        if (st == DevStatus::NotCompiled || st == DevStatus::Unavailable) continue;
        ASSERT_EQ(st, DevStatus::Ok) << ctx.error;
        Buf weights, out;
        Stream* s = nullptr;
        // Read-only pages: an op may only name this buffer as an input.
        ASSERT_EQ(buf_wrap_host(&ctx, const_cast<uint8_t*>(w.view.base), w.view.size, &weights), DevStatus::Ok) << ctx.error;
        ASSERT_EQ(buf_alloc(&ctx, t->nbytes, BufMode::Shared, &out), DevStatus::Ok);
        ASSERT_EQ(stream_create(&ctx, &s), DevStatus::Ok);
        ASSERT_EQ(op_add_f32(s, &weights, t->offset / 4u, &weights, t->offset / 4u, &out, 0, m.a.size()), DevStatus::Ok) << ctx.error;
        ASSERT_EQ(stream_submit(s), DevStatus::Ok) << ctx.error;
        ASSERT_EQ(stream_wait(s), DevStatus::Ok) << ctx.error;
        const float* got = static_cast<const float*>(out.host);
        for (size_t i = 0; i < m.a.size(); ++i) ASSERT_EQ(got[i], 2.0f * m.a[i]) << ctx.caps.name << " " << i;
        stream_destroy(s);
        buf_free(&ctx, &out);
        buf_free(&ctx, &weights);
        device_close(&ctx);
    }
    weights_close(&w);
}
#endif

}  // namespace
