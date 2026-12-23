// test_bolt_torch_unpickle.cpp — the PyTorch checkpoint reader (MAXX-102):
// what it accepts, and above all what it refuses. Every pickle and zip here
// is hand built (torch_zip_test_util.h).

#include "bolt/io/bolt_torch_zip.h"

#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "fuzz/torch_zip_fuzz_checks.h"
#include "torch_zip_test_util.h"

using namespace bolt::io;
using torch_test::Entry;
using torch_test::Pickle;

namespace {

const uint8_t* u8(const std::string& s) { return reinterpret_cast<const uint8_t*>(s.data()); }

TorchError parse_error(const std::string& pkl) {
    PickleDoc doc;
    TorchError err;
    EXPECT_EQ(pickle_parse(u8(pkl), pkl.size(), &doc, &err), err.status == TorchStatus::Ok);
    pickle_close(&doc);
    return err;
}

TorchStatus parse_status(const std::string& pkl) { return parse_error(pkl).status; }

TorchStatus open_status(const std::string& zip) {
    TorchArchive a;
    TorchError err;
    EXPECT_EQ(torch_open(u8(zip), zip.size(), &a, &err), err.status == TorchStatus::Ok);
    torch_close(&a);
    return err.status;
}

struct OutPath {
    std::string path;
    OutPath() {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        path = (std::filesystem::temp_directory_path() / (std::string("bolt_unpickle_") + info->name() + ".boltw")).string();
        clear();
    }
    ~OutPath() { clear(); }
    void clear() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        std::filesystem::remove(path + ".tmp", ec);
    }
};

TorchError convert(const std::string& zip, const std::string& path, TorchConvertStats* stats = nullptr) {
    TorchArchive a;
    TorchError err;
    TorchConvertOptions o;
    o.model = "test";
    o.licence = WeightsLicence::ResearchOnly;
    o.source_sha256[0] = 0x87;
    if (torch_open(u8(zip), zip.size(), &a, &err)) (void)torch_convert(a, o, path.c_str(), stats, &err);
    torch_close(&a);
    return err;
}

// ---- accepted --------------------------------------------------------------

TEST(TorchUnpickle, ReadsAPackageAndBindsItsTensors) {
    const std::string z = torch_test::package_zip();
    TorchArchive a;
    TorchError err;
    ASSERT_TRUE(torch_open(u8(z), z.size(), &a, &err)) << err.text;
    const PickleDoc& d = a.doc;
    ASSERT_EQ(d.tensor_count, 2u);
    const uint32_t state = pickle_dict_get(d, d.root, "state");
    ASSERT_NE(state, kPickleNil);
    const uint32_t w = pickle_dict_get(d, state, "b.weight");
    ASSERT_NE(w, kPickleNil);
    const TorchTensor& t = d.tensors[d.nodes[w].a];
    EXPECT_EQ(t.dtype, TorchDType::F32);
    EXPECT_EQ(t.rank, 2u);
    EXPECT_EQ(t.dims[1], 3u);
    float last = 0;
    std::memcpy(&last, t.data + 20, 4);
    EXPECT_EQ(last, 6.0f);
    const TorchTensor& b = d.tensors[d.nodes[pickle_dict_get(d, state, "a.bias")].a];
    EXPECT_EQ(b.dtype, TorchDType::F16);
    EXPECT_EQ(b.data[1], 0x40);  // one element into the storage
    const uint32_t kwargs = pickle_dict_get(d, d.root, "kwargs");
    const PickleNode& seg = d.nodes[pickle_dict_get(d, kwargs, "segment")];
    EXPECT_EQ(seg.kind, PickleKind::Fraction);
    EXPECT_EQ(seg.i, 39);
    EXPECT_EQ(seg.den, 5);
    EXPECT_STREQ(pickle_global_name(d, pickle_dict_get(d, d.root, "klass")), "demucs.htdemucs HTDemucs");
    EXPECT_EQ(pickle_dict_get(d, d.root, "nope"), kPickleNil);
    torch_close(&a);
    torch_close(&a);
}

TEST(TorchUnpickle, ConvertsAPackageToBoltw) {
    OutPath out;
    TorchConvertStats stats;
    const TorchError err = convert(torch_test::package_zip(), out.path, &stats);
    ASSERT_EQ(err.status, TorchStatus::Ok) << err.text;
    EXPECT_EQ(stats.tensors, 2u);
    EXPECT_EQ(stats.tensor_bytes, 24u + 6u);
    WeightsFile w;
    ASSERT_EQ(weights_open(out.path.c_str(), &w), WeightsStatus::Ok);
    EXPECT_EQ(weights_verify(w.view), WeightsStatus::Ok);
    EXPECT_EQ(w.view.header->licence, static_cast<uint32_t>(WeightsLicence::ResearchOnly));
    EXPECT_EQ(w.view.header->source_sha256[0], 0x87);
    const WeightsTensorEntry* t = weights_find(w.view, "a.bias");
    ASSERT_NE(t, nullptr);
    EXPECT_EQ(t->dtype, static_cast<uint32_t>(bolt::DType::F16));
    EXPECT_EQ(std::memcmp(weights_data(w.view, t), "\x00\x40\x00\x42\x00\x44", 6), 0);
    int64_t nfft = 0;
    EXPECT_TRUE(weights_config_int(w.view, "nfft", &nfft) && nfft == 4096);
    EXPECT_EQ(weights_config(w.view, "sources")->i[0], 2);
    EXPECT_STREQ(weights_config(w.view, "sources.1")->str, "bass");
    EXPECT_STREQ(weights_config(w.view, "klass")->str, "demucs.htdemucs HTDemucs");
    EXPECT_EQ(weights_config(w.view, "segment")->i[0], 39);
    weights_close(&w);
}

TEST(TorchUnpickle, ReadsBareAndWrappedStateDicts) {
    Pickle bare;
    bare.global("collections", "OrderedDict").op(')').op('R').str("w").tensor("FloatStorage", "0", 2, 0, {2}, {1}).op('s');
    bare.op('}').str("_metadata").op('}').op('s').op('b');  // module state_dict() carries this
    OutPath out;
    const std::vector<std::pair<std::string, std::string>> st = {{"0", torch_test::floats({7, 8})}};
    EXPECT_EQ(convert(torch_test::checkpoint(bare.stop(), st), out.path).status, TorchStatus::Ok);
    Pickle wrapped;
    wrapped.op('}').str("state_dict").op('}').str("w").tensor("FloatStorage", "0", 2, 0, {2}, {1}).op('s').op('s');
    EXPECT_EQ(convert(torch_test::checkpoint(wrapped.stop(), st), out.path).status, TorchStatus::Ok);
}

// ---- refused globals and opcodes -------------------------------------------

TEST(TorchUnpickle, RefusesEveryGlobalOffTheAllowlist) {
    const std::pair<const char*, const char*> names[] = {
        {"os", "system"}, {"posix", "system"}, {"nt", "system"}, {"subprocess", "Popen"}, {"builtins", "eval"},
        {"builtins", "exec"}, {"builtins", "getattr"}, {"__builtin__", "eval"}, {"torch", "load"},
        {"torch.storage", "_load_from_bytes"}, {"torch._utils", "_rebuild_parameter"}, {"torch", "HalfStorage2"},
        {"torch", "halfstorage"}, {"collections", "OrderedDict.fromkeys"}, {"collections", "defaultdict"},
        {"demucs.htdemucs", "HTDemucs.load"}, {"numpy", "load"}, {"numpy.core.multiarray", "_reconstruct"},
        {"_codecs", "decode"}, {"", "OrderedDict"}, {"collections", ""}, {"fractions", "Fraction "}, {"operator", "attrgetter"}};
    for (const auto& n : names) {
        // The classic payload: GLOBAL, argument, REDUCE.
        const std::string pkl = Pickle().global(n.first, n.second).str("echo pwned").op(0x85).op('R').stop();
        const TorchError err = parse_error(pkl);
        EXPECT_EQ(err.status, TorchStatus::ForbiddenGlobal) << n.first << "." << n.second;
        EXPECT_EQ(err.offset, 2u);  // refused at the GLOBAL itself
    }
    // Split differently, the joined text is the same: must not match.
    Pickle p;
    p.op('c').s += "torch HalfStorage\n\n";
    EXPECT_EQ(parse_status(p.stop()), TorchStatus::ForbiddenGlobal);
    EXPECT_EQ(parse_status(Pickle().global(std::string(5000, 'a'), "b").stop()), TorchStatus::ForbiddenGlobal);
}

TEST(TorchUnpickle, RefusesEveryUnknownOpcode) {
    const std::string allowed("N\x88\x89KMJGX}])(teu\x85\x86\x87" "asqrhjcQRb.");
    ASSERT_EQ(allowed.size(), 29u);
    for (int op = 0; op < 256; ++op) {
        if (allowed.find(static_cast<char>(op)) != std::string::npos) continue;
        // Enough operands and a mark, so that only the opcode can be at fault.
        const std::string pkl = Pickle().op('(').op('}').op(')').op(op).le(0, 8).stop();
        const TorchError err = parse_error(pkl);
        EXPECT_EQ(err.status, TorchStatus::BadOpcode) << "opcode " << op;
        EXPECT_EQ(err.offset, 5u) << "opcode " << op;
    }
    std::string other = Pickle().op('N').stop();
    ASSERT_EQ(parse_status(other), TorchStatus::Ok);
    for (char proto : {'\x00', '\x01', '\x03', '\x04', '\x05'}) {
        other[1] = proto;
        EXPECT_EQ(parse_status(other), TorchStatus::BadOpcode);
    }
}

// ---- refused structure -----------------------------------------------------

TEST(TorchUnpickle, RefusesStackAndMemoMisuse) {
    const auto bad = [](const Pickle& p) { return parse_status(p.stop()) == TorchStatus::BadPickle; };
    EXPECT_TRUE(bad(Pickle())) << "empty stack at STOP";
    EXPECT_TRUE(bad(Pickle().op('N').op('N'))) << "two values";
    EXPECT_TRUE(bad(Pickle().op('N').op('('))) << "open mark";
    EXPECT_TRUE(bad(Pickle().op('t'))) << "tuple without mark";
    EXPECT_TRUE(bad(Pickle().op('N').op('(').op(0x85))) << "pop through a mark";
    EXPECT_TRUE(bad(Pickle().op('N').op('(').op('q').le(0, 1))) << "memo through a mark";
    EXPECT_TRUE(bad(Pickle().op('h').le(0, 1))) << "unset memo";
    EXPECT_TRUE(bad(Pickle().op('N').op('q').le(0, 1).op('q').le(0, 1))) << "memo set twice";
    EXPECT_TRUE(bad(Pickle().op(']').str("k").i(1).op('s'))) << "SETITEM on a list";
    EXPECT_TRUE(bad(Pickle().op('}').op('(').i(1).op('u'))) << "odd SETITEMS";
    EXPECT_TRUE(bad(Pickle().op('(').i(1).op('e'))) << "APPENDS without a list";
    EXPECT_TRUE(bad(Pickle().op('a'))) << "APPEND on nothing";
    EXPECT_TRUE(bad(Pickle().op(']').op('}').op('b'))) << "BUILD on a list";
    EXPECT_TRUE(bad(Pickle().op('N').op(')').op('R'))) << "REDUCE of a non-global";
    EXPECT_TRUE(bad(Pickle().global("torch", "HalfStorage").op(')').op('R'))) << "calling a storage class";
    EXPECT_TRUE(bad(Pickle().global("collections", "OrderedDict").op(']').op(0x85).op('R'))) << "OrderedDict(list)";
    EXPECT_TRUE(bad(Pickle().str("x").op('Q'))) << "string persistent id";
    EXPECT_EQ(parse_status(Pickle().op('N').stop() + "N"), TorchStatus::BadPickle) << "bytes after STOP";
    EXPECT_EQ(parse_status(Pickle().op('N').op('r').le(0x7FFFFFFF, 4).stop()), TorchStatus::TooLarge);
    Pickle deep;
    for (uint32_t i = 0; i <= kPickleMaxMarks; ++i) deep.op('(');
    EXPECT_EQ(parse_status(deep.stop()), TorchStatus::TooLarge);
    Pickle wide;
    for (uint32_t i = 0; i <= kPickleMaxStack; ++i) wide.op('N');
    EXPECT_EQ(parse_status(wide.stop()), TorchStatus::TooLarge);
}

TEST(TorchUnpickle, RefusesBadFractions) {
    const auto status = [](const char* text) {
        return parse_status(Pickle().global("fractions", "Fraction").str(text).op(0x85).op('R').stop());
    };
    for (const char* good : {"39/5", "-1/2", "7"}) EXPECT_EQ(status(good), TorchStatus::Ok) << good;
    for (const char* bad : {"", "-", "1/0", "1/", "/2", "1/2/3", "1.5", " 1", "9999999999999999999", "1/-2"}) {
        EXPECT_EQ(status(bad), TorchStatus::BadPickle) << bad;
    }
}

TEST(TorchUnpickle, EveryTruncationIsRefused) {
    const std::string pkl = torch_test::package_pickle();
    ASSERT_EQ(parse_status(pkl), TorchStatus::Ok);
    for (size_t n = 0; n < pkl.size(); ++n) EXPECT_NE(parse_status(pkl.substr(0, n)), TorchStatus::Ok) << n;
    const std::string z = torch_test::package_zip();
    ASSERT_EQ(open_status(z), TorchStatus::Ok);
    for (size_t n = 0; n < z.size(); ++n) EXPECT_NE(open_status(z.substr(0, n)), TorchStatus::Ok) << n;
}

// A list that contains itself, and 60 doublings of a tuple: both are cheap
// because nodes are shared, and neither may hang or grow.
TEST(TorchUnpickle, CyclesAndSharingStayFinite) {
    EXPECT_EQ(parse_status(Pickle().op(']').op('q').le(0, 1).op('h').le(0, 1).op('a').stop()), TorchStatus::Ok);
    Pickle bomb;
    bomb.op('N').op(0x85);
    for (int i = 0; i < 60; ++i) bomb.op('q').le(static_cast<uint64_t>(i), 1).op('h').le(static_cast<uint64_t>(i), 1).op(0x86);
    EXPECT_EQ(parse_status(bomb.stop()), TorchStatus::Ok);
    OutPath out;
    Pickle self;
    self.op('}').op('q').le(0, 1).str("state_dict").op('h').le(0, 1).op('s');
    EXPECT_EQ(convert(torch_test::checkpoint(self.stop(), {}), out.path).status, TorchStatus::BadCheckpoint);
}

// ---- refused tensors -------------------------------------------------------

TorchStatus tensor_status(const std::string& cls, int64_t elems, int64_t offset, std::vector<int64_t> size,
                          std::vector<int64_t> stride, const std::string& storage = std::string(24, '\0')) {
    Pickle p;
    p.op('}').str("w").tensor(cls, "0", elems, offset, size, stride).op('s');
    OutPath out;
    const TorchStatus st = convert(torch_test::checkpoint(p.stop(), {{"0", storage}}), out.path).status;
    EXPECT_EQ(st == TorchStatus::Ok, std::filesystem::exists(out.path));
    return st;
}

TEST(TorchUnpickle, RefusesTensorsOutsideTheirStorage) {
    EXPECT_EQ(tensor_status("FloatStorage", 6, 0, {2, 3}, {3, 1}), TorchStatus::Ok);
    EXPECT_EQ(tensor_status("FloatStorage", 6, 0, {}, {}), TorchStatus::Ok);  // scalar
    EXPECT_EQ(tensor_status("FloatStorage", 6, 1, {2, 3}, {3, 1}), TorchStatus::BadPickle);
    EXPECT_EQ(tensor_status("FloatStorage", 6, 6, {}, {}), TorchStatus::BadPickle);
    EXPECT_EQ(tensor_status("FloatStorage", 6, -1, {2}, {1}), TorchStatus::BadPickle);
    EXPECT_EQ(tensor_status("FloatStorage", 6, 0, {7}, {1}), TorchStatus::BadPickle);
    EXPECT_EQ(tensor_status("FloatStorage", 6, 0, {2}, {6}), TorchStatus::BadPickle);
    EXPECT_EQ(tensor_status("FloatStorage", 6, 0, {2, 3}, {1}), TorchStatus::BadPickle);  // rank mismatch
    EXPECT_EQ(tensor_status("FloatStorage", 6, 0, {1, 1, 1, 1, 6}, {1, 1, 1, 1, 1}), TorchStatus::BadPickle);
    const int64_t big = 0x7FFFFFFF;
    EXPECT_EQ(tensor_status("FloatStorage", 6, 0, {big, big, big, big}, {big, big, big, big}), TorchStatus::BadPickle);
    // The pickle claims more, or less, than the zip entry holds.
    EXPECT_EQ(tensor_status("FloatStorage", 7, 0, {7}, {1}), TorchStatus::BadCheckpoint);
    EXPECT_EQ(tensor_status("FloatStorage", 5, 0, {5}, {1}), TorchStatus::BadCheckpoint);
    EXPECT_EQ(tensor_status("FloatStorage", 6, 0, {6}, {1}, std::string(25, '\0')), TorchStatus::BadCheckpoint);
}

TEST(TorchUnpickle, RefusesWhatBoltwCannotHold) {
    EXPECT_EQ(tensor_status("DoubleStorage", 3, 0, {3}, {1}), TorchStatus::Unsupported);
    EXPECT_EQ(tensor_status("LongStorage", 3, 0, {3}, {1}), TorchStatus::Unsupported);
    EXPECT_EQ(tensor_status("FloatStorage", 6, 0, {3, 2}, {1, 3}), TorchStatus::Unsupported);  // transposed
    EXPECT_EQ(tensor_status("FloatStorage", 6, 0, {0}, {1}), TorchStatus::Unsupported);        // empty
    EXPECT_EQ(tensor_status("BFloat16Storage", 12, 0, {12}, {1}), TorchStatus::Ok);
    EXPECT_EQ(tensor_status("CharStorage", 24, 0, {24}, {1}), TorchStatus::Ok);
}

TEST(TorchUnpickle, RefusesCheckpointsThatAreNotStateDicts) {
    OutPath out;
    const auto status = [&](const Pickle& p) { return convert(torch_test::checkpoint(p.stop(), {}), out.path).status; };
    EXPECT_EQ(status(Pickle().op('N')), TorchStatus::BadCheckpoint);
    EXPECT_EQ(status(Pickle().op('}')), TorchStatus::BadCheckpoint);
    EXPECT_EQ(status(Pickle().op('}').str("w").i(1).op('s')), TorchStatus::BadCheckpoint);
    EXPECT_EQ(status(Pickle().op('}').str("k\xc3\xa9").i(1).op('s')), TorchStatus::Unsupported);
    Pickle missing;
    missing.op('}').str("w").tensor("FloatStorage", "9", 1, 0, {1}, {1}).op('s');
    EXPECT_EQ(status(missing), TorchStatus::BadCheckpoint);
    EXPECT_FALSE(std::filesystem::exists(out.path));
}

// ---- refused zips ----------------------------------------------------------

std::vector<Entry> plain() { return {Entry{"a/data.pkl", Pickle().op('N').stop()}, Entry{"a/version", "3\n"}}; }

TEST(TorchZip, AcceptsStoredArchives) {
    EXPECT_EQ(open_status(torch_test::zip(plain())), TorchStatus::Ok);
    EXPECT_EQ(open_status(torch_test::zip(plain(), false)), TorchStatus::Ok);  // no zip64 end record
    std::vector<Entry> padded = plain();
    padded[0].local_extra = std::string("FB\x04\x00ZZZZ", 8);  // torch's alignment padding
    EXPECT_EQ(open_status(torch_test::zip(padded)), TorchStatus::Ok);
}

TEST(TorchZip, RefusesAnomalies) {
    const auto with = [](auto change) {
        std::vector<Entry> e = plain();
        change(e);
        return open_status(torch_test::zip(e));
    };
    EXPECT_EQ(with([](auto& e) { e[1].method = 8; }), TorchStatus::ZipUnsupported) << "deflate";
    EXPECT_EQ(with([](auto& e) { e[1].flags |= 1u; }), TorchStatus::ZipUnsupported) << "encrypted";
    EXPECT_EQ(with([](auto& e) { e[1].name = e[0].name; }), TorchStatus::ZipCorrupt) << "duplicate name";
    EXPECT_EQ(with([](auto& e) { e[1].name = std::string("a/\0b", 4); }), TorchStatus::ZipCorrupt) << "NUL in a name";
    EXPECT_EQ(with([](auto& e) { e[1].name = std::string(300, 'n'); }), TorchStatus::ZipCorrupt) << "long name";
    EXPECT_EQ(with([](auto& e) { e[0].name = "data.pkl"; }), TorchStatus::BadCheckpoint) << "no root";
    EXPECT_EQ(with([](auto& e) { e[1].name = "b/data.pkl"; }), TorchStatus::BadCheckpoint) << "two pickles";
    EXPECT_EQ(with([](auto& e) { e[1] = Entry{"a/byteorder", "big"}; }), TorchStatus::Unsupported) << "big-endian";
    EXPECT_EQ(with([](auto& e) { e[1] = Entry{"a/byteorder", "little"}; }), TorchStatus::Ok);

    const std::string z = torch_test::zip(plain());
    const size_t eocd = z.size() - 22u;
    const size_t dir = static_cast<uint8_t>(z[eocd + 16]) | static_cast<size_t>(static_cast<uint8_t>(z[eocd + 17])) << 8;
    const auto patched = [&](size_t at, char v) {
        std::string c = z;
        EXPECT_NE(c[at], v);
        c[at] = v;
        return open_status(c);
    };
    EXPECT_EQ(patched(0, 'X'), TorchStatus::NotZip);
    EXPECT_EQ(patched(eocd + 20, 1), TorchStatus::ZipUnsupported) << "comment length";
    EXPECT_EQ(patched(eocd + 4, 1), TorchStatus::ZipUnsupported) << "disk number";
    EXPECT_EQ(patched(eocd + 8, 1), TorchStatus::ZipUnsupported) << "entry counts differ";
    EXPECT_EQ(patched(eocd - 1, 1), TorchStatus::ZipCorrupt) << "zip64 locator";
    EXPECT_EQ(patched(eocd - 76 + 24, 9), TorchStatus::ZipCorrupt) << "zip64 record count";
    EXPECT_EQ(patched(dir + 30, 1), TorchStatus::ZipUnsupported) << "central extra field";
    EXPECT_EQ(patched(dir + 42, 1), TorchStatus::ZipCorrupt) << "local header offset";
    EXPECT_EQ(patched(26, 9), TorchStatus::ZipCorrupt) << "local name length";
    EXPECT_EQ(patched(30, 'b'), TorchStatus::ZipCorrupt) << "local name";
    EXPECT_EQ(patched(42, 'K'), TorchStatus::ZipBadCrc) << "entry data";
    EXPECT_EQ(open_status(z + "x"), TorchStatus::ZipUnsupported) << "trailing byte";
    std::string sizes = z;
    for (int i = 0; i < 4; ++i) sizes[dir + 20u + static_cast<size_t>(i)] = '\xFF';
    EXPECT_EQ(open_status(sizes), TorchStatus::ZipUnsupported) << "zip64 size marker";
}

TEST(TorchZip, RefusesEntriesThatShareBytes) {
    // Point the second record at the first entry (same name, so the headers
    // agree): only the overlap rule can refuse it.
    std::vector<Entry> e = {Entry{"a/x", "same"}, Entry{"a/x", "same"}};
    std::string z = torch_test::zip(e);
    const size_t eocd = z.size() - 22u;
    const size_t dir = static_cast<uint8_t>(z[eocd + 16]);
    z[dir + 49u + 42u] = 0;
    TorchArchive a;
    TorchError err;
    EXPECT_FALSE(torch_open(u8(z), z.size(), &a, &err));
    EXPECT_NE(std::strstr(err.text, "overlap"), nullptr) << err.text;
}

// ---- seeded mutations (the fuzz target's checks, in every build) -----------

TEST(TorchUnpickle, SeededMutationsHoldTheReaderInvariants) {
    OutPath out;
    ASSERT_EQ(convert(torch_test::package_zip(), out.path).status, TorchStatus::Ok);
    MappedFile m{};
    ASSERT_EQ(mapped_file_open(out.path.c_str(), &m), FileIoStatus::kOk);
    const std::string seeds[4] = {torch_test::package_pickle(), torch_test::package_pickle(), torch_test::package_zip(),
                                  std::string(reinterpret_cast<const char*>(m.base), m.size)};
    mapped_file_close(&m);
    std::mt19937 rng(102u);
    for (uint32_t round = 0; round < 40000u; ++round) {
        const uint8_t mode = static_cast<uint8_t>(round & 3u);
        std::string s = seeds[mode];
        const size_t meta = mode == 3u ? 1400u : s.size();  // .boltw: aim at the tables
        const uint32_t edits = 1u + rng() % 4u;
        for (uint32_t i = 0; i < edits; ++i) {
            const size_t at = rng() % meta;
            switch (rng() % 4u) {
                case 0: s[at] = static_cast<char>(rng()); break;
                case 1: s[at] = static_cast<char>(s[at] ^ (1 << (rng() % 8u))); break;
                case 2: s[at] = static_cast<char>(rng() % 2u ? 0xFF : 0x00); break;
                default: s[at] = s[rng() % meta]; break;
            }
        }
        if (mode < 2u && rng() % 4u == 0u) s.erase(rng() % s.size(), 1u + rng() % 4u);
        const char* bad = torch_fuzz::check_any(mode, u8(s), s.size());
        ASSERT_EQ(bad, nullptr) << "round " << round << ": " << bad;
    }
}

}  // namespace
