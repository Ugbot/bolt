// UInt64 columns (INT64 annotated UINT_64): every encoding brings every bit back, and min/max, page bounds and the
// boundary order are the unsigned ones. A signed bound would name 2^63 the smallest value and prune matching rows.

#include "bolt/ingest/bolt_parquet_write.h"
#include "bolt/ingest/bolt_parquet_read.h"
#include "bolt/ingest/bolt_parquet_meta.h"
#include "bolt/ingest/bolt_parquet_pageindex.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "bolt/bolt_arena.h"
#include "bolt/bolt_column.h"
#include "bolt/bolt_types.h"

namespace {

using namespace bolt::ingest::parquet;
constexpr std::uint64_t kTop = 1ull << 63;

std::vector<std::uint8_t> slurp(const std::string& path) {
    std::vector<std::uint8_t> v;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return v;
    std::uint8_t buf[4096];
    for (std::size_t n; (n = std::fread(buf, 1, sizeof buf, f)) != 0u;) v.insert(v.end(), buf, buf + n);
    std::fclose(f);
    return v;
}

struct File {
    std::vector<std::uint8_t> bytes;
    bool ok = false;
};

// One column `u`, nullable, every `null_every`-th row NULL (0: none).
File write_file(const std::vector<std::uint64_t>& v, std::uint32_t null_every, void (*set)(ParquetWriteOpts*)) {
    bolt::Arena arena;
    auto* b = arena.allocate_array<bolt::BoltBatch>(1);
    bolt::BoltBatch::init_empty(b);
    const auto n = static_cast<std::int64_t>(v.size());
    b->num_cols = 1; b->num_rows = n;
    bolt::BoltBatch::alloc_columns(b, &arena, 1);
    b->schema.add_field("u", bolt::BoltType::UInt64, true);
    bolt::BoltColumn& c = b->columns[b->read_epoch][0];
    c = bolt::BoltColumn::make_flat_alloc(n, bolt::BoltType::UInt64, &arena);
    std::memcpy(c.data, v.data(), v.size() * 8u);
    if (null_every != 0u) {
        auto* bits = static_cast<std::uint8_t*>(arena.allocate(v.size() / 8u + 1u, 8));
        std::memset(bits, 0, v.size() / 8u + 1u);
        for (std::size_t i = 0; i < v.size(); ++i) if (i % null_every != 0u) bits[i >> 3] |= static_cast<std::uint8_t>(1u << (i & 7u));
        c.validity = bits; c.validity_offset = 0; c.stats.all_valid = false;
    }
    ParquetWriteOpts o{};
    o.n_columns = 1;
    std::strncpy(o.columns[0].name, "u", sizeof(o.columns[0].name));
    o.columns[0].type = bolt::BoltType::UInt64;
    o.columns[0].nullable = true;
    o.emit_statistics = true;
    set(&o);
    const std::string path = (std::filesystem::temp_directory_path() / "bolt_parquet_write_uint64.parquet").string();
    ParquetWriter* w = parquet_write_open(path.c_str(), &o);
    File f;
    if (w == nullptr) return f;
    const bool wrote = parquet_write_row_group(w, b);
    f.ok = parquet_write_close(w) && wrote;
    f.bytes = slurp(path);
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return f;
}

std::uint64_t at(const std::uint8_t* p) { std::uint64_t v = 0; std::memcpy(&v, p, 8); return v; }

void expect_reads_back(const File& f, const std::vector<std::uint64_t>& v, std::uint32_t null_every) {
    ASSERT_TRUE(f.ok);
    bolt::Arena a;
    auto* b = a.allocate_array<bolt::BoltBatch>(1);
    ASSERT_TRUE(parquet_read_file(f.bytes.data(), f.bytes.size(), &a, b));
    ASSERT_EQ(b->num_rows, static_cast<std::int64_t>(v.size()));
    const bolt::BoltColumn& c = b->columns[b->read_epoch][0];
    ASSERT_EQ(c.type, bolt::BoltType::UInt64);
    for (std::size_t i = 0; i < v.size(); ++i) {
        const bool null = null_every != 0u && i % null_every == 0u;
        ASSERT_EQ(c.is_null(static_cast<std::int64_t>(i)), null) << i;
        if (!null) ASSERT_EQ(static_cast<const std::uint64_t*>(c.data)[i], v[i]) << i;
    }
}

std::vector<std::uint64_t> values(std::size_t n) {
    std::vector<std::uint64_t> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = i * 0x9E3779B97F4A7C15ull;      // spread over all 64 bits
    if (n > 4u) { v[1] = UINT64_MAX; v[2] = 1u; v[3] = kTop; v[4] = kTop - 1u; }
    return v;
}

TEST(BoltParquetWriteUInt64, EveryEncodingKeepsEveryBit) {
    const auto v = values(5000);
    std::vector<std::uint64_t> few(5000);
    for (std::size_t i = 0; i < few.size(); ++i) few[i] = i % 3u == 0u ? UINT64_MAX : (i % 3u == 1u ? kTop : 7u);
    void (*const sets[])(ParquetWriteOpts*) = {
        [](ParquetWriteOpts* o) { o->columns[0].encoding = static_cast<std::uint8_t>(PqWriteEncoding::Plain); },
        [](ParquetWriteOpts* o) { o->columns[0].encoding = static_cast<std::uint8_t>(PqWriteEncoding::Dictionary); },
        [](ParquetWriteOpts* o) { o->columns[0].encoding = static_cast<std::uint8_t>(PqWriteEncoding::DeltaBinaryPacked); },
        [](ParquetWriteOpts* o) { o->columns[0].encoding = static_cast<std::uint8_t>(PqWriteEncoding::ByteStreamSplit); },
    };
    for (std::size_t s = 0; s < 4u; ++s) {
        for (const std::uint32_t nulls : {0u, 3u}) {
            SCOPED_TRACE(testing::Message() << "encoding " << s << " nulls " << nulls);
            expect_reads_back(write_file(v, nulls, sets[s]), v, nulls);
            expect_reads_back(write_file(few, nulls, sets[s]), few, nulls);
        }
    }
}

TEST(BoltParquetWriteUInt64, BoundsAreUnsigned) {
    const auto v = values(5000);
    const File f = write_file(v, 5, [](ParquetWriteOpts*) {});               // row 0, the smallest value, is NULL
    ASSERT_TRUE(f.ok);
    bolt::Arena a;
    PqMeta m{};
    ASSERT_TRUE(parquet_read_meta(f.bytes.data(), f.bytes.size(), &a, &m));
    ASSERT_EQ(m.chunks[0].min_len, 8u);
    ASSERT_EQ(m.chunks[0].max_len, 8u);
    EXPECT_EQ(at(m.chunks[0].min_bytes), 1u);
    EXPECT_EQ(at(m.chunks[0].max_bytes), UINT64_MAX);
}

// Ascending through 2^63: the pages' bounds must hold their rows and be declared ascending.
TEST(BoltParquetWriteUInt64, PageBoundsHoldTheirRowsAcrossTheSignBit) {
    std::vector<std::uint64_t> v(20000);
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = kTop - 10000u + i;
    const File f = write_file(v, 0, [](ParquetWriteOpts* o) {
        o->emit_page_index = true; o->data_page_target_bytes = 8192; o->columns[0].encoding = static_cast<std::uint8_t>(PqWriteEncoding::Plain);
        o->n_sorting_columns = 1; o->sorting_columns[0] = ParquetSortingColumn{0, false, false};
    });
    ASSERT_TRUE(f.ok) << "a true ascending claim was refused";
    bolt::Arena a;
    PqMeta m{};
    ASSERT_TRUE(parquet_read_meta(f.bytes.data(), f.bytes.size(), &a, &m));
    std::vector<PqPageLocation> locs(4096);
    std::vector<PqPageStat> stats(4096);
    PqOffsetIndex oi{}; PqColumnIndex ci{};
    oi.pages = locs.data(); oi.pages_cap = 4096; ci.pages = stats.data(); ci.pages_cap = 4096;
    ASSERT_TRUE(pq_read_offset_index(f.bytes.data(), f.bytes.size(), m.chunks[0], &oi));
    ASSERT_TRUE(pq_read_column_index(f.bytes.data(), f.bytes.size(), m.chunks[0], &ci));
    ASSERT_GT(oi.n_pages, 3u);
    ASSERT_EQ(oi.n_pages, ci.n_pages);
    for (std::uint32_t p = 0; p < oi.n_pages; ++p) {
        const auto first = static_cast<std::size_t>(oi.pages[p].first_row_index);
        const auto last = p + 1u < oi.n_pages ? static_cast<std::size_t>(oi.pages[p + 1u].first_row_index) : v.size();
        EXPECT_EQ(at(ci.pages[p].min_bytes), v[first]) << p;
        EXPECT_EQ(at(ci.pages[p].max_bytes), v[last - 1u]) << p;
    }
    EXPECT_EQ(static_cast<int>(ci.boundary_order), 1);
    EXPECT_FALSE(write_file({kTop, 1u}, 0, [](ParquetWriteOpts* o) {
        o->n_sorting_columns = 1; o->sorting_columns[0] = ParquetSortingColumn{0, false, false};
    }).ok) << "2^63, 1 is ascending only when read as signed";
}

}  // namespace
