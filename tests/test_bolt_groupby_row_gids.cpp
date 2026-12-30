// GroupbyTypedState::row_gids: the kernel's group of every ingested row, on every path that finds one; and grouped_fold
// over them. G2CHK-794.
#include "bolt/join/bolt_groupby.h"
#include "bolt/kernels/group_stats.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {
using namespace bolt;

constexpr std::size_t k_rows = 9000;   // several windows, ending in a part of one

struct Input {
    std::vector<std::int64_t> a, b;
    std::vector<StringView>   s;
    std::string               bytes;
    std::vector<std::uint8_t> valid;
    std::vector<BoltColumn>   keys;
};

// Shapes: 0 one int, 1 two ints, 2 three ints (fallback), 3 short text, 4 long text (fallback), 5 an int with NULLs.
Input make(int shape, std::int64_t groups) {
    Input in;
    in.a.resize(k_rows); in.b.resize(k_rows); in.s.resize(k_rows); in.valid.assign(k_rows / 8 + 1, 0xff);
    in.bytes.reserve(k_rows * 48);
    for (std::size_t i = 0; i < k_rows; ++i) {
        const std::int64_t g = static_cast<std::int64_t>(i * 7919) % groups;
        in.a[i] = g - groups / 2;
        in.b[i] = g % 5;
        char t[48];
        const int len = std::snprintf(t, sizeof t, shape == 4 ? "a key too long for its cell %lld" : "k%lld", static_cast<long long>(g));
        std::memset(&in.s[i], 0, sizeof(StringView));
        in.s[i].length = static_cast<std::uint32_t>(len);
        if (len <= 12) {
            std::memcpy(reinterpret_cast<char*>(&in.s[i]) + offsetof(StringView, prefix), t, static_cast<std::size_t>(len));
        } else {
            std::memcpy(in.s[i].prefix, t, 4);
            in.s[i].ref.buf_idx = 0;
            in.s[i].ref.offset = static_cast<std::uint32_t>(in.bytes.size());
            in.bytes.append(t, static_cast<std::size_t>(len));
        }
        if (shape == 5 && g % 3 == 0) in.valid[i / 8] = static_cast<std::uint8_t>(in.valid[i / 8] & ~(1u << (i % 8)));
    }
    const auto ints = [&](std::vector<std::int64_t>& v, bool nulls) {
        return BoltColumn::make_flat(v.data(), nulls ? in.valid.data() : nullptr, static_cast<std::int64_t>(k_rows), BoltType::Int64);
    };
    if (shape <= 2 || shape == 5) in.keys.push_back(ints(in.a, shape == 5));
    if (shape == 1 || shape == 2) in.keys.push_back(ints(in.b, false));
    if (shape == 2) in.keys.push_back(ints(in.a, false));
    if (shape == 3 || shape == 4) {
        BoltColumn c = BoltColumn::make_flat(in.s.data(), nullptr, static_cast<std::int64_t>(k_rows), BoltType::Utf8);
        c.str_overflow_base = in.bytes.data();
        in.keys.push_back(c);
    }
    return in;
}

std::string text_of(const Input& in, std::int64_t row) {
    std::string t;
    for (const BoltColumn& k : in.keys) {
        if (k.is_null(row)) { t += "NULL|"; continue; }
        if (k.type == BoltType::Int64) { t += std::to_string(static_cast<const std::int64_t*>(k.data)[row]) + "|"; continue; }
        const StringView& sv = static_cast<const StringView*>(k.data)[row];
        t.append(kernels::utf8::sv_bytes(sv, in.bytes.data()), sv.length).append("|");
    }
    return t;
}

void check(int shape, std::int64_t groups, bool sparse, std::uint64_t hint) {
    SCOPED_TRACE("shape " + std::to_string(shape) + " groups " + std::to_string(groups) + " sparse " + std::to_string(sparse));
    const Input in = make(shape, groups);
    std::vector<std::uint32_t> sel;
    for (std::uint32_t i = 0; i < k_rows; ++i) if (i % 3 != 1) sel.push_back(i);
    const std::size_t n = sparse ? sel.size() : k_rows;
    Arena arena;
    AggSpec spec{};
    spec.kind = AggKind::CountStar;
    GroupbyTypedState st{};
    ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&st, &arena, in.keys.data(), static_cast<std::uint8_t>(in.keys.size()), nullptr, 0,
                                                  &spec, 1, hint, 1u << 20));
    ASSERT_EQ(st.row_gids, nullptr);
    std::map<std::string, std::int32_t> group_of;
    std::vector<std::int64_t> count;
    for (int pass = 0; pass < 2; ++pass) {   // the second finds every group made: its gids are the first's
        std::vector<std::int32_t> gid(n + 1, -7);
        st.row_gids = gid.data();
        groupby_agg_multi_key_typed_ingest(&st, in.keys.data(), nullptr, sparse ? sel.data() : nullptr,
                                           sparse ? static_cast<std::uint32_t>(sel.size()) : 0, static_cast<std::int64_t>(k_rows));
        ASSERT_FALSE(st.oom);
        ASSERT_EQ(gid[n], -7) << "wrote past the last row";
        count.resize(st.entry_count, 0);
        for (std::size_t i = 0; i < n; ++i) {
            const std::int32_t g = gid[i];
            ASSERT_TRUE(g >= 0 && g < static_cast<std::int32_t>(st.entry_count)) << i;
            ASSERT_EQ(group_of.emplace(text_of(in, static_cast<std::int64_t>(sparse ? sel[i] : i)), g).first->second, g) << i;
            ++count[static_cast<std::size_t>(g)];
        }
    }
    EXPECT_EQ(group_of.size(), st.entry_count);
    st.row_gids = nullptr;
    GroupbyTypedState into{};   // a merge names the group each of st's groups went to
    ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&into, &arena, in.keys.data(), static_cast<std::uint8_t>(in.keys.size()), nullptr, 0,
                                                  &spec, 1, 16, 1u << 20));
    std::vector<std::int32_t> first(st.entry_count, -7), second(st.entry_count, -7);
    into.row_gids = first.data();
    ASSERT_TRUE(groupby_agg_multi_key_typed_merge(&into, &st));
    into.row_gids = second.data();
    ASSERT_TRUE(groupby_agg_multi_key_typed_merge(&into, &st));
    ASSERT_EQ(into.entry_count, st.entry_count);
    ASSERT_EQ(first, second);
    for (std::uint32_t g = 0; g < st.entry_count; ++g)
        ASSERT_EQ(into.accums[static_cast<std::uint32_t>(first[g])].a, 2 * count[g]) << g;
    std::vector<BoltColumn> out(in.keys.size());
    BoltColumn counts[1]{};
    std::uint32_t made = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed_finalize(&st, out.data(), counts, &made));
    ASSERT_EQ(made, count.size());
    for (std::uint32_t g = 0; g < made; ++g)
        ASSERT_EQ(static_cast<const std::int64_t*>(counts[0].data)[g], count[g]) << "row g of the result is group g";
}

TEST(GroupbyRowGids, EveryPathNamesTheGroupOfEachRow) {
    for (int shape = 0; shape <= 5; ++shape)
        for (std::int64_t groups : {1, 5, 60, 700, 8000})
            for (bool sparse : {false, true})
                for (std::uint64_t hint : {std::uint64_t{16}, std::uint64_t{20000}}) check(shape, groups, sparse, hint);
}

TEST(GroupedFold, EqualsAPlainLoopInRowOrder) {
    namespace gs = kernels::group_stats;
    for (std::size_t n : {0u, 1u, 15u, 16u, 17u, 5000u}) {
        std::vector<std::int32_t> gid(n);
        std::vector<double> x(n);
        for (std::size_t i = 0; i < n; ++i) { gid[i] = static_cast<std::int32_t>((i * 31) % 97); x[i] = 1e9 + static_cast<double>((i * i) % 13); }
        std::vector<gs::CorrMoments> a(97), b(97);
        for (auto& m : a) gs::corr_moments_init(&m);
        for (auto& m : b) gs::corr_moments_init(&m);
        std::int64_t next = 0;
        gs::grouped_fold(a.data(), gid.data(), static_cast<std::int64_t>(n), [&](gs::CorrMoments* c, std::int64_t i) {
            EXPECT_EQ(i, next++);
            gs::var_moments_update(c, x[static_cast<std::size_t>(i)]);
        });
        for (std::size_t i = 0; i < n; ++i) gs::var_moments_update(&b[static_cast<std::size_t>(gid[i])], x[i]);
        EXPECT_EQ(next, static_cast<std::int64_t>(n));
        EXPECT_EQ(std::memcmp(static_cast<const void*>(a.data()), b.data(), sizeof(gs::CorrMoments) * a.size()), 0);
    }
}
}  // namespace
