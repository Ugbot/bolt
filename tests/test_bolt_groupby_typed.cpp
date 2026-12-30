// Tests for bolt::groupby_agg_multi_key_typed (K-AGG-A + K-AGG-A.2).
//
// Scope: kernel-output correctness on small typed inputs.
//   - Int64 single-key + SUM
//   - Int32 multi-key + COUNT(*)
//   - Decimal128 SUM + AVG
//   - Date32 keys
//   - Composite-key (2) hash discriminates correctly
//   - K-AGG-A.2 item 1: NULL masking via BoltColumn::validity
//   - K-AGG-A.2 item 2: per-(agg, group) DISTINCT folding (Int64 + Utf8)
//   - K-AGG-A.2 item 3: Utf8 byte-lex MIN / MAX

#include "bolt/join/bolt_groupby.h"
#include "bolt/kernels/numeric_key.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace bolt;
namespace dec = bolt::kernels::decimal;

// Build an AggSpec with explicit zero-init for `distinct` and padding so
// the kernel sees deterministic input even on stack-uninitialised flags.
inline AggSpec make_spec(AggKind k, uint8_t in_col,
                         uint8_t distinct = 0) noexcept {
    AggSpec s{};
    s.kind = k; s.in_col = in_col; s.distinct = distinct;
    return s;
}

TEST(BoltGroupbyTyped, Int64SingleKeySum) {
    Arena a;
    int64_t ks[] = {1, 2, 1, 2, 1, 3};
    int64_t vs[] = {10, 20, 30, 40, 50, 60};
    BoltColumn key = BoltColumn::make_flat(ks, nullptr, 6, BoltType::Int64);
    BoltColumn val = BoltColumn::make_flat(vs, nullptr, 6, BoltType::Int64);
    AggSpec spec = make_spec(AggKind::Sum, 0);
    BoltColumn ok[1], oa[1];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, &val, 1, &spec, 1, 6,
                                            ok, oa, &ng, &a, /*hint=*/8));
    EXPECT_EQ(ng, 3u);
    int64_t* outk = static_cast<int64_t*>(ok[0].data);
    int64_t* outv = static_cast<int64_t*>(oa[0].data);
    int64_t sum_by_key[4] = {0, 0, 0, 0};
    for (uint32_t i = 0; i < ng; ++i) sum_by_key[outk[i]] = outv[i];
    EXPECT_EQ(sum_by_key[1], 90);
    EXPECT_EQ(sum_by_key[2], 60);
    EXPECT_EQ(sum_by_key[3], 60);
}

TEST(BoltGroupbyTyped, CountStarMatchesRowCount) {
    Arena a;
    int64_t ks[] = {5, 5, 5, 7, 7, 9};
    BoltColumn key = BoltColumn::make_flat(ks, nullptr, 6, BoltType::Int64);
    AggSpec spec = make_spec(AggKind::CountStar, 0);
    BoltColumn ok[1], oa[1];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, nullptr, 0, &spec, 1, 6,
                                            ok, oa, &ng, &a, /*hint=*/4));
    EXPECT_EQ(ng, 3u);
    int64_t* outk = static_cast<int64_t*>(ok[0].data);
    int64_t* outc = static_cast<int64_t*>(oa[0].data);
    int64_t cnt_by_key[10] = {0};
    for (uint32_t i = 0; i < ng; ++i) cnt_by_key[outk[i]] = outc[i];
    EXPECT_EQ(cnt_by_key[5], 3);
    EXPECT_EQ(cnt_by_key[7], 2);
    EXPECT_EQ(cnt_by_key[9], 1);
}

TEST(BoltGroupbyTyped, CompositeKeyDiscriminates) {
    Arena a;
    int32_t k0[] = {1, 1, 2, 2};
    int64_t k1[] = {10, 20, 10, 10};
    int64_t vs[] = {1, 2, 4, 8};
    BoltColumn keys[2];
    keys[0] = BoltColumn::make_flat(k0, nullptr, 4, BoltType::Int32);
    keys[1] = BoltColumn::make_flat(k1, nullptr, 4, BoltType::Int64);
    BoltColumn val = BoltColumn::make_flat(vs, nullptr, 4, BoltType::Int64);
    AggSpec spec = make_spec(AggKind::Sum, 0);
    BoltColumn ok[2], oa[1];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed(keys, 2, &val, 1, &spec, 1, 4,
                                            ok, oa, &ng, &a, /*hint=*/4));
    EXPECT_EQ(ng, 3u);
    int64_t* outv = static_cast<int64_t*>(oa[0].data);
    int64_t total = 0;
    for (uint32_t i = 0; i < ng; ++i) total += outv[i];
    EXPECT_EQ(total, 1 + 2 + 12);
}

TEST(BoltGroupbyTyped, Decimal128SumPreservesScale) {
    Arena a;
    int64_t ks[] = {1, 1, 2};
    dec::Decimal128 vs[3] = {
        dec::d128_from_i64(100),
        dec::d128_from_i64(250),
        dec::d128_from_i64(700),
    };
    BoltColumn key = BoltColumn::make_flat(ks, nullptr, 3, BoltType::Int64);
    BoltColumn val = BoltColumn::make_flat(vs, nullptr, 3, BoltType::Decimal128);
    val.decimal_scale = 2;
    AggSpec spec = make_spec(AggKind::Sum, 0);
    BoltColumn ok[1], oa[1];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, &val, 1, &spec, 1, 3,
                                            ok, oa, &ng, &a, /*hint=*/4));
    EXPECT_EQ(ng, 2u);
    EXPECT_EQ(oa[0].type, BoltType::Decimal128);
    EXPECT_EQ(oa[0].decimal_scale, 2);
    dec::Decimal128* outv = static_cast<dec::Decimal128*>(oa[0].data);
    int64_t* outk = static_cast<int64_t*>(ok[0].data);
    for (uint32_t i = 0; i < ng; ++i) {
        if (outk[i] == 1) EXPECT_EQ(dec::d128_cmp(outv[i], dec::d128_from_i64(350)), 0);
        if (outk[i] == 2) EXPECT_EQ(dec::d128_cmp(outv[i], dec::d128_from_i64(700)), 0);
    }
}

TEST(BoltGroupbyTyped, Date32KeysGroup) {
    Arena a;
    int32_t ks[] = {18000, 18001, 18000, 18001, 18000};
    int64_t vs[] = {1, 2, 4, 8, 16};
    BoltColumn key = BoltColumn::make_flat(ks, nullptr, 5, BoltType::Date32);
    BoltColumn val = BoltColumn::make_flat(vs, nullptr, 5, BoltType::Int64);
    AggSpec spec = make_spec(AggKind::Sum, 0);
    BoltColumn ok[1], oa[1];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, &val, 1, &spec, 1, 5,
                                            ok, oa, &ng, &a, /*hint=*/4));
    EXPECT_EQ(ng, 2u);
    EXPECT_EQ(ok[0].type, BoltType::Date32);
    int32_t* outk = static_cast<int32_t*>(ok[0].data);
    int64_t* outv = static_cast<int64_t*>(oa[0].data);
    for (uint32_t i = 0; i < ng; ++i) {
        if (outk[i] == 18000) EXPECT_EQ(outv[i], 1 + 4 + 16);
        if (outk[i] == 18001) EXPECT_EQ(outv[i], 2 + 8);
    }
}

TEST(BoltGroupbyTyped, MinMaxInt64) {
    Arena a;
    int64_t ks[] = {1, 1, 1, 2, 2};
    int64_t vs[] = {30, 10, 20, 5, 50};
    BoltColumn key = BoltColumn::make_flat(ks, nullptr, 5, BoltType::Int64);
    BoltColumn val = BoltColumn::make_flat(vs, nullptr, 5, BoltType::Int64);
    AggSpec specs[2];
    specs[0] = make_spec(AggKind::Min, 0);
    specs[1] = make_spec(AggKind::Max, 0);
    BoltColumn ok[1], oa[2];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, &val, 1, specs, 2, 5,
                                            ok, oa, &ng, &a, /*hint=*/4));
    EXPECT_EQ(ng, 2u);
    int64_t* outk = static_cast<int64_t*>(ok[0].data);
    int64_t* mins = static_cast<int64_t*>(oa[0].data);
    int64_t* maxs = static_cast<int64_t*>(oa[1].data);
    for (uint32_t i = 0; i < ng; ++i) {
        if (outk[i] == 1) { EXPECT_EQ(mins[i], 10); EXPECT_EQ(maxs[i], 30); }
        if (outk[i] == 2) { EXPECT_EQ(mins[i], 5);  EXPECT_EQ(maxs[i], 50); }
    }
}

// G2CHK-1506: a caller that does not own the state's arena gets every output
// buffer from its own.
TEST(BoltGroupbyTyped, FinalizeAllocatesFromTheCallersArena) {
    Arena owner, caller;
    int64_t ks[] = {1, 1, 2, 2};
    int64_t vs[] = {30, 10, 5, 7};
    BoltColumn key = BoltColumn::make_flat(ks, nullptr, 4, BoltType::Int64);
    BoltColumn val = BoltColumn::make_flat(vs, nullptr, 4, BoltType::Int64);
    const AggSpec spec = make_spec(AggKind::Sum, 0);
    GroupbyTypedState st{};
    ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&st, &owner, &key, 1, &val, 1, &spec, 1, 8));
    groupby_agg_multi_key_typed_ingest(&st, &key, &val, nullptr, 0, 4);
    const size_t used = owner.total_allocated();
    BoltColumn ok[1], oa[1];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed_finalize(&st, ok, oa, &ng, &caller));
    ASSERT_EQ(ng, 2u);
    EXPECT_EQ(owner.total_allocated(), used);
    EXPECT_TRUE(caller.contains_backing(ok[0].data, ng * sizeof(int64_t)));
    EXPECT_TRUE(caller.contains_backing(oa[0].data, ng * sizeof(int64_t)));
    const auto* sums = static_cast<const int64_t*>(oa[0].data);
    EXPECT_EQ(sums[0] + sums[1], 52);
}

// --- K-AGG-A.2 item 1: NULL masking via BoltColumn::validity ---
//
// Build a 6-row column with rows 1 and 4 NULL. Bits set: 0,2,3,5 → byte 0b00101101
// SUM should skip the NULL rows, COUNT should skip them, COUNT(*) counts every row.
TEST(BoltGroupbyTyped, NullMaskingSkipsNullsForSumCount) {
    Arena a;
    int64_t ks[] = {1, 1, 1, 2, 2, 2};
    int64_t vs[] = {10, 999, 20, 30, 999, 40};   // 999 are "null" payloads
    // Validity: bit i = 1 iff row i is non-NULL. Rows 1,4 are NULL.
    uint8_t validity[1] = {0b00101101};   // bits 0,2,3,5 set
    BoltColumn key = BoltColumn::make_flat(ks, nullptr, 6, BoltType::Int64);
    BoltColumn val = BoltColumn::make_flat(vs, validity, 6, BoltType::Int64);
    AggSpec specs[3];
    specs[0] = make_spec(AggKind::Sum, 0);
    specs[1] = make_spec(AggKind::Count, 0);
    specs[2] = make_spec(AggKind::CountStar, 0);
    BoltColumn ok[1], oa[3];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, &val, 1, specs, 3, 6,
                                            ok, oa, &ng, &a, /*hint=*/4));
    EXPECT_EQ(ng, 2u);
    int64_t* outk = static_cast<int64_t*>(ok[0].data);
    int64_t* sums = static_cast<int64_t*>(oa[0].data);
    int64_t* cnts = static_cast<int64_t*>(oa[1].data);
    int64_t* css  = static_cast<int64_t*>(oa[2].data);
    for (uint32_t i = 0; i < ng; ++i) {
        if (outk[i] == 1) {
            EXPECT_EQ(sums[i], 30);   // 10 + 20 (skip null at row 1)
            EXPECT_EQ(cnts[i], 2);
            EXPECT_EQ(css[i],  3);
        }
        if (outk[i] == 2) {
            EXPECT_EQ(sums[i], 70);   // 30 + 40 (skip null at row 4)
            EXPECT_EQ(cnts[i], 2);
            EXPECT_EQ(css[i],  3);
        }
    }
}

// MIN / MAX with NULLs: must NOT mutate the slot identity when valid==false.
// If item 1 is broken, MIN would see the poison 999 and pick it.
TEST(BoltGroupbyTyped, NullMaskingSkipsNullsForMinMax) {
    Arena a;
    int64_t ks[] = {1, 1, 1};
    int64_t vs[] = {100, -999, 50};   // -999 is "null" payload
    uint8_t validity[1] = {0b00000101};   // bits 0,2 set (row 1 is NULL)
    BoltColumn key = BoltColumn::make_flat(ks, nullptr, 3, BoltType::Int64);
    BoltColumn val = BoltColumn::make_flat(vs, validity, 3, BoltType::Int64);
    AggSpec specs[2];
    specs[0] = make_spec(AggKind::Min, 0);
    specs[1] = make_spec(AggKind::Max, 0);
    BoltColumn ok[1], oa[2];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, &val, 1, specs, 2, 3,
                                            ok, oa, &ng, &a, /*hint=*/4));
    EXPECT_EQ(ng, 1u);
    int64_t* mn = static_cast<int64_t*>(oa[0].data);
    int64_t* mx = static_cast<int64_t*>(oa[1].data);
    EXPECT_EQ(mn[0], 50);    // NOT -999
    EXPECT_EQ(mx[0], 100);
}

// --- K-AGG-A.2 item 2: DISTINCT folding ---
//
// Two groups, with duplicate values within each group. SUM(DISTINCT)
// must fold duplicates per group; COUNT(DISTINCT) must count uniques.
TEST(BoltGroupbyTyped, DistinctInt64SumAndCount) {
    Arena a;
    int64_t ks[] = {1, 1, 1, 1, 2, 2, 2};
    int64_t vs[] = {10, 20, 10, 30, 5, 5, 7};
    BoltColumn key = BoltColumn::make_flat(ks, nullptr, 7, BoltType::Int64);
    BoltColumn val = BoltColumn::make_flat(vs, nullptr, 7, BoltType::Int64);
    AggSpec specs[2];
    specs[0] = make_spec(AggKind::Sum,   0, /*distinct=*/1);
    specs[1] = make_spec(AggKind::Count, 0, /*distinct=*/1);
    BoltColumn ok[1], oa[2];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, &val, 1, specs, 2, 7,
                                            ok, oa, &ng, &a, /*hint=*/4));
    EXPECT_EQ(ng, 2u);
    int64_t* outk = static_cast<int64_t*>(ok[0].data);
    int64_t* sums = static_cast<int64_t*>(oa[0].data);
    int64_t* cnts = static_cast<int64_t*>(oa[1].data);
    for (uint32_t i = 0; i < ng; ++i) {
        if (outk[i] == 1) { EXPECT_EQ(sums[i], 60); EXPECT_EQ(cnts[i], 3); }
        if (outk[i] == 2) { EXPECT_EQ(sums[i], 12); EXPECT_EQ(cnts[i], 2); }
    }
}

// --- K-AGG-A.2 item 3: Utf8 byte-lex MIN/MAX ---
//
// Three group-1 strings with the same length+prefix would have collided
// under the legacy Int64-cmp path. Verify the byte-lex compare picks the
// correct min/max.
static StringView sv_inline(const char* s, uint32_t len) noexcept {
    StringView v{};
    v.length = len;
    // 4-byte prefix copied first; tail in inline_data (max 8 bytes).
    // length ≤ 12 so the whole content fits inline.
    assert(len <= 12u);
    std::memcpy(v.prefix, s, len < 4u ? len : 4u);
    if (len > 4u) {
        std::memcpy(v.inline_data, s + 4, len - 4u);
    }
    return v;
}

TEST(BoltGroupbyTyped, Utf8ByteLexMinMax) {
    Arena a;
    int64_t ks[] = {1, 1, 1, 2, 2};
    StringView vs[5] = {
        sv_inline("banana", 6),
        sv_inline("apple",  5),
        sv_inline("cherry", 6),
        sv_inline("kiwi",   4),
        sv_inline("grape",  5),
    };
    BoltColumn key = BoltColumn::make_flat(ks, nullptr, 5, BoltType::Int64);
    BoltColumn val = BoltColumn::make_flat(vs, nullptr, 5, BoltType::Utf8);
    AggSpec specs[2];
    specs[0] = make_spec(AggKind::Min, 0);
    specs[1] = make_spec(AggKind::Max, 0);
    BoltColumn ok[1], oa[2];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, &val, 1, specs, 2, 5,
                                            ok, oa, &ng, &a, /*hint=*/4));
    EXPECT_EQ(ng, 2u);
    EXPECT_EQ(oa[0].type, BoltType::Utf8);
    EXPECT_EQ(oa[1].type, BoltType::Utf8);
    int64_t* outk = static_cast<int64_t*>(ok[0].data);
    StringView* mn = static_cast<StringView*>(oa[0].data);
    StringView* mx = static_cast<StringView*>(oa[1].data);
    auto sv_eq = [](const StringView& a, const char* s, uint32_t n) {
        if (a.length != n) return false;
        const uint32_t hp = (n < 4u) ? n : 4u;
        if (std::memcmp(a.prefix, s, hp) != 0) return false;
        if (n > 4u && std::memcmp(a.inline_data, s + 4, n - 4u) != 0) return false;
        return true;
    };
    for (uint32_t i = 0; i < ng; ++i) {
        if (outk[i] == 1) {
            EXPECT_TRUE(sv_eq(mn[i], "apple",  5));
            EXPECT_TRUE(sv_eq(mx[i], "cherry", 6));
        }
        if (outk[i] == 2) {
            EXPECT_TRUE(sv_eq(mn[i], "grape", 5));
            EXPECT_TRUE(sv_eq(mx[i], "kiwi",  4));
        }
    }
}

// DISTINCT folding for Utf8 inline strings — exercises distinct_cells16.
TEST(BoltGroupbyTyped, Utf8DistinctCount) {
    Arena a;
    int64_t ks[] = {1, 1, 1, 1, 2};
    StringView vs[5] = {
        sv_inline("alpha", 5),
        sv_inline("beta",  4),
        sv_inline("alpha", 5),   // dup
        sv_inline("gamma", 5),
        sv_inline("delta", 5),
    };
    BoltColumn key = BoltColumn::make_flat(ks, nullptr, 5, BoltType::Int64);
    BoltColumn val = BoltColumn::make_flat(vs, nullptr, 5, BoltType::Utf8);
    AggSpec spec = make_spec(AggKind::Count, 0, /*distinct=*/1);
    BoltColumn ok[1], oa[1];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, &val, 1, &spec, 1, 5,
                                            ok, oa, &ng, &a, /*hint=*/4));
    EXPECT_EQ(ng, 2u);
    int64_t* outk = static_cast<int64_t*>(ok[0].data);
    int64_t* cnts = static_cast<int64_t*>(oa[0].data);
    for (uint32_t i = 0; i < ng; ++i) {
        if (outk[i] == 1) EXPECT_EQ(cnts[i], 3);   // alpha, beta, gamma
        if (outk[i] == 2) EXPECT_EQ(cnts[i], 1);
    }
}

// ---------------------------------------------------------------------------
// K-AGG-A.3 - cross-morsel begin/ingest/finalize + selection-vector ingest.
// ---------------------------------------------------------------------------
namespace xmorsel_anon {
using namespace bolt;
}

TEST(BoltGroupbyTypedXMorsel, ThreeMorselsSameAsOneShot) {
    int64_t ks_all[] = {1, 2, 1, 2, 1, 3, 3, 2, 1, 4};
    int64_t vs_all[] = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
    constexpr int64_t N = 10;
    bolt::Arena a_one;
    uint32_t ng_one = 0;
    bolt::BoltColumn ok_one[1], oa_one[1];
    {
        bolt::BoltColumn key = bolt::BoltColumn::make_flat(ks_all, nullptr, N, bolt::BoltType::Int64);
        bolt::BoltColumn val = bolt::BoltColumn::make_flat(vs_all, nullptr, N, bolt::BoltType::Int64);
        bolt::AggSpec spec{}; spec.kind = bolt::AggKind::Sum; spec.in_col = 0; spec.distinct = 0;
        ASSERT_TRUE(bolt::groupby_agg_multi_key_typed(&key, 1, &val, 1, &spec, 1, N,
                                                ok_one, oa_one, &ng_one, &a_one, 8));
    }
    bolt::Arena a;
    bolt::GroupbyTypedState st{};
    bolt::BoltColumn key_desc = bolt::BoltColumn::make_flat(ks_all, nullptr, 0, bolt::BoltType::Int64);
    bolt::BoltColumn val_desc = bolt::BoltColumn::make_flat(vs_all, nullptr, 0, bolt::BoltType::Int64);
    bolt::AggSpec spec{}; spec.kind = bolt::AggKind::Sum; spec.in_col = 0; spec.distinct = 0;
    ASSERT_TRUE(bolt::groupby_agg_multi_key_typed_begin(
        &st, &a, &key_desc, 1, &val_desc, 1, &spec, 1, 8));
    const int64_t splits[3] = {4, 3, 3};
    int64_t off = 0;
    for (int s = 0; s < 3; ++s) {
        bolt::BoltColumn k = bolt::BoltColumn::make_flat(ks_all + off, nullptr, splits[s], bolt::BoltType::Int64);
        bolt::BoltColumn v = bolt::BoltColumn::make_flat(vs_all + off, nullptr, splits[s], bolt::BoltType::Int64);
        bolt::groupby_agg_multi_key_typed_ingest(&st, &k, &v, nullptr, 0, splits[s]);
        ASSERT_FALSE(st.oom);
        off += splits[s];
    }
    bolt::BoltColumn ok[1], oa[1];
    uint32_t ng = 0;
    ASSERT_TRUE(bolt::groupby_agg_multi_key_typed_finalize(&st, ok, oa, &ng));
    EXPECT_EQ(ng, ng_one);
    int64_t* k_one = static_cast<int64_t*>(ok_one[0].data);
    int64_t* s_one = static_cast<int64_t*>(oa_one[0].data);
    int64_t* k_x   = static_cast<int64_t*>(ok[0].data);
    int64_t* s_x   = static_cast<int64_t*>(oa[0].data);
    int64_t sum_one[8] = {0}, sum_x[8] = {0};
    for (uint32_t i = 0; i < ng_one; ++i) sum_one[k_one[i]] = s_one[i];
    for (uint32_t i = 0; i < ng;     ++i) sum_x[k_x[i]]     = s_x[i];
    for (int i = 0; i < 8; ++i) EXPECT_EQ(sum_one[i], sum_x[i]) << "k=" << i;
}

TEST(BoltGroupbyTypedXMorsel, SelectionVectorIngestSumsOnlySelected) {
    int64_t ks[] = {1, 2, 1, 2, 1, 2, 1, 2};
    int64_t vs[] = {10, 20, 30, 40, 50, 60, 70, 80};
    uint32_t sel[] = {1, 3, 5, 7};
    bolt::Arena a;
    bolt::BoltColumn key_desc = bolt::BoltColumn::make_flat(ks, nullptr, 0, bolt::BoltType::Int64);
    bolt::BoltColumn val_desc = bolt::BoltColumn::make_flat(vs, nullptr, 0, bolt::BoltType::Int64);
    bolt::AggSpec spec{}; spec.kind = bolt::AggKind::Sum; spec.in_col = 0; spec.distinct = 0;
    bolt::GroupbyTypedState st{};
    ASSERT_TRUE(bolt::groupby_agg_multi_key_typed_begin(
        &st, &a, &key_desc, 1, &val_desc, 1, &spec, 1, 4));
    bolt::BoltColumn k = bolt::BoltColumn::make_flat(ks, nullptr, 8, bolt::BoltType::Int64);
    bolt::BoltColumn v = bolt::BoltColumn::make_flat(vs, nullptr, 8, bolt::BoltType::Int64);
    bolt::groupby_agg_multi_key_typed_ingest(&st, &k, &v, sel, 4, 8);
    ASSERT_FALSE(st.oom);
    bolt::BoltColumn ok[1], oa[1];
    uint32_t ng = 0;
    ASSERT_TRUE(bolt::groupby_agg_multi_key_typed_finalize(&st, ok, oa, &ng));
    EXPECT_EQ(ng, 1u);
    EXPECT_EQ(static_cast<int64_t*>(ok[0].data)[0], 2);
    EXPECT_EQ(static_cast<int64_t*>(oa[0].data)[0], 200);
}

TEST(BoltGroupbyTypedXMorsel, MixedDenseAndSparseMorselsMergeCorrectly) {
    bolt::Arena a;
    bolt::BoltColumn key_desc = bolt::BoltColumn::make_flat(static_cast<int64_t*>(nullptr), nullptr, 0, bolt::BoltType::Int64);
    bolt::BoltColumn val_desc = bolt::BoltColumn::make_flat(static_cast<int64_t*>(nullptr), nullptr, 0, bolt::BoltType::Int64);
    bolt::AggSpec spec{}; spec.kind = bolt::AggKind::Sum; spec.in_col = 0; spec.distinct = 0;
    bolt::GroupbyTypedState st{};
    ASSERT_TRUE(bolt::groupby_agg_multi_key_typed_begin(
        &st, &a, &key_desc, 1, &val_desc, 1, &spec, 1, 4));
    int64_t ks1[] = {1, 2, 1};
    int64_t vs1[] = {10, 20, 30};
    bolt::BoltColumn k1 = bolt::BoltColumn::make_flat(ks1, nullptr, 3, bolt::BoltType::Int64);
    bolt::BoltColumn v1 = bolt::BoltColumn::make_flat(vs1, nullptr, 3, bolt::BoltType::Int64);
    bolt::groupby_agg_multi_key_typed_ingest(&st, &k1, &v1, nullptr, 0, 3);
    int64_t ks2[] = {2, 99, 2};
    int64_t vs2[] = {7, 0, 7};
    uint32_t sel2[] = {0, 2};
    bolt::BoltColumn k2 = bolt::BoltColumn::make_flat(ks2, nullptr, 3, bolt::BoltType::Int64);
    bolt::BoltColumn v2 = bolt::BoltColumn::make_flat(vs2, nullptr, 3, bolt::BoltType::Int64);
    bolt::groupby_agg_multi_key_typed_ingest(&st, &k2, &v2, sel2, 2, 3);
    ASSERT_FALSE(st.oom);
    bolt::BoltColumn ok[1], oa[1];
    uint32_t ng = 0;
    ASSERT_TRUE(bolt::groupby_agg_multi_key_typed_finalize(&st, ok, oa, &ng));
    EXPECT_EQ(ng, 2u);
    int64_t sums[3] = {0, 0, 0};
    int64_t* okp = static_cast<int64_t*>(ok[0].data);
    int64_t* oap = static_cast<int64_t*>(oa[0].data);
    for (uint32_t i = 0; i < ng; ++i) sums[okp[i]] = oap[i];
    EXPECT_EQ(sums[1], 40);
    EXPECT_EQ(sums[2], 34);
}

TEST(BoltGroupbyTypedXMorsel, AvgAccumulatesDenominatorAcrossMorsels) {
    bolt::Arena a;
    bolt::BoltColumn key_desc = bolt::BoltColumn::make_flat(static_cast<int64_t*>(nullptr), nullptr, 0, bolt::BoltType::Int64);
    bolt::BoltColumn val_desc = bolt::BoltColumn::make_flat(static_cast<int64_t*>(nullptr), nullptr, 0, bolt::BoltType::Int64);
    bolt::AggSpec spec{}; spec.kind = bolt::AggKind::Avg; spec.in_col = 0; spec.distinct = 0;
    bolt::GroupbyTypedState st{};
    ASSERT_TRUE(bolt::groupby_agg_multi_key_typed_begin(
        &st, &a, &key_desc, 1, &val_desc, 1, &spec, 1, 4));
    int64_t ks[] = {1, 1};
    int64_t v1[] = {2, 4};
    int64_t v2[] = {6, 8};
    bolt::BoltColumn k = bolt::BoltColumn::make_flat(ks, nullptr, 2, bolt::BoltType::Int64);
    bolt::BoltColumn V1 = bolt::BoltColumn::make_flat(v1, nullptr, 2, bolt::BoltType::Int64);
    bolt::BoltColumn V2 = bolt::BoltColumn::make_flat(v2, nullptr, 2, bolt::BoltType::Int64);
    bolt::groupby_agg_multi_key_typed_ingest(&st, &k, &V1, nullptr, 0, 2);
    bolt::groupby_agg_multi_key_typed_ingest(&st, &k, &V2, nullptr, 0, 2);
    bolt::BoltColumn ok[1], oa[1];
    uint32_t ng = 0;
    ASSERT_TRUE(bolt::groupby_agg_multi_key_typed_finalize(&st, ok, oa, &ng));
    EXPECT_EQ(ng, 1u);
    EXPECT_DOUBLE_EQ(static_cast<double*>(oa[0].data)[0], 5.0);
}

// An integer AVG rounds its exact sum once: 3 x (2^53+1) / 3 is 2^53 (ties to even), not 2^53+2.
TEST(BoltGroupbyTyped, IntAvgRoundsOnceInBothKernels) {
    constexpr int64_t v = (int64_t{1} << 53) + 1;
    int64_t ks[] = {1, 1, 1, 2, 2, 2}, vs[] = {v, v, v, -v, -v, -v};
    const BoltColumn key = BoltColumn::make_flat(ks, nullptr, 6, BoltType::Int64);
    const BoltColumn val = BoltColumn::make_flat(vs, nullptr, 6, BoltType::Int64);
    AggSpec spec = make_spec(AggKind::Avg, 0);
    for (const bool one_shot : {true, false}) {
        Arena a;
        BoltColumn ok[1], oa[1];
        uint32_t ng = 0;
        if (one_shot) {
            ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, &val, 1, &spec, 1, 6, ok, oa, &ng, &a, 4));
        } else {
            GroupbyTypedState st{};
            ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&st, &a, &key, 1, &val, 1, &spec, 1, 4));
            groupby_agg_multi_key_typed_ingest(&st, &key, &val, nullptr, 0, 6);
            ASSERT_TRUE(groupby_agg_multi_key_typed_finalize(&st, ok, oa, &ng));
        }
        ASSERT_EQ(ng, 2u);
        for (uint32_t r = 0; r < ng; ++r)
            EXPECT_EQ(static_cast<double*>(oa[0].data)[r],
                      static_cast<int64_t*>(ok[0].data)[r] == 1 ? 9007199254740992.0 : -9007199254740992.0) << one_shot;
    }
}

// --- K-AGG-A.4-PREREQ: Utf8 agg_identity must encode a valid inline StringView.
//
// Before the fix `agg_identity(Min, Utf8)` returned {INT64_MAX, 0}, aliased as
// a StringView with length = (INT64_MAX & 0xFFFFFFFF) = 0xFFFFFFFF — far above
// the 12-byte inline cap. The very first `apply()` against that identity
// asserted in `cur.length <= 12u`. In release builds NDEBUG hid the bug, but
// the StringView was still malformed. This test asserts the encoded identity
// is a well-formed inline StringView regardless of NDEBUG.
TEST(BoltGroupbyTyped, Utf8AggIdentityIsValidInlineStringView) {
    const GbCell16 id_min =
        gb_detail::agg_identity(AggKind::Min, BoltType::Utf8);
    const GbCell16 id_max =
        gb_detail::agg_identity(AggKind::Max, BoltType::Utf8);
    StringView sv_min{}, sv_max{};
    std::memcpy(&sv_min, &id_min, sizeof(sv_min));
    std::memcpy(&sv_max, &id_max, sizeof(sv_max));
    // Inline invariant: length must be ≤ 12.
    EXPECT_LE(sv_min.length, 12u);
    EXPECT_LE(sv_max.length, 12u);
    // MIN identity must be byte-lex-greater than any real ASCII string (a 12-
    // byte all-0xFF inline view is the byte-lex max among inline StringViews
    // built from ASCII input).
    EXPECT_EQ(sv_min.length, 12u);
    for (int i = 0; i < 4; ++i) EXPECT_EQ(static_cast<unsigned char>(sv_min.prefix[i]), 0xFFu);
    for (int i = 0; i < 8; ++i) EXPECT_EQ(static_cast<unsigned char>(sv_min.inline_data[i]), 0xFFu);
    // MAX identity must be byte-lex-less than any real string — empty works.
    EXPECT_EQ(sv_max.length, 0u);
    // Round-trip through apply(): the identity must not assert and must be
    // replaced by any real value on the very first application.
    GbCell16 slot = id_min;
    StringView v = sv_inline("apple", 5);
    GbCell16 vc{};
    std::memcpy(&vc, &v, sizeof(v));
    bool wrapped = false;
    gb_detail::apply(AggKind::Min, BoltType::Utf8, &slot, vc, /*valid=*/true, &wrapped);
    StringView out{};
    std::memcpy(&out, &slot, sizeof(out));
    EXPECT_EQ(out.length, 5u);
    EXPECT_EQ(std::memcmp(out.prefix, "appl", 4), 0);
    EXPECT_EQ(out.inline_data[0], 'e');
}

// ---------------------------------------------------------------------------
// Float64 aggregation. Before the fix, SUM/AVG/MIN/MAX over a Float64 payload
// accumulated the IEEE-754 bit pattern as int64 (apply()/finalize had no float
// arm) → garbage (~-1.5e17). These pin the corrected double-arithmetic path.
// ---------------------------------------------------------------------------
TEST(BoltGroupbyTyped, Float64SumAvgMinMax) {
    Arena a;
    int64_t ks[] = {1, 1, 1, 2, 2};
    double  vs[] = {1.5, 2.5, 3.0, 10.25, 100.75};   // g1: {1.5,2.5,3.0} g2:{10.25,100.75}
    BoltColumn key = BoltColumn::make_flat(ks, nullptr, 5, BoltType::Int64);
    BoltColumn val = BoltColumn::make_flat(vs, nullptr, 5, BoltType::Float64);
    AggSpec specs[4];
    specs[0] = make_spec(AggKind::Sum, 0);
    specs[1] = make_spec(AggKind::Avg, 0);
    specs[2] = make_spec(AggKind::Min, 0);
    specs[3] = make_spec(AggKind::Max, 0);
    BoltColumn ok[1], oa[4];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, &val, 1, specs, 4, 5,
                                            ok, oa, &ng, &a, /*hint=*/4));
    EXPECT_EQ(ng, 2u);
    // SUM/MIN/MAX preserve Float64; AVG is Float64.
    for (int j = 0; j < 4; ++j) EXPECT_EQ(oa[j].type, BoltType::Float64);
    int64_t* outk = static_cast<int64_t*>(ok[0].data);
    double*  sums = static_cast<double*>(oa[0].data);
    double*  avgs = static_cast<double*>(oa[1].data);
    double*  mins = static_cast<double*>(oa[2].data);
    double*  maxs = static_cast<double*>(oa[3].data);
    for (uint32_t i = 0; i < ng; ++i) {
        if (outk[i] == 1) {
            EXPECT_DOUBLE_EQ(sums[i], 7.0);
            EXPECT_DOUBLE_EQ(avgs[i], 7.0 / 3.0);
            EXPECT_DOUBLE_EQ(mins[i], 1.5);
            EXPECT_DOUBLE_EQ(maxs[i], 3.0);
        }
        if (outk[i] == 2) {
            EXPECT_DOUBLE_EQ(sums[i], 111.0);
            EXPECT_DOUBLE_EQ(avgs[i], 55.5);
            EXPECT_DOUBLE_EQ(mins[i], 10.25);
            EXPECT_DOUBLE_EQ(maxs[i], 100.75);
        }
    }
}

// Negative floats: MIN/MAX must use IEEE compare, not int64 bit compare (a
// negative double's sign bit makes it the int64-largest pattern).
TEST(BoltGroupbyTyped, Float64NegativesMinMax) {
    Arena a;
    int64_t ks[] = {1, 1, 1};
    double  vs[] = {-2.0, -10.0, 5.0};
    BoltColumn key = BoltColumn::make_flat(ks, nullptr, 3, BoltType::Int64);
    BoltColumn val = BoltColumn::make_flat(vs, nullptr, 3, BoltType::Float64);
    AggSpec specs[2] = { make_spec(AggKind::Min, 0), make_spec(AggKind::Max, 0) };
    BoltColumn ok[1], oa[2];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, &val, 1, specs, 2, 3,
                                            ok, oa, &ng, &a, /*hint=*/4));
    EXPECT_EQ(ng, 1u);
    EXPECT_DOUBLE_EQ(static_cast<double*>(oa[0].data)[0], -10.0);
    EXPECT_DOUBLE_EQ(static_cast<double*>(oa[1].data)[0], 5.0);
}

// Large-N single-group SUM/AVG exercises the two-pass columnar path (gid
// materialisation + gb_p2_generic → apply) rather than the per-row fallback.
TEST(BoltGroupbyTyped, Float64LargeNTwoPassSum) {
    Arena a;
    constexpr int64_t N = 4096;
    int64_t* ks = a.allocate_array<int64_t>(N);
    double*  vs = a.allocate_array<double>(N);
    ASSERT_NE(ks, nullptr);
    ASSERT_NE(vs, nullptr);
    double expect = 0.0;
    for (int64_t i = 0; i < N; ++i) { ks[i] = 1; vs[i] = 0.25 * static_cast<double>(i); expect += vs[i]; }
    BoltColumn key = BoltColumn::make_flat(ks, nullptr, N, BoltType::Int64);
    BoltColumn val = BoltColumn::make_flat(vs, nullptr, N, BoltType::Float64);
    AggSpec specs[2] = { make_spec(AggKind::Sum, 0), make_spec(AggKind::Avg, 0) };
    BoltColumn ok[1], oa[2];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, &val, 1, specs, 2, N,
                                            ok, oa, &ng, &a, /*hint=*/4));
    EXPECT_EQ(ng, 1u);
    EXPECT_DOUBLE_EQ(static_cast<double*>(oa[0].data)[0], expect);
    EXPECT_DOUBLE_EQ(static_cast<double*>(oa[1].data)[0], expect / static_cast<double>(N));
}

// Cross-morsel partial merge over Float64 — exercises gb_merge_combine's
// apply() add arm on float partial cells.
TEST(BoltGroupbyTypedXMorsel, Float64TwoMorselsSumMerge) {
    bolt::Arena a;
    bolt::BoltColumn key_desc = bolt::BoltColumn::make_flat(static_cast<int64_t*>(nullptr), nullptr, 0, bolt::BoltType::Int64);
    bolt::BoltColumn val_desc = bolt::BoltColumn::make_flat(static_cast<double*>(nullptr), nullptr, 0, bolt::BoltType::Float64);
    bolt::AggSpec spec{}; spec.kind = bolt::AggKind::Sum; spec.in_col = 0; spec.distinct = 0;
    bolt::GroupbyTypedState st{};
    ASSERT_TRUE(bolt::groupby_agg_multi_key_typed_begin(
        &st, &a, &key_desc, 1, &val_desc, 1, &spec, 1, 4));
    int64_t ks1[] = {1, 2};
    double  v1[]  = {1.5, 10.0};
    int64_t ks2[] = {1, 2};
    double  v2[]  = {2.5, 20.0};
    bolt::BoltColumn k1 = bolt::BoltColumn::make_flat(ks1, nullptr, 2, bolt::BoltType::Int64);
    bolt::BoltColumn V1 = bolt::BoltColumn::make_flat(v1, nullptr, 2, bolt::BoltType::Float64);
    bolt::BoltColumn k2 = bolt::BoltColumn::make_flat(ks2, nullptr, 2, bolt::BoltType::Int64);
    bolt::BoltColumn V2 = bolt::BoltColumn::make_flat(v2, nullptr, 2, bolt::BoltType::Float64);
    bolt::groupby_agg_multi_key_typed_ingest(&st, &k1, &V1, nullptr, 0, 2);
    bolt::groupby_agg_multi_key_typed_ingest(&st, &k2, &V2, nullptr, 0, 2);
    ASSERT_FALSE(st.oom);
    bolt::BoltColumn ok[1], oa[1];
    uint32_t ng = 0;
    ASSERT_TRUE(bolt::groupby_agg_multi_key_typed_finalize(&st, ok, oa, &ng));
    EXPECT_EQ(ng, 2u);
    int64_t* okp = static_cast<int64_t*>(ok[0].data);
    double*  oap = static_cast<double*>(oa[0].data);
    for (uint32_t i = 0; i < ng; ++i) {
        if (okp[i] == 1) EXPECT_DOUBLE_EQ(oap[i], 4.0);
        if (okp[i] == 2) EXPECT_DOUBLE_EQ(oap[i], 30.0);
    }
}

// ---------------------------------------------------------------------------
// K-AGG-B: spilled (>12-byte) Utf8 GROUP BY keys through the ONE-SHOT
// groupby_agg_multi_key_typed. Grouping/hash/equality already resolve
// spilled keys by content, but the one-shot emit path must ALSO hand the
// output key column a str_overflow_base that owns the spilled bytes — the
// stored StringView's ref.offset is meaningless without a base, and a
// nullptr base dereferenced as `base + offset` is the exact base-anchor
// crash class (G2FEAT-283/295/307). These tests fail by construction
// against the pre-fix kernel (out_keys[k].str_overflow_base == nullptr).
// ---------------------------------------------------------------------------

// Build a spilled StringView (length > 12) referencing `base + off`.
static StringView sv_spilled(const char* base, uint32_t off, uint32_t len) {
    StringView v{};
    v.length = len;
    std::memcpy(v.prefix, base + off, 4);
    v.ref.buf_idx = 0;
    v.ref.offset  = off;
    return v;
}

// Build an inline StringView (length <= 12): prefix[0..4) + inline_data[0..8).
static StringView sv_inl(const char* s, uint32_t len) {
    StringView v{};
    v.length = len;
    const uint32_t p = (len < 4u) ? len : 4u;
    if (p > 0) std::memcpy(v.prefix, s, p);
    if (len > 4u) std::memcpy(v.inline_data, s + 4, len - 4u);
    return v;
}

// Resolve one output group key's content bytes as a std::string, via the
// output column's own str_overflow_base (inline views ignore the base).
static std::string resolve_key(const BoltColumn& col, uint32_t row) {
    StringView sv;
    std::memcpy(&sv, &static_cast<const StringView*>(col.data)[row], 16);
    const char* b = static_cast<const char*>(col.str_overflow_base);
    const char* p = bolt::kernels::utf8::sv_bytes(sv, b);
    return std::string(p, sv.length);
}

// Shared body: run the one-shot grouper over a Utf8 key column mixing two
// spilled keys and one inline key (with duplicates) and verify grouping,
// per-group SUM/COUNT, and — the K-AGG-B fix — that the output key column
// owns its spilled bytes and every group key resolves to the right string.
static void check_spilled_utf8_key_grouping(const BoltColumn& key_col,
                                            const int64_t* vals, int64_t n) {
    Arena a;
    BoltColumn val = BoltColumn::make_flat(const_cast<int64_t*>(vals), nullptr,
                                           n, BoltType::Int64);
    AggSpec specs[2] = {make_spec(AggKind::Sum, 0),
                        make_spec(AggKind::CountStar, 0)};
    BoltColumn ok[1], oa[2];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed(&key_col, 1, &val, 1, specs, 2, n,
                                            ok, oa, &ng, &a, /*hint=*/8));
    EXPECT_EQ(ng, 3u);
    EXPECT_EQ(ok[0].type, BoltType::Utf8);

    // Per-group aggregates verified WITHOUT touching the spilled base, so
    // this part passes both pre- and post-fix (grouping was already correct).
    const int64_t* sums = static_cast<const int64_t*>(oa[0].data);
    const int64_t* cnts = static_cast<const int64_t*>(oa[1].data);
    // Expected (sum,count) multiset: A=(40,2) B=(20,1) C=(15,3).
    int seen_A = 0, seen_B = 0, seen_C = 0;
    for (uint32_t i = 0; i < ng; ++i) {
        if (sums[i] == 40 && cnts[i] == 2) ++seen_A;
        else if (sums[i] == 20 && cnts[i] == 1) ++seen_B;
        else if (sums[i] == 15 && cnts[i] == 3) ++seen_C;
        else ADD_FAILURE() << "unexpected group sum=" << sums[i]
                           << " count=" << cnts[i];
    }
    EXPECT_EQ(seen_A, 1);
    EXPECT_EQ(seen_B, 1);
    EXPECT_EQ(seen_C, 1);

    // K-AGG-B fix: spilled group keys are present, so the output key column
    // MUST own a non-null str_overflow_base. ASSERT (not EXPECT) so a
    // pre-fix run returns here instead of dereferencing a nullptr base.
    ASSERT_NE(ok[0].str_overflow_base, nullptr)
        << "output Utf8 key column lacks a spilled-byte base — spilled group "
           "keys dangle";

    // Every group key resolves to the correct content bytes via the output
    // column's own base — proves the deep copy is correct (not just non-null).
    bool got_A = false, got_B = false, got_C = false;
    for (uint32_t i = 0; i < ng; ++i) {
        const std::string k = resolve_key(ok[0], i);
        if (k == "alpha_long_key_0001") { got_A = true; EXPECT_EQ(sums[i], 40); EXPECT_EQ(cnts[i], 2); }
        else if (k == "beta_longer_key_0002") { got_B = true; EXPECT_EQ(sums[i], 20); EXPECT_EQ(cnts[i], 1); }
        else if (k == "short") { got_C = true; EXPECT_EQ(sums[i], 15); EXPECT_EQ(cnts[i], 3); }
        else ADD_FAILURE() << "unresolved/garbled group key: '" << k << "'";
    }
    EXPECT_TRUE(got_A);
    EXPECT_TRUE(got_B);
    EXPECT_TRUE(got_C);
}

TEST(BoltGroupbyTyped, SpilledUtf8KeyGroupsAndResolvesFromOwnBase) {
    // Overflow buffer holding the two spilled (>12B) key strings.
    static char ovf[64];
    std::memset(ovf, 0, sizeof(ovf));
    std::memcpy(ovf + 0,  "alpha_long_key_0001", 19);   // offset 0,  len 19
    std::memcpy(ovf + 24, "beta_longer_key_0002", 20);  // offset 24, len 20
    StringView keys[6] = {
        sv_spilled(ovf, 0, 19),    // A
        sv_inl("short", 5),        // C
        sv_spilled(ovf, 24, 20),   // B
        sv_spilled(ovf, 0, 19),    // A (dup)
        sv_inl("short", 5),        // C (dup)
        sv_inl("short", 5),        // C (dup)
    };
    int64_t vals[6] = {10, 5, 20, 30, 5, 5};   // A:10+30=40, C:5+5+5=15, B:20
    BoltColumn key = BoltColumn::make_flat(keys, nullptr, 6, BoltType::Utf8);
    key.str_overflow_base = ovf;
    check_spilled_utf8_key_grouping(key, vals, 6);
}

// SLICE case: the key column's data pointer starts PAST row 0 of a larger
// StringView array while str_overflow_base points at the full overflow
// buffer. Spilled ref.offsets are relative to that full base — a fix that
// assumed the base begins at the slice's first row (offset 0) would resolve
// garbage. The two leading padding views deliberately differ in content.
TEST(BoltGroupbyTyped, SpilledUtf8KeySlicedColumnResolvesCorrectly) {
    static char ovf[96];
    std::memset(ovf, 0, sizeof(ovf));
    std::memcpy(ovf + 0,  "PADPADPADPADPADPAD00", 20);   // padding row's key
    std::memcpy(ovf + 32, "alpha_long_key_0001", 19);
    std::memcpy(ovf + 56, "beta_longer_key_0002", 20);
    // Full array of 8; real keys live at [2..8).
    StringView full[8] = {
        sv_spilled(ovf, 0, 20),    // padding row 0 (not scanned)
        sv_inl("pad", 3),          // padding row 1 (not scanned)
        sv_spilled(ovf, 32, 19),   // A
        sv_inl("short", 5),        // C
        sv_spilled(ovf, 56, 20),   // B
        sv_spilled(ovf, 32, 19),   // A (dup)
        sv_inl("short", 5),        // C (dup)
        sv_inl("short", 5),        // C (dup)
    };
    int64_t vals[6] = {10, 5, 20, 30, 5, 5};
    BoltColumn key = BoltColumn::make_flat(full + 2, nullptr, 6, BoltType::Utf8);
    key.str_overflow_base = ovf;   // full base; offsets are absolute into it
    check_spilled_utf8_key_grouping(key, vals, 6);
}

}  // namespace

// ---------------------------------------------------------------------------
// G2COV-30 / W31-L5z — a NULL in a GROUP BY KEY.
//
// The value side above has been null-aware since K-AGG-A.2. The KEY side was
// not: read_cell16 / hash_keys / keys_equal never look at validity, so a null
// key was hashed as the undefined bytes underneath it. Measured through
// chukonu on a real parquet file, a NULL Utf8 key decoded as a ZERO-LENGTH
// StringView and silently MERGED with the empty-string group — 6 groups where
// DuckDB gives 7, with the "" group gone from the output.
//
// W31-L5z: the kernel now ANSWERS this for every key type whose cell.b is
// free (`read_key_cell16` tags a null with a reserved b, which no real key of
// those types can produce, and finalize publishes a validity bitmap). The
// paragraph above still stands WHOLE for Utf8 — that measured defect is a
// StringView reinterpretation, and Utf8 uses both cell halves, so it has no
// free slot and is still REFUSED. Both halves are pinned below.
//
// This file demanded a REFUSAL for the int case until W31-L5z, and a pin
// asserting a refusal for a shape the engine gets right is a pin that blocks
// the fix (W19-L2, W24-L2). Re-derived against an ORACLE rather than relaxed:
// DuckDB 1.4.5 on the identical rows answers (1, 30), (2, 40), (NULL, 30) —
// SQL puts every NULL in ONE group, which is also SPARQL's rule (W3C
// `group03`).
// ---------------------------------------------------------------------------

TEST(BoltGroupbyTyped, NullGroupKeyFoldsAsOneGroup) {
    Arena a;
    int64_t ks[] = {1, 1, 2, 2};
    int64_t vs[] = {10, 20, 30, 40};
    uint8_t kvalid[1] = {0b00001011};        // row 2's KEY is NULL
    BoltColumn key = BoltColumn::make_flat(ks, kvalid, 4, BoltType::Int64);
    BoltColumn val = BoltColumn::make_flat(vs, nullptr, 4, BoltType::Int64);
    AggSpec specs[1] = { make_spec(AggKind::Sum, 0) };
    BoltColumn ok[1], oa[1];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, &val, 1, specs, 1, 4,
                                            ok, oa, &ng, &a, /*hint=*/4));
    // THREE groups, not two: the NULL row is its own, exactly as DuckDB says.
    ASSERT_EQ(ng, 3u);
    // Asserted by (key, validity, sum) triples rather than by group COUNT: a
    // kernel that produced three groups by SPLITTING the two NULL-free ones
    // would pass a count check and be a wrong distribution.
    const auto* kb = static_cast<const int64_t*>(ok[0].data);
    const auto* sb = static_cast<const int64_t*>(oa[0].data);
    ASSERT_NE(ok[0].validity, nullptr) << "the NULL group needs a validity bit";
    int64_t sum_k1 = -1, sum_k2 = -1, sum_null = -1;
    int n_null = 0;
    for (uint32_t g = 0; g < ng; ++g) {
        const bool valid =
            ((ok[0].validity[g >> 3] >> (g & 7)) & 1) != 0;
        if (!valid) { ++n_null; sum_null = sb[g]; continue; }
        if (kb[g] == 1) sum_k1 = sb[g];
        if (kb[g] == 2) sum_k2 = sb[g];
    }
    EXPECT_EQ(n_null, 1) << "every NULL row belongs to exactly ONE group";
    EXPECT_EQ(sum_k1, 30);     // rows 0,1
    EXPECT_EQ(sum_k2, 40);     // row 3
    EXPECT_EQ(sum_null, 30);   // row 2 alone
    // ... and the SAME data with every key bit set folds to TWO groups: the
    // null group keys off validity, not off the mere presence of a bitmap.
    // Every parquet column DuckDB writes is nullable, so reacting to presence
    // would change TPC-H outright.
    uint8_t all_valid[1] = {0b00001111};
    BoltColumn key2 = BoltColumn::make_flat(ks, all_valid, 4, BoltType::Int64);
    ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed(&key2, 1, &val, 1, specs, 1, 4,
                                            ok, oa, &ng, &a, /*hint=*/4));
    EXPECT_EQ(ng, 2u);
    EXPECT_EQ(ok[0].validity, nullptr)
        << "a null-free aggregate must emit the SAME column shape as before";
}

// G2CHK-311: a NULL Utf8 key is its own group, distinct from "" (the defect
// the header paragraph measured: NULL decoded as a zero-length view merged
// with ""). DuckDB 1.5: SELECT k, sum(v) over ('a',10),(NULL,20),('',30),
// (NULL,40),('a',50) -> ('a',60), ('',30), (NULL,60).
TEST(BoltGroupbyTyped, NullUtf8GroupKeyIsItsOwnGroup) {
    Arena a;
    const char* txt[5] = {"a", "junk", "", "zz", "a"};
    const uint32_t lens[5] = {1, 4, 0, 2, 1};
    StringView ks[5];
    for (int i = 0; i < 5; ++i) ks[i] = sv_inline(txt[i], lens[i]);
    ks[3].length = 0;                        // a null slot's bytes are junk
    int64_t vs[] = {10, 20, 30, 40, 50};
    uint8_t kvalid[1] = {0b00010101};        // rows 1 and 3 are NULL
    BoltColumn key = BoltColumn::make_flat(ks, kvalid, 5, BoltType::Utf8);
    BoltColumn val = BoltColumn::make_flat(vs, nullptr, 5, BoltType::Int64);
    AggSpec specs[1] = { make_spec(AggKind::Sum, 0) };
    BoltColumn ok[1], oa[1];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, &val, 1, specs, 1, 5,
                                            ok, oa, &ng, &a, /*hint=*/8));
    ASSERT_EQ(ng, 3u);
    ASSERT_NE(ok[0].validity, nullptr);
    const auto* kb = static_cast<const StringView*>(ok[0].data);
    const auto* sb = static_cast<const int64_t*>(oa[0].data);
    int64_t sum_a = -1, sum_empty = -1, sum_null = -1;
    for (uint32_t g = 0; g < ng; ++g) {
        if (((ok[0].validity[g >> 3] >> (g & 7)) & 1) == 0) {
            EXPECT_EQ(kb[g].length, 0u) << "the NULL slot holds defined bytes";
            sum_null = sb[g];
        } else if (kb[g].length == 0) {
            sum_empty = sb[g];
        } else {
            sum_a = sb[g];
        }
    }
    EXPECT_EQ(sum_a, 60);
    EXPECT_EQ(sum_empty, 30);
    EXPECT_EQ(sum_null, 60);
}

// The stateful path across morsels, with a spilled (>12) key and a NULL in
// each morsel: the null group must be found again, not re-inserted.
TEST(BoltGroupbyTyped, NullUtf8GroupKeyStatefulAcrossMorsels) {
    Arena a;
    char big[] = "a-long-spilled-key";
    StringView ks[4];
    ks[0] = sv_inline("x", 1);
    std::memset(&ks[1], 0, sizeof(StringView));
    ks[1].length = 18; std::memcpy(ks[1].prefix, big, 4);
    ks[1].ref.buf_idx = 0; ks[1].ref.offset = 0;
    ks[2] = sv_inline("x", 1);
    ks[3] = ks[1];
    int64_t vs[] = {1, 2, 4, 8};
    uint8_t v0[1] = {0b00000001};            // morsel 0: row 1 NULL
    uint8_t v1[1] = {0b00000010};            // morsel 1: row 0 NULL
    GroupbyTypedState st{};
    BoltColumn kd = BoltColumn::make_flat(ks, nullptr, 0, BoltType::Utf8);
    BoltColumn vd = BoltColumn::make_flat(vs, nullptr, 0, BoltType::Int64);
    AggSpec spec = make_spec(AggKind::Sum, 0);
    ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&st, &a, &kd, 1, &vd, 1,
                                                  &spec, 1, 8));
    for (int m = 0; m < 2; ++m) {
        BoltColumn k = BoltColumn::make_flat(ks + 2 * m, m == 0 ? v0 : v1, 2,
                                             BoltType::Utf8);
        k.str_overflow_base = big;
        BoltColumn v = BoltColumn::make_flat(vs + 2 * m, nullptr, 2,
                                             BoltType::Int64);
        groupby_agg_multi_key_typed_ingest(&st, &k, &v, nullptr, 0, 2);
        ASSERT_FALSE(st.oom);
        ASSERT_FALSE(st.null_key);
    }
    BoltColumn ok[1], oa[1];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed_finalize(&st, ok, oa, &ng));
    ASSERT_EQ(ng, 3u);                       // "x", NULL, the spilled key
    ASSERT_NE(ok[0].validity, nullptr);
    const auto* sb = static_cast<const int64_t*>(oa[0].data);
    const auto* kb = static_cast<const StringView*>(ok[0].data);
    int64_t sum_x = -1, sum_null = -1, sum_big = -1;
    for (uint32_t g = 0; g < ng; ++g) {
        if (((ok[0].validity[g >> 3] >> (g & 7)) & 1) == 0) sum_null = sb[g];
        else if (kb[g].length == 1) sum_x = sb[g];
        else sum_big = sb[g];
    }
    EXPECT_EQ(sum_x, 1);
    EXPECT_EQ(sum_null, 2 + 4);
    EXPECT_EQ(sum_big, 8);
}

// Decimal keys: Decimal64's b is a sign extension and Decimal128 is bounded
// by precision, so {0, tag} is exact. A zero-valued key stays distinct.
TEST(BoltGroupbyTyped, NullDecimalGroupKeyIsItsOwnGroup) {
    Arena a;
    int64_t m64[4] = {0, 0, -5, 0};
    dec::Decimal128 m128[4] = {{0, 0}, {0, 0}, {-5, -1}, {0, 0}};
    uint8_t kvalid[1] = {0b00000101};        // rows 1 and 3 NULL
    int64_t vs[] = {1, 2, 4, 8};
    BoltColumn val = BoltColumn::make_flat(vs, nullptr, 4, BoltType::Int64);
    AggSpec specs[1] = { make_spec(AggKind::Sum, 0) };
    for (int t = 0; t < 2; ++t) {
        BoltColumn key = (t == 0)
            ? BoltColumn::make_flat(m64, kvalid, 4, BoltType::Decimal64)
            : BoltColumn::make_flat(m128, kvalid, 4, BoltType::Decimal128);
        BoltColumn ok[1], oa[1];
        uint32_t ng = 0;
        ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, &val, 1, specs, 1, 4,
                                                ok, oa, &ng, &a, 8)) << t;
        ASSERT_EQ(ng, 3u) << t;
        ASSERT_NE(ok[0].validity, nullptr) << t;
        const auto* sb = static_cast<const int64_t*>(oa[0].data);
        int64_t sum_null = -1, sum_rest = 0;
        for (uint32_t g = 0; g < ng; ++g) {
            if (((ok[0].validity[g >> 3] >> (g & 7)) & 1) == 0) sum_null = sb[g];
            else sum_rest += sb[g];
        }
        EXPECT_EQ(sum_null, 10) << t;
        EXPECT_EQ(sum_rest, 5) << t;
    }
}

// The scan is byte-at-a-time with masked partial ends, so the arithmetic is
// exercised directly at every offset/length inside a byte and across byte
// boundaries. One null is planted at each row in turn; the scan must find it
// from every window origin that contains it and from none that does not.
//
// W31-L5z — THE KEY TYPE HERE IS LOAD-BEARING AND IT CHANGED. `window_has_null
// _key` no longer scans a type the kernel can now ANSWER, so over an Int64 key
// it correctly returns false everywhere and this sweep would assert NOTHING
// while still printing green. G2CHK-311 answers Decimal64 too, so the sweep
// uses FixedSizeBinary, a type the kernel still refuses (G2CHK-944 answers
// Binary); only the type tag moves.
// Every type an eight-byte key slot holds groups NULL apart from its own zero: a type added to the enum and not to the
// key lists (TIMESTAMP_NTZ was) fails here.
TEST(BoltGroupbyTyped, NullKeyIsItsOwnGroupForEveryNarrowType) {
    int seen = 0;
    for (int t = 0; t < static_cast<int>(BoltType::NUM_TYPES); ++t) {
        const auto type = static_cast<BoltType>(t);
        if (!kernels::numeric_key::slot8_type_ok(type)) continue;
        ++seen;
        ASSERT_TRUE(gb_detail::gb_key_type_can_tag_null(type)) << "type " << t;
        Arena arena;
        alignas(8) uint8_t data[8 * 8] = {};
        uint8_t validity = 0xaf;                                    // rows 4 and 6 are NULL, over a zero
        BoltColumn key = BoltColumn::make_flat(data, &validity, 8, type);
        AggSpec spec{};
        spec.kind = AggKind::CountStar;
        BoltColumn out[1]{}, counts[1]{};
        uint32_t n = 0;
        ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, nullptr, 0, &spec, 1, 8, out, counts, &n, &arena, 8)) << "type " << t;
        ASSERT_EQ(n, 2u) << "type " << t;
        for (uint32_t i = 0; i < n; ++i)
            EXPECT_EQ(static_cast<const int64_t*>(counts[0].data)[i], out[0].is_null(i) ? 2 : 6) << "type " << t;
    }
    EXPECT_GE(seen, 17);
}

TEST(BoltGroupbyTyped, WindowHasNullKeyCoversEveryBitPosition) {
    constexpr int64_t kN = 40;                 // 5 bytes of bitmap
    int64_t ks[kN];
    for (int64_t i = 0; i < kN; ++i) ks[i] = i;
    for (int64_t null_row = 0; null_row < kN; ++null_row) {
        uint8_t bits[8];
        for (int b = 0; b < 8; ++b) bits[b] = 0xFF;
        bits[null_row >> 3] = static_cast<uint8_t>(
            bits[null_row >> 3] & ~(1u << (null_row & 7)));
        BoltColumn key = BoltColumn::make_flat(ks, bits, kN, BoltType::FixedSizeBinary);
        for (int64_t start = 0; start < kN; ++start) {
            for (int64_t count = 0; start + count <= kN; ++count) {
                const bool want = (null_row >= start && null_row < start + count);
                EXPECT_EQ(gb_detail::window_has_null_key(&key, 1, nullptr,
                                                         start, count), want)
                    << "null_row=" << null_row << " start=" << start
                    << " count=" << count;
            }
        }
    }
}

// Sparse (selection-vector) windows take the other branch: a null row that the
// selection SKIPS must not trip the refusal, and one it INCLUDES must.
TEST(BoltGroupbyTyped, WindowHasNullKeyHonoursSelection) {
    int64_t ks[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    uint8_t bits[1] = {0b11110111};            // row 3 is NULL
    // FixedSizeBinary for the same reason as the sweep above: an answered key type
    // is no longer scanned, so this would pass vacuously.
    BoltColumn key = BoltColumn::make_flat(ks, bits, 8, BoltType::FixedSizeBinary);
    const uint32_t skips[4] = {0, 1, 2, 4};
    const uint32_t hits[4]  = {0, 3, 5, 7};
    EXPECT_FALSE(gb_detail::window_has_null_key(&key, 1, skips, 0, 4));
    EXPECT_TRUE(gb_detail::window_has_null_key(&key, 1, hits, 0, 4));
    // A key column with no bitmap is skipped outright (the common case).
    BoltColumn plain = BoltColumn::make_flat(ks, nullptr, 8, BoltType::Int64);
    EXPECT_FALSE(gb_detail::window_has_null_key(&plain, 1, nullptr, 0, 8));
}

// ---------------------------------------------------------------------------
// G2CHK-295: COUNT(DISTINCT utf8) must dedup spilled (>12-byte) strings by
// CONTENT. The view of a spilled string carries a buffer offset, so equal
// content at two offsets (or two morsels' buffers at one offset) compared
// by raw 16 bytes gives the wrong count. Also: more than the inline-cell
// capacity of distinct values per group must still count exactly.
// ---------------------------------------------------------------------------
namespace g2chk295 {

bolt::StringView sv_spilled(const char* buf, uint32_t off, uint32_t len) {
    bolt::StringView v{};
    v.length = len;
    std::memcpy(v.prefix, buf + off, 4);
    v.ref.buf_idx = 0;
    v.ref.offset  = off;
    return v;
}

TEST(BoltGroupbyTypedG2chk295, SpilledEqualContentAtTwoOffsetsCountsOnce) {
    bolt::Arena a;
    const std::string z(40, 'z');
    const std::string y = std::string(4, 'z') + std::string(36, 'y');
    const std::string pool = z + z + y;
    int64_t ks[] = {1, 1, 1, 2, 2};
    bolt::StringView vs[5] = {
        sv_spilled(pool.data(), 0, 40), sv_spilled(pool.data(), 40, 40),
        sv_spilled(pool.data(), 80, 40), sv_spilled(pool.data(), 0, 40),
        sv_spilled(pool.data(), 40, 40),
    };
    bolt::BoltColumn key = bolt::BoltColumn::make_flat(ks, nullptr, 5, bolt::BoltType::Int64);
    bolt::BoltColumn val = bolt::BoltColumn::make_flat(vs, nullptr, 5, bolt::BoltType::Utf8);
    val.str_overflow_base = const_cast<char*>(pool.data());
    bolt::AggSpec spec = make_spec(bolt::AggKind::Count, 0, /*distinct=*/1);
    bolt::BoltColumn ok[1], oa[1];
    uint32_t ng = 0;
    ASSERT_TRUE(bolt::groupby_agg_multi_key_typed(&key, 1, &val, 1, &spec, 1, 5,
                                                  ok, oa, &ng, &a, /*hint=*/4));
    ASSERT_EQ(ng, 2u);
    const int64_t* outk = static_cast<int64_t*>(ok[0].data);
    const int64_t* cnts = static_cast<int64_t*>(oa[0].data);
    for (uint32_t i = 0; i < ng; ++i) {
        if (outk[i] == 1) EXPECT_EQ(cnts[i], 2);
        if (outk[i] == 2) EXPECT_EQ(cnts[i], 1);
    }
}

TEST(BoltGroupbyTypedG2chk295, SpilledAcrossMorselsComparesContent) {
    bolt::Arena a;
    bolt::BoltColumn key_desc = bolt::BoltColumn::make_flat(static_cast<int64_t*>(nullptr), nullptr, 0, bolt::BoltType::Int64);
    bolt::BoltColumn val_desc = bolt::BoltColumn::make_flat(static_cast<bolt::StringView*>(nullptr), nullptr, 0, bolt::BoltType::Utf8);
    bolt::AggSpec spec = make_spec(bolt::AggKind::Count, 0, /*distinct=*/1);
    bolt::GroupbyTypedState st{};
    ASSERT_TRUE(bolt::groupby_agg_multi_key_typed_begin(
        &st, &a, &key_desc, 1, &val_desc, 1, &spec, 1, 4));
    // Same offset, same prefix, different tails, different buffers: the
    // raw views are byte-identical but the strings are not.
    std::string p1 = std::string(4, 'x') + std::string(36, 'a');
    std::string p2 = std::string(4, 'x') + std::string(36, 'b');
    std::string p3 = std::string(4, 'x') + std::string(36, 'a');
    const bolt::StringView v1[1] = {sv_spilled(p1.data(), 0, 40)};
    const bolt::StringView v2[1] = {sv_spilled(p2.data(), 0, 40)};
    const bolt::StringView v3[1] = {sv_spilled(p3.data(), 0, 40)};
    int64_t ks[] = {7};
    const bolt::StringView* morsels[3] = {v1, v2, v3};
    char* bases[3] = {p1.data(), p2.data(), p3.data()};
    for (int m = 0; m < 3; ++m) {
        bolt::BoltColumn k = bolt::BoltColumn::make_flat(ks, nullptr, 1, bolt::BoltType::Int64);
        bolt::BoltColumn v = bolt::BoltColumn::make_flat(
            const_cast<bolt::StringView*>(morsels[m]), nullptr, 1, bolt::BoltType::Utf8);
        v.str_overflow_base = bases[m];
        bolt::groupby_agg_multi_key_typed_ingest(&st, &k, &v, nullptr, 0, 1);
        // The morsel's buffer dies with it; the set must own its bytes.
        std::memset(bases[m], '?', 40);
    }
    ASSERT_FALSE(st.oom);
    bolt::BoltColumn ok[1], oa[1];
    uint32_t ng = 0;
    ASSERT_TRUE(bolt::groupby_agg_multi_key_typed_finalize(&st, ok, oa, &ng));
    ASSERT_EQ(ng, 1u);
    EXPECT_EQ(static_cast<int64_t*>(oa[0].data)[0], 2);
}

TEST(BoltGroupbyTypedG2chk295, ManyDistinctPerGroupCountsExactly) {
    bolt::Arena a;
    constexpr uint32_t kN = 300;
    std::string pool;
    std::vector<int64_t> ks;
    std::vector<bolt::StringView> vs;
    for (uint32_t i = 0; i < kN; ++i) {
        // Even i: short inline strings; odd i: long spilled ones. Each
        // value appears twice.
        const std::string s = (i % 2 == 0)
            ? "s" + std::to_string(i)
            : "a-long-spilled-string-" + std::to_string(i);
        for (int rep = 0; rep < 2; ++rep) {
            ks.push_back(1);
            if (s.size() <= 12) {
                bolt::StringView v{};
                v.length = static_cast<uint32_t>(s.size());
                std::memcpy(v.prefix, s.data(), s.size() < 4 ? s.size() : 4);
                if (s.size() > 4) std::memcpy(v.inline_data, s.data() + 4, s.size() - 4);
                vs.push_back(v);
            } else {
                const uint32_t off = static_cast<uint32_t>(pool.size());
                pool += s;
                bolt::StringView v{};
                v.length = static_cast<uint32_t>(s.size());
                std::memcpy(v.prefix, s.data(), 4);
                v.ref.offset = off;
                vs.push_back(v);
            }
        }
    }
    const int64_t n = static_cast<int64_t>(ks.size());
    bolt::BoltColumn key = bolt::BoltColumn::make_flat(ks.data(), nullptr, n, bolt::BoltType::Int64);
    bolt::BoltColumn val = bolt::BoltColumn::make_flat(vs.data(), nullptr, n, bolt::BoltType::Utf8);
    val.str_overflow_base = pool.data();
    bolt::AggSpec spec = make_spec(bolt::AggKind::Count, 0, /*distinct=*/1);
    bolt::BoltColumn ok[1], oa[1];
    uint32_t ng = 0;
    ASSERT_TRUE(bolt::groupby_agg_multi_key_typed(&key, 1, &val, 1, &spec, 1, n,
                                                  ok, oa, &ng, &a, /*hint=*/4));
    ASSERT_EQ(ng, 1u);
    EXPECT_EQ(static_cast<int64_t*>(oa[0].data)[0], static_cast<int64_t>(kN));

    bolt::Arena a2;
    bolt::GroupbyTypedState st{};
    ASSERT_TRUE(bolt::groupby_agg_multi_key_typed_begin(
        &st, &a2, &key, 1, &val, 1, &spec, 1, 4));
    bolt::groupby_agg_multi_key_typed_ingest(&st, &key, &val, nullptr, 0, n);
    ASSERT_FALSE(st.oom);
    ASSERT_TRUE(bolt::groupby_agg_multi_key_typed_finalize(&st, ok, oa, &ng));
    ASSERT_EQ(ng, 1u);
    EXPECT_EQ(static_cast<int64_t*>(oa[0].data)[0], static_cast<int64_t>(kN));
}

}  // namespace g2chk295

// G2GRAPH-382: (Int64 NULL, Utf8 NULL) and (0, '') hash to the same 64-bit
// value (both composite hashes cancel to 0). The table held one gid per hash
// and the colliding insert overwrote it, so the NULL group split in two.
// DuckDB: GROUP BY over (NULL,NULL),(0,''),(NULL,NULL) -> 2 groups.
namespace g2graph382 {

StringView sv_empty() noexcept {
    StringView v{};
    v.length = 0;
    return v;
}

struct Rows {
    int64_t    w[4];
    StringView s[4];
    uint8_t    wv[1];
    uint8_t    sv[1];
};

void fill(Rows* r) {
    const int64_t junk[4] = {77, 0, 99, 0};
    for (int i = 0; i < 4; ++i) { r->w[i] = junk[i]; r->s[i] = sv_empty(); }
    r->s[0].length = 3;                      // a null slot's bytes are junk
    r->wv[0] = 0b00001010;                   // rows 0 and 2: w NULL
    r->sv[0] = 0b00001010;                   // rows 0 and 2: s NULL
}

void check_groups(const BoltColumn* ok, const BoltColumn* oa, uint32_t ng,
                  int64_t want_null, int64_t want_zero) {
    ASSERT_EQ(ng, 2u);
    const auto* cnt = static_cast<const int64_t*>(oa[0].data);
    int64_t got_null = -1, got_zero = -1;
    for (uint32_t g = 0; g < ng; ++g) {
        const bool wnull = ok[0].validity != nullptr &&
            ((ok[0].validity[g >> 3] >> (g & 7)) & 1) == 0;
        if (wnull) got_null = cnt[g]; else got_zero = cnt[g];
    }
    EXPECT_EQ(got_null, want_null);
    EXPECT_EQ(got_zero, want_zero);
}

TEST(BoltGroupbyTypedG2graph382, NullNullAndZeroEmptyStayTwoGroups) {
    Arena a;
    Rows r{};
    fill(&r);
    BoltColumn keys[2] = {
        BoltColumn::make_flat(r.w, r.wv, 4, BoltType::Int64),
        BoltColumn::make_flat(r.s, r.sv, 4, BoltType::Utf8)};
    BoltColumn val = BoltColumn::make_flat(r.w, nullptr, 4, BoltType::Int64);
    AggSpec spec = make_spec(AggKind::CountStar, 0);
    BoltColumn ok[2], oa[1];
    uint32_t ng = 0;
    // rows: (NULL,NULL) (0,'') (NULL,NULL) (0,'')
    ASSERT_TRUE(groupby_agg_multi_key_typed(keys, 2, &val, 1, &spec, 1, 4,
                                            ok, oa, &ng, &a, /*hint=*/8));
    check_groups(ok, oa, ng, 2, 2);
}

TEST(BoltGroupbyTypedG2graph382, CollidingGroupsSurviveMergeAndGrow) {
    Arena a;
    Rows r{};
    fill(&r);
    AggSpec spec = make_spec(AggKind::CountStar, 0);
    GroupbyTypedState p[2]{};
    for (int m = 0; m < 2; ++m) {
        // partial m sees rows [2m, 2m+2): (NULL,NULL) then (0,'')
        BoltColumn kd[2] = {
            BoltColumn::make_flat(r.w, nullptr, 0, BoltType::Int64),
            BoltColumn::make_flat(r.s, nullptr, 0, BoltType::Utf8)};
        BoltColumn vd = BoltColumn::make_flat(r.w, nullptr, 0, BoltType::Int64);
        ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&p[m], &a, kd, 2, &vd, 1,
                                                      &spec, 1, 2));
        p[m].grow_cap = 1u << 10;
        uint8_t wv[1] = {0b00000010}, sv[1] = {0b00000010};
        BoltColumn k[2] = {
            BoltColumn::make_flat(r.w + 2 * m, wv, 2, BoltType::Int64),
            BoltColumn::make_flat(r.s + 2 * m, sv, 2, BoltType::Utf8)};
        BoltColumn v = BoltColumn::make_flat(r.w + 2 * m, nullptr, 2,
                                             BoltType::Int64);
        groupby_agg_multi_key_typed_ingest(&p[m], k, &v, nullptr, 0, 2);
        ASSERT_FALSE(p[m].oom);
    }
    ASSERT_TRUE(groupby_agg_multi_key_typed_merge(&p[0], &p[1]));
    BoltColumn ok[2], oa[1];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed_finalize(&p[0], ok, oa, &ng));
    check_groups(ok, oa, ng, 2, 2);
}

}  // namespace g2graph382

// G2CHK-736: literal raw coefficients isolate scale capping from overflow.
// Decimal64 high scales are synthetic physical-lane coverage, not SQL declarations.
void check_decimal_avg_output(const BoltColumn& keys, const BoltColumn& avg,
                              uint32_t ng, uint8_t scale, int64_t positive) {
    ASSERT_EQ(ng, 4u);
    EXPECT_EQ(avg.type, BoltType::Decimal128);
    EXPECT_EQ(avg.decimal_scale, scale);
    const auto* ks = static_cast<const int64_t*>(keys.data);
    const auto* raw = static_cast<const dec::Decimal128*>(avg.data);
    uint32_t seen = 0;
    for (uint32_t r = 0; r < 4; ++r) {
        ASSERT_GE(ks[r], 0); ASSERT_LT(ks[r], 4);
        seen |= 1u << ks[r];
        const int64_t expected = ks[r] == 0 ? positive : ks[r] == 1 ? -positive : 0;
        EXPECT_EQ(raw[r].lo, expected) << "group=" << ks[r];
        EXPECT_EQ(raw[r].hi, expected < 0 ? -1 : 0) << "group=" << ks[r];
    }
    EXPECT_EQ(seen, 15u);
}

TEST(BoltGroupbyTypedG2chk736, DecimalAvgScaleCeilingAllFinalizers) {
    constexpr uint8_t scales[] = {2, 34, 35, 36, 37, 38};
    constexpr int64_t expected[] = {25000, 25000, 2500, 250, 25, 3};
    int64_t ks[] = {0,0,0,1,1,1,2,2,2,3,3,3};
    int64_t v64[] = {1,4,99,-1,-4,99,1,-1,99,99,99,99};
    dec::Decimal128 v128[12];
    for (uint32_t i = 0; i < 12; ++i) v128[i] = dec::d128_from_i64(v64[i]);
    uint8_t valid[] = {0xdb, 0}; // valid: 0,1,3,4,6,7; NULLs never enter sum/count.
    uint32_t first[] = {0,2,4,6,8,10}, second[] = {1,3,5,7,9,11};
    for (uint32_t lane = 0; lane < 2; ++lane) {
        for (uint32_t s = 0; s < 6; ++s) {
            for (uint32_t path = 0; path < 3; ++path) {
                SCOPED_TRACE(::testing::Message() << "lane=" << lane << " scale=" << +scales[s] << " path=" << path);
                Arena arena;
                BoltColumn key = BoltColumn::make_flat(ks, nullptr, 12, BoltType::Int64);
                BoltColumn val = BoltColumn::make_flat(lane ? static_cast<void*>(v128) : v64,
                    valid, 12, lane ? BoltType::Decimal128 : BoltType::Decimal64);
                val.decimal_scale = scales[s];
                AggSpec spec = make_spec(AggKind::Avg, 0);
                BoltColumn out_keys[1], out_avg[1]; uint32_t ng = 0;
                if (path == 0) {
                    ASSERT_TRUE(groupby_agg_multi_key_typed(&key,1,&val,1,&spec,1,12,
                        out_keys,out_avg,&ng,&arena,8));
                } else {
                    GroupbyTypedState dst{}, src{};
                    ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&dst,&arena,&key,1,&val,1,&spec,1,8));
                    groupby_agg_multi_key_typed_ingest(&dst,&key,&val,first,6,12);
                    ASSERT_FALSE(dst.oom);
                    if (path == 1) {
                        groupby_agg_multi_key_typed_ingest(&dst,&key,&val,second,6,12);
                    } else {
                        ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&src,&arena,&key,1,&val,1,&spec,1,8));
                        groupby_agg_multi_key_typed_ingest(&src,&key,&val,second,6,12);
                        ASSERT_FALSE(src.oom);
                        ASSERT_TRUE(groupby_agg_multi_key_typed_merge(&dst,&src));
                    }
                    ASSERT_FALSE(dst.oom);
                    ASSERT_TRUE(groupby_agg_multi_key_typed_finalize(&dst,out_keys,out_avg,&ng));
                }
                check_decimal_avg_output(out_keys[0],out_avg[0],ng,s == 0 ? 6 : 38,expected[s]);
            }
        }
    }
}

TEST(BoltGroupbyTypedG2chk736, DecimalAvgEmptyGrouped) {
    for (uint32_t path = 0; path < 2; ++path) {
        Arena arena;
        int64_t dummy = 0;
        BoltColumn key = BoltColumn::make_flat(&dummy,nullptr,0,BoltType::Int64);
        BoltColumn val = BoltColumn::make_flat(&dummy,nullptr,0,BoltType::Decimal64);
        val.decimal_scale = 38;
        AggSpec spec = make_spec(AggKind::Avg,0);
        BoltColumn ok[1], oa[1]; uint32_t ng = 99;
        if (path == 0) {
            ASSERT_TRUE(groupby_agg_multi_key_typed(&key,1,&val,1,&spec,1,0,ok,oa,&ng,&arena,8));
        } else {
            GroupbyTypedState st{};
            ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&st,&arena,&key,1,&val,1,&spec,1,8));
            ASSERT_TRUE(groupby_agg_multi_key_typed_finalize(&st,ok,oa,&ng));
        }
        EXPECT_EQ(ng,0u);
        EXPECT_EQ(oa[0].type,BoltType::Decimal128);
        EXPECT_EQ(oa[0].decimal_scale,38);
    }
}

// G2CHK-1554: a List, Struct or Map key is a view over its encoded bytes: it groups and counts distinct by them, comes
// back as a view column, has no MIN / MAX, and an offsets-and-children column is refused.
TEST(BoltGroupbyTyped, NestedKeysGroupByEncodedBytes) {
    for (const BoltType t : {BoltType::List, BoltType::Struct, BoltType::Map}) {
        Arena a;
        StringView keys[6] = {sv_inline("one", 3), sv_inline("two", 3), sv_inline("one", 3),
                              sv_inline("three", 5), sv_inline("two", 3), sv_inline("one", 3)};
        int64_t one[6] = {1, 1, 1, 1, 1, 1};
        BoltColumn key = BoltColumn::make_flat(keys, nullptr, 6, BoltType::Binary);
        key.type = t;
        const BoltColumn group = BoltColumn::make_flat(one, nullptr, 6, BoltType::Int64);
        const AggSpec count = make_spec(AggKind::CountStar, 0);
        BoltColumn ok[1], oa[1];
        uint32_t ng = 0;
        ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, nullptr, 0, &count, 1, 6, ok, oa, &ng, &a, 0));
        ASSERT_EQ(ng, 3u);
        EXPECT_EQ(ok[0].type, t);
        EXPECT_EQ(ok[0].type_size_bytes, sizeof(StringView));
        int64_t seen = 0;
        for (uint32_t i = 0; i < ng; ++i) {
            const StringView v = static_cast<const StringView*>(ok[0].data)[i];
            const std::string g(v.prefix, v.prefix + v.length);
            const int64_t n = static_cast<const int64_t*>(oa[0].data)[i];
            EXPECT_EQ(n, g == "one" ? 3 : g == "two" ? 2 : 1) << g;
            seen += n;
        }
        EXPECT_EQ(seen, 6);

        const AggSpec distinct = make_spec(AggKind::Count, 0, /*distinct=*/1);
        ASSERT_TRUE(groupby_agg_multi_key_typed(&group, 1, &key, 1, &distinct, 1, 6, ok, oa, &ng, &a, 0));
        ASSERT_EQ(ng, 1u);
        EXPECT_EQ(static_cast<const int64_t*>(oa[0].data)[0], 3);

        for (const AggKind k : {AggKind::Min, AggKind::Max}) {
            const AggSpec order = make_spec(k, 0);
            EXPECT_FALSE(groupby_agg_multi_key_typed(&group, 1, &key, 1, &order, 1, 6, ok, oa, &ng, &a, 0));
            GroupbyTypedState st{};
            EXPECT_FALSE(groupby_agg_multi_key_typed_begin(&st, &a, &group, 1, &key, 1, &order, 1, 8));
        }
        key.format = ColumnFormat::Nested;
        EXPECT_FALSE(groupby_agg_multi_key_typed(&key, 1, nullptr, 0, &count, 1, 6, ok, oa, &ng, &a, 0));
        GroupbyTypedState st{};
        EXPECT_FALSE(groupby_agg_multi_key_typed_begin(&st, &a, &key, 1, nullptr, 0, &count, 1, 8));
    }
}

// G2CHK-944: Binary group keys and MIN/MAX over Binary are bytewise, like Utf8.
TEST(BoltGroupbyTyped, BinaryKeysAndMinMaxAreBytewise) {
    Arena a;
    StringView keys[6] = {sv_inline("\xff\x00", 2), sv_inline("ab", 2), sv_inline("\xff\x00", 2),
                          sv_inline("ab", 2), sv_inline("\xff\x00", 2), sv_inline("", 0)};
    StringView vals[6] = {sv_inline("\x10", 1), sv_inline("\xff", 1), sv_inline("\x02\x03", 2),
                          sv_inline("a", 1), sv_inline("\xfe\xff", 2), sv_inline("z", 1)};
    BoltColumn key = BoltColumn::make_flat(keys, nullptr, 6, BoltType::Binary);
    BoltColumn val = BoltColumn::make_flat(vals, nullptr, 6, BoltType::Binary);
    AggSpec specs[3];
    specs[0] = make_spec(AggKind::Min, 0);
    specs[1] = make_spec(AggKind::Max, 0);
    specs[2] = make_spec(AggKind::CountStar, 0);
    BoltColumn ok[1], oa[3];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed(&key, 1, &val, 1, specs, 3, 6, ok, oa, &ng, &a, 4));
    ASSERT_EQ(ng, 3u);
    EXPECT_EQ(ok[0].type, BoltType::Binary);
    EXPECT_EQ(oa[0].type, BoltType::Binary);
    EXPECT_EQ(oa[1].type, BoltType::Binary);
    const auto* k = static_cast<const StringView*>(ok[0].data);
    const auto* mn = static_cast<const StringView*>(oa[0].data);
    const auto* mx = static_cast<const StringView*>(oa[1].data);
    const auto* cnt = static_cast<const int64_t*>(oa[2].data);
    auto bytes = [](const StringView& v) { return std::string(v.prefix, v.prefix + v.length); };
    int seen = 0;
    for (uint32_t i = 0; i < ng; ++i) {
        const std::string g = bytes(k[i]);
        if (g == std::string("\xff\x00", 2)) {
            EXPECT_EQ(cnt[i], 3);
            EXPECT_EQ(bytes(mn[i]), std::string("\x02\x03", 2));
            EXPECT_EQ(bytes(mx[i]), std::string("\xfe\xff", 2));
            seen |= 1;
        } else if (g == "ab") {
            EXPECT_EQ(cnt[i], 2);
            EXPECT_EQ(bytes(mn[i]), "a");
            EXPECT_EQ(bytes(mx[i]), "\xff");
            seen |= 2;
        } else if (g.empty()) {
            EXPECT_EQ(cnt[i], 1);
            seen |= 4;
        }
    }
    EXPECT_EQ(seen, 7);
}

// G2CHK-944: a group whose only value sorts above the 12 x 0xFF MIN identity
// (a longer 0xFF run, spilled) answers that value, not the identity.
TEST(BoltGroupbyTyped, ByteMinAboveTheIdentityIsTheValue) {
    Arena a;
    char pool[32];
    std::memset(pool, 0xFF, sizeof(pool));
    StringView big{};
    big.length = 13;
    std::memset(big.prefix, 0xFF, 4);
    big.ref.buf_idx = 0;
    big.ref.offset = 0;
    int64_t ks[2] = {7, 7};
    StringView vs[2] = {big, sv_inline("", 0)};
    uint8_t valid[1] = {0b01};   // row 1 is NULL
    BoltColumn key = BoltColumn::make_flat(ks, nullptr, 2, BoltType::Int64);
    BoltColumn val = BoltColumn::make_flat(vs, valid, 2, BoltType::Binary);
    val.str_overflow_base = pool;
    val.stats.all_valid = false;
    AggSpec specs[2];
    specs[0] = make_spec(AggKind::Min, 0);
    specs[1] = make_spec(AggKind::Max, 0);
    // The one-shot entry is inline-only for byte MIN/MAX; the state API (what
    // chukonu drives) resolves spilled values.
    GroupbyTypedState st{};
    ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&st, &a, &key, 1, &val, 1, specs, 2, 4));
    groupby_agg_multi_key_typed_ingest(&st, &key, &val, nullptr, 0, 2);
    ASSERT_FALSE(st.oom);
    BoltColumn ok[1], oa[2];
    uint32_t ng = 0;
    ASSERT_TRUE(groupby_agg_multi_key_typed_finalize(&st, ok, oa, &ng));
    ASSERT_EQ(ng, 1u);
    for (int s = 0; s < 2; ++s) {
        const StringView out = static_cast<const StringView*>(oa[s].data)[0];
        ASSERT_EQ(out.length, 13u) << "agg " << s;
        const char* bytes = kernels::utf8::sv_bytes(out, static_cast<const char*>(oa[s].str_overflow_base));
        EXPECT_EQ(std::string(bytes, 13), std::string(13, '\xff')) << "agg " << s;
    }
}

namespace g2chk977 {

using namespace bolt;
namespace dec = bolt::kernels::decimal;

dec::Decimal128 pow10_times(int64_t m, int e) { return dec::d128_mul(dec::d128_from_i64(m), dec::d128_pow10(e)); }

TEST(BoltDecimalDivG2chk977, RoundingModeIsOneSwitch) {
    dec::Decimal128 q{};
    ASSERT_EQ(dec::d128_div_scaled(dec::d128_from_i64(5), 0, dec::d128_from_i64(2), 0, 0,
                                   dec::DecRound::HalfUp, &q), dec::DivStatus::Ok);
    EXPECT_EQ(q.lo, 3);
    ASSERT_EQ(dec::d128_div_scaled(dec::d128_from_i64(-5), 0, dec::d128_from_i64(2), 0, 0,
                                   dec::DecRound::HalfUp, &q), dec::DivStatus::Ok);
    EXPECT_EQ(q.lo, -3);
    ASSERT_EQ(dec::d128_div_scaled(dec::d128_from_i64(5), 0, dec::d128_from_i64(2), 0, 0,
                                   dec::DecRound::TowardZero, &q), dec::DivStatus::Ok);
    EXPECT_EQ(q.lo, 2);
    ASSERT_EQ(dec::d128_div_scaled(dec::d128_from_i64(-5), 0, dec::d128_from_i64(2), 0, 0,
                                   dec::DecRound::TowardZero, &q), dec::DivStatus::Ok);
    EXPECT_EQ(q.lo, -2);
    ASSERT_EQ(dec::d128_avg(dec::d128_from_i64(5), 38, 2, 38, &q), dec::DivStatus::Ok);
    EXPECT_EQ(q.lo, dec::k_decimal_avg_round == dec::DecRound::HalfUp ? 3 : 2);
}

TEST(BoltDecimalDivG2chk977, AvgPast38DigitsOverflows) {
    dec::Decimal128 q{};
    // AVG of one 10^35 at scale 0 is 10^39 at scale 4.
    EXPECT_EQ(dec::d128_avg(dec::d128_pow10(35), 0, 1, 4, &q), dec::DivStatus::Overflow);
    EXPECT_EQ(q.lo, 0);
    EXPECT_EQ(q.hi, 0);
    EXPECT_EQ(dec::d128_avg(dec::d128_pow10(33), 0, 1, 4, &q), dec::DivStatus::Ok);
    EXPECT_EQ(dec::d128_avg(dec::d128_pow10(38), 0, 1, 0, &q), dec::DivStatus::Overflow);
    dec::Decimal128 r{};
    EXPECT_FALSE(dec::d128_add_wrapped(pow10_times(9, 37), pow10_times(-9, 37), &r));
    EXPECT_FALSE(dec::d128_add_wrapped(pow10_times(9, 37), pow10_times(8, 37), &r));
    EXPECT_FALSE(dec::d128_within_38_digits(r));
    EXPECT_TRUE(dec::d128_add_wrapped(r, pow10_times(9, 37), &r));
}

TEST(BoltDecimalDivG2chk977, ExactAddSubMul) {
    dec::Decimal128 r{};
    ASSERT_EQ(dec::d128_addsub_exact(dec::d128_from_i64(125), 2, dec::d128_from_i64(-3), 0, false, &r),
              dec::DivStatus::Ok);
    EXPECT_EQ(r.lo, -175);   // 1.25 + -3 = -1.75
    ASSERT_EQ(dec::d128_addsub_exact(dec::d128_from_i64(125), 2, dec::d128_from_i64(-3), 0, true, &r),
              dec::DivStatus::Ok);
    EXPECT_EQ(r.lo, 425);
    EXPECT_EQ(dec::d128_addsub_exact(pow10_times(6, 37), 0, pow10_times(6, 37), 0, false, &r),
              dec::DivStatus::Overflow);
    ASSERT_EQ(dec::d128_addsub_exact(pow10_times(6, 37), 0, pow10_times(6, 37), 0, true, &r),
              dec::DivStatus::Ok);
    EXPECT_EQ(r.lo, 0);
    // 10^20 at scale 0 aligned to scale 18 is 10^38.
    EXPECT_EQ(dec::d128_addsub_exact(dec::d128_pow10(20), 0, dec::d128_from_i64(0), 18, false, &r),
              dec::DivStatus::Overflow);
    ASSERT_EQ(dec::d128_mul_exact(dec::d128_from_i64(-12), pow10_times(3, 30), &r), dec::DivStatus::Ok);
    EXPECT_EQ(dec::d128_cmp(r, pow10_times(-36, 30)), 0);
    EXPECT_EQ(dec::d128_mul_exact(dec::d128_pow10(19), dec::d128_pow10(19), &r), dec::DivStatus::Overflow);
    EXPECT_EQ(dec::d128_mul_exact(pow10_times(9, 37), pow10_times(9, 37), &r), dec::DivStatus::Overflow);
    ASSERT_EQ(dec::d128_mul_exact(pow10_times(9, 18), pow10_times(-11, 18), &r), dec::DivStatus::Ok);
    EXPECT_EQ(dec::d128_cmp(r, pow10_times(-99, 36)), 0);    const dec::Decimal128 col[4] = {dec::d128_from_i64(3), pow10_times(-7, 30), dec::d128_from_i64(-1),
                                    pow10_times(6, 30)};
    EXPECT_EQ(dec::d128_cmp(dec::d128_col_max_abs(col, 4), pow10_times(7, 30)), 0);
    EXPECT_EQ(dec::d128_cmp(dec::d128_col_max_abs(col, 0), dec::d128_from_i64(0)), 0);
}

// Group 0: 6e37 + 6e37 = 1.2e38 (past 38 digits, inside 128 bits).
// Group 1: 1 + 2 (fine). Rows interleave so every ingest path sees both.
struct Fixture {
    int64_t keys[4] = {0, 1, 0, 1};
    dec::Decimal128 vals[4];
    Fixture() {
        vals[0] = pow10_times(6, 37); vals[1] = dec::d128_from_i64(1);
        vals[2] = pow10_times(6, 37); vals[3] = dec::d128_from_i64(2);
    }
};

void check_rows(const GroupbyTypedState& st, const BoltColumn& keys, uint32_t ng, uint32_t j) {
    ASSERT_EQ(ng, 2u);
    const auto* ks = static_cast<const int64_t*>(keys.data);
    for (uint32_t r = 0; r < ng; ++r)
        EXPECT_EQ(groupby_typed_dec_overflow(&st, j, r), ks[r] == 0) << "row " << r;
}

TEST(BoltGroupbyTypedG2chk977, SumAndAvgPast38DigitsReportedPerGroup) {
    for (uint32_t path = 0; path < 2; ++path) {
        SCOPED_TRACE(::testing::Message() << "path=" << path);
        Fixture f;
        Arena arena;
        BoltColumn key = BoltColumn::make_flat(f.keys, nullptr, 4, BoltType::Int64);
        BoltColumn val = BoltColumn::make_flat(f.vals, nullptr, 4, BoltType::Decimal128);
        val.decimal_scale = 0;
        BoltColumn payload[2] = {val, val};
        AggSpec specs[2] = {make_spec(AggKind::Sum, 0), make_spec(AggKind::Avg, 1)};
        GroupbyTypedState dst{}, src{};
        ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&dst, &arena, &key, 1, payload, 2, specs, 2, 8));
        uint32_t first[] = {0, 1}, second[] = {2, 3};
        groupby_agg_multi_key_typed_ingest(&dst, &key, payload, first, 2, 4);
        if (path == 0) {
            groupby_agg_multi_key_typed_ingest(&dst, &key, payload, second, 2, 4);
        } else {
            ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&src, &arena, &key, 1, payload, 2, specs, 2, 8));
            groupby_agg_multi_key_typed_ingest(&src, &key, payload, second, 2, 4);
            ASSERT_TRUE(groupby_agg_multi_key_typed_merge(&dst, &src));
        }
        EXPECT_FALSE(dst.dec_sum_wrapped);
        BoltColumn ok[1], oa[2]; uint32_t ng = 0;
        ASSERT_TRUE(groupby_agg_multi_key_typed_finalize(&dst, ok, oa, &ng));
        check_rows(dst, ok[0], ng, 0);
        check_rows(dst, ok[0], ng, 1);
    }
    Fixture f;
    Arena arena;
    BoltColumn key = BoltColumn::make_flat(f.keys, nullptr, 4, BoltType::Int64);
    BoltColumn val = BoltColumn::make_flat(f.vals, nullptr, 4, BoltType::Decimal128);
    AggSpec spec = make_spec(AggKind::Sum, 0);
    BoltColumn ok[1], oa[1]; uint32_t ng = 0;
    EXPECT_FALSE(groupby_agg_multi_key_typed(&key, 1, &val, 1, &spec, 1, 4, ok, oa, &ng, &arena, 8));
}

TEST(BoltGroupbyTypedG2chk977, WrapPast128BitsIsFlagged) {
    // Three 9e37 in one group: the running sum leaves the signed 128-bit
    // word, so its final bits say nothing; the state flag does. Row counts
    // cover the one-row fallback, the plain and the banked loops.
    for (const uint32_t n : {3u, 64u, 5000u}) {
        SCOPED_TRACE(::testing::Message() << "rows=" << n);
        std::vector<int64_t> keys(n, 7);
        std::vector<dec::Decimal128> vals(n, pow10_times(9, 37));
        Arena arena;
        BoltColumn key = BoltColumn::make_flat(keys.data(), nullptr, n, BoltType::Int64);
        BoltColumn val = BoltColumn::make_flat(vals.data(), nullptr, n, BoltType::Decimal128);
        AggSpec spec = make_spec(AggKind::Sum, 0);
        GroupbyTypedState st{};
        ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&st, &arena, &key, 1, &val, 1, &spec, 1, 8));
        groupby_agg_multi_key_typed_ingest(&st, &key, &val, nullptr, 0, n);
        EXPECT_TRUE(st.dec_sum_wrapped);
        GroupbyTypedState other{};
        ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&other, &arena, &key, 1, &val, 1, &spec, 1, 8));
        ASSERT_TRUE(groupby_agg_multi_key_typed_merge(&other, &st));
        EXPECT_TRUE(other.dec_sum_wrapped);
        BoltColumn ok[1], oa[1]; uint32_t ng = 0;
        EXPECT_FALSE(groupby_agg_multi_key_typed(&key, 1, &val, 1, &spec, 1, n, ok, oa, &ng, &arena, 8));
    }
    // Two partials of 9e37 each fit; their merge wraps.
    int64_t keys[2] = {1, 1};
    dec::Decimal128 vals[2] = {pow10_times(9, 37), pow10_times(9, 37)};
    Arena arena;
    BoltColumn key = BoltColumn::make_flat(keys, nullptr, 2, BoltType::Int64);
    BoltColumn val = BoltColumn::make_flat(vals, nullptr, 2, BoltType::Decimal128);
    AggSpec spec = make_spec(AggKind::Sum, 0);
    GroupbyTypedState a{}, b{};
    ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&a, &arena, &key, 1, &val, 1, &spec, 1, 8));
    ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&b, &arena, &key, 1, &val, 1, &spec, 1, 8));
    uint32_t r0[] = {0}, r1[] = {1};
    groupby_agg_multi_key_typed_ingest(&a, &key, &val, r0, 1, 2);
    groupby_agg_multi_key_typed_ingest(&b, &key, &val, r1, 1, 2);
    EXPECT_FALSE(a.dec_sum_wrapped);
    EXPECT_FALSE(b.dec_sum_wrapped);
    ASSERT_TRUE(groupby_agg_multi_key_typed_merge(&a, &b));
    EXPECT_TRUE(a.dec_sum_wrapped);
}

TEST(BoltGroupbyTypedG2chk977, LargeValuesTakeTheCheckedPathExactly) {
    // |v| = 2^103: a window's bound saturates, so the fast pass is undone and
    // rerun checked. Few groups take the banked loop, many the plain one.
    for (const uint32_t groups : {2u, 2000u}) {
        SCOPED_TRACE(::testing::Message() << "groups=" << groups);
        const uint32_t n = groups * 3;
        std::vector<int64_t> keys(n);
        std::vector<dec::Decimal128> vals(n);
        for (uint32_t i = 0; i < n; ++i) {
            keys[i] = i % groups;
            vals[i] = dec::Decimal128{0, (i & 1u) ? -(int64_t{1} << 39) : (int64_t{1} << 39)};
        }
        Arena arena;
        BoltColumn key = BoltColumn::make_flat(keys.data(), nullptr, n, BoltType::Int64);
        BoltColumn val = BoltColumn::make_flat(vals.data(), nullptr, n, BoltType::Decimal128);
        AggSpec spec = make_spec(AggKind::Sum, 0);
        GroupbyTypedState st{};
        ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&st, &arena, &key, 1, &val, 1, &spec, 1, 4096));
        groupby_agg_multi_key_typed_ingest(&st, &key, &val, nullptr, 0, n);
        EXPECT_FALSE(st.dec_sum_wrapped);
        BoltColumn ok[1], oa[1]; uint32_t ng = 0;
        ASSERT_TRUE(groupby_agg_multi_key_typed_finalize(&st, ok, oa, &ng));
        ASSERT_EQ(ng, groups);
        const auto* ks = static_cast<const int64_t*>(ok[0].data);
        const auto* sums = static_cast<const dec::Decimal128*>(oa[0].data);
        for (uint32_t r = 0; r < ng; ++r) {
            // Group g holds rows g, g + groups, g + 2 * groups.
            int64_t net = 0;
            for (uint32_t k = 0; k < 3; ++k) net += ((ks[r] + k * groups) & 1u) ? -1 : 1;
            const dec::Decimal128 want = dec::d128_mul(dec::d128_from_i64(net),
                                                       dec::Decimal128{0, int64_t{1} << 39});
            EXPECT_EQ(dec::d128_cmp(sums[r], want), 0) << "group " << ks[r];
            EXPECT_FALSE(groupby_typed_dec_overflow(&st, 0, r));
        }
    }
}

}  // namespace g2chk977

namespace g2chk1528 {

using namespace bolt;

// An integer partial's sum can pass 64 bits while the total does not, and the
// other way round. Merging must add all 128 bits, whichever way it is split.
template <class T>
bool merged(const std::vector<std::vector<T>>& parts, BoltType type, bool by_class, double* avg, int64_t* sum) {
    Arena arena;
    AggSpec specs[2] = {make_spec(AggKind::Avg, 0), make_spec(AggKind::Sum, 0)};
    const uint32_t n_aggs = sum != nullptr ? 2 : 1;
    std::vector<int64_t> keys(4096, 7);
    GroupbyTypedState total{};
    for (size_t p = 0; p < parts.size(); ++p) {
        std::vector<T> v = parts[p];
        const auto n = static_cast<int64_t>(v.size());
        BoltColumn key = BoltColumn::make_flat(keys.data(), nullptr, n, BoltType::Int64);
        BoltColumn val = BoltColumn::make_flat(v.data(), nullptr, n, type);
        GroupbyTypedState part{};
        if (p == 0) EXPECT_TRUE(groupby_agg_multi_key_typed_begin(&total, &arena, &key, 1, &val, 1, specs, n_aggs, 8));
        EXPECT_TRUE(groupby_agg_multi_key_typed_begin(&part, &arena, &key, 1, &val, 1, specs, n_aggs, 8));
        groupby_agg_multi_key_typed_ingest(&part, &key, &val, nullptr, 0, n);
        if (!by_class) { EXPECT_TRUE(groupby_agg_multi_key_typed_merge(&total, &part)); continue; }
        for (uint32_t c = 0; c < 4; ++c) EXPECT_TRUE(groupby_agg_multi_key_typed_merge_class(&total, &part, c, 4));
    }
    BoltColumn ok[1], oa[2];
    uint32_t ng = 0;
    if (!groupby_agg_multi_key_typed_finalize(&total, ok, oa, &ng)) return false;
    EXPECT_EQ(ng, 1u);
    *avg = static_cast<const double*>(oa[0].data)[0];
    if (sum != nullptr) *sum = static_cast<const int64_t*>(oa[1].data)[0];
    return true;
}

TEST(BoltGroupbyTypedG2chk1528, PartialIntegerSumsMergeAll128Bits) {
    constexpr int64_t k62 = int64_t{1} << 62;
    const std::vector<int64_t> up(4, k62), down(4, -k62);   // +2^64 and -2^64
    for (const bool by_class : {false, true}) {
        double avg = 0;
        int64_t sum = 0;
        // Only the partials leave 64 bits; the total is 7.
        ASSERT_TRUE(merged<int64_t>({up, down, {7}}, BoltType::Int64, by_class, &avg, &sum));
        EXPECT_EQ(sum, 7);
        EXPECT_EQ(avg, 7.0 / 9.0);
        // 2^64 + 5 is refused, never answered as 5.
        EXPECT_FALSE(merged<int64_t>({up, {5}}, BoltType::Int64, by_class, &avg, &sum));
        EXPECT_FALSE(merged<int64_t>({{5}, down}, BoltType::Int64, by_class, &avg, &sum));
        ASSERT_TRUE(merged<int64_t>({up, up, up}, BoltType::Int64, by_class, &avg, nullptr));
        EXPECT_EQ(avg, static_cast<double>(k62));
        ASSERT_TRUE(merged<int64_t>({down, down}, BoltType::Int64, by_class, &avg, nullptr));
        EXPECT_EQ(avg, -static_cast<double>(k62));
        // Partials inside 64 bits still carry into and borrow from the upper half.
        ASSERT_TRUE(merged<int64_t>({{k62, k62 - 1}, {k62, k62}}, BoltType::Int64, by_class, &avg, nullptr));
        EXPECT_EQ(avg, static_cast<double>(k62));
        ASSERT_TRUE(merged<int32_t>({{-5}, {2}, {INT32_MIN}}, BoltType::Int32, by_class, &avg, &sum));
        EXPECT_EQ(sum, int64_t{INT32_MIN} - 3);
    }
}

}  // namespace g2chk1528

namespace g2chk1529 {

using namespace bolt;

// Sixteen keys of three types: every one must take part in the grouping, on
// ingest, on growth and on merge. Key k of group g is bit k of g, so two
// groups can differ in any single key.
TEST(BoltGroupbyTypedG2chk1529, SixteenKeysGroupAndMerge) {
    constexpr uint32_t n = 60000, groups = 20000;
    std::vector<std::vector<int64_t>> ints(kGbMaxKeys);
    std::vector<std::vector<double>> dbls(kGbMaxKeys);
    std::vector<std::vector<StringView>> strs(kGbMaxKeys);
    std::vector<int64_t> val(n);
    BoltColumn keys[kGbMaxKeys];
    for (uint32_t k = 0; k < kGbMaxKeys; ++k) {
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t bit = ((i % groups) >> k) & 1u;
            if (k % 3 == 0) ints[k].push_back(bit);
            else if (k % 3 == 1) dbls[k].push_back(bit + 0.5);
            else strs[k].push_back(StringView::from_cstr(bit != 0 ? "one" : "zero"));
        }
        keys[k] = k % 3 == 0 ? BoltColumn::make_flat(ints[k].data(), nullptr, n, BoltType::Int64)
                : k % 3 == 1 ? BoltColumn::make_flat(dbls[k].data(), nullptr, n, BoltType::Float64)
                             : BoltColumn::make_flat(strs[k].data(), nullptr, n, BoltType::Utf8);
    }
    for (uint32_t i = 0; i < n; ++i) val[i] = i;
    BoltColumn v = BoltColumn::make_flat(val.data(), nullptr, n, BoltType::Int64);
    AggSpec specs[2] = {make_spec(AggKind::Sum, 0), make_spec(AggKind::CountStar, 0)};
    for (const bool merge : {false, true}) {
        Arena arena;
        GroupbyTypedState a{}, b{};
        ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&a, &arena, keys, kGbMaxKeys, &v, 1, specs, 2, 64, /*grow_cap=*/1u << 16));
        ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&b, &arena, keys, kGbMaxKeys, &v, 1, specs, 2, 64, /*grow_cap=*/1u << 16));
        groupby_agg_multi_key_typed_ingest(&a, keys, &v, nullptr, 0, n / 2);
        std::vector<uint32_t> rest(n - n / 2);
        for (uint32_t i = 0; i < rest.size(); ++i) rest[i] = n / 2 + i;
        groupby_agg_multi_key_typed_ingest(merge ? &b : &a, keys, &v, rest.data(), static_cast<uint32_t>(rest.size()), n);
        if (merge) ASSERT_TRUE(groupby_agg_multi_key_typed_merge(&a, &b));
        ASSERT_FALSE(a.oom);
        BoltColumn ok[kGbMaxKeys], oa[2];
        uint32_t ng = 0;
        ASSERT_TRUE(groupby_agg_multi_key_typed_finalize(&a, ok, oa, &ng));
        ASSERT_EQ(ng, groups);
        std::vector<uint8_t> seen(groups, 0);
        for (uint32_t r = 0; r < ng; ++r) {
            uint32_t g = 0;
            for (uint32_t k = 0; k < kGbMaxKeys; ++k) {
                const bool bit = k % 3 == 0 ? static_cast<const int64_t*>(ok[k].data)[r] == 1
                               : k % 3 == 1 ? static_cast<const double*>(ok[k].data)[r] == 1.5
                                            : static_cast<const StringView*>(ok[k].data)[r].length == 3;
                g |= static_cast<uint32_t>(bit) << k;
            }
            ASSERT_LT(g, groups);
            ASSERT_EQ(seen[g]++, 0);
            EXPECT_EQ(static_cast<const int64_t*>(oa[1].data)[r], 3);
            EXPECT_EQ(static_cast<const int64_t*>(oa[0].data)[r], int64_t{3} * g + 3 * int64_t{groups});
        }
    }
}

}  // namespace g2chk1529

namespace g2chk1527 {

using namespace bolt;

// A merge grows its table before it is full, and one that may not grow still takes every group up to its cap.
TEST(BoltGroupbyTypedG2chk1527, MergeGrowsAtTheLoadIngestDoes) {
    constexpr uint32_t n = 100000;
    std::vector<int64_t> k(n);
    for (uint32_t i = 0; i < n; ++i) k[i] = int64_t{i} * 7 - 50;
    BoltColumn key = BoltColumn::make_flat(k.data(), nullptr, n, BoltType::Int64);
    AggSpec spec = make_spec(AggKind::Sum, 0);
    Arena arena;
    GroupbyTypedState src{};
    ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&src, &arena, &key, 1, &key, 1, &spec, 1, 64, 1u << 20));
    groupby_agg_multi_key_typed_ingest(&src, &key, &key, nullptr, 0, n);
    for (const uint64_t grow : {uint64_t{1} << 20, uint64_t{0}}) {
        GroupbyTypedState dst{};
        ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&dst, &arena, &key, 1, &key, 1, &spec, 1, grow != 0 ? 64 : n, grow));
        ASSERT_TRUE(groupby_agg_multi_key_typed_merge(&dst, &src));
        if (grow != 0) EXPECT_LE(dst.entry_count, dst.cap / 4 * 3);
        else EXPECT_EQ(dst.cap, 131072u);
        BoltColumn ok, oa;
        uint32_t ng = 0;
        ASSERT_TRUE(groupby_agg_multi_key_typed_finalize(&dst, &ok, &oa, &ng));
        ASSERT_EQ(ng, n);
        for (uint32_t r = 0; r < ng; ++r)
            ASSERT_EQ(static_cast<const int64_t*>(ok.data)[r], static_cast<const int64_t*>(oa.data)[r]);
    }
    GroupbyTypedState small{};
    ASSERT_TRUE(groupby_agg_multi_key_typed_begin(&small, &arena, &key, 1, &key, 1, &spec, 1, 1024, 0));
    EXPECT_FALSE(groupby_agg_multi_key_typed_merge(&small, &src));
    EXPECT_TRUE(small.oom);
    EXPECT_EQ(small.entry_count, small.cap);
}

}  // namespace g2chk1527
