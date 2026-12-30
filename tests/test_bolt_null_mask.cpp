// The NULL-mask kernels against a row-at-a-time model with std::optional, at every bit offset and many lengths.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <vector>

#include "bolt/kernels/bolt_null_mask.h"

namespace k = bolt::kernels;
using Bool3 = std::optional<bool>;

namespace {

struct Lane {
    std::vector<int64_t> v;
    std::vector<uint8_t> nulls;
    Bool3 at(size_t i, bool masked) const { return masked && nulls[i] ? Bool3{} : Bool3{v[i] != 0}; }
};

Lane lane(std::mt19937_64& r, size_t n) {
    Lane l;
    for (size_t i = 0; i < n; ++i) {
        l.v.push_back(r() % 3 == 0 ? 0 : static_cast<int64_t>(r() % 3) - 1);
        l.nulls.push_back(r() % 3 == 0);
    }
    return l;
}

Bool3 and3(Bool3 a, Bool3 b) {
    if ((a && !*a) || (b && !*b)) return false;
    return a && b ? Bool3{true} : Bool3{};
}
Bool3 or3(Bool3 a, Bool3 b) {
    if ((a && *a) || (b && *b)) return true;
    return a && b ? Bool3{false} : Bool3{};
}

}  // namespace

TEST(BoltNullMask, ValidityToMaskAndBack) {
    std::mt19937_64 r(7);
    for (int64_t off = 0; off < 17; ++off) {
        for (int64_t n : {0, 1, 7, 8, 9, 15, 16, 63, 64, 65, 200}) {
            for (int density : {0, 2, 9}) {
                const size_t bytes = static_cast<size_t>((off + n + 7) / 8);
                std::vector<uint8_t> bm(bytes == 0 ? 1 : bytes);   // exactly sized: a sanitizer sees a read past it
                for (auto& b : bm) b = density == 0 ? 0xFF : static_cast<uint8_t>(density == 2 ? r() : ~(1u << (r() % 8)));
                std::vector<uint8_t> want, got(static_cast<size_t>(n) + 1, 0xAA);
                int64_t nulls = 0;
                for (int64_t i = 0; i < n; ++i) {
                    want.push_back(((bm[static_cast<size_t>((off + i) >> 3)] >> ((off + i) & 7)) & 1) == 0);
                    nulls += want.back();
                }
                ASSERT_EQ(k::nulls_from_validity(bm.data(), off, n, got.data()), nulls);
                if (nulls == 0) { if (n > 0) ASSERT_EQ(got[0], 0xAA); continue; }
                ASSERT_EQ(std::vector<uint8_t>(got.begin(), got.begin() + n), want);
                ASSERT_EQ(got[static_cast<size_t>(n)], 0xAA);
                ASSERT_TRUE(k::nulls_any(got.data(), n));
                std::vector<int32_t> sel;
                for (int64_t i = 0; i < n; ++i) sel.push_back(static_cast<int32_t>(r() % static_cast<uint64_t>(n)));
                std::vector<uint8_t> at(static_cast<size_t>(n));
                int64_t hit = 0;
                for (int32_t s : sel) hit += want[static_cast<size_t>(s)];
                ASSERT_EQ(k::nulls_from_validity_at(bm.data(), off, sel.data(), n, at.data()), hit);
                for (size_t i = 0; i < sel.size(); ++i) ASSERT_EQ(at[i], want[static_cast<size_t>(sel[i])]);
                std::vector<uint8_t> back(bm.size(), 0xFF), other(bm.size());
                k::clear_validity(back.data(), off, want.data(), n);
                for (int64_t i = 0; i < static_cast<int64_t>(bm.size()) * 8; ++i) {
                    const bool valid = (back[static_cast<size_t>(i >> 3)] >> (i & 7)) & 1;
                    ASSERT_EQ(valid, i < off || i >= off + n || !want[static_cast<size_t>(i - off)]) << i;
                }
                k::clear_validity(other.data(), off, want.data(), n);   // a cleared bit is never set again
                for (uint8_t b : other) ASSERT_EQ(b, 0);
            }
        }
    }
}

TEST(BoltNullMask, ThreeValuedLogic) {
    std::mt19937_64 r(11);
    for (size_t n : {size_t{1}, size_t{9}, size_t{64}, size_t{1000}}) {
        const Lane a = lane(r, n), b = lane(r, n);
        for (int masks = 1; masks < 4; ++masks) {
            const uint8_t* an = (masks & 1) ? a.nulls.data() : nullptr;
            const uint8_t* bn = (masks & 2) ? b.nulls.data() : nullptr;
            std::vector<int64_t> v(n), t(n);
            std::vector<uint8_t> nu(n), s(n), f(n);
            const auto len = static_cast<int64_t>(n);
            k::logical_and_nulls(a.v.data(), an, b.v.data(), bn, len, v.data(), nu.data());
            for (size_t i = 0; i < n; ++i) {
                const Bool3 w = and3(a.at(i, an != nullptr), b.at(i, bn != nullptr));
                ASSERT_EQ(nu[i], !w.has_value());
                ASSERT_EQ(v[i], w.value_or(false));
            }
            k::logical_or_nulls(a.v.data(), an, b.v.data(), bn, len, v.data(), nu.data());
            for (size_t i = 0; i < n; ++i) {
                const Bool3 w = or3(a.at(i, an != nullptr), b.at(i, bn != nullptr));
                ASSERT_EQ(nu[i], !w.has_value());
                ASSERT_EQ(v[i], w.value_or(false));
            }
            k::nulls_select(a.v.data(), an, bn, len, s.data());
            k::nulls_or_true(b.v.data(), an, bn, len, f.data());
            for (size_t i = 0; i < n; ++i) {
                const bool x = an != nullptr && a.nulls[i], y = bn != nullptr && b.nulls[i];
                ASSERT_EQ(s[i], a.v[i] != 0 ? x : y);
                ASSERT_EQ(f[i], x || (b.v[i] != 0 && !y));
            }
        }
        std::vector<int64_t> t(n);
        k::true_lane(a.v.data(), a.nulls.data(), static_cast<int64_t>(n), t.data());
        for (size_t i = 0; i < n; ++i) ASSERT_EQ(t[i], a.v[i] != 0 && !a.nulls[i]);
        for (bool is_null : {true, false}) {
            k::nulls_to_lane(a.nulls.data(), static_cast<int64_t>(n), is_null, t.data());
            for (size_t i = 0; i < n; ++i) ASSERT_EQ(t[i], (a.nulls[i] != 0) == is_null);
        }
    }
}

TEST(BoltNullMask, DivisionByZero) {
    const std::vector<int64_t> a{7, -7, 7, INT64_MIN, 0, 5, INT64_MIN}, b{2, 2, 0, 1, 0, -1, 3};
    std::vector<int64_t> q(a.size()), m(a.size());
    std::vector<uint8_t> z(a.size());
    const auto n = static_cast<int64_t>(a.size());
    ASSERT_TRUE(k::div_or_zero_i64(a.data(), b.data(), n, q.data()));
    EXPECT_EQ(q, (std::vector<int64_t>{3, -3, 0, INT64_MIN, 0, -5, INT64_MIN / 3}));
    k::mod_or_zero_i64(a.data(), b.data(), n, m.data());
    EXPECT_EQ(m, (std::vector<int64_t>{1, -1, 0, 0, 0, 0, INT64_MIN % 3}));
    EXPECT_TRUE(k::nulls_where_zero(b.data(), nullptr, n, z.data()));
    EXPECT_EQ(z, (std::vector<uint8_t>{0, 0, 1, 0, 1, 0, 0}));
    const std::vector<uint8_t> skip{0, 0, 1, 0, 1, 0, 0};
    EXPECT_FALSE(k::nulls_where_zero(b.data(), skip.data(), n, z.data()));
    const int64_t lo = INT64_MIN, minus = -1;
    EXPECT_FALSE(k::div_or_zero_i64(&lo, &minus, 1, q.data()));
    k::mod_or_zero_i64(&lo, &minus, 1, m.data());
    EXPECT_EQ(m[0], 0);
    const std::vector<double> d{0.0, -0.0, NAN, 1.0};
    EXPECT_TRUE(k::nulls_where_zero(d.data(), nullptr, 4, z.data()));
    EXPECT_EQ(std::vector<uint8_t>(z.begin(), z.begin() + 4), (std::vector<uint8_t>{1, 1, 0, 0}));
}

TEST(BoltNullMask, ZeroAndWiden) {
    struct Pair { uint64_t lo, hi; };
    const std::vector<uint8_t> nulls{0, 1, 0};
    std::vector<Pair> p{{1, 2}, {3, 4}, {5, 6}};
    k::zero_nulls(p.data(), nulls.data(), 3, p.data());
    EXPECT_EQ(p[0].hi, 2u); EXPECT_EQ(p[1].lo, 0u); EXPECT_EQ(p[1].hi, 0u); EXPECT_EQ(p[2].lo, 5u);
    const std::vector<int8_t> v{-128, 0, 127};
    const std::vector<int32_t> sel{2, 0, 0, 1};
    std::vector<int64_t> w(4);
    k::widen_rows(v.data(), nullptr, 3, w.data());
    EXPECT_EQ(w[0], -128); EXPECT_EQ(w[2], 127);
    k::widen_rows(v.data(), sel.data(), 4, w.data());
    EXPECT_EQ(w, (std::vector<int64_t>{127, -128, -128, 0}));
    const std::vector<uint8_t> t{0, 1, 0x80};
    k::bool_rows(t.data(), nullptr, 3, w.data());
    EXPECT_EQ(std::vector<int64_t>(w.begin(), w.begin() + 3), (std::vector<int64_t>{0, 1, 1}));
    k::bool_rows(t.data(), sel.data(), 4, w.data());
    EXPECT_EQ(w, (std::vector<int64_t>{1, 0, 0, 1}));
}
