#include <gtest/gtest.h>

#include <cstring>
#include <numeric>
#include <random>
#include <string>

#include "bolt/datetime/bolt_calendar_arith.h"
#include "bolt/kernels/bolt_int_math.h"
#include "bolt/kernels/bolt_text_spark.h"

namespace im = bolt::kernels::intmath;
using bolt::cal::AddUnit;

TEST(IntMath, GcdAndLcmAgreeWithTheStandardLibrary) {
    std::mt19937_64 rng(7);
    for (int i = 0; i < 20000; ++i) {
        const int shift = static_cast<int>(rng() % 63) + 1;
        const int64_t a = static_cast<int64_t>(rng()) >> shift, b = static_cast<int64_t>(rng()) >> (rng() % 63 + 1);
        int64_t g = -1, l = -1;
        ASSERT_TRUE(im::gcd_i64(a, b, &g));
        ASSERT_EQ(g, std::gcd(a, b)) << a << " " << b;
        const bool fits = a == 0 || b == 0 ||
                          static_cast<unsigned __int128>(im::magnitude(a)) / static_cast<uint64_t>(g) * im::magnitude(b) <= INT64_MAX;
        ASSERT_EQ(im::lcm_i64(a, b, &l), fits) << a << " " << b;
        if (fits) { ASSERT_EQ(l, a == 0 || b == 0 ? 0 : std::lcm(a, b)); }
    }
}

TEST(IntMath, AnswersPastBigintAreReported) {
    int64_t r = 0;
    EXPECT_FALSE(im::gcd_i64(INT64_MIN, 0, &r));
    EXPECT_FALSE(im::gcd_i64(INT64_MIN, INT64_MIN, &r));
    ASSERT_TRUE(im::gcd_i64(INT64_MIN, 6, &r));
    EXPECT_EQ(r, 2);
    EXPECT_FALSE(im::lcm_i64(INT64_MAX, 2, &r));
    EXPECT_FALSE(im::lcm_i64(INT64_MIN, 1, &r));
    ASSERT_TRUE(im::lcm_i64(-4, 6, &r));
    EXPECT_EQ(r, 12);
    ASSERT_TRUE(im::shl_i64(1, 62, &r));
    EXPECT_EQ(r, int64_t{1} << 62);
    EXPECT_FALSE(im::shl_i64(1, 63, &r));
    EXPECT_FALSE(im::shl_i64(2, 62, &r));
    EXPECT_FALSE(im::shl_i64(-1, 1, &r));
    EXPECT_FALSE(im::shl_i64(1, -1, &r));
    ASSERT_TRUE(im::shl_i64(0, 100, &r));
    EXPECT_EQ(r, 0);
    EXPECT_EQ(im::shr_i64(-8, 1), -4);
    EXPECT_EQ(im::shr_i64(-8, 63), -1);
    EXPECT_EQ(im::shr_i64(-8, 64), 0);
    EXPECT_EQ(im::shr_i64(8, -1), 0);
}

namespace {
constexpr int64_t kSec = 1000000, kDay = 86400 * kSec;
int64_t at(int y, int m, int d, int h = 0, int mi = 0, int s = 0, int us = 0) {
    return bolt::cal::days_from_ymd(y, m, d) * kDay + (h * 3600LL + mi * 60 + s) * kSec + us;
}
int64_t diff(AddUnit u, int64_t a, int64_t b) {
    int64_t r = INT64_MIN;
    EXPECT_TRUE(bolt::cal::diff_boundaries_us(u, a, b, &r));
    return r;
}
}  // namespace

// Recorded from DuckDB 2.0's date_diff.
TEST(UnitBoundaries, CountsTheBoundariesBetweenTwoTimes) {
    EXPECT_EQ(diff(AddUnit::Day, at(2024, 1, 5, 23), at(2024, 1, 6, 1)), 1);
    EXPECT_EQ(diff(AddUnit::Hour, at(2024, 1, 5, 23, 59), at(2024, 1, 6, 0, 1)), 1);
    EXPECT_EQ(diff(AddUnit::Month, at(2024, 1, 31), at(2024, 2, 1)), 1);
    EXPECT_EQ(diff(AddUnit::Quarter, at(2024, 3, 31), at(2024, 4, 1)), 1);
    EXPECT_EQ(diff(AddUnit::Year, at(2023, 12, 31), at(2024, 1, 1)), 1);
    EXPECT_EQ(diff(AddUnit::Year, at(2024, 1, 1), at(2023, 12, 31)), -1);
    EXPECT_EQ(diff(AddUnit::Second, at(1969, 12, 31, 23, 59, 59, 500000), at(1970, 1, 1, 0, 0, 0, 500000)), 1);
    EXPECT_EQ(diff(AddUnit::Microsecond, at(2024, 1, 1), at(2024, 1, 2)), kDay);
    EXPECT_EQ(diff(AddUnit::Week, at(2024, 1, 7), at(2024, 1, 8)), 0);
    EXPECT_EQ(diff(AddUnit::Week, at(2024, 1, 3), at(2024, 1, 10)), 1);
    EXPECT_EQ(diff(AddUnit::Week, at(2024, 1, 10), at(2024, 1, 3)), -1);
    EXPECT_EQ(diff(AddUnit::Week, at(1969, 12, 30), at(1970, 1, 5)), 0);
    int64_t r = 0;
    EXPECT_FALSE(bolt::cal::diff_boundaries_us(AddUnit::Microsecond, INT64_MIN, INT64_MAX, &r));
}

TEST(UnitAt, TakesOneCodePointFromEitherEnd) {
    const std::string s = "a\xC3\xA9\xE2\x82\xAC";   // a é €
    const auto unit = [&](int64_t n) {
        uint32_t b = 9, e = 9;
        bolt::kernels::text::unit_at(s.data(), static_cast<uint32_t>(s.size()), n, &b, &e);
        return s.substr(b, e - b);
    };
    EXPECT_EQ(unit(1), "a");
    EXPECT_EQ(unit(2), "\xC3\xA9");
    EXPECT_EQ(unit(3), "\xE2\x82\xAC");
    EXPECT_EQ(unit(-1), "\xE2\x82\xAC");
    EXPECT_EQ(unit(-3), "a");
    EXPECT_EQ(unit(0) + unit(4) + unit(-4) + unit(INT64_MIN) + unit(INT64_MAX), "");
}
