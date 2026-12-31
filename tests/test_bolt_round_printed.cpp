// Rounding a DOUBLE by the digits it prints as (G2CHK-1561). Expected values are java.math.BigDecimal's over Double.toString.
#include <gtest/gtest.h>

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "bolt/kernels/bolt_round_printed.h"

namespace pr = bolt::kernels::printed;
using bolt::kernels::decimal::Decimal128;

namespace {

// The same by decimal text alone: every digit of the printed number, cut at `places` and rounded.
std::string by_text(double x, int places, bool even) {
    char buf[1200];
    const auto r = std::to_chars(buf, buf + sizeof buf, std::fabs(x), std::chars_format::scientific);
    std::string digits;
    const char* e = buf;
    for (; e < r.ptr && *e != 'e'; ++e) if (*e != '.') digits.push_back(*e);
    const int point = 1 + std::atoi(std::string(e + 1, static_cast<const char*>(r.ptr)).c_str());   // digits before the decimal point
    const int keep = point + places;
    if (keep < 0) return "0";
    while (static_cast<int>(digits.size()) < keep) digits.push_back('0');
    std::string kept = "0" + digits.substr(0, static_cast<std::size_t>(keep));
    const std::string rest = digits.substr(static_cast<std::size_t>(keep));
    const bool half = !rest.empty() && rest[0] == '5' && rest.find_first_not_of('0', 1) == std::string::npos;
    const bool up = half ? (!even || ((kept.back() - '0') & 1) != 0) : !rest.empty() && rest[0] >= '5';
    for (std::size_t i = kept.size(); up && i-- > 0;) {
        if (kept[i] != '9') { ++kept[i]; break; }
        kept[i] = '0';
    }
    const std::size_t first = kept.find_first_not_of('0');
    return first == std::string::npos ? "0" : (x < 0 ? "-" : "") + kept.substr(first);
}

std::string text_of(Decimal128 v) {
    const bool neg = v.hi < 0;
    if (neg) v = bolt::kernels::decimal::d128_neg(v);
    unsigned __int128 u = (static_cast<unsigned __int128>(static_cast<std::uint64_t>(v.hi)) << 64) | static_cast<std::uint64_t>(v.lo);
    std::string s;
    do { s.insert(s.begin(), static_cast<char>('0' + static_cast<int>(u % 10))); u /= 10; } while (u != 0);
    return (neg ? "-" : "") + s;
}

std::uint64_t bits(double x) { std::uint64_t b; std::memcpy(&b, &x, 8); return b; }

void both_agree(double x, int places) {
    for (const bool even : {false, true}) {
        const std::string want = by_text(x, places, even) + "e" + std::to_string(-places);
        const double got = pr::round_f64(x, places, even ? pr::Tie::Even : pr::Tie::Away);
        ASSERT_EQ(bits(got), bits(std::strtod(want.c_str(), nullptr) + 0.0)) << x << " to " << places << (even ? " even" : "") << ", want " << want;
    }
    if (places < 0 || places > 38) return;
    Decimal128 v;
    const std::string want = by_text(x, places, false);
    const bool fits = want.size() - (want[0] == '-' ? 1u : 0u) <= 38;
    if (!fits) return;   // the caller's precision refuses it
    ASSERT_TRUE(pr::unscaled_f64(x, places, &v)) << x;
    ASSERT_EQ(text_of(v), want) << x << " at " << places;
}

TEST(RoundPrinted, Known) {
    EXPECT_EQ(pr::round_f64(1.255, 2, pr::Tie::Away), 1.26);
    EXPECT_EQ(pr::round_f64(1.255, 2, pr::Tie::Even), 1.26);
    EXPECT_EQ(pr::round_f64(1.245, 2, pr::Tie::Even), 1.24);
    EXPECT_EQ(pr::round_f64(-2.675, 2, pr::Tie::Away), -2.68);
    EXPECT_EQ(pr::round_f64(2.5, 0, pr::Tie::Away), 3.0);
    EXPECT_EQ(pr::round_f64(2.5, 0, pr::Tie::Even), 2.0);
    EXPECT_EQ(pr::round_f64(1250.0, -2, pr::Tie::Away), 1300.0);
    EXPECT_EQ(pr::round_f64(1250.0, -2, pr::Tie::Even), 1200.0);
    EXPECT_EQ(pr::round_f64(0.49999999999999994, 0, pr::Tie::Away), 0.0);
    EXPECT_FALSE(std::signbit(pr::round_f64(-0.001, 2, pr::Tie::Away)));
    EXPECT_FALSE(std::signbit(pr::round_f64(-0.0, 2, pr::Tie::Away)));
    EXPECT_TRUE(std::isnan(pr::round_f64(NAN, 2, pr::Tie::Away)));
    EXPECT_EQ(pr::round_f64(-INFINITY, 2, pr::Tie::Away), -INFINITY);
    EXPECT_EQ(pr::round_f64(1.7976931348623157e308, 400, pr::Tie::Away), 1.7976931348623157e308);
    Decimal128 v;
    ASSERT_TRUE(pr::unscaled_f64(0.1, 38, &v));
    EXPECT_EQ(text_of(v), "1" + std::string(37, '0'));
    ASSERT_TRUE(pr::unscaled_f64(1e22, 10, &v));
    EXPECT_EQ(text_of(v), "1" + std::string(32, '0'));
    EXPECT_FALSE(pr::unscaled_f64(1e38, 0, &v));
    EXPECT_FALSE(pr::unscaled_f64(NAN, 2, &v));
    EXPECT_FALSE(pr::unscaled_f64(INFINITY, 2, &v));
}

TEST(RoundPrinted, AgreesWithDecimalText) {
    std::mt19937_64 rng(1561);
    for (int i = 0; i < 200000; ++i) {
        const int places = static_cast<int>(rng() % 12);
        // a tie in print, one digit past `places`
        const double tie = std::strtod((std::to_string(rng() % 10000000) + "5e" + std::to_string(-places - 1)).c_str(), nullptr);
        both_agree((i & 1) != 0 ? -tie : tie, places);
        both_agree(std::nextafter(tie, INFINITY), places);
        both_agree(std::nextafter(tie, -INFINITY), places);
        if (HasFatalFailure()) return;
    }
    for (int i = 0; i < 200000; ++i) {
        double x = 0.0;
        const std::uint64_t b = rng();
        std::memcpy(&x, &b, 8);
        if (std::isfinite(x) && x != 0.0) both_agree(x, static_cast<int>(rng() % 60) - 20);
        x = std::ldexp(static_cast<double>(static_cast<std::int64_t>(rng())), -static_cast<int>(rng() % 90));
        if (x != 0.0) both_agree(x, static_cast<int>(rng() % 39));
        if (HasFatalFailure()) return;
    }
}

TEST(RoundPrinted, ColumnsAreTheirRows) {
    std::mt19937_64 rng(7);
    std::vector<double> in(4099), out(4099);
    for (int places = -3; places <= 24; ++places) {
        for (auto& x : in) {
            const auto k = rng();
            x = (k & 7) == 0 ? static_cast<double>(k >> 40) + 0.5 : (k & 7) == 1 ? NAN : (k & 7) == 2 ? -0.0 : static_cast<double>(static_cast<std::int64_t>(k)) * 1e-14;
        }
        for (const auto tie : {pr::Tie::Away, pr::Tie::Even}) {
            pr::round_f64_col(in.data(), static_cast<std::int64_t>(in.size()), places, tie, out.data());
            for (std::size_t i = 0; i < in.size(); ++i) {
                const double want = pr::round_f64(in[i], places, tie);
                ASSERT_TRUE(bits(out[i]) == bits(want) || (std::isnan(out[i]) && std::isnan(want))) << in[i] << " to " << places;
            }
        }
    }
}

}  // namespace
