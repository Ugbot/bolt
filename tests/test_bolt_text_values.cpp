// Text cells into typed columns, and the types a file's columns have.
#include "bolt/ingest/bolt_text_values.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "bolt/kernels/bolt_date.h"

using namespace bolt;
using namespace bolt::ingest;
using namespace bolt::ingest::textval;

namespace {

struct Column {
    std::string       text;
    std::vector<Cell> cells;
    void add(const std::string& v, CellKind k = CellKind::Text) {
        const uint32_t off = static_cast<uint32_t>(text.size());
        text += v;
        text += ',';
        cells.push_back(Cell{off, static_cast<uint32_t>(v.size()), off, k, 0, {0, 0}});
    }
    void null() { cells.push_back(Cell{0, 0, 0, CellKind::Null, 0, {0, 0}}); }
    uint32_t n() const { return static_cast<uint32_t>(cells.size()); }
};
Column col(std::initializer_list<const char*> vs, CellKind k = CellKind::Text) {
    Column c;
    for (const char* v : vs) { if (v == nullptr) c.null(); else c.add(v, k); }
    return c;
}

template <class T>
std::vector<T> read(Column& c, Target to, const Rules& r, std::string* got) {
    std::vector<T> out(c.n());
    std::vector<Got> g(c.n());
    const uint32_t bad = convert(c.cells.data(), c.n(), Bytes{c.text.data(), nullptr}, to, r, out.data(), g.data());
    uint32_t count = 0;
    got->clear();
    for (Got x : g) { got->push_back(x == Got::Value ? 'v' : x == Got::Null ? '-' : 'x'); count += x == Got::Misfit; }
    EXPECT_EQ(bad, count);
    return out;
}

Target of(BoltType t, uint8_t p = 0, uint8_t s = 0) { Target x; x.type = t; x.precision = p; x.scale = s; return x; }

Target guess(std::initializer_list<const char*> vs, const Guess& g = {}) {
    Column c = col(vs);
    Profile all{};
    for (uint32_t i = 0; i < c.n(); ++i) {   // one profile a value, merged: the order cannot matter
        Profile one{};
        classify(&c.cells[i], 1, Bytes{c.text.data(), nullptr}, g, &one);
        all.merge(one);
    }
    Profile whole{};
    classify(c.cells.data(), c.n(), Bytes{c.text.data(), nullptr}, g, &whole);
    const Target a = resolve(all, g), b = resolve(whole, g);
    EXPECT_EQ(a.type, b.type);
    EXPECT_EQ(a.scale, b.scale);
    return b;
}

}  // namespace

TEST(TextValues, Integers) {
    std::string got;
    Column c = col({"0", "-1", "+7", "123456789", "9223372036854775807", "-9223372036854775808", "9223372036854775808", "", "-", " 1", "1.0", "12a", nullptr,
                    "00000000000000000000000042", "1234567812345678", "1234567:"});
    const auto v = read<int64_t>(c, of(BoltType::Int64), {}, &got);
    EXPECT_EQ(got, "vvvvvvx-xxxx-vvx");
    EXPECT_EQ(v[1], -1);
    EXPECT_EQ(v[2], 7);
    EXPECT_EQ(v[4], INT64_MAX);
    EXPECT_EQ(v[5], INT64_MIN);
    EXPECT_EQ(v[13], 42);
    EXPECT_EQ(v[14], 1234567812345678);
    Column small = col({"127", "128", "-128", "-129"});
    const auto t = read<int8_t>(small, of(BoltType::Int8), {}, &got);
    EXPECT_EQ(got, "vxvx");
    EXPECT_EQ(t[1], 0);
    EXPECT_EQ(t[2], -128);
}

TEST(TextValues, Decimals) {
    std::string got;
    Column c = col({"1.5", "-0.05", "12", "1.005", "1.004", "1,234.5", "1e2", "99999999.99", "100000000", ".5", "5.", "", ".", "-", "1.2.3"});
    const auto v = read<int64_t>(c, of(BoltType::Decimal64, 10, 2), {}, &got);
    EXPECT_EQ(got, "vvvvvvvvxvv-xxx");
    EXPECT_EQ(v[0], 150);
    EXPECT_EQ(v[1], -5);
    EXPECT_EQ(v[3], 101);
    EXPECT_EQ(v[4], 100);
    EXPECT_EQ(v[5], 123450);
    EXPECT_EQ(v[6], 10000);
    EXPECT_EQ(v[7], 9999999999);
    Rules exact;
    exact.exact = true;
    Column e = col({"1.50", "1.500", "1.505"});
    read<int64_t>(e, of(BoltType::Decimal64, 10, 2), exact, &got);
    EXPECT_EQ(got, "vvx");
    struct Wide { uint64_t lo, hi; };
    Column w = col({"-1.5", "12345678901234567890123456789012345678", "123456789012345678901234567890123456789"});
    const auto x = read<Wide>(w, of(BoltType::Decimal128, 38, 0), {}, &got);
    EXPECT_EQ(got, "vvx");
    EXPECT_EQ(x[0].lo, static_cast<uint64_t>(-2));
    EXPECT_EQ(x[0].hi, UINT64_MAX);
}

// The fast path against the general one, which an exponent of zero asks for.
TEST(TextValues, WideDecimals) {
    struct Wide { uint64_t lo, hi; };
    uint64_t seed = 5;
    const auto draw = [&seed](uint32_t n) { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return static_cast<uint32_t>(seed >> 33) % n; };
    for (uint8_t scale : {uint8_t{0}, uint8_t{1}, uint8_t{16}, uint8_t{19}, uint8_t{20}, uint8_t{30}, uint8_t{38}}) {
        Column fast, slow;
        for (int i = 0; i < 4000; ++i) {
            const char* sign[] = {"", "", "-", "+"};
            std::string v = sign[draw(4)];
            const uint32_t whole = draw(22), frac = draw(24);
            for (uint32_t k = 0; k < whole; ++k) v += static_cast<char>('0' + (draw(5) == 0 ? 9 : draw(10)));
            if (frac != 0) v += '.';
            for (uint32_t k = 0; k < frac; ++k) v += static_cast<char>('0' + (draw(5) == 0 ? 9 : draw(10)));
            fast.add(v);
            slow.add(whole + frac == 0 ? v : v + "e0");
        }
        std::string a, b;
        const auto x = read<Wide>(fast, of(BoltType::Decimal128, 38, scale), {}, &a);
        const auto y = read<Wide>(slow, of(BoltType::Decimal128, 38, scale), {}, &b);
        EXPECT_EQ(a, b);
        for (size_t i = 0; i < x.size(); ++i) {
            ASSERT_TRUE(x[i].lo == y[i].lo && x[i].hi == y[i].hi)
                << "scale " << int{scale} << ": " << std::string(slow.text.data() + slow.cells[i].off, slow.cells[i].len);
        }
    }
}

TEST(TextValues, DoublesAreTheNearest) {
    std::string got;
    Column c;
    std::vector<double> want;
    uint64_t seed = 11;
    for (int i = 0; i < 20000; ++i) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        char b[64];
        if (i % 3 == 0) std::snprintf(b, sizeof b, "%.*f", static_cast<int>(seed >> 60), static_cast<double>(static_cast<int64_t>(seed)) / 1e12);
        else if (i % 3 == 1) std::snprintf(b, sizeof b, "%.17g", std::ldexp(static_cast<double>(seed >> 11), static_cast<int>(seed % 200) - 150));
        else std::snprintf(b, sizeof b, "%s%llu.%llu", (seed & 1) ? "-" : "", static_cast<unsigned long long>(seed >> 40), static_cast<unsigned long long>(seed % 100000));
        c.add(b);
        want.push_back(std::strtod(b, nullptr));
    }
    const auto v = read<double>(c, of(BoltType::Float64), {}, &got);
    EXPECT_EQ(got, std::string(want.size(), 'v'));
    for (size_t i = 0; i < want.size(); ++i) ASSERT_EQ(v[i], want[i]) << c.text.substr(c.cells[i].off, c.cells[i].len);
    Column s = col({"NaN", "Infinity", "-Infinity", "1e400", "-1e-400", " 2.5 ", "1d", "nan", "inf", "0x10", "1e", "abc", "-0"});
    const auto w = read<double>(s, of(BoltType::Float64), {}, &got);
    EXPECT_EQ(got, "vvvvvvvxxxxxv");
    EXPECT_TRUE(std::isnan(w[0]));
    EXPECT_TRUE(std::isinf(w[3]));
    EXPECT_EQ(w[4], 0.0);
    EXPECT_EQ(w[5], 2.5);
    EXPECT_TRUE(std::signbit(w[12]));
}

TEST(TextValues, DatesAndTimes) {
    std::string got;
    Rules iso;
    iso.loose_dates = false;
    Column c = col({"2024-02-29", "2023-02-29", "1969-12-31", "2024-1-5", "2024-13-01", "20240101", "0001-01-01"});
    const auto d = read<int32_t>(c, of(BoltType::Date32), iso, &got);
    EXPECT_EQ(got, "vxvxxxv");
    EXPECT_EQ(d[0], 19782);
    EXPECT_EQ(d[2], -1);
    read<int32_t>(c, of(BoltType::Date32), {}, &got);
    EXPECT_EQ(got, "vxvvxxv");
    Column t = col({"2024-01-05 10:02:03", "2024-01-05T10:02:03.5", "1969-12-31 23:59:59.999999999", "2024-01-05", "2024-01-05 25:00:00", "2024-01-05T10:02:03Z",
                    "2024-01-05 10:02:03+02:00"});
    const auto u = read<int64_t>(t, of(BoltType::Timestamp), {}, &got);
    EXPECT_EQ(got, "vvvvxvv");
    EXPECT_EQ(u[0], 1704448923000000);
    EXPECT_EQ(u[1], 1704448923500000);
    EXPECT_EQ(u[2], -1);
    EXPECT_EQ(u[5], u[0]);
    EXPECT_EQ(u[6], u[0] - 7200000000);
    dtfmt::Pattern p;
    ASSERT_EQ(dtfmt::compile("dd/MM/yyyy", 10, &p), dtfmt::CompileStatus::Ok);
    Rules own;
    own.date_pattern = &p;
    Column o = col({"29/02/2024", "31/12/1969", "2024-02-29"});
    const auto q = read<int32_t>(o, of(BoltType::Date32), own, &got);
    EXPECT_EQ(got, "vvx");
    EXPECT_EQ(q[0], 19782);
    EXPECT_EQ(q[1], -1);
}

TEST(TextValues, EveryDayOfFourCenturies) {
    Column c;
    std::vector<int64_t> want;
    for (int64_t d = -73049; d < 73049; ++d) {
        const auto y = kernels::date::civil_from_days32(static_cast<int32_t>(d));
        char b[16];
        std::snprintf(b, sizeof b, "%04d-%02d-%02d", y.y, static_cast<int>(y.m), static_cast<int>(y.d));
        c.add(b);
        want.push_back(d);
    }
    std::string got;
    const auto v = read<int32_t>(c, of(BoltType::Date32), {}, &got);
    EXPECT_EQ(got, std::string(want.size(), 'v'));
    for (size_t i = 0; i < want.size(); ++i) ASSERT_EQ(v[i], want[i]);
}

TEST(TextValues, Strings) {
    Column c = col({"short", "a value longer than twelve bytes", nullptr, "NULL"});
    const std::string built = "rebuilt from a quoted field";
    std::string scratch = "xx" + built;
    Cell r = c.cells[1];
    r.off = 2;
    r.len = static_cast<uint32_t>(built.size());
    r.flags = cell_flag::kScratch;
    c.cells.push_back(r);
    c.cells[1] = c.cells[0];
    Rules rules;
    rules.null_text = Name{"NULL", 4};
    std::vector<StringView> out(5);
    std::vector<Got> got(5);
    EXPECT_EQ(convert(c.cells.data(), 5, Bytes{c.text.data(), scratch.data()}, Target{}, rules, out.data(), got.data()), 0u);
    EXPECT_EQ(got[2], Got::Null);
    EXPECT_EQ(got[3], Got::Null);
    EXPECT_EQ(out[0].length, 5u);
    EXPECT_EQ(out[4].length, built.size());
    EXPECT_EQ(std::string(c.text.data() + out[4].ref.offset, out[4].length), built);
    EXPECT_EQ(out[4].ref.offset, r.home);
}

TEST(TextValues, Booleans) {
    std::string got;
    Target b = of(BoltType::Int64);
    b.boolean = true;
    Column c = col({"true", "FALSE", "True", "yes", "1", "fals3", ""});
    const auto v = read<int64_t>(c, b, {}, &got);
    EXPECT_EQ(got, "vvvxxx-");
    EXPECT_EQ(v[0], 1);
    EXPECT_EQ(v[1], 0);
}

TEST(TextValues, JsonKindsKeepTheirTypes) {
    std::string got;
    Rules r;
    r.typed_text = true;
    Column c;
    c.add("12", CellKind::Int);
    c.add("1.5", CellKind::Float);
    c.add("12", CellKind::Text);
    c.add("true", CellKind::True);
    c.add("NaN", CellKind::Text);
    c.add("{\"a\":1}", CellKind::Nested);
    read<int64_t>(c, of(BoltType::Int64), r, &got);
    EXPECT_EQ(got, "vxxxxx");
    read<double>(c, of(BoltType::Float64), r, &got);
    EXPECT_EQ(got, "vvxxvx");
    read<uint8_t>(c, of(BoltType::Bool), r, &got);
    EXPECT_EQ(got, "xxxvxx");
    read<int64_t>(c, of(BoltType::Timestamp), r, &got);
    EXPECT_EQ(got, "vxxxxx");
    read<StringView>(c, Target{}, r, &got);
    EXPECT_EQ(got, "vvvvvv");
}

TEST(TextTypes, TheNarrowestThatHoldsAll) {
    EXPECT_EQ(guess({"1", "2"}).type, BoltType::Int64);
    EXPECT_EQ(guess({nullptr, nullptr}).type, BoltType::Utf8);
    EXPECT_EQ(guess({"1", "x"}).type, BoltType::Utf8);
    const Target d = guess({"1.5", "22.125", "7"});
    EXPECT_EQ(d.type, BoltType::Decimal64);
    EXPECT_EQ(d.scale, 3);
    EXPECT_EQ(guess({"1.5", "12345678901234567890"}).type, BoltType::Decimal128);
    EXPECT_EQ(guess({"18446744073709551616"}).type, BoltType::Decimal128);
    EXPECT_EQ(guess({"1.5", "1e5"}).type, BoltType::Float64);
    EXPECT_EQ(guess({"1", "NaN"}).type, BoltType::Float64);
    EXPECT_EQ(guess({"2024-01-01", nullptr}).type, BoltType::Date32);
    EXPECT_EQ(guess({"2024-01-01", "2024-01-01 10:00:00"}).type, BoltType::Timestamp);
    EXPECT_EQ(guess({"2024-01-01", "7"}).type, BoltType::Utf8);
    EXPECT_EQ(guess({"2024-1-1"}).type, BoltType::Utf8);
    EXPECT_TRUE(guess({"true", "False"}).boolean);
    EXPECT_EQ(guess({"true", "1"}).type, BoltType::Utf8);
    EXPECT_EQ(guess({" 1"}).type, BoltType::Utf8);
    EXPECT_EQ(guess({"nan"}).type, BoltType::Utf8);
    EXPECT_EQ(guess({"-"}).type, BoltType::Utf8);
    EXPECT_EQ(guess({"1f"}).type, BoltType::Utf8);
}

TEST(TextTypes, LooseAndSmall) {
    Guess g;
    g.fraction_decimal = false;
    g.small_ints = true;
    g.loose = true;
    EXPECT_EQ(guess({"1", "2"}, g).type, BoltType::Int32);
    EXPECT_EQ(guess({"1", "3000000000"}, g).type, BoltType::Int64);
    EXPECT_EQ(guess({"1", "18446744073709551616"}, g).type, BoltType::Decimal128);
    EXPECT_EQ(guess({"1", "2.5"}, g).type, BoltType::Float64);
    EXPECT_EQ(guess({" 1 "}, g).type, BoltType::Float64);
    EXPECT_EQ(guess({"1d"}, g).type, BoltType::Float64);
    EXPECT_EQ(guess({"2024-1-5"}, g).type, BoltType::Timestamp);
    EXPECT_EQ(guess({"2024-01-05T10:02:03Z"}, g).type, BoltType::Timestamp);
}

TEST(TextValues, JsonKindsDecideTheType) {
    Guess g;
    g.fraction_decimal = false;
    g.rules.typed_text = true;
    const auto of_cells = [&g](std::initializer_list<std::pair<const char*, CellKind>> vs) {
        Column c;
        for (const auto& [v, k] : vs) c.add(v, k);
        Profile p{};
        classify(c.cells.data(), c.n(), Bytes{c.text.data(), nullptr}, g, &p);
        const Target t = resolve(p, g);
        std::string got;
        Rules r = g.rules;
        r.exact = true;
        if (t.type == BoltType::Utf8) read<StringView>(c, t, r, &got);
        else if (t.type == BoltType::Date32) read<int32_t>(c, t, r, &got);
        else read<int64_t>(c, t, r, &got);
        EXPECT_EQ(got.find('x'), std::string::npos) << got;   // the type guessed holds every value
        EXPECT_EQ(got.find('-'), std::string::npos) << got;   // and none of them reads as NULL
        return t;
    };
    using K = CellKind;
    EXPECT_EQ(of_cells({{"1", K::Text}, {"2", K::Text}}).type, BoltType::Utf8);
    EXPECT_EQ(of_cells({{"true", K::Text}}).type, BoltType::Utf8);
    EXPECT_EQ(of_cells({{"", K::Text}}).type, BoltType::Utf8);
    EXPECT_EQ(of_cells({{"NaN", K::Text}}).type, BoltType::Utf8);
    EXPECT_EQ(of_cells({{"1", K::Int}, {"2", K::Text}}).type, BoltType::Utf8);
    EXPECT_EQ(of_cells({{"1", K::Int}, {"[1]", K::Nested}}).type, BoltType::Utf8);
    EXPECT_EQ(of_cells({{"1", K::Int}, {"true", K::True}}).type, BoltType::Utf8);
    EXPECT_EQ(of_cells({{"1", K::Int}, {"-2", K::Int}}).type, BoltType::Int64);
    EXPECT_EQ(of_cells({{"1", K::Int}, {"1e3", K::Float}, {"1.5", K::Float}}).type, BoltType::Float64);
    EXPECT_EQ(of_cells({{"2024-01-05", K::Text}}).type, BoltType::Date32);
    EXPECT_EQ(of_cells({{"2024-01-05", K::Text}, {"2024-01-05T10:00:00", K::Text}}).type, BoltType::Timestamp);
    EXPECT_EQ(of_cells({{"2024-01-05", K::Text}, {"20240105", K::Int}}).type, BoltType::Utf8);
    EXPECT_TRUE(of_cells({{"true", K::True}, {"false", K::False}}).boolean);
}

TEST(TextValues, NestedColumnsHoldObjectsOrArrays) {
    Guess g;
    g.rules.typed_text = true;
    Column c;
    c.add("{\"a\":1}", CellKind::Nested);
    c.add("{\"b\":\"longer than twelve\"}", CellKind::Nested);
    Profile p{};
    classify(c.cells.data(), c.n(), Bytes{c.text.data(), nullptr}, g, &p);
    EXPECT_EQ(resolve(p, g).nested, Nest::Object);
    c.add("[1]", CellKind::Nested);
    c.add("{", CellKind::Text);
    std::string got;
    Target t;
    t.nested = Nest::Object;
    read<StringView>(c, t, g.rules, &got);
    EXPECT_EQ(got.substr(got.size() - 2), "xx") << got;
    EXPECT_EQ(got.find('x'), got.size() - 2) << got;
    classify(c.cells.data(), c.n(), Bytes{c.text.data(), nullptr}, g, &p);
    EXPECT_EQ(resolve(p, g).type, BoltType::Utf8);
    EXPECT_EQ(resolve(p, g).nested, Nest::None);
}

TEST(TextTypes, TightDecimalsAndTextAlone) {
    Guess g;
    g.tight = true;
    const Target t = guess({"2.5", "-31.25"}, g);
    EXPECT_EQ(t.type, BoltType::Decimal128);
    EXPECT_EQ(t.precision, 4);
    EXPECT_EQ(t.scale, 2);
    EXPECT_EQ(guess({"18446744073709551616"}, g).precision, 20);
    EXPECT_EQ(guess({"17."}, g).type, BoltType::Decimal128);
    EXPECT_EQ(guess({"17."}, g).scale, 0);
    g.as_text = true;
    g.rules.typed_text = true;
    Column c;
    c.add("1", CellKind::Int);
    c.add("true", CellKind::True);
    Profile p{};
    classify(c.cells.data(), c.n(), Bytes{c.text.data(), nullptr}, g, &p);
    EXPECT_EQ(resolve(p, g).type, BoltType::Utf8);
}

TEST(TextValues, BinaryAsBytesOrInBase64) {
    std::string got;
    Rules r;
    r.typed_text = r.base64 = true;
    Column c = col({"YWJj", "YWI=", "YQ==", "", " YWJj YWJj ", "YWJjZGVmZ2hpamtsbW5vcHFy", "YWJ", "YW=j", "YWI=YWI=", "Y===", "YW.j", "2024/01/05"});
    c.add("1234", CellKind::Int);
    std::vector<Got> g(c.n());
    const std::string before = c.text;
    EXPECT_EQ(find_misfits(c.cells.data(), c.n(), Bytes{c.text.data(), nullptr}, of(BoltType::Binary), r, g.data()), 7u);
    EXPECT_EQ(c.text, before);
    const auto v = read<StringView>(c, of(BoltType::Binary), r, &got);
    EXPECT_EQ(got, "vvvvvvxxxxxxx");
    const auto text = [&](size_t i) { return std::string(v[i].length <= 12 ? v[i].prefix : c.text.data() + v[i].ref.offset, v[i].length); };
    EXPECT_EQ(text(0) + "," + text(1) + "," + text(2) + "," + text(3) + "," + text(4), "abc,ab,a,,abcabc");
    EXPECT_EQ(text(5), "abcdefghijklmnopqr");
    Column plain = col({"YWJj", "\x01"});
    read<StringView>(plain, of(BoltType::Binary), {}, &got);
    EXPECT_EQ(got, "vv");
    EXPECT_FALSE(text_can_misfit(of(BoltType::Binary), {}));
}

TEST(TextValues, SpellingsOfTheirOwn) {
    std::string got;
    Rules r;
    read<double>(*std::make_unique<Column>(col({"Inf", "+NaN", "-NaN"})), of(BoltType::Float64), r, &got);
    EXPECT_EQ(got, "xvv");
    r.pos_inf = Name{"big", 3};
    read<double>(*std::make_unique<Column>(col({"big", "Infinity", "-big"})), of(BoltType::Float64), r, &got);
    EXPECT_EQ(got, "vvx");
    dtfmt::Pattern p;
    ASSERT_EQ(dtfmt::compile("dd/MM/yyyy HH:mm", 16, &p), dtfmt::CompileStatus::Ok);
    r.ntz_pattern = &p;
    Column c = col({"05/01/2024 10:02", "2024-01-05"});
    EXPECT_EQ(read<int64_t>(c, of(BoltType::TimestampNtz), r, &got)[0], 1704448920000000);
    EXPECT_EQ(got, "vx");
    read<int64_t>(c, of(BoltType::Timestamp), r, &got);
    EXPECT_EQ(got, "xv");
    Column z = col({"2024-01-05T10:02:03Z", "2024-01-05 10:02:03 Europe/Paris", "2024-01-05 10:02", "2024-01-05T"});
    read<int64_t>(z, of(BoltType::TimestampNtz), {}, &got);
    EXPECT_EQ(got, "xxvx");
    read<int64_t>(z, of(BoltType::Timestamp), {}, &got);
    EXPECT_EQ(got, "vvvx");
    Column n = col({"7"}, CellKind::Int);
    read<int64_t>(n, of(BoltType::TimestampNtz), {}, &got);   // a wall clock counts from no instant
    EXPECT_EQ(got, "x");
}

TEST(TextTypes, WhatSaysNothing) {
    Guess g;
    EXPECT_EQ(guess({"\"", "1"}, g).type, BoltType::Utf8);
    g.rules.typed_text = true;
    for (const bool null : {false, true}) {
        g.rules.empty_null = null;
        Column c;
        c.add("", CellKind::Text);
        c.add("5", CellKind::Int);
        Profile p{};
        classify(c.cells.data(), c.n(), Bytes{c.text.data(), nullptr}, g, &p);
        EXPECT_EQ(resolve(p, g).type, null ? BoltType::Int64 : BoltType::Utf8);
        std::string got;
        read<int64_t>(c, of(BoltType::Int64), g.rules, &got);
        EXPECT_EQ(got, null ? "-v" : "xv");
        read<StringView>(c, Target{}, g.rules, &got);
        EXPECT_EQ(got, "vv");
    }
    Guess loose;
    loose.loose = true;
    EXPECT_EQ(guess({"2024-01"}, loose).type, BoltType::Timestamp);   // a month is no day
    EXPECT_EQ(guess({"2024-1-5"}, loose).type, BoltType::Timestamp);
    EXPECT_EQ(guess({"2024-01-05"}, loose).type, BoltType::Date32);
}
