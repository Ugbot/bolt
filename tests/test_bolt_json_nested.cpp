// from_json over nested types: what fits, what reads NULL, and which texts count as not fitting (bolt_json_spark_nested.h).
#include <gtest/gtest.h>

#include <cstring>
#include <string>
#include <vector>

#include "bolt/datetime/bolt_datetime_fmt.h"
#include "bolt/ingest/bolt_text_values.h"
#include "bolt/kernels/bolt_json_spark_nested.h"
#include "bolt/kernels/bolt_nested_text.h"

namespace {

using bolt::BoltType;
namespace jk = bolt::kernels::jsonspark;
namespace nr = bolt::nested_row;
namespace tv = bolt::ingest::textval;

struct Shape {
    std::vector<nr::TypeNode>  nodes;
    std::vector<jk::NodeMeta>  meta;
    jk::Tree                   tree{};

    std::uint16_t add(BoltType t, const char* name) {
        nr::TypeNode n{};
        n.type = t;
        n.nullable = 1;
        n.fixed_bytes = t == BoltType::Bool ? 1 : t == BoltType::Date32 || t == BoltType::Int32 ? 4 : t == BoltType::Timestamp || t == BoltType::TimestampNtz ? 8 : 0;
        nodes.push_back(n);
        meta.push_back(jk::NodeMeta{name, static_cast<std::uint8_t>(std::strlen(name)), 0});
        return static_cast<std::uint16_t>(nodes.size() - 1);
    }
    void kids(std::uint16_t at, std::uint16_t first, std::uint16_t n) { nodes[at].first_child = first; nodes[at].n_children = n; }
    const jk::Tree& view(const tv::Rules* rules) {
        tree.t.nodes = nodes.data();
        tree.t.n = static_cast<decltype(tree.t.n)>(nodes.size());
        tree.meta = meta.data();
        tree.tz = bolt::tz::kUtc;
        tree.read_time = &tv::read_time;
        tree.time_rules = rules;
        return tree;
    }
};

// struct<n:int, v:leaf, raw:string>, struct<a:array<leaf>>, struct<m:map<string,leaf>>, struct<z:array<struct<v:leaf>>>
Shape flat(BoltType leaf) {
    Shape s;
    s.add(BoltType::Struct, "");
    s.kids(0, 1, 3);
    s.add(BoltType::Int32, "n");
    s.add(leaf, "v");
    s.add(BoltType::Utf8, "raw");
    return s;
}
Shape listed(BoltType leaf) {
    Shape s;
    s.add(BoltType::Struct, "");
    s.kids(0, 1, 1);
    s.kids(s.add(BoltType::List, "a"), 2, 1);
    s.add(leaf, "element");
    return s;
}
Shape mapped(BoltType leaf) {
    Shape s;
    s.add(BoltType::Struct, "");
    s.kids(0, 1, 1);
    s.kids(s.add(BoltType::Map, "m"), 2, 1);
    const auto e = s.add(BoltType::Struct, "entries");
    s.kids(e, 3, 2);
    s.nodes[e].nullable = 0;
    s.nodes[s.add(BoltType::Utf8, "key")].nullable = 0;
    s.add(leaf, "value");
    return s;
}
Shape records(BoltType leaf) {
    Shape s;
    s.add(BoltType::Struct, "");
    s.kids(0, 1, 1);
    s.kids(s.add(BoltType::List, "z"), 2, 1);
    s.kids(s.add(BoltType::Struct, "element"), 3, 1);
    s.add(leaf, "v");
    return s;
}

// The value as JSON again, "NULL" for none, with "!" before it when something did not fit. The check without a value must agree.
std::string read(Shape& s, const std::string& json, const tv::Rules& rules = tv::Rules{}, std::uint32_t raw = ~0u) {
    const jk::Tree& t = s.view(&rules);
    s.tree.raw_field = raw;
    std::vector<std::uint8_t> room(json.size() * 64 + 4096);
    std::uint32_t len = 0;
    bool misfit = false;
    const auto* text = reinterpret_cast<const std::uint8_t*>(json.data());
    const auto n = static_cast<std::uint32_t>(json.size());
    const int rc = jk::from_json(t, 0, text, n, room.data(), static_cast<std::uint32_t>(room.size()), &len, jk::ParseRules{}, &misfit);
    EXPECT_GE(rc, 0) << json;
    if (raw == ~0u && rc == 1) EXPECT_EQ(jk::json_fits(t, 0, text, n, jk::ParseRules{}), !misfit) << json;
    if (rc != 1) return misfit ? "!NULL" : "NULL";
    std::vector<char> back(json.size() * 8 + 256);
    jk::Out o{back.data(), static_cast<std::uint32_t>(back.size()), 0, false};
    EXPECT_EQ(jk::to_json(t, 0, nr::Span{room.data(), len}, &o), 1) << json;
    return (misfit ? "!" : "") + std::string(back.data(), o.n);
}

}  // namespace

TEST(BoltJsonNested, Dates) {
    Shape s = flat(BoltType::Date32);
    EXPECT_EQ(read(s, R"({"n":1,"v":"2024-01-05"})"), R"({"n":1,"v":"2024-01-05"})");
    EXPECT_EQ(read(s, R"({"n":1,"v":"2024-1-5"})"), R"({"n":1,"v":"2024-01-05"})");
    EXPECT_EQ(read(s, R"({"n":1,"v":"2024\u002d01-05"})"), R"({"n":1,"v":"2024-01-05"})");
    EXPECT_EQ(read(s, R"({"n":1,"v":null})"), R"({"n":1})");
    for (const char* bad : {R"("x")", R"("")", R"("2024-02-30")", "5", "1.5", "true", "[1]", R"({"a":1})"}) {
        EXPECT_EQ(read(s, std::string(R"({"n":1,"v":)") + bad + "}"), R"(!{"n":1})") << bad;
    }
    EXPECT_EQ(read(s, R"({"n":1,"v":")" + std::string(300, '1') + "\"}"), R"(!{"n":1})");
}

TEST(BoltJsonNested, Timestamps) {
    Shape s = flat(BoltType::Timestamp);
    tv::Rules paris;
    ASSERT_TRUE(bolt::tz::zone_parse("Europe/Paris", 12, &paris.zone));
    EXPECT_EQ(read(s, R"({"v":"2024-01-05T10:02:03Z"})"), R"({"v":"2024-01-05T10:02:03.000Z"})");
    EXPECT_EQ(read(s, R"({"v":"2024-01-05 10:02:03"})", paris), R"({"v":"2024-01-05T09:02:03.000Z"})");
    EXPECT_EQ(read(s, R"({"v":1704448923})"), R"({"v":"2024-01-05T10:02:03.000Z"})");
    EXPECT_EQ(read(s, R"({"v":99999999999999999999})"), "!{}");
    EXPECT_EQ(read(s, R"({"v":1.5})"), "!{}");
    Shape w = flat(BoltType::TimestampNtz);
    EXPECT_EQ(read(w, R"({"v":"2024-01-05 10:02:03"})", paris), R"({"v":"2024-01-05T10:02:03.000"})");
    EXPECT_EQ(read(w, R"({"v":"2024-01-05T10:02:03Z"})"), "!{}");
    EXPECT_EQ(read(w, R"({"v":1704448923})"), "!{}");
}

TEST(BoltJsonNested, Patterns) {
    bolt::dtfmt::Pattern day, minute;
    ASSERT_EQ(bolt::dtfmt::compile("dd/MM/yyyy", 10, &day), bolt::dtfmt::CompileStatus::Ok);
    ASSERT_EQ(bolt::dtfmt::compile("dd.MM.yyyy HH:mm", 16, &minute), bolt::dtfmt::CompileStatus::Ok);
    tv::Rules r;
    r.date_pattern = &day;
    r.stamp_pattern = &minute;
    Shape d = flat(BoltType::Date32), t = flat(BoltType::Timestamp);
    EXPECT_EQ(read(d, R"({"v":"05\/01\/2024"})", r), R"({"v":"2024-01-05"})");
    EXPECT_EQ(read(d, R"({"v":"2024-01-05"})", r), "!{}");
    EXPECT_EQ(read(t, R"({"v":"05.01.2024 10:02"})", r), R"({"v":"2024-01-05T10:02:00.000Z"})");
}

TEST(BoltJsonNested, Binary) {
    Shape s = flat(BoltType::Binary);
    const std::pair<const char*, const char*> good[] = {{"", ""}, {"YQ==", "YQ=="}, {"YWI=", "YWI="}, {"YWJj", "YWJj"}, {"AP\\/+", "AP/+"}, {"YWJj\\n", "YWJj"}, {" YWJj YWJj", "YWJjYWJj"}};
    for (const auto& [in, out] : good) EXPECT_EQ(read(s, std::string(R"({"v":")") + in + "\"}"), std::string(R"({"v":")") + out + "\"}") << in;
    for (const char* bad : {"YQ", "YQ=", "YW Jj", "-_-_", "=", "x", "YQ==YQ==", "\\u0100WJj"}) EXPECT_EQ(read(s, std::string(R"({"v":")") + bad + "\"}"), "!{}") << bad;
    EXPECT_EQ(read(s, R"({"v":5})"), "!{}");
}

// A misfit inside a struct is that field alone; inside an array or a map it is the whole of it.
TEST(BoltJsonNested, WhatAMisfitTakesWithIt) {
    Shape a = listed(BoltType::Date32), m = mapped(BoltType::Date32), z = records(BoltType::Date32);
    EXPECT_EQ(read(a, R"({"a":["2024-01-05",null]})"), R"({"a":["2024-01-05",null]})");
    EXPECT_EQ(read(a, R"({"a":["2024-01-05","?","2024-01-05"]})"), "!{}");
    EXPECT_EQ(read(a, R"({"a":"2024-01-05"})"), "!{}");
    EXPECT_EQ(read(a, R"({"a":null})"), "{}");
    EXPECT_EQ(read(m, R"({"m":{"k":"2024-01-05","l":null}})"), R"({"m":{"k":"2024-01-05","l":null}})");
    EXPECT_EQ(read(m, R"({"m":{"k":"2024-01-05","l":"?"}})"), "!{}");
    EXPECT_EQ(read(z, R"({"z":[{"v":"2024-01-05"},{"v":"?"}]})"), R"(!{"z":[{"v":"2024-01-05"},{}]})");
    EXPECT_EQ(read(z, R"({"z":[{"v":"2024-01-05"},8]})"), "!{}");
}

TEST(BoltJsonNested, TheTextOfAMisfit) {
    Shape s = flat(BoltType::Date32);
    const tv::Rules r;
    EXPECT_EQ(read(s, R"({"n":1,"v":"2024-01-05","raw":"x"})", r, 2), R"({"n":1,"v":"2024-01-05"})");
    EXPECT_EQ(read(s, R"({"n":1,"v":"?"})", r, 2), R"(!{"n":1,"raw":"{\"n\":1,\"v\":\"?\"}"})");
    EXPECT_EQ(read(s, R"({"n":1,)", r, 2), R"(!{"raw":"{\"n\":1,"})");
    EXPECT_EQ(read(s, "", r, 2), "NULL");
}

TEST(BoltJsonNested, TextAsWritten) {
    const std::string texts[] = {R"({ "a" : 1 })", "[ 1,  2.50 ]", "1E+3", "-0.0", "0.10", "true", R"({"b":[1e3,{}]})"};
    for (const std::string& t : texts) {
        for (const bool own : {true, false}) {
            Shape s = flat(BoltType::Utf8), l = listed(BoltType::Utf8);
            s.tree.own_text = l.tree.own_text = own;
            const jk::Tree& c = s.view(nullptr);
            const std::string json = R"({"n":1,"v":)" + t + R"(,"raw":"z"})";
            std::vector<std::uint8_t> room(4096);
            std::uint32_t len = 0;
            ASSERT_EQ(jk::from_json(c, 0, reinterpret_cast<const std::uint8_t*>(json.data()), static_cast<std::uint32_t>(json.size()),
                                    room.data(), 4096, &len), 1);
            nr::Span f{};
            nr::LeafView lv{};
            ASSERT_EQ(nr::struct_field(c.t, 0, nr::Span{room.data(), len}, 1, &f), 1);
            ASSERT_TRUE(nr::leaf_view(c.t, 2, f, &lv));
            const std::string got(reinterpret_cast<const char*>(lv.bytes), lv.len);
            if (own) EXPECT_EQ(got, t);
            else if (t == "1E+3") EXPECT_EQ(got, "1000.0");
            ASSERT_EQ(nr::struct_field(c.t, 0, nr::Span{room.data(), len}, 2, &f), 1);   // the field after it is still read
            ASSERT_TRUE(nr::leaf_view(c.t, 3, f, &lv));
            EXPECT_EQ(std::string(reinterpret_cast<const char*>(lv.bytes), lv.len), "z");
        }
    }
}

namespace {
// `json` read as the type, then printed the way a cast to text prints it.
std::string printed(Shape& s, std::uint32_t root, const std::string& json, bool plain = true) {
    const tv::Rules rules{};
    const jk::Tree& t = s.view(&rules);
    std::vector<std::uint8_t> room(json.size() * 64 + 4096);
    std::uint32_t len = 0;
    if (jk::from_json(t, 0, reinterpret_cast<const std::uint8_t*>(json.data()), static_cast<std::uint32_t>(json.size()), room.data(),
                      static_cast<std::uint32_t>(room.size()), &len) != 1) return "NULL";
    nr::Span v{room.data(), len};
    if (root != 0) {
        nr::Span f{};
        EXPECT_EQ(nr::struct_field(t.t, 0, v, 0, &f), 1);
        v = f;
    }
    jk::Out count{nullptr, 0, 0, false};
    const int first = jk::nested_text(t, root, v, plain, &count);
    if (first == 0) return "NULL";
    std::vector<char> back(count.n + 1);
    jk::Out o{back.data(), count.n, 0, false};
    EXPECT_EQ(jk::nested_text(t, root, v, plain, &o), 1);
    EXPECT_EQ(o.n, count.n);
    if (count.n > 1) {
        jk::Out tight{back.data(), count.n - 1, 0, false};
        EXPECT_EQ(jk::nested_text(t, root, v, plain, &tight), -1);
    }
    return std::string(back.data(), count.n);
}
}  // namespace

TEST(BoltJsonNested, NestedAsText) {
    Shape n = listed(BoltType::Int32), t = listed(BoltType::Utf8), d = listed(BoltType::Date32), w = listed(BoltType::Timestamp);
    EXPECT_EQ(printed(n, 1, R"({"a":[1,null,3]})"), "[1, null, 3]");
    EXPECT_EQ(printed(n, 1, R"({"a":[]})"), "[]");
    EXPECT_EQ(printed(n, 1, R"({"a":null})"), "NULL");
    EXPECT_EQ(printed(n, 0, R"({"a":null})"), "{null}");
    EXPECT_EQ(printed(n, 0, R"({"a":[7]})"), "{[7]}");
    EXPECT_EQ(printed(t, 1, R"({"a":["a",null,"b, c","","q\"r"]})"), "[a, null, b, c, , q\"r]");
    EXPECT_EQ(printed(d, 1, R"({"a":["2024-01-05"]})"), "[2024-01-05]");
    EXPECT_EQ(printed(w, 1, R"({"a":["2024-01-05T10:02:03Z","1969-12-31T23:59:59.5Z"]})"), "[2024-01-05 10:02:03, 1969-12-31 23:59:59.5]");
    Shape m = mapped(BoltType::Bool), z = records(BoltType::Int32);
    EXPECT_EQ(printed(m, 1, R"({"m":{"k":true,"a longer key than twelve":null}})"), "{k -> true, a longer key than twelve -> null}");
    EXPECT_EQ(printed(m, 1, R"({"m":{}})"), "{}");
    EXPECT_EQ(printed(z, 0, R"({"z":[{"v":1},{"v":null},null]})"), "{[{1}, {null}, null]}");
}

TEST(BoltJsonNested, SmallDecimalText) {
    char b[80];
    EXPECT_EQ(std::string(b, jk::java_decimal_chars(b, sizeof b, false, bolt::kernels::u128::U128{0, 1}, 8)), "1E-8");
    EXPECT_EQ(std::string(b, jk::java_decimal_chars(b, sizeof b, true, bolt::kernels::u128::U128{0, 1}, 8, true)), "-0.00000001");
    EXPECT_EQ(std::string(b, jk::java_decimal_chars(b, sizeof b, false, bolt::kernels::u128::U128{0, 150}, 2, true)), "1.50");
}
