// One type for a column of JSON values.
#include "bolt/kernels/bolt_json_shape.h"

#include <algorithm>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

namespace jk = bolt::kernels::jsonspark;

struct Room {
    std::vector<jk::IType>  types;
    std::vector<jk::IField> fields;
    std::vector<uint8_t>    chars;
    jk::InferPool           pool{};

    explicit Room(uint32_t n) : types(n), fields(n), chars(n * 8u) {
        pool.types = types.data();
        pool.fields = fields.data();
        pool.chars = chars.data();
        pool.cap_types = pool.cap_fields = n;
        pool.cap_chars = n * 8u;
    }
};

struct Rules { bool as_text = false, decimals = false, drop_null = false; };

std::string type_of(const std::vector<std::string>& values, Rules rules = {}, uint32_t room = 64, bool* fits = nullptr) {
    Room a(room), b(room);
    for (jk::InferPool* p : {&a.pool, &b.pool}) { p->as_text = rules.as_text; p->decimals = rules.decimals; p->drop_null = rules.drop_null; }
    jk::Shape s{&a.pool, &b.pool};
    jk::shape_begin(&s);
    for (const std::string& v : values) {
        const bool ok = jk::shape_add(&s, reinterpret_cast<const uint8_t*>(v.data()), static_cast<uint32_t>(v.size()));
        if (fits != nullptr) *fits = ok;
        if (!ok) return "full";
    }
    char text[512];
    jk::Out o{text, sizeof text, 0, false};
    EXPECT_TRUE(jk::shape_ddl(s, &o));
    return std::string(text, o.n);
}

TEST(JsonShape, FieldsOfEveryValue) {
    EXPECT_EQ(type_of({R"({"x":1,"y":[1,2]})", R"({"x":2.5})", R"({"z":true})"}), "STRUCT<x: DOUBLE, y: ARRAY<BIGINT>, z: BOOLEAN>");
    EXPECT_EQ(type_of({R"(["a","b"])", "[]", "[null]"}), "ARRAY<STRING>");
    EXPECT_EQ(type_of({R"([{"a":1}])", R"([{"b":"t"},{"a":null}])"}), "ARRAY<STRUCT<a: BIGINT, b: STRING>>");
    EXPECT_EQ(type_of({R"({"a":{"b":1}})", R"({"a":7})"}), "STRUCT<a: STRING>");
    EXPECT_EQ(type_of({R"({"a":null})"}), "STRUCT<a: STRING>");
}

TEST(JsonShape, NothingToSay) {
    EXPECT_EQ(type_of({}), "STRING");
    EXPECT_EQ(type_of({"null"}, {false, false, true}), "");
    EXPECT_EQ(type_of({"{}", "{}"}), "");
    EXPECT_EQ(type_of({"[{}]"}), "");
    EXPECT_EQ(type_of({"not json", R"({"a":)", R"({"a":1})"}), "STRUCT<a: BIGINT>");
}

TEST(JsonShape, Rules) {
    const std::vector<std::string> v{R"({"b":true,"d":2.5,"i":1,"n":null})", R"({"d":31.25})"};
    EXPECT_EQ(type_of(v), "STRUCT<b: BOOLEAN, d: DOUBLE, i: BIGINT, n: STRING>");
    EXPECT_EQ(type_of(v, {true, false, false}), "STRUCT<b: STRING, d: STRING, i: STRING, n: STRING>");
    EXPECT_EQ(type_of(v, {false, true, true}), "STRUCT<b: BOOLEAN, d: DECIMAL(4,2), i: BIGINT>");
    EXPECT_EQ(type_of({R"([0.05])"}, {false, true, false}), "ARRAY<DECIMAL(2,2)>");
    EXPECT_EQ(type_of({R"([1e3])"}, {false, true, false}), "ARRAY<DOUBLE>");
}

TEST(JsonShape, AnyOrderAnyLength) {
    std::vector<std::string> v;
    for (int i = 0; i < 9; ++i) v.push_back("{\"f" + std::to_string(i % 5) + "\":" + (i % 2 != 0 ? "1.5" : "[1]") + "}");
    const std::string want = type_of(v, {}, 256);
    std::sort(v.begin(), v.end());
    for (int i = 0; i < 200; ++i) { std::next_permutation(v.begin(), v.end()); ASSERT_EQ(type_of(v, {}, 256), want); }
    // Room for the type and one value is room for any number of them.
    EXPECT_EQ(type_of(std::vector<std::string>(20000, R"({"a":1,"b":[1.5],"c":"t"})"), {}, 24), "STRUCT<a: BIGINT, b: ARRAY<DOUBLE>, c: STRING>");
    bool fits = true;
    EXPECT_EQ(type_of({R"({"a":1,"b":2,"c":3,"d":4,"e":5,"f":6,"g":7,"h":8})"}, {}, 6, &fits), "full");
    EXPECT_FALSE(fits);
}

}  // namespace
