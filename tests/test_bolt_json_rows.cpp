// JSON text into rows: the fast path, the careful one, and texts cut into spans.
#include "bolt/ingest/bolt_json_rows.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "bolt/kernels/bolt_encode_spark.h"

using namespace bolt::ingest;
using namespace bolt::ingest::jsonrows;

namespace {

const char* kind_mark(CellKind k) {
    switch (k) {
        case CellKind::Null: return "~";
        case CellKind::Text: return "'";
        case CellKind::Int: return "i";
        case CellKind::Float: return "f";
        case CellKind::True: case CellKind::False: return "b";
        case CellKind::Nested: return "n";
    }
    return "?";
}

struct Got {
    std::vector<Status> status;
    std::string         rows;   // name=<kind>text; ... | a row
    uint64_t            at = 0;
};

// Every record of a text, up to the first that cannot be read past.
Got read(const Format& f, const std::string& t, uint64_t from = 0, uint64_t to = UINT64_MAX) {
    Got g;
    std::vector<Member> m(2);
    std::vector<char> scratch(8);
    const uint64_t len = to == UINT64_MAX ? t.size() : to;
    uint64_t pos = from, rounds = 0;
    while (rounds++ < 100000) {
        const Record r = next_object(f, t.data(), pos, len, m.data(), static_cast<uint32_t>(m.size()), scratch.data(), scratch.size(), 0);
        if (r.status == Status::Full) { scratch.resize(scratch.size() * 2); continue; }
        if (r.status == Status::Ok && r.members > m.size()) { m.resize(r.members); continue; }
        if (r.status == Status::End) break;
        g.status.push_back(r.status);
        if (r.status == Status::Ok) {
            for (uint32_t i = 0; i < r.members; ++i) {
                const Cell& c = m[i].value;
                const char* base = (c.flags & cell_flag::kScratch) != 0 ? scratch.data() : t.data();
                EXPECT_LE(c.home, t.size());
                g.rows += std::string(m[i].name, m[i].name_len) + "=" + kind_mark(c.kind);
                if (c.kind != CellKind::Null) g.rows.append(base + c.off, c.len);
                g.rows += ";";
            }
            g.rows += "|";
        }
        if (r.status == Status::Bad) { g.at = r.at; if (!f.lines) break; }
        EXPECT_TRUE(r.next > pos || r.next == len);
        if (r.next == pos) break;
        pos = r.next;
    }
    return g;
}

std::string rows(const std::string& t, const Format& f = {}) {
    const Got g = read(f, t);
    for (Status s : g.status) if (s == Status::Bad || s == Status::NotObject) return "refused";
    return g.rows;
}

struct Random {
    uint64_t seed;
    uint32_t operator()(uint32_t n) { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return static_cast<uint32_t>(seed >> 33) % n; }
};

std::string gap(Random& r) { const char* g[] = {"", "", "", " ", "\n", "\t \r\n"}; return g[r(6)]; }

std::string value(Random& r, int depth);
std::string text(Random& r) {
    std::string s = "\"";
    for (uint32_t n = r(12); n > 0; --n) {
        const char* parts[] = {"a", "bcdefghijk", "\\\"", "\\\\", "\\n", "\\u00e9", "\\ud83d\\ude00", "\\ud83d", "é", "{", "]", ",", ":", " ", "'", "\\/", "//", "\\u0000"};
        s += parts[r(18)];
    }
    return s + "\"";
}
std::string object(Random& r, int depth) {
    std::string s = "{" + gap(r);
    for (uint32_t n = r(5), i = 0; i < n; ++i) s += (i != 0 ? "," + gap(r) : "") + text(r) + gap(r) + ":" + gap(r) + value(r, depth + 1) + gap(r);
    return s + "}";
}
std::string value(Random& r, int depth) {
    const char* plain[] = {"0", "-1", "12345678901234567890", "1.5", "-0.25e+10", "1E5", "true", "false", "null", "100"};
    const uint32_t k = r(depth < 4 ? 14 : 12);
    if (k < 10) return plain[k];
    if (k < 12) return text(r);
    if (k == 12) return object(r, depth);
    std::string s = "[" + gap(r);
    for (uint32_t n = r(4), i = 0; i < n; ++i) s += (i != 0 ? "," : "") + gap(r) + value(r, depth + 1) + gap(r);
    return s + "]";
}

// A comment in front sends a record to the careful reader.
Got carefully(const std::string& t, Format f = {}) {
    f.comments = true;
    return read(f, "/**/" + t);
}

}  // namespace

TEST(JsonRows, Values) {
    EXPECT_EQ(rows(R"({"a":1,"b":-2.5,"c":"x y","d":true,"e":false,"f":null})"), "a=i1;b=f-2.5;c='x y;d=btrue;e=bfalse;f=~;|");
    EXPECT_EQ(rows(R"({"a":{"x":[1,"}"]},"b":[ {} ]}  {"a":1e5}{})"), R"(a=n{"x":[1,"}"]};b=n[ {} ];|a=f1e5;||)");
    EXPECT_EQ(rows("{\"s\":\"\\\"q\\\" \\n caf\\u00e9 \\ud83d\\ude00 \\ud83d!\",\"\\u0061b\":\"\"}"), "s='\"q\" \n café 😀 ?!;ab=';|");
    EXPECT_EQ(rows("\n {\"a\" : 1 ,\n \"b\" : 2 }\n\n"), "a=i1;b=i2;|");
    EXPECT_EQ(rows(""), "");
    for (const char* bad : {"{", "{\"a\"}", "{\"a\":}", "{\"a\":1,}", "{\"a\":1 \"b\":2}", "{a:1}", "{'a':1}", "{\"a\":'x'}", "{\"a\":01}", "{\"a\":+1}", "{\"a\":1.}",
                            "{\"a\":.5}", "{\"a\":NaN}", "{\"a\":tru}", "{\"a\":truer}", "{\"a\":\"\\x\"}", "{\"a\":\"\\u12g4\"}", "{\"a\":\"x\ny\"}", "{\"a\":\"x}", "1", "[1]", "null",
                            "{\"a\":[1,]}", "{\"a\":{\"b\"}}", "{\"a\":1}]", "// x\n{}", "{\"a\":1/**/}", "{\"a\":\"\\'\"}"}) {
        EXPECT_EQ(rows(bad), "refused") << bad;
    }
}

TEST(JsonRows, Liberties) {
    Format f;
    f.single_quotes = true;
    EXPECT_EQ(rows(R"({'a':'it\'s "x"',"b":"'"})", f), "a='it's \"x\";b='';|");
    f = Format{};
    f.bare_names = true;
    EXPECT_EQ(rows("{a:1,b_2 : 2,\"c\":{d:3}}", f), "a=i1;b_2=i2;c=n{d:3};|");
    EXPECT_EQ(rows("{a b:1}", f), "refused");
    f = Format{};
    f.comments = true;
    EXPECT_EQ(rows("/* x */ {\"a\"/**/:1, // one\n\"b\":/* } */2} // end", f), "a=i1;b=i2;|");
    EXPECT_EQ(rows("{\"a\":1} /* open", f), "refused");
    f = Format{};
    f.leading_zeros = true;
    EXPECT_EQ(rows("{\"a\":007,\"b\":-00.5}", f), "a=i007;b=f-00.5;|");
    f = Format{};
    f.any_escape = true;
    EXPECT_EQ(rows("{\"a\":\"\\x\\é\\n\"}", f), "a='xé\n;|");
    f = Format{};
    f.raw_controls = true;
    EXPECT_EQ(rows("{\"a\":\"x\ty\"}", f), "a='x\ty;|");
    f = Format{};
    f.nan = true;
    EXPECT_EQ(rows("{\"a\":NaN,\"b\":-Infinity,\"c\":-INF,\"d\":+INF}", f), "a=fNaN;b=f-Infinity;c=f-Infinity;d=f+Infinity;|");
}

TEST(JsonRows, Lines) {
    Format f;
    f.lines = true;
    const Got g = read(f, "{\"a\":1} trailing\n\n{\"a\":\n1}\r\n[{\"a\":2}]\r{\"a\":3}\n5\n{\"a\":4}");
    const std::vector<Status> want = {Status::Ok, Status::Skipped, Status::Bad, Status::Bad, Status::Array, Status::Ok, Status::NotObject, Status::Ok};
    EXPECT_EQ(g.status, want);
    EXPECT_EQ(g.rows, "a=i1;|a=i3;|a=i4;|");
    f.line_end = csvsplit::LineEnd::Given;
    f.newline[0] = '|';
    f.newline[1] = '|';
    f.newline_len = 2;
    EXPECT_EQ(read(f, "{\"a\":\"x|y\"}||{\"a\":\n2}||").rows, "a='x|y;|a=i2;|");
}

TEST(JsonRows, FastAndCarefulAgree) {
    Random r{7};
    for (int i = 0; i < 30000; ++i) {
        std::string t = object(r, 0);
        if (i % 2 == 1) {   // damaged
            const char* noise = "\"\\{}[]:,0ae. \n\x01";
            const uint32_t at = r(static_cast<uint32_t>(t.size()));
            if (r(2) == 0) t.erase(at, 1 + r(3)); else t.insert(at, 1, noise[r(14)]);
        }
        if (!bolt::kernels::encx::utf8_valid(reinterpret_cast<const uint8_t*>(t.data()), t.size())) continue;
        if (i % 2 == 1 && t.find("//") != std::string::npos) continue;   // outside a string only the careful reader takes it
        const Got a = read({}, t);
        Got b = carefully(t);
        std::erase(b.status, Status::Skipped);   // the comment alone
        ASSERT_EQ(a.status, b.status) << t;
        ASSERT_EQ(a.rows, b.rows) << t;
        if (i % 2 == 0) { ASSERT_EQ(a.status, std::vector<Status>{Status::Ok}) << t; }
    }
}

TEST(JsonRows, CutsKeepEveryRecord) {
    Random r{3};
    for (int i = 0; i < 3000; ++i) {
        const int shape = static_cast<int>(r(3));   // one after another, one array, arrays and values mixed
        std::string t = gap(r), want;
        bool open = shape == 1;
        if (open) t += "[" + gap(r);
        const uint32_t n = r(20);
        for (uint32_t k = 0; k < n; ++k) {
            const std::string o = object(r, 1);
            want += read({}, o).rows;
            if (shape == 2 && r(3) == 0) { t += "[" + gap(r) + o + gap(r) + "]" + gap(r); continue; }
            if (open && k != 0) t += "," + gap(r);
            t += o + gap(r);
        }
        if (open) t += "]" + gap(r);
        for (uint64_t min : {uint64_t{1}, uint64_t{40}, uint64_t{1} << 20}) {
            Cutter c;
            Span s;
            std::string got;
            uint64_t last = 0;
            while (cut({}, t.data(), t.size(), min, &c, &s)) {
                ASSERT_LE(last, s.begin);
                last = s.end;
                Format f;
                f.elements = s.elements;
                const Got g = read(f, t, s.begin, s.end);
                ASSERT_EQ(g.status.size(), s.values);
                got += g.rows;
            }
            ASSERT_FALSE(c.bad) << t;
            ASSERT_EQ(got, want) << t;
        }
    }
    Format f;
    for (const char* bad : {"[{},]", "[{}", "[{} {}]", "[", "]", "{}]", "{\"a\":[}", "[{}],"}) {
        Cutter c;
        Span s;
        const std::string t = bad;
        bool refused = false;
        while (cut(f, t.data(), t.size(), 1, &c, &s)) {
            f.elements = s.elements;
            for (Status st : read(f, t, s.begin, s.end).status) refused = refused || st == Status::Bad;
        }
        EXPECT_TRUE(c.bad || refused) << bad;
    }
    Cutter first;
    first.first_only = true;
    Span s;
    const std::string two = "[{\"a\":1},{\"a\":2}] {\"a\":3}";
    ASSERT_TRUE(cut(f, two.data(), two.size(), 1000, &first, &s));
    EXPECT_EQ(two.substr(s.begin, s.end - s.begin), "{\"a\":1},{\"a\":2}");
    EXPECT_FALSE(cut(f, two.data(), two.size(), 1000, &first, &s));
}
