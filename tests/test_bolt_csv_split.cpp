// CSV text into records and fields: known answers, and the fast path against the full reader.
#include "bolt/ingest/bolt_csv_split.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace bolt::ingest;
using namespace bolt::ingest::csvsplit;

namespace {

using Row = std::vector<std::string>;   // "~" is a missing field
using Table = std::vector<Row>;

Format rfc(LineEnd e = LineEnd::Any) {   // a doubled quote is a quote, and a quoted field may hold line ends
    Format f;
    f.escape = '"';
    f.escape_escape = '\0';
    f.line_end = e;
    f.quotes_span = true;
    return f;
}

Table read_all(const Format& f, const std::string& text) {
    Table t;
    std::vector<char> scratch(2 * text.size() + kScratchSlack);
    Field out[64];
    uint64_t pos = 0;
    for (uint64_t guard = 0; guard <= text.size() + 1; ++guard) {
        const Record r = next_record(f, text.data(), pos, text.size(), out, 64, scratch.data(), scratch.size(), 0);
        if (r.status == Status::End) return t;
        EXPECT_GT(r.next, pos);
        pos = r.next;
        if (r.status == Status::Skipped) continue;
        if (r.status != Status::Ok) { t.push_back({"!"}); continue; }
        Row row;
        for (uint32_t i = 0; i < r.fields && i < 64; ++i) row.push_back(out[i].null ? "~" : std::string(out[i].ptr, out[i].len));
        t.push_back(row);
    }
    ADD_FAILURE() << "the reader did not reach the end";
    return t;
}

}  // namespace

TEST(CsvSplit, QuotesByTheStandard) {
    EXPECT_EQ(read_all(rfc(), "a,b\n1,\"x,y\"\n"), (Table{{"a", "b"}, {"1", "x,y"}}));
    EXPECT_EQ(read_all(rfc(), "\"say \"\"hi\"\"\",2\n"), (Table{{"say \"hi\"", "2"}}));
    EXPECT_EQ(read_all(rfc(), "\"\",\"\"\"\"\n"), (Table{{"", "\""}}));
    EXPECT_EQ(read_all(rfc(), "1,,\"\"\n"), (Table{{"1", "~", ""}}));
    EXPECT_EQ(read_all(rfc(), "a,b\\\nc,d"), (Table{{"a", "b\\"}, {"c", "d"}}));
}

TEST(CsvSplit, LineEndsInsideQuotes) {
    EXPECT_EQ(read_all(rfc(), "1,\"two\nlines\"\n2,z\n"), (Table{{"1", "two\nlines"}, {"2", "z"}}));
    EXPECT_EQ(read_all(rfc(), "1,\"two\r\nlines\"\r\n2,z\r\n"), (Table{{"1", "two\r\nlines"}, {"2", "z"}}));
    EXPECT_EQ(read_all(rfc(), "1,\"a\"\"\r\nb\"\n2,z"), (Table{{"1", "a\"\r\nb"}, {"2", "z"}}));
    Format lines = rfc();
    lines.quotes_span = false;   // a record ends with its line, whatever its quotes say
    EXPECT_EQ(read_all(lines, "1,\"two\nlines\"\n").size(), 2u);
}

TEST(CsvSplit, AnyLineEnd) {
    EXPECT_EQ(read_all(rfc(), "a,1\nb,2\r\nc,3\rd,4"), (Table{{"a", "1"}, {"b", "2"}, {"c", "3"}, {"d", "4"}}));
    EXPECT_EQ(read_all(rfc(), "a,\r\nb,2\r\n"), (Table{{"a", "~"}, {"b", "2"}}));
    EXPECT_EQ(read_all(rfc(), "\n\na,1\n\r\n\nb,2\n\n"), (Table{{"a", "1"}, {"b", "2"}}));
}

TEST(CsvSplit, GivenLineEnd) {
    Format f = rfc(LineEnd::Given);
    f.newline[0] = ';';
    f.newline_len = 1;
    EXPECT_EQ(read_all(f, "a,1;b,\"2;3\";c,4"), (Table{{"a", "1"}, {"b", "2\n3"}, {"c", "4"}}));
    f.newline[0] = '\r';
    f.newline[1] = '\n';
    f.newline_len = 2;
    EXPECT_EQ(read_all(f, "a,1\r\nb,2\rx\r\n"), (Table{{"a", "1"}, {"b", "2\rx"}}));
}

TEST(CsvSplit, WideSeparatorsAndComments) {
    Format f = rfc();
    std::memcpy(f.sep, "||", 2);
    f.sep_len = 2;
    f.comment = '#';
    EXPECT_EQ(read_all(f, "a||b|c||d\n#no\n\"x||y\"||1||\n"), (Table{{"a", "b|c", "d"}, {"x||y", "1", "~"}}));
    EXPECT_FALSE(has_plain_rows(f));
}

TEST(CsvSplit, SeparatorsAloneMakeARow) {
    Format f = rfc();
    f.sep[0] = '\t';
    f.quotes_span = false;
    EXPECT_EQ(read_all(f, "\t\n  \n1\t2\n"), (Table{{"~", "~"}, {"1", "2"}}));
}

TEST(CsvSplit, LinesOfBlanks) {
    const std::string text = "1,a\n\n  \t\n2,b\n   ";
    for (const bool span : {false, true}) {   // the answer does not hang on whether a quote can hold a line end
        Format f = rfc();
        f.quotes_span = span;
        EXPECT_EQ(read_all(f, text), (Table{{"1", "a"}, {"2", "b"}}));
        f.blank_lines = true;
        EXPECT_EQ(read_all(f, text), (Table{{"1", "a"}, {"  \t"}, {"2", "b"}, {"   "}}));
        f.blank_lines = false;
        f.sep[0] = '\t';
        EXPECT_EQ(read_all(f, "1\ta\n\t\n"), (Table{{"1", "a"}, {"~", "~"}}));
        EXPECT_EQ(read_all(f, "  x\n"), (Table{{"  x"}}));
    }
}

TEST(CsvSplit, RebuiltFieldsFitWhereTheyCameFrom) {
    Format f = rfc();
    for (const OnQuote q : {OnQuote::StopAtDelimiter, OnQuote::StopAtClosingQuote, OnQuote::BackToDelimiter}) {
        f.on_quote = q;
        for (const std::string& text : {std::string("ab,\"x\"\"y\",\"\"\"\",z\"\"z"), std::string("\"a,b\"c,d\"\",\"e\"\"\"f,g"), std::string("\"a\r\n\"\"b\",c\n")}) {
            std::vector<char> scratch(2 * text.size() + kScratchSlack);
            Field out[16];
            const Record r = next_record(f, text.data(), 0, text.size(), out, 16, scratch.data(), scratch.size(), 0);
            ASSERT_EQ(r.status, Status::Ok);
            uint32_t end = 0;
            for (uint32_t i = 0; i < r.fields; ++i) {
                if (out[i].null || out[i].len == 0) continue;
                if (out[i].ptr >= text.data() && out[i].ptr < text.data() + text.size()) { end = static_cast<uint32_t>(out[i].ptr - text.data()) + out[i].len; continue; }
                EXPECT_GE(out[i].home, end) << text << " field " << i;
                end = out[i].home + out[i].len;
                EXPECT_LE(end, text.size());
            }
        }
    }
}

TEST(CsvSplit, FormatChecks) {
    Format f;
    EXPECT_TRUE(format_ok(f));
    f.sep[0] = '"';
    EXPECT_FALSE(format_ok(f));
    f = Format{};
    f.line_end = LineEnd::Any;
    f.sep[0] = '\n';
    EXPECT_FALSE(format_ok(f));
    f = Format{};
    f.newline_len = 1;
    EXPECT_FALSE(format_ok(f));
}

// The rows plain_rows takes, with next_record for each one it stops at, are the rows next_record reads alone.
TEST(CsvSplit, PlainRowsAreTheSameRows) {
    const char* pieces[] = {",", "\n", "\r\n", "\r", "\"", "a", "bc", " ", "#", "0123456789", "a longer field with words in it", ",", "\n", "1,2\n", "x,y\r\n", "é"};
    uint32_t seed = 7;
    const auto draw = [&](uint32_t n) { seed = seed * 1664525u + 1013904223u; return (seed >> 16) % n; };
    uint64_t fast = 0;
    for (int round = 0; round < 6000; ++round) {
        std::string text;
        const uint32_t n = draw(60), kinds = round % 3 == 0 ? 16u : 15u;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t k = draw(kinds);
            if (k == 4 && round % 2 == 0) continue;   // half the texts hold no quote
            text += pieces[k];
        }
        Format f = rfc();
        f.quotes_span = round % 5 != 0;
        if (round % 4 == 1) f.comment = '#';
        if (round % 7 == 2) { f.line_end = LineEnd::Given; f.newline[0] = '\n'; f.newline_len = 1; }
        ASSERT_TRUE(has_plain_rows(f));
        const uint32_t fields = 1 + draw(3);
        Table want, got;
        for (const Row& r : read_all(f, text)) want.push_back(r);

        constexpr uint32_t kRows = 5;
        std::vector<Cell> cells(kRows * fields);
        const CellBlock block{cells.data(), kRows, fields};
        std::vector<char> scratch(2 * text.size() + kScratchSlack);
        Field out[64];
        uint64_t pos = 0;
        while (pos < text.size()) {
            const uint32_t row0 = draw(2);
            const Rows p = plain_rows(f, text.data(), pos, text.size(), fields, block, row0, kRows - row0);
            ASSERT_LE(p.next, text.size());
            fast += p.rows;
            for (uint32_t r = 0; r < p.rows; ++r) {
                Row row;
                for (uint32_t c = 0; c < fields; ++c) {
                    const Cell& x = cells[c * kRows + row0 + r];
                    row.push_back(x.kind == CellKind::Null ? "~" : text.substr(x.off, x.len));
                }
                got.push_back(row);
            }
            pos = p.next;
            if (pos >= text.size()) break;
            if (p.rows == kRows - row0) continue;
            const Record r = next_record(f, text.data(), pos, text.size(), out, 64, scratch.data(), scratch.size(), 0);
            ASSERT_GT(r.next, pos);
            pos = r.next;
            if (r.status == Status::Skipped) continue;
            Row row;
            for (uint32_t i = 0; i < r.fields && i < 64; ++i) row.push_back(out[i].null ? "~" : std::string(out[i].ptr, out[i].len));
            got.push_back(row);
        }
        ASSERT_EQ(got, want) << "round " << round << " fields " << fields << " text " << ::testing::PrintToString(text);
    }
    EXPECT_GT(fast, 5000u);
}
