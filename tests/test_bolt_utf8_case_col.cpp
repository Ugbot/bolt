// utf8_case_col against the per-string case maps: SQL's and Python's, inline and pooled views, ASCII and not.
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "bolt/kernels/bolt_utf8.h"
#include "bolt/kernels/bolt_utf8_col.h"

namespace u8 = bolt::kernels::utf8;
using bolt::StringView;

namespace {

struct Column {
    std::string             pool;
    std::vector<StringView> views;
};

Column column(const std::vector<std::string>& rows) {
    Column c;
    for (const std::string& s : rows) {
        const auto len = static_cast<uint32_t>(s.size());
        if (len <= 12u) { c.views.push_back(u8::sv_make_inline(s.data(), len)); continue; }
        StringView v;
        std::memset(&v, 0, sizeof(v));
        v.length = len;
        std::memcpy(v.prefix, s.data(), 4);
        v.ref.offset = static_cast<uint32_t>(c.pool.size());
        c.pool += s;
        c.views.push_back(v);
    }
    return c;
}

std::string mapped(const std::string& s, bool upper, bool python) {
    std::string out(s.size() * 6 + 16, '\0');
    const auto len = static_cast<uint32_t>(s.size());
    out.resize(python ? u8::utf8_case_map_python(s.data(), len, upper, out.data())
                      : u8::utf8_case_map(s.data(), len, upper, out.data()));
    return out;
}

void check(const std::vector<std::string>& rows) {
    const Column c = column(rows);
    const auto n = static_cast<int64_t>(rows.size());
    for (int form = 0; form < 4; ++form) {
        const bool upper = (form & 1) != 0, python = (form & 2) != 0;
        std::vector<char> room(c.pool.size() * 6 + rows.size() * 80 + 16);
        std::vector<StringView> out(rows.size() + 1);
        std::memset(static_cast<void*>(out.data()), 0x5a, out.size() * sizeof(StringView));
        u8::SvSink sink{room.data(), 0u, static_cast<uint32_t>(room.size())};
        ASSERT_TRUE(u8::utf8_case_col(c.views.data(), c.pool.data(), n, upper, python, &sink, out.data()));
        for (size_t i = 0; i < rows.size(); ++i) {
            const std::string want = mapped(rows[i], upper, python);
            const std::string got(u8::sv_bytes(out[i], room.data()), out[i].length);
            ASSERT_EQ(got, want) << "row " << i << " upper=" << upper << " python=" << python;
            if (want.size() <= 12u) {   // equality compares all 16 bytes of an inline view
                const StringView v = u8::sv_make_inline(want.data(), static_cast<uint32_t>(want.size()));
                ASSERT_EQ(std::memcmp(&v, &out[i], sizeof(v)), 0) << "row " << i;
            }
        }
        ASSERT_EQ(out[rows.size()].length, 0x5a5a5a5au) << "wrote past the last row";
    }
}

std::string word(std::mt19937_64& r, size_t longest, bool ascii) {
    static const char* const k_wide[] = {"é", "É", "ß", "İ", "ı", "Σ", "ς", "ŉ", "ﬁ", "Ⱥ", "漢", "😀", "Ǆ", "ǅ"};
    std::string s;
    const size_t want = r() % (longest + 1);
    while (s.size() < want) {
        if (!ascii && r() % 4 == 0) s += k_wide[r() % (sizeof(k_wide) / sizeof(k_wide[0]))];
        else s += static_cast<char>(r() % 128);
    }
    return s;
}

TEST(Utf8CaseCol, EveryAsciiByteAtEveryInlinePlace) {
    std::vector<std::string> rows;
    for (size_t at = 0; at < 12; ++at)
        for (int b = 0; b < 128; ++b) {
            std::string s(12, 'q');
            s[at] = static_cast<char>(b);
            rows.push_back(s);
        }
    check(rows);
}

TEST(Utf8CaseCol, RandomColumnsEqualThePerStringMaps) {
    std::mt19937_64 r(1);
    for (int round = 0; round < 3000; ++round) {
        std::vector<std::string> rows(r() % 40);
        const size_t longest = r() % 2 == 0 ? 12 : 40;
        const bool ascii = r() % 2 == 0;
        for (std::string& s : rows) s = word(r, longest, ascii);
        check(rows);
        if (HasFatalFailure()) return;
    }
}

TEST(Utf8CaseCol, OneOddRowSendsTheColumnDownTheGeneralPath) {
    for (const char* odd : {"é", "a string of more than twelve bytes"}) {
        std::vector<std::string> rows(50, "abcXYZ");
        rows[31] = odd;
        check(rows);
    }
    check({});
}

TEST(Utf8CaseCol, AFullSinkIsRefused) {
    const Column c = column({"a string of more than twelve bytes"});
    char room[8];
    StringView out;
    u8::SvSink sink{room, 0u, sizeof(room)};
    EXPECT_FALSE(u8::utf8_case_col(c.views.data(), c.pool.data(), 1, true, false, &sink, &out));
}

}  // namespace
