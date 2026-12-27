// test_bolt_regex_backtrack.cpp — the capture-group backtracking engine
// (regex_compile / regex_search / regex_substitute) against DuckDB 1.5.5
// (RE2) answers for the same pattern and text (G2CHK-341), and repeated groups
// against Python re, Go regexp and java.util.regex (G2CHK-1487).

#include "bolt/kernels/bolt_regex.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <gtest/gtest.h>

using namespace bolt::kernels::regex;

namespace {

struct Case { const char* pat; const char* text; bool want; };

// DuckDB: SELECT regexp_matches(text, pat).
const Case kMatch[] = {
    {"^a{3}$", "aaa", true},        {"^a{3}$", "a{3}", false},
    {"^a{3}$", "aa", false},        {"^a{3}$", "aaaa", false},
    {"^a{2,}$", "aaaa", true},      {"^a{2,}$", "a", false},
    {"^a{2,3}$", "aaaa", false},    {"^a{2,3}$", "aaa", true},
    {"^a{0}$", "", true},           {"^a{0}b$", "b", true},
    {"a+?b", "aab", true},          {"\\d+", "x12", true},
    {"^\\d{3}-\\d{4}$", "555-1234", true}, {"^\\d{3}-\\d{4}$", "55-1234", false},
    {"[\\d]", "5", true},           {"[\\d]", "x", false},
    {"^\\w+$", "ab_9", true},       {"^\\w+$", "a-b", false},
    {"^\\s$", " ", true},           {"^\\s$", "\v", false},
    {"\\D", "123", false},          {"\\S", "  x", true},
    {"^(ab){2}$", "abab", true},    {"^(ab){2}$", "ab", false},
    {"^(ab){2,}$", "ababab", true}, {"^(?:ab){1,2}c$", "ababc", true},
    {"^(?:ab){1,2}c$", "abababc", false},
    {"a{", "a{", true},             {"a{,2}", "a{,2}", true},
    {"a}", "a}", true},             {"\\{", "{", true},
    {"x{a}", "x{a}", true},
    {"^[a-c]{2}\\.[^.]{1,3}$", "ab.xyz", true},
    {"^[a-c]{2}\\.[^.]{1,3}$", "ab.xyzw", false},
    {"\\n", "a\nb", true},          {"\\t", "a\tb", true},
    {"^.{3}$", "日本語", true},      {"^(.){2}$", "日本", true},
    {"[\\]]", "]", true},           {"[a\\-z]", "-", true},
};

// DuckDB: SELECT regexp_replace(text, pat, repl) (first match only).
struct Repl { const char* text; const char* pat; const char* repl; const char* want; };
const Repl kReplace[] = {
    {"aaab", "a+?", "X", "Xaab"},
    {"<a><b>", "<.+?>", "X", "X<b>"},
    {"2024-01-05", "^(\\d{4})-(\\d{2})-(\\d{2})$", "\\3/\\2/\\1", "05/01/2024"},
    {"abbb", "ab{2,}?", "Z", "Zb"},
    {"xaaay", "a{1,2}", "-", "x-ay"},
};

// DuckDB refuses each ("invalid repetition size", "bad repetition
// operator", "missing argument", "invalid escape", "trailing \"); the
// last group is valid RE2 this engine does not implement.
const char* kRefused[] = {
    "{2}", "a{2,1}", "a{1001}", "a**", "a*+", "\\q", "a\\", "x{1}{2}", "*a",
    "(+a)", "\\1", "a*??", "a{2}+",
    "^*", "\\b", "[[:alpha:]]", "[\\D]", "(?i)a", "a|b", "(?=a)", "(ab){300}",
};

bool search(const char* pat, const char* text, MatchResult* mr) {
    CompiledPattern cp;
    const bool ok = regex_compile(pat, static_cast<uint32_t>(std::strlen(pat)), &cp);
    EXPECT_TRUE(ok) << "compile failed for /" << pat << "/";
    if (!ok) return false;
    const bool m = regex_search(&cp, text, static_cast<int32_t>(std::strlen(text)), mr);
    EXPECT_FALSE(mr->exhausted) << "/" << pat << "/ on '" << text << "'";
    return m;
}

TEST(RegexBacktrack, MatchesAgreeWithDuckDB) {
    for (const Case& c : kMatch) {
        MatchResult mr;
        EXPECT_EQ(search(c.pat, c.text, &mr), c.want)
            << "/" << c.pat << "/ on '" << c.text << "'";
    }
}

TEST(RegexBacktrack, ReplaceFirstAgreesWithDuckDB) {
    for (const Repl& r : kReplace) {
        MatchResult mr;
        ASSERT_TRUE(search(r.pat, r.text, &mr)) << r.pat;
        char buf[256];
        const int32_t n = regex_substitute(&mr, r.text, r.repl,
            static_cast<uint32_t>(std::strlen(r.repl)), buf, sizeof(buf));
        ASSERT_GE(n, 0);
        std::string out(r.text, static_cast<size_t>(mr.g_start[0]));
        out.append(buf, static_cast<size_t>(n));
        out.append(r.text + mr.g_end[0]);
        EXPECT_EQ(out, r.want) << "/" << r.pat << "/ on '" << r.text << "'";
    }
}

TEST(RegexBacktrack, UnsupportedSyntaxIsRefusedNotReadAsLiteral) {
    for (const char* p : kRefused) {
        CompiledPattern cp;
        EXPECT_FALSE(regex_compile(p, static_cast<uint32_t>(std::strlen(p)), &cp))
            << "/" << p << "/ compiled";
    }
}

// Three stack words per repetition of (ab)+, two for the capture, and three to
// see that no further repetition follows.
TEST(RegexBacktrack, GroupRepetitionsPastTheStackAreExhaustionNotNoMatch) {
    const size_t most = (static_cast<size_t>(kRegexStackWords) - 5u) / 3u;
    std::string text;
    for (size_t i = 0; i <= most; ++i) text += "ab";
    CompiledPattern cp;
    ASSERT_TRUE(regex_compile("^(ab)+$", 7, &cp));
    MatchResult mr;
    EXPECT_FALSE(regex_search(&cp, text.data(), static_cast<int32_t>(text.size()), &mr));
    EXPECT_TRUE(mr.exhausted);
    text.resize(most * 2u);
    EXPECT_TRUE(regex_search(&cp, text.data(), static_cast<int32_t>(text.size()), &mr));
    EXPECT_FALSE(mr.exhausted);
}

TEST(RegexBacktrack, StepBudgetExhaustionIsReported) {
    std::string text(4000, 'a');
    CompiledPattern cp;
    ASSERT_TRUE(regex_compile("^a*a*a*b", 8, &cp));
    MatchResult mr;
    EXPECT_FALSE(regex_search(&cp, text.data(), static_cast<int32_t>(text.size()), &mr));
    EXPECT_TRUE(mr.exhausted);
}

TEST(RegexBacktrack, StaleCaptureFromAFailedStartIsCleared) {
    MatchResult mr;
    ASSERT_TRUE(search("(x)?y", "xzy", &mr));
    EXPECT_EQ(mr.g_start[0], 2);
    EXPECT_EQ(mr.g_start[1], -1);
}

// java.util.regex flavor (regex_compile_java): answers checked against Spark 4.0.1 (JVM).
bool jsearch(const char* pat, const std::string& text, MatchResult* mr) {
    CompiledPattern cp;
    EXPECT_TRUE(regex_compile_java(pat, static_cast<uint32_t>(std::strlen(pat)), &cp)) << pat;
    return regex_search(&cp, text.data(), static_cast<int32_t>(text.size()), mr);
}

TEST(RegexJava, DotExcludesEveryLineTerminator) {
    MatchResult mr;
    EXPECT_FALSE(jsearch("a.b", "a\rb", &mr));
    EXPECT_FALSE(jsearch("a.b", "a\xC2\x85" "b", &mr));
    EXPECT_FALSE(jsearch("a.b", "a\xE2\x80\xA8" "b", &mr));
    EXPECT_FALSE(jsearch("a.b", "a\xE2\x80\xA9" "b", &mr));
    EXPECT_TRUE(jsearch("a.b", "a\xC2\xA0" "b", &mr));   // NBSP is an ordinary character
    CompiledPattern cp;
    ASSERT_TRUE(regex_compile("a.b", 3, &cp));             // the RE2 flavor keeps its answer
    EXPECT_TRUE(regex_search(&cp, "a\rb", 3, &mr));
}

TEST(RegexJava, DollarMatchesBeforeAFinalTerminator) {
    MatchResult mr;
    EXPECT_TRUE(jsearch("b$", "ab\n", &mr));
    EXPECT_EQ(mr.g_end[0], 2);
    EXPECT_TRUE(jsearch("b$", "ab\r\n", &mr));
    EXPECT_TRUE(jsearch("b$", "ab\r", &mr));
    EXPECT_TRUE(jsearch("b$", "ab\xE2\x80\xA8", &mr));
    EXPECT_FALSE(jsearch("b$", "ab\n\n", &mr));
    EXPECT_FALSE(jsearch("b$", "ab\nc", &mr));
}

TEST(RegexJava, SpaceClassHasVerticalTab) {
    MatchResult mr;
    EXPECT_TRUE(jsearch("^\\s$", "\v", &mr));
    EXPECT_FALSE(jsearch("^\\S$", "\v", &mr));
}

TEST(RegexJava, JavaOnlyFormsAreRefused) {
    CompiledPattern cp;
    for (const char* p : {"\\v", "[[a]]", "[a&&b]", "a{", "a{,2}", "x{a}"}) {
        EXPECT_FALSE(regex_compile_java(p, static_cast<uint32_t>(std::strlen(p)), &cp)) << p;
    }
}

TEST(RegexJava, SearchFromKeepsTheStartAnchor) {
    CompiledPattern cp;
    ASSERT_TRUE(regex_compile_java("^a", 2, &cp));
    MatchResult mr;
    EXPECT_TRUE(regex_search_from(&cp, "aa", 2, 0, &mr));
    EXPECT_FALSE(regex_search_from(&cp, "aa", 2, 1, &mr));
    ASSERT_TRUE(regex_compile_java("a", 1, &cp));
    ASSERT_TRUE(regex_search_from(&cp, "aba", 3, 1, &mr));
    EXPECT_EQ(mr.g_start[0], 2);
}

// ---- repeated groups (G2CHK-1487) ----

// "start end" of the match and of each group, "-" for no match, "exhausted".
std::string spans(const std::string& pat, const std::string& text, bool java) {
    CompiledPattern cp;
    if (!regex_compile_flavor(pat.data(), static_cast<uint32_t>(pat.size()), &cp, java)) return "refused";
    MatchResult mr;
    const bool hit = regex_search(&cp, text.data(), static_cast<int32_t>(text.size()), &mr);
    if (mr.exhausted) return hit ? "exhausted and matched" : "exhausted";
    if (!hit) return "-";
    std::string out;
    for (int g = 0; g <= cp.n_groups; ++g) {
        if (g > 0) out += ' ';
        out += std::to_string(mr.g_start[g]) + ' ' + std::to_string(mr.g_end[g]);
    }
    return out;
}

struct Spans { const char* pat; const char* text; const char* want; };

// Go regexp (RE2's answers); DuckDB 1.4.5 agrees on the text of group 1.
const Spans kRepeated[] = {
    {"([^ab ]+){2}$", "xyz", "0 3 2 3"},
    {"((?:B?)+)a", "Ba", "0 2 0 1"},
    {"^a(a{1,2}){2}", "aaa", "0 3 2 3"},
    {"^(a+){3}$", "aaaaa", "0 5 4 5"},
    {"^(a+?){2}$", "aaaaa", "0 5 1 5"},
    {"^((a{1,2}){2}b)+$", "aabaaab", "0 7 3 7 5 6"},
    {"^(?:(a)|)", "a", "refused"},
    {"(?:(a)?b)*", "abb", "0 3 0 1"},        // a repetition without (a) keeps the last one's
    {"^(?:(b)){0,2}", "a", "0 0 -1 -1"},     // a repetition that failed leaves nothing
    {"((a))*($)", "a ", "2 2 -1 -1 -1 -1 2 2"},
    {"(a*)+", "b", "0 0 0 0"},
    {"(a*)+", "aa", "0 2 0 2"},
    {"(a*)*", "b", "0 0 0 0"},
    {"(a*){2,}", "aa", "0 2 2 2"},
    {"(a?\?)+$", "a", "0 1 0 1"},
    {"(a?\?){0,3}$", "a", "0 1 0 1"},
    {"(a*?)+$", "aa", "0 2 0 2"},
    {"(^){2}$", "", "0 0 0 0"},
    {"^(\\w{2,3})+?$", "abcde", "0 5 3 5"},
};

// java.util.regex, JDK 21: an empty repetition is kept.
const Spans kRepeatedJava[] = {
    {"([^ab ]+){2}$", "xyz", "0 3 2 3"},
    {"((?:B?)+)a", "Ba", "0 2 0 1"},
    {"^a(a{1,2}){2}", "aaa", "0 3 2 3"},
    {"(a*)+", "b", "0 0 0 0"},
    {"(a*)+", "aa", "0 2 2 2"},
    {"(a?\?)+$", "a", "0 1 1 1"},
    {"(a?\?){3}$", "a", "0 1 1 1"},
    {"(?:(a)?b)*", "abb", "0 3 0 1"},
};

TEST(RegexRepeatedGroup, AgreesWithRE2) {
    for (const Spans& c : kRepeated) {
        EXPECT_EQ(spans(c.pat, c.text, false), c.want) << "/" << c.pat << "/ on '" << c.text << "'";
    }
}

TEST(RegexRepeatedGroup, AgreesWithJava) {
    for (const Spans& c : kRepeatedJava) {
        EXPECT_EQ(spans(c.pat, c.text, true), c.want) << "/" << c.pat << "/ on '" << c.text << "'";
    }
}

// Exponential for a backtracker without the memo; each answers, and says no.
TEST(RegexRepeatedGroup, NestedRepeatsWithoutAMatchStayPolynomial) {
    const std::string a = std::string(200, 'a') + "!";
    for (const char* p : {"^(a+)+$", "^(a*)*$", "^(\\w+\\s?)*$", "^((a{1,2}){1,2})*$", "^(a+){2,30}$",
                          "^((a?)+)+$", "^(a+?)+?$", "^((a*?)*?b?)*$"}) {
        EXPECT_EQ(spans(p, a, false), "-") << p;
        EXPECT_EQ(spans(p, a, true), "-") << p;
    }
}

std::string repeat(const std::string& unit, size_t n, const std::string& between = "") {
    std::string out;
    for (size_t i = 0; i < n; ++i) out += (i > 0 ? between : "") + unit;
    return out;
}

// A word limit on a text that breaks it: states x counts x length, not more.
TEST(RegexRepeatedGroup, BoundedCountsAnswerOn64KBOfText) {
    std::string prose = repeat("lorem ipsum dolor sit amet", 2500, " ");
    ASSERT_GE(prose.size(), 65536u);
    for (const char* p : {"^(\\w+\\s?){1,200}$", "^(\\w+\\s*){1,100}$", "^(\\w{1,10}\\s?){1,200}$", "^(\\w+?\\s?){2,30}$",
                          "^(\\w+\\s?){200}$", "^((\\w+)\\s?){50,200}$"}) {
        EXPECT_EQ(spans(p, prose + "!", false), "-") << p;
        EXPECT_EQ(spans(p, prose + "!", true), "-") << p;
        EXPECT_EQ(spans(p, prose.substr(0, 252) + "!", false), "-") << p;
    }
    const std::string a(65536, 'a');
    for (const char* p : {"^(a+){2,30}$", "^([0-9a-f]+:?){2,8}$", "^([A-Za-z]+[ -]?){2,5}$", "^(a+){2,1000}$",
                          "^(\\s*\\w+){1,1000}$", "^(\\w+?\\s?){2,8}$"}) {
        EXPECT_EQ(spans(p, a + "!", false), "-") << p;
        EXPECT_EQ(spans(p, a + "!", true), "-") << p;
    }
    EXPECT_EQ(spans("^(a+){2,30}$", a, false), "0 65536 65535 65536");
    EXPECT_EQ(spans("^(\\w+\\s?){1,200}$", repeat("word", 200, " "), false), "0 999 995 999");
    EXPECT_EQ(spans("^(\\w+\\s?){1,200}$", repeat("word", 201, " "), false), "-");
}

// Chains of empty repetitions of a counted group inside another counted group.
TEST(RegexRepeatedGroup, NestedCountsOfAGroupThatCanBeEmptyAnswer) {
    const Spans cases[] = {   // Go regexp
        {"((a?){0,16}b?){0,17}b$", "a", "-"},
        {"^(^[a-c]*){2,3}$", "bac", "0 3 0 3"},   // the copies still owed come first: '^' cannot match later
        {"(^(a?\?)[ab]*){2}$", "ab", "0 2 0 2 0 0"},
        {"((a?){0,16}b?){0,17}b$", "ab", "0 2 1 1 1 1"},
        {"((\\w* ?){0,17},?){0,17};", "a", "-"},
        {"^((\\w*,?){0,20};?){0,17}$", "ab,ba;c!", "-"},
        {"^((\\w*,?){0,20};?){0,17}$", "ab,ba;c", "0 7 7 7 7 7"},
        {"(((a?)(b?)){5,40}b?){0,17}$", "", "0 0 0 0 0 0 0 0 0 0"},
        {"(((a?)(b?)){5,40}b?){0,17}$", "ab", "0 2 2 2 2 2 2 2 2 2"},
        {"((a?\?){0,16}b?){0,17}b$", "a", "-"},
        {"((\\w*? ?){0,17},?){0,17};", "a", "-"},
    };
    for (const Spans& c : cases) EXPECT_EQ(spans(c.pat, c.text, false), c.want) << c.pat << " on " << c.text;
    for (const int inner : {15, 16, 17, 50}) {
        for (const int outer : {2, 8, 17}) {
            const std::string p = "^((\\w*\\s*){1," + std::to_string(inner) + "}[,;]?){1," + std::to_string(outer) + "}$";
            EXPECT_EQ(spans(p, "a b, c d; 12.5 x-y", false), "-") << p;
            EXPECT_EQ(spans(p, "a b, c d; 12.5 x-y", true), "-") << p;
        }
    }
}

// The same bodies on texts too long for a bit per repetition number.
TEST(RegexRepeatedGroup, CountsOfAGroupThatCanBeEmptyAnswerOn64KBOfText) {
    const std::string prose = repeat("lorem ipsum dolor sit amet", 2500, " ");
    ASSERT_GE(prose.size(), 65536u);
    for (const char* p : {"^(\\w*\\s?){1,200}$", "^(\\w*\\s*){0,50}$", "^(\\w*\\s?){0,400}$"}) {
        EXPECT_EQ(spans(p, prose.substr(0, 251), false), "0 251 251 251") << p;
        for (const size_t n : {size_t{252}, size_t{327}, size_t{1300}, prose.size()}) {
            EXPECT_EQ(spans(p, prose.substr(0, n) + "!", false), "-") << p << " on " << n;
            EXPECT_EQ(spans(p, prose.substr(0, n) + "!", true), "-") << p << " on " << n;
        }
    }
}

// chukonu's plan digest hashes the blob.
TEST(RegexBacktrack, CompileSetsEveryByte) {
    for (const char* p : {"", "a", "^$", "(\\w+)=([^;]*)", "((\\w+)\\s*=\\s*([^;]*);?\\s*)*$", "((a?){0,16}b?){0,17}b$", "(a*?)+$"}) {
        for (const bool java : {false, true}) {
            CompiledPattern a, b;
            std::memset(static_cast<void*>(&a), 0x00, sizeof(a));
            std::memset(static_cast<void*>(&b), 0xFF, sizeof(b));
            const uint32_t n = static_cast<uint32_t>(std::strlen(p));
            ASSERT_TRUE(regex_compile_flavor(p, n, &a, java)) << p;
            ASSERT_TRUE(regex_compile_flavor(p, n, &b, java)) << p;
            EXPECT_EQ(std::memcmp(&a, &b, sizeof(a)), 0) << p;
        }
    }
}

// A match that begins with '$' is looked for near the end of the text only.
TEST(RegexBacktrack, PatternsThatBeginWithTheEndAnchor) {
    const std::string x(40, 'x');
    EXPECT_EQ(spans("^$", x, false), "-");
    EXPECT_EQ(spans("^$", "", false), "0 0");
    EXPECT_EQ(spans("^$", "\n", false), "-");
    EXPECT_EQ(spans("$", x, false), "40 40");
    EXPECT_EQ(spans("$", x + "\n", false), "41 41");
    EXPECT_EQ(spans("$(a?)", "\xE6\x97\xA5\xE6\x9C\xAC", false), "6 6 6 6");
    for (const char* end : {"\n", "\r", "\r\n", "\xC2\x85", "\xE2\x80\xA8", "\xE2\x80\xA9"}) {
        EXPECT_EQ(spans("$", x + end, true), "40 40");
        EXPECT_EQ(spans("^$", end, true), "0 0");
        EXPECT_EQ(spans("^$", "x" + std::string(end), true), "-");
    }
}

TEST(RegexRepeatedGroup, StackHoldsAFewHundredRepetitions) {
    const size_t n = 300;
    const struct { const char* pat; std::string text; } cases[] = {
        {"^((\\w+)=(\\w+)&?)+$", repeat("key=val", n, "&")},
        {"^((\\w+)\\s*=\\s*([^;]*);?\\s*)*$", repeat("k = v;", n, " ")},
        {"([?&]([^=&]+)=([^&]*))+", "/p?k=v" + repeat("&k=v", n - 1)},
        {"^(([^:]+):([^;]*);)+$", repeat("k:v;", n)},
        {"^(\\w+=[^,]*,?)+$", repeat("key=val", n, ",")},
        {"^(-?\\d+(\\.\\d+)?,?)+$", repeat("1.5", n, ",")},
        {"^(\\s*at [\\w.$]+\\([^)]*\\)\\n?)+$", repeat("  at a.b.C(F.java:1)", n, "\n")},
        {"\"([^\"\\\\]*(\\\\.)?)*\"", "\"" + repeat("ab\\n", n) + "\""},
    };
    for (const auto& c : cases) {
        const std::string got = spans(c.pat, c.text, false);
        EXPECT_NE(got, "-") << c.pat;
        EXPECT_NE(got.rfind("exhausted", 0), 0u) << c.pat;
    }
}

// The three ways to match a pattern (RegexWay) and the byte sets that skip
// ends: `$`, a literal, a class, a multi-byte character, the end of a group.
TEST(RegexBacktrack, EndsThatCannotContinueAreSkippedNotLost) {
    const Spans kEnds[] = {
        {"^(.*?)$", "a b", "0 3 0 3"},       {"([^.]+)$", "a.b.cd", "4 6 4 6"},   {"(\\w+)$", "a b", "2 3 2 3"},
        {"^\\s*(.*?)\\s*$", " a b ", "0 5 1 4"}, {"^(.*)/(.*)$", "a/b/c", "0 5 0 3 4 5"},
        {"(.*)é(.*)", "aébéc", "0 7 0 4 6 7"}, {"(.*?)é", "aéb", "0 3 0 1"},      {"(a*)(a?)$", "aa", "0 2 0 2 2 2"},
        {"(a*)(a)$", "aaa", "0 3 0 2 2 3"},  {"(\\w*)(\\d+)", "ab12", "0 4 0 3 3 4"}, {"(a?)(b?)c", "abc", "0 3 0 1 1 2"},
        {"^(x)?(y)?z", "yz", "0 2 -1 -1 0 1"}, {"(a{2,3})(a*?)$", "aaaa", "0 4 0 3 3 4"}, {"([^,]{1,2}),", "abc,", "1 4 1 3"},
        {"^$", "", "0 0"},                   {"^", "a", "0 0"},                   {"a*$", "ba", "1 2"},
    };
    for (const Spans& c : kEnds) EXPECT_EQ(spans(c.pat, c.text, false), c.want) << "/" << c.pat << "/ on '" << c.text << "'";
    EXPECT_EQ(spans("(\\w+)$", "ab\n", true), "0 2 0 2");   // Java's $ before a final terminator
    EXPECT_EQ(spans("([^x]*?)$", "ab\n", true), "0 2 0 2");
    EXPECT_EQ(spans("(.*)$", "ab\xC2\x85", true), "0 2 0 2");
}

// Past the memo, the stack or the steps, the search says so.
TEST(RegexRepeatedGroup, PastTheBoundsTheSearchIsExhaustedNotNoMatch) {
    const std::string a = std::string(kRegexMemoBits, 'a') + "!";
    for (const char* p : {"^(aa?)+$", "^(a{1,2}){2,1000}$", "^(a?\?)+$", "^(?:a?){3,}$"}) {
        EXPECT_EQ(spans(p, a, false), "exhausted") << p;
        EXPECT_EQ(spans(p, a, true), "exhausted") << p;
    }
    EXPECT_EQ(spans("^(a+)+$", a, false), "-");
    const std::string yes = "0 " + std::to_string(kRegexMemoBits) + " 0 " + std::to_string(kRegexMemoBits);
    EXPECT_EQ(spans("^(a+)+!", a, false), "0 " + std::to_string(kRegexMemoBits + 1) + yes.substr(yes.find(" 0 ")));
}

TEST(RegexRepeatedGroup, LargestPatternsStayInBounds) {
    std::string nested;
    for (int i = 0; i < kRegexMaxGroupDepth; ++i) nested += "(?:";
    nested += "a";
    for (int i = 0; i < kRegexMaxGroupDepth; ++i) nested += "){0,2}";
    EXPECT_EQ(spans(nested, "aaaa", false), "0 4");
    EXPECT_EQ(spans(nested, "aaaa", true), "0 4");
    EXPECT_EQ(spans("(?:" + nested + ")", "aaaa", false), "refused");
    for (size_t at; (at = nested.find(",2}")) != std::string::npos;) nested.replace(at, 3, ",1000}");
    EXPECT_EQ(spans(nested, "aaaa", false), "0 4");
    nested.insert(nested.find('a') + 1, "?\?");   // a lazy body passes every empty copy
    EXPECT_EQ(spans(nested, "aaaa", false), "exhausted");
    std::string wide;
    for (int i = 0; i < kMaxNodes / 2; ++i) wide += "(?:){0,2}";   // every node a repeated group
    EXPECT_EQ(spans(wide, "a", false), "0 0");
    EXPECT_EQ(spans("(?:a{0,2}){0,100}b", "aaaaaaaaaaaaaaaaaaaaaaaa", false), "-");
}

// tests/gen_regex_backtrack_cases.py: its header says what is compared. The
// committed file is a sample; BOLT_REGEX_CASES names a larger one.
TEST(RegexRepeatedGroup, RandomPatternsAgreeWithPythonGoAndJava) {
    const char* other = std::getenv("BOLT_REGEX_CASES");
    const std::string path = other != nullptr ? other : BOLT_TEST_DATA_DIR "/regex_backtrack_cases.txt";
    std::ifstream in(path);
    ASSERT_TRUE(in.good()) << "missing " << path;
    size_t rows = 0, wrong = 0;
    for (std::string line; std::getline(in, line); ++rows) {
        const size_t p = line.find('\t') + 1, t = line.find('\t', p) + 1, w = line.find('\t', t) + 1;
        ASSERT_TRUE(p > 0 && t > p && w > t) << line;
        const std::string oracle = line.substr(0, p - 1), pat = line.substr(p, t - 1 - p), want = line.substr(w);
        std::string text = line.substr(t, w - 1 - t);
        for (size_t at; (at = text.find("\\n")) != std::string::npos;) text.replace(at, 2, "\n");
        std::string got = spans(pat, text, oracle.rfind("java", 0) == 0);
        if (oracle.back() == '0' && got.rfind(want + " ", 0) == 0) got = want;   // only the start of the answer
        if (got != want && ++wrong <= 20) {
            ADD_FAILURE() << oracle << " /" << pat << "/ on '" << line.substr(t, w - 1 - t) << "': want " << want
                          << ", got " << got;
        }
    }
    EXPECT_EQ(wrong, 0u);
    EXPECT_GE(rows, 4000u);
    RecordProperty("pairs", static_cast<int>(rows));
}

}  // namespace
