// test_bolt_utf8.cpp — coverage for the UTF-8 native operator kernels.

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "bolt/bolt_arena.h"
#include "bolt/bolt_types.h"
#include "bolt/kernels/bolt_utf8.h"

using bolt::Arena;
using bolt::StringView;
namespace ku = bolt::kernels::utf8;

namespace {

// Build an inline StringView from a string literal (<= 12 bytes).
static StringView make_inline(const char* s) {
    return StringView::from_cstr(s);
}

// Build a spilled view backed by an external byte buffer.  Caller passes the
// buffer base and a byte offset; we set ref.offset accordingly.  Length must
// be > 12 to exercise the spilled path.
static StringView make_spilled(const char* bytes, uint32_t len, uint32_t offset) {
    StringView v;
    memset(&v, 0, sizeof(v));
    v.length = len;
    memcpy(v.prefix, bytes, 4);
    v.ref.buf_idx = 0;
    v.ref.offset = offset;
    return v;
}

class Utf8Test : public ::testing::Test {
protected:
    Arena arena_;
};

TEST_F(Utf8Test, CompareInline) {
    StringView a[3] = {
        make_inline("apple"),
        make_inline("banana"),
        make_inline("cherry"),
    };
    StringView b[3] = {
        make_inline("apple"),
        make_inline("banana_"),  // longer
        make_inline("cherryy"),  // longer
    };
    int32_t out[3];
    ku::utf8_compare(a, b, out, 3);
    EXPECT_EQ(out[0],  0);
    EXPECT_EQ(out[1], -1);
    EXPECT_EQ(out[2], -1);
}

TEST_F(Utf8Test, FilterEqInline) {
    StringView data[5] = {
        make_inline("foo"),
        make_inline("bar"),
        make_inline("foo"),
        make_inline("baz"),
        make_inline("foo"),
    };
    int32_t sel[5];
    auto needle = make_inline("foo");
    int64_t c = ku::utf8_filter_eq(data, 5, needle, sel);
    ASSERT_EQ(c, 3);
    EXPECT_EQ(sel[0], 0);
    EXPECT_EQ(sel[1], 2);
    EXPECT_EQ(sel[2], 4);
}

TEST_F(Utf8Test, FilterEqSpilled) {
    // 16-byte strings exercise spilled path.
    const char buf[] = "AAAAAAAAAAAAAAAA"  // 16
                       "BBBBBBBBBBBBBBBB"
                       "AAAAAAAAAAAAAAAA";
    StringView data[3] = {
        make_spilled(buf, 16, 0),
        make_spilled(buf + 16, 16, 16),
        make_spilled(buf + 32, 16, 32),
    };
    auto needle = make_spilled(buf, 16, 0);
    int32_t sel[3];
    int64_t c = ku::utf8_filter_eq(data, 3, needle, sel, buf, buf);
    ASSERT_EQ(c, 2);
    EXPECT_EQ(sel[0], 0);
    EXPECT_EQ(sel[1], 2);
}

TEST_F(Utf8Test, FilterNe) {
    StringView data[3] = {
        make_inline("foo"),
        make_inline("bar"),
        make_inline("foo"),
    };
    auto needle = make_inline("foo");
    int32_t sel[3];
    int64_t c = ku::utf8_filter_ne(data, 3, needle, sel);
    ASSERT_EQ(c, 1);
    EXPECT_EQ(sel[0], 1);
}

// G2FEAT-341 — the inline masked-compare lane must be exact even when a
// producer leaves GARBAGE in an inline view's unused prefix/inline_data
// bytes (the mask, not zero-padding, carries correctness).
TEST_F(Utf8Test, FilterEqInlineGarbagePadding) {
    StringView data[4] = {
        make_inline("ZTEK"),
        make_inline("ZETA"),
        make_inline("ZTEK"),
        make_inline("ZT"),      // shorter — length leg must reject
    };
    // Poison every unused byte past each view's logical length.
    for (auto& v : data) {
        for (uint32_t b = v.length; b < 4u; ++b) v.prefix[b] = char(0xA5);
        const uint32_t tl = (v.length > 4u) ? v.length - 4u : 0u;
        for (uint32_t b = tl; b < 8u; ++b) v.inline_data[b] = char(0x5A);
    }
    auto needle = make_inline("ZTEK");
    for (uint32_t b = 0; b < 8u; ++b) needle.inline_data[b] = char(0x77);
    int32_t sel[4];
    int64_t c = ku::utf8_filter_eq(data, 4, needle, sel);
    ASSERT_EQ(c, 2);
    EXPECT_EQ(sel[0], 0);
    EXPECT_EQ(sel[1], 2);
    // Boundary lengths: 4 (prefix-only), 12 (full inline), 0 (empty).
    StringView d2[3] = { make_inline("ABCD"), make_inline("ABCDEFGHIJKL"),
                         make_inline("") };
    int64_t c4 = ku::utf8_filter_eq(d2, 3, make_inline("ABCD"), sel);
    ASSERT_EQ(c4, 1);
    EXPECT_EQ(sel[0], 0);
    int64_t c12 = ku::utf8_filter_eq(d2, 3, make_inline("ABCDEFGHIJKL"), sel);
    ASSERT_EQ(c12, 1);
    EXPECT_EQ(sel[0], 1);
    int64_t c0 = ku::utf8_filter_eq(d2, 3, make_inline(""), sel);
    ASSERT_EQ(c0, 1);
    EXPECT_EQ(sel[0], 2);
}

// G2FEAT-341 — sparse (_selected) variants: same results as the dense
// kernels restricted to the selection, with sel_out carrying ROW ids.
TEST_F(Utf8Test, FilterEqNeSelected) {
    StringView data[6] = {
        make_inline("L"),  make_inline("T"), make_inline("L"),
        make_inline("N"),  make_inline("L"), make_inline("LL"),
    };
    const int32_t sel_in[4] = {0, 2, 3, 5};   // window skips rows 1 and 4
    auto needle = make_inline("L");
    int32_t sel_out[6];
    int64_t c = ku::utf8_filter_eq_selected(data, sel_in, 4, needle, sel_out);
    ASSERT_EQ(c, 2);
    EXPECT_EQ(sel_out[0], 0);
    EXPECT_EQ(sel_out[1], 2);
    c = ku::utf8_filter_ne_selected(data, sel_in, 4, needle, sel_out);
    ASSERT_EQ(c, 2);
    EXPECT_EQ(sel_out[0], 3);
    EXPECT_EQ(sel_out[1], 5);
}

TEST_F(Utf8Test, FilterEqSelectedSpilledScalar) {
    const char buf[] = "AAAAAAAAAAAAAAAA"    // 16
                       "BBBBBBBBBBBBBBBB"
                       "AAAAAAAAAAAAAAAA";
    StringView data[3] = {
        make_spilled(buf, 16, 0),
        make_spilled(buf + 16, 16, 16),
        make_spilled(buf + 32, 16, 32),
    };
    const int32_t sel_in[3] = {0, 1, 2};
    auto needle = make_spilled(buf, 16, 0);
    int32_t sel_out[3];
    int64_t c = ku::utf8_filter_eq_selected(data, sel_in, 3, needle, sel_out,
                                            buf, buf);
    ASSERT_EQ(c, 2);
    EXPECT_EQ(sel_out[0], 0);
    EXPECT_EQ(sel_out[1], 2);
    c = ku::utf8_filter_ne_selected(data, sel_in, 3, needle, sel_out, buf, buf);
    ASSERT_EQ(c, 1);
    EXPECT_EQ(sel_out[0], 1);
}

TEST_F(Utf8Test, HashStability) {
    auto a = make_inline("hello");
    auto b = make_inline("hello");
    uint64_t ha = ku::utf8_hash_one(a.prefix, a.length);
    uint64_t hb = ku::utf8_hash_one(b.prefix, b.length);
    EXPECT_EQ(ha, hb);
    auto c = make_inline("world");
    uint64_t hc = ku::utf8_hash_one(c.prefix, c.length);
    EXPECT_NE(ha, hc);
}

TEST_F(Utf8Test, HashArray) {
    StringView d[4] = {
        make_inline("foo"), make_inline("bar"),
        make_inline("foo"), make_inline("baz"),
    };
    uint64_t out[4];
    ku::utf8_hash(d, 4, out);
    EXPECT_EQ(out[0], out[2]);
    EXPECT_NE(out[0], out[1]);
    EXPECT_NE(out[0], out[3]);
}

TEST_F(Utf8Test, LikeCompileClassification) {
    ku::CompiledLike p;
    auto pat = make_inline("foo");
    ASSERT_TRUE(ku::utf8_like_compile(pat, &p));
    EXPECT_EQ(p.kind, ku::LikeKind::Exact);

    pat = make_inline("foo%");
    ASSERT_TRUE(ku::utf8_like_compile(pat, &p));
    EXPECT_EQ(p.kind, ku::LikeKind::Prefix);

    pat = make_inline("%BRASS");
    ASSERT_TRUE(ku::utf8_like_compile(pat, &p));
    EXPECT_EQ(p.kind, ku::LikeKind::Suffix);
    EXPECT_EQ(p.literal_len, 5u);

    pat = make_inline("%mid%");
    ASSERT_TRUE(ku::utf8_like_compile(pat, &p));
    EXPECT_EQ(p.kind, ku::LikeKind::Contains);

    pat = make_inline("a_b%c");
    ASSERT_TRUE(ku::utf8_like_compile(pat, &p));
    EXPECT_EQ(p.kind, ku::LikeKind::General);
}

TEST_F(Utf8Test, LikeFilterPrefixSuffixContainsExact) {
    StringView data[6] = {
        make_inline("brass"),
        make_inline("steel"),
        make_inline("copperBRASS"),
        make_inline("BRASS"),
        make_inline("aluminum"),
        make_inline("middle"),
    };
    ku::CompiledLike p;
    int32_t sel[6];

    auto suf = make_inline("%BRASS");
    ASSERT_TRUE(ku::utf8_like_compile(suf, &p));
    int64_t c = ku::utf8_filter_like(data, 6, &p, sel);
    ASSERT_EQ(c, 2);
    EXPECT_EQ(sel[0], 2);
    EXPECT_EQ(sel[1], 3);

    auto pre = make_inline("brass%");
    ASSERT_TRUE(ku::utf8_like_compile(pre, &p));
    c = ku::utf8_filter_like(data, 6, &p, sel);
    ASSERT_EQ(c, 1);
    EXPECT_EQ(sel[0], 0);

    auto contains = make_inline("%idd%");
    ASSERT_TRUE(ku::utf8_like_compile(contains, &p));
    c = ku::utf8_filter_like(data, 6, &p, sel);
    ASSERT_EQ(c, 1);
    EXPECT_EQ(sel[0], 5);

    auto exact = make_inline("steel");
    ASSERT_TRUE(ku::utf8_like_compile(exact, &p));
    c = ku::utf8_filter_like(data, 6, &p, sel);
    ASSERT_EQ(c, 1);
    EXPECT_EQ(sel[0], 1);
}

TEST_F(Utf8Test, LikeGeneral) {
    StringView data[5] = {
        make_inline("aXbYc"),
        make_inline("aXbZc"),
        make_inline("aXbc"),
        make_inline("ab"),
        make_inline("aXXbYYc"),
    };
    ku::CompiledLike p;
    auto pat = make_inline("a_b%c");
    ASSERT_TRUE(ku::utf8_like_compile(pat, &p));
    int32_t sel[5];
    int64_t c = ku::utf8_filter_like(data, 5, &p, sel);
    // Matches: "aXbYc" (X then "Yc"->%c absorbs "Y"+c?  needs Y then "c").
    // Let's enumerate: pattern = LIT(a), UND, LIT(b), PCT, LIT(c).
    //  "aXbYc" -> a,X,b,Yc?  after PCT we need final LIT 'c'.  "Y"+"c" => yes.
    //  "aXbZc" -> yes.
    //  "aXbc"  -> yes (% matches empty).
    //  "ab"    -> _ matches X but b doesn't follow.  no.
    //  "aXXbYYc"-> _ matches X, then need 'b' at offset 2 which is 'X'.  no.
    ASSERT_EQ(c, 3);
    EXPECT_EQ(sel[0], 0);
    EXPECT_EQ(sel[1], 1);
    EXPECT_EQ(sel[2], 2);
}

TEST_F(Utf8Test, LikeNotLike) {
    StringView data[3] = {
        make_inline("foo"), make_inline("bar"), make_inline("foo"),
    };
    ku::CompiledLike p;
    auto pat = make_inline("foo");
    ASSERT_TRUE(ku::utf8_like_compile(pat, &p));
    int32_t sel[3];
    int64_t c = ku::utf8_filter_not_like(data, 3, &p, sel);
    ASSERT_EQ(c, 1);
    EXPECT_EQ(sel[0], 1);
}

TEST_F(Utf8Test, Substring) {
    StringView in[3] = {
        make_inline("hello"),
        make_inline("worldwide!"),
        make_inline("abcdefghijkl"),  // 12 bytes (still inline)
    };
    StringView out[3];
    // SUBSTRING(s, 2, 3): 1-based start 2, length 3.
    ku::utf8_substring(in, 3, 2, 3, out, &arena_, reinterpret_cast<const char*>(&arena_));
    EXPECT_EQ(out[0].length, 3u);
    EXPECT_EQ(memcmp(out[0].prefix, "ell", 3), 0);
    EXPECT_EQ(out[1].length, 3u);
    EXPECT_EQ(memcmp(out[1].prefix, "orl", 3), 0);
    EXPECT_EQ(out[2].length, 3u);
    EXPECT_EQ(memcmp(out[2].prefix, "bcd", 3), 0);
}

TEST_F(Utf8Test, SubstringSaturatesAndClamps) {
    StringView in[2] = { make_inline("abcd"), make_inline("xy") };
    StringView out[2];
    // start past end → empty
    ku::utf8_substring(in, 2, 10, 5, out, &arena_, reinterpret_cast<const char*>(&arena_));
    EXPECT_EQ(out[0].length, 0u);
    EXPECT_EQ(out[1].length, 0u);
    // start < 1 → clamp to 1; length saturates at remaining.
    ku::utf8_substring(in, 2, 0, 100, out, &arena_, reinterpret_cast<const char*>(&arena_));
    EXPECT_EQ(out[0].length, 4u);
    EXPECT_EQ(out[1].length, 2u);
}

TEST_F(Utf8Test, Trim) {
    StringView in[3] = {
        make_inline("  hi  "),
        make_inline("nope"),
        make_inline("\tx\n"),
    };
    StringView lo[3], ro[3], to[3];
    auto anchor = reinterpret_cast<const char*>(&arena_);
    ku::utf8_ltrim(in, 3, lo, &arena_, anchor);
    ku::utf8_rtrim(in, 3, ro, &arena_, anchor);
    ku::utf8_trim (in, 3, to, &arena_, anchor);
    EXPECT_EQ(lo[0].length, 4u);
    EXPECT_EQ(memcmp(lo[0].prefix, "hi  ", 4), 0);
    EXPECT_EQ(ro[0].length, 4u);
    EXPECT_EQ(memcmp(ro[0].prefix, "  hi", 4), 0);
    EXPECT_EQ(to[0].length, 2u);
    EXPECT_EQ(memcmp(to[0].prefix, "hi", 2), 0);
    EXPECT_EQ(lo[1].length, 4u);  // unchanged
    EXPECT_EQ(to[2].length, 1u);
}

TEST_F(Utf8Test, UpperLower) {
    StringView in[3] = {
        make_inline("Hello"),
        make_inline("MIXED case"),
        make_inline("123"),
    };
    StringView up[3], lo[3];
    auto anchor = reinterpret_cast<const char*>(&arena_);
    ku::utf8_upper(in, 3, up, &arena_, anchor);
    ku::utf8_lower(in, 3, lo, &arena_, anchor);
    EXPECT_EQ(up[0].length, 5u);
    EXPECT_EQ(memcmp(up[0].prefix, "HELL", 4), 0);
    EXPECT_EQ(up[0].inline_data[0], 'O');
    EXPECT_EQ(lo[1].length, 10u);
    EXPECT_EQ(memcmp(lo[1].prefix, "mixe", 4), 0);
    EXPECT_EQ(up[2].length, 3u);
    EXPECT_EQ(memcmp(up[2].prefix, "123", 3), 0);
}

TEST_F(Utf8Test, ByteAndCharLength) {
    StringView in[3] = {
        make_inline("hi"),         // 2 ASCII
        make_inline("a\xc3\xa9"),  // 'a' + 'é' (2-byte UTF-8) = 3 bytes / 2 codepoints
        make_inline(""),
    };
    int32_t bl[3], cl[3];
    ku::utf8_byte_length(in, 3, bl);
    ku::utf8_char_length(in, 3, cl);
    EXPECT_EQ(bl[0], 2);  EXPECT_EQ(cl[0], 2);
    EXPECT_EQ(bl[1], 3);  EXPECT_EQ(cl[1], 2);
    EXPECT_EQ(bl[2], 0);  EXPECT_EQ(cl[2], 0);
}

TEST_F(Utf8Test, Position) {
    StringView hay[3] = {
        make_inline("hello world"),
        make_inline("nope"),
        make_inline("abcabc"),
    };
    int32_t pos[3];
    auto needle = make_inline("ab");
    ku::utf8_position(hay, 3, needle, pos);
    EXPECT_EQ(pos[0], 0);    // missing
    EXPECT_EQ(pos[1], 0);
    EXPECT_EQ(pos[2], 1);    // 1-based
    // Empty needle → position 1.
    auto empty = make_inline("");
    ku::utf8_position(hay, 1, empty, pos);
    EXPECT_EQ(pos[0], 1);
}

TEST_F(Utf8Test, Concat) {
    StringView a[2] = { make_inline("foo"), make_inline("hello_") };
    StringView b[2] = { make_inline("bar"), make_inline("world!!") };
    StringView out[2];
    auto anchor = reinterpret_cast<const char*>(&arena_);
    ku::utf8_concat(a, b, 2, out, &arena_, anchor);
    EXPECT_EQ(out[0].length, 6u);
    EXPECT_EQ(memcmp(out[0].prefix, "foob", 4), 0);
    EXPECT_EQ(out[0].inline_data[0], 'a');
    EXPECT_EQ(out[0].inline_data[1], 'r');
    EXPECT_EQ(out[1].length, 13u);  // spilled
    EXPECT_FALSE(out[1].is_inline());
}

TEST_F(Utf8Test, Replace) {
    StringView in[3] = {
        make_inline("ababab"),
        make_inline("nochange"),
        make_inline("xx"),
    };
    StringView out[3];
    auto anchor = reinterpret_cast<const char*>(&arena_);
    auto from = make_inline("a");
    auto to   = make_inline("Z");
    ku::utf8_replace(in, 3, from, to, out, &arena_, anchor);
    EXPECT_EQ(out[0].length, 6u);
    EXPECT_EQ(memcmp(out[0].prefix, "ZbZb", 4), 0);
    EXPECT_EQ(out[1].length, 8u);
    EXPECT_EQ(out[2].length, 2u);
    EXPECT_EQ(memcmp(out[2].prefix, "xx", 2), 0);
}

TEST_F(Utf8Test, ReplaceGrows) {
    StringView in[1] = { make_inline("aaa") };
    StringView out[1];
    auto anchor = reinterpret_cast<const char*>(&arena_);
    auto from = make_inline("a");
    auto to   = make_inline("ZZZZ");  // grows 3x
    ku::utf8_replace(in, 1, from, to, out, &arena_, anchor);
    EXPECT_EQ(out[0].length, 12u);  // 3 * 4 = 12 (still inline)
}

// ===========================================================================
// StringView::cmp_prefix + sv_bytelex_{min,max} — byte-lex semantics for
// typed GROUP BY MIN/MAX over Utf8 keys. Regression coverage for the
// "short string beats long string regardless of content" bug in the old
// length-first cmp_prefix shortcut.
// ===========================================================================

// ===========================================================================
// utf8_substr_const (bolt_string.h) — vectorized fixed-window SUBSTRING.
// ===========================================================================
}  // namespace

#include "bolt/kernels/bolt_string.h"

namespace {

TEST_F(Utf8Test, SubstrConst_PrefixInline) {
    // The TPC-H Q22 shape: substring(x, 1, 2) — country code from a phone.
    StringView in[4] = {
        make_inline("13-456-789"),  // -> "13"
        make_inline("31-000"),      // -> "31"
        make_inline("7"),           // start past end of the 2-window -> "7"
        make_inline(""),            // empty -> empty
    };
    StringView out[4];
    bolt::kernels::utf8_substr_const(in, 4, nullptr, /*start1=*/1, /*take=*/2, out);
    EXPECT_EQ(out[0].length, 2u);
    EXPECT_EQ(memcmp(out[0].prefix, "13", 2), 0);
    EXPECT_EQ(out[1].length, 2u);
    EXPECT_EQ(memcmp(out[1].prefix, "31", 2), 0);
    EXPECT_EQ(out[2].length, 1u);             // saturated at remaining bytes
    EXPECT_EQ(out[2].prefix[0], '7');
    EXPECT_EQ(out[3].length, 0u);             // empty source -> empty
}

TEST_F(Utf8Test, SubstrConst_MidWindowAndClamp) {
    StringView in[3] = {
        make_inline("abcdefgh"),    // substring(.,3,4) -> "cdef"
        make_inline("ab"),          // start 3 past end -> empty
        make_inline("abcdefgh"),    // substring(.,7,9) -> "gh" (saturate)
    };
    StringView o1[3], o2[3];
    bolt::kernels::utf8_substr_const(in, 3, nullptr, 3, 4, o1);
    EXPECT_EQ(o1[0].length, 4u);
    EXPECT_EQ(memcmp(o1[0].prefix, "cdef", 4), 0);
    EXPECT_EQ(o1[1].length, 0u);
    bolt::kernels::utf8_substr_const(in, 3, nullptr, 7, 9, o2);
    EXPECT_EQ(o2[2].length, 2u);
    EXPECT_EQ(memcmp(o2[2].prefix, "gh", 2), 0);
}

// W31-L18q -- THE GAP THE THREE CASES ABOVE LEAVE OPEN.
//
// `SubstrConst_SpilledSourcePrefixWindow` below uses start1=1 take=2, i.e.
// start+take = 3, which is INSIDE the real 4-byte prefix -- and its own
// comment says so ("prefix[] holds the first 4 bytes"). So the test was
// written to the CORRECT model while the kernel's guard read
// `start + t <= 12u`, and nothing probed the window BETWEEN them: bytes 5..12
// of a SPILLED view, which are not string data at all but the
// `{buf_idx, offset}` ref, because `inline_data` and `ref` share a union.
//
// Measured through the SQL surface before the fix: `substring(v,1,10)` over a
// 20-byte value answered 'abcd' where DuckDB answers 'abcdefghij' -- the four
// real prefix bytes followed by the ref's zero bytes, which renders as a
// plausible SHORT STRING rather than as visible garbage. TPC-H Q22's
// `substring(c_phone,1,2)` -- the case this kernel was written for -- is
// start+take = 3 and is correct either way, which is why no board saw it.
TEST_F(Utf8Test, SubstrConst_SpilledSourceWindowPastPrefix) {
    const char* big = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";   // 26 bytes, spilled
    StringView sp = make_spilled(big, 26, 0);
    StringView out[1];

    // Window 1..10 crosses byte 4, so it MUST consult the base. Reading the
    // view's own bytes gives "ABCD" + six bytes of ref.
    bolt::kernels::utf8_substr_const(&sp, 1, big, 1, 10, out);
    EXPECT_EQ(out[0].length, 10u);
    EXPECT_EQ(memcmp(out[0].prefix, "ABCDEFGHIJ", 10), 0);

    // A window that STARTS past the prefix -- nothing correct can come from
    // the view alone.
    bolt::kernels::utf8_substr_const(&sp, 1, big, 5, 4, out);
    EXPECT_EQ(out[0].length, 4u);
    EXPECT_EQ(memcmp(out[0].prefix, "EFGH", 4), 0);

    // Exactly the boundary: start+take == 4 is the last window that may skip
    // the chase, and start+take == 5 is the first that may not.
    bolt::kernels::utf8_substr_const(&sp, 1, big, 1, 4, out);
    EXPECT_EQ(out[0].length, 4u);
    EXPECT_EQ(memcmp(out[0].prefix, "ABCD", 4), 0);
    bolt::kernels::utf8_substr_const(&sp, 1, big, 1, 5, out);
    EXPECT_EQ(out[0].length, 5u);
    EXPECT_EQ(memcmp(out[0].prefix, "ABCDE", 5), 0);

    // A NON-ZERO spill offset, so a fix that ignored `offset` and simply read
    // `base` from 0 still fails. The view describes bytes 4.. of `big`.
    StringView sp2 = make_spilled(big + 4, 22, 4);
    bolt::kernels::utf8_substr_const(&sp2, 1, big, 1, 8, out);
    EXPECT_EQ(out[0].length, 8u);
    EXPECT_EQ(memcmp(out[0].prefix, "EFGHIJKL", 8), 0);

    // CONTROL: an INLINE source keeps reading straight from the view for a
    // window up to 12 -- the two disjuncts are not the same bound, and
    // narrowing the inline one to 4 would break this.
    StringView in = make_inline("abcdefghijkl");     // 12 bytes
    bolt::kernels::utf8_substr_const(&in, 1, nullptr, 1, 12, out);
    EXPECT_EQ(out[0].length, 12u);
    EXPECT_EQ(memcmp(out[0].prefix, "abcdefghijkl", 12), 0);
}

TEST_F(Utf8Test, SubstrConst_SpilledSourcePrefixWindow) {
    // A spilled (>12B) source: a window inside the first 12 bytes must read
    // the inline prefix WITHOUT consulting the spill base (the inline-fast
    // path). prefix[] holds the first 4 bytes; the window [1,2] is in range.
    const char* big = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";   // 26 bytes
    StringView sp = make_spilled(big, 26, 0);
    StringView out[1];
    // start1=1 take=2 -> "AB", entirely in the 4-byte prefix, base unused.
    bolt::kernels::utf8_substr_const(&sp, 1, /*spilled_base=*/nullptr, 1, 2, out);
    EXPECT_EQ(out[0].length, 2u);
    EXPECT_EQ(memcmp(out[0].prefix, "AB", 2), 0);
}

}  // namespace

#include "bolt/join/bolt_groupby.h"

namespace {

TEST_F(Utf8Test, CmpPrefix_ByteLexNotLengthFirst) {
    // "b" vs "aa" — byte-lex: "aa" < "b" because 'a' < 'b' on the first byte.
    // Old (broken) cmp_prefix returned 'b' < 'aa' (length-first: 1 < 2).
    auto sb  = make_inline("b");
    auto saa = make_inline("aa");
    EXPECT_LT(StringView::cmp_prefix(saa, sb), 0);
    EXPECT_GT(StringView::cmp_prefix(sb, saa), 0);

    // Equal-length prefixes that differ in content.
    auto a = make_inline("apple");
    auto b = make_inline("banana");
    EXPECT_LT(StringView::cmp_prefix(a, b), 0);

    // Identical 4-byte prefix, lengths differ → undecidable (0); caller
    // must fall back to a full byte compare on the spilled tail.
    auto p1 = make_inline("hello");
    auto p2 = make_inline("help");
    EXPECT_NE(StringView::cmp_prefix(p1, p2), 0);  // 5th byte not seen, but
                                                    // 4-byte prefix differs.

    auto same_prefix_short = make_inline("abcd");
    auto same_prefix_long  = make_inline("abcdef");
    EXPECT_EQ(StringView::cmp_prefix(same_prefix_short, same_prefix_long), 0);
}

// Helper: assert two StringViews are bit-equal (16-byte POD compare).
static void expect_sv_eq(const StringView& got, const StringView& want) {
    EXPECT_EQ(0, memcmp(&got, &want, sizeof(StringView)));
}

TEST_F(Utf8Test, SvBytelexMinMax_InlineByteLex) {
    auto apple  = make_inline("apple");
    auto banana = make_inline("banana");
    auto cherry = make_inline("cherry");

    StringView mn1 = bolt::sv_bytelex_min(banana, nullptr, apple,  nullptr);
    StringView mn2 = bolt::sv_bytelex_min(apple,  nullptr, banana, nullptr);
    StringView mx1 = bolt::sv_bytelex_max(apple,  nullptr, cherry, nullptr);
    expect_sv_eq(mn1, apple);
    expect_sv_eq(mn2, apple);
    expect_sv_eq(mx1, cherry);

    // Regression: short string vs long string with smaller first byte.
    // Byte-lex "aa" < "b"; the broken length-first shortcut said "b" < "aa".
    auto aa = make_inline("aa");
    auto b  = make_inline("b");
    StringView mn_ab = bolt::sv_bytelex_min(b,  nullptr, aa, nullptr);
    StringView mx_ab = bolt::sv_bytelex_max(aa, nullptr, b,  nullptr);
    expect_sv_eq(mn_ab, aa);
    expect_sv_eq(mx_ab, b);
}

TEST_F(Utf8Test, SvBytelexMinMax_TailDisambiguation) {
    // Identical 4-byte prefix; length differs → falls back to byte compare.
    // "abcd" vs "abcdef": "abcd" is a strict prefix → "abcd" < "abcdef".
    auto s4 = make_inline("abcd");
    auto s6 = make_inline("abcdef");
    StringView mn = bolt::sv_bytelex_min(s6, nullptr, s4, nullptr);
    StringView mx = bolt::sv_bytelex_max(s4, nullptr, s6, nullptr);
    expect_sv_eq(mn, s4);
    expect_sv_eq(mx, s6);
}

// Scalar reference: plain bytewise equality (no SIMD, no early width
// shortcut) — a kernel bug cannot paper over itself.
static bool ref_bytes_equal(const char* a, const char* b, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

// Bit-parity gate for bytes_equal_simd. Length 1021 is prime → exercises
// the SIMD body (16/32-lane) AND the scalar/memcmp tail. Random data with
// a single planted mismatch swept across both the body and the tail; the
// SIMD result must equal the all-scalar recompute at every position.
TEST_F(Utf8Test, BytesEqualSimdParityBodyAndTail) {
    constexpr uint32_t N = 1021;
    std::vector<char> a(N), b(N);
    std::mt19937 rng(0xB17E5);
    std::uniform_int_distribution<int> dist(0, 255);
    for (uint32_t i = 0; i < N; ++i) {
        a[i] = static_cast<char>(dist(rng));
        b[i] = a[i];                       // start fully equal
    }
    // Equal case.
    EXPECT_TRUE(ku::bytes_equal_simd(a.data(), b.data(), N));
    EXPECT_EQ(ref_bytes_equal(a.data(), b.data(), N), true);

    // Sweep a single-byte mismatch across body + tail boundaries.
    const uint32_t probes[] = {0u, 1u, 15u, 16u, 17u, 31u, 32u, 33u,
                               512u, 1008u, 1019u, 1020u};
    for (uint32_t p : probes) {
        const char saved = b[p];
        b[p] = static_cast<char>(saved ^ 0x01);     // flip one bit
        const bool got = ku::bytes_equal_simd(a.data(), b.data(), N);
        const bool ref = ref_bytes_equal(a.data(), b.data(), N);
        EXPECT_EQ(got, ref) << "mismatch at p=" << p;
        EXPECT_FALSE(got)   << "planted mismatch must be detected, p=" << p;
        b[p] = saved;                                // restore
    }
}


// ===========================================================================
// G2FEAT-146 -- bytes_like must test '%' BEFORE the literal/`_` branch.
//
// `p[pi] == s[si]` is ALSO true when the haystack byte is itself a literal
// '%'. With the literal branch first, the pattern's WILDCARD gets consumed as
// a literal match, the star is never recorded, and the matcher can no longer
// backtrack -- it scans to the end and reports no match.
//
// Only haystacks containing a literal '%' are affected, which is why
// URL-encoded data exposed it and TPC-H/TAQ never did. A fuzzer whose HAYSTACK
// alphabet excludes '%' cannot find this: the original 400k-case sweep over
// {a,b} passed clean. The alphabet below deliberately includes both wildcards.
// ===========================================================================

// Reference matcher: exhaustive, obviously-correct, no backtracking cleverness.
bool ref_like(const char* s, uint32_t slen,
              const char* p, uint32_t plen) noexcept {
    if (plen == 0) return slen == 0;
    if (p[0] == '%') {
        for (uint32_t k = 0; k <= slen; ++k) {
            if (ref_like(s + k, slen - k, p + 1, plen - 1)) return true;
        }
        return false;
    }
    if (slen == 0) return false;
    if (p[0] != '_' && p[0] != s[0]) return false;
    return ref_like(s + 1, slen - 1, p + 1, plen - 1);
}

TEST_F(Utf8Test, BytesLike_WildcardBeatsLiteralPercentInHaystack) {
    // The exact ClickBench row: the byte after `.ru` is a literal '%'.
    const char* u = "https://produkty%2Fbonprix.ru%2Fkurtka-a-datch2867&pvno=2";
    const uint32_t ulen = static_cast<uint32_t>(std::strlen(u));

    EXPECT_TRUE(ku::bytes_like(u, ulen, "%.ru%", 5))
        << "pre-fix this returned false: the trailing '%' matched the "
           "haystack's literal '%' and destroyed the backtrack point";

    // Controls that passed even PRE-fix -- they pin that the fix did not
    // simply loosen matching. Both differ from the failing case only in
    // whether a '%' sits where the pattern's wildcard is tested.
    EXPECT_TRUE(ku::bytes_like(u, ulen, "%.r%", 4));        // next byte is 'u'
    EXPECT_TRUE(ku::bytes_like(u, ulen, "%.ru%2F%", 8));    // wildcard consumed, then matches
    EXPECT_TRUE(ku::bytes_like(u, ulen, "%bonprix%", 9));
    EXPECT_FALSE(ku::bytes_like(u, ulen, "%.rux%", 6));     // genuinely absent
    EXPECT_FALSE(ku::bytes_like(u, ulen, "%zzzz%", 6));

    // A literal '%' must still be matchable BY a literal '%' in the pattern
    // where that is the only reading -- `_` forces one byte, so the '%' that
    // follows has to match the haystack's '%' as a literal.
    EXPECT_TRUE(ku::bytes_like("a%b", 3, "a%b", 3));
    EXPECT_TRUE(ku::bytes_like("a%b", 3, "_%_", 3));
}

TEST_F(Utf8Test, BytesLike_ExhaustiveVsReferenceWithWildcardsInHaystack) {
    // Every string up to length 5 and every pattern up to length 4 over an
    // alphabet that INCLUDES both wildcard characters. This is the coverage
    // the original sweep lacked.
    const char alpha[] = {'a', 'b', '%', '_'};
    constexpr int kA = 4;
    char sbuf[6], pbuf[5];
    std::int64_t checked = 0, mismatches = 0;
    for (uint32_t sl = 0; sl <= 5u; ++sl) {
        const std::int64_t sn = static_cast<std::int64_t>(std::pow(kA, sl));
        for (std::int64_t sc = 0; sc < sn; ++sc) {
            std::int64_t t = sc;
            for (uint32_t i = 0; i < sl; ++i) { sbuf[i] = alpha[t % kA]; t /= kA; }
            for (uint32_t pl = 0; pl <= 4u; ++pl) {
                const std::int64_t pn = static_cast<std::int64_t>(std::pow(kA, pl));
                for (std::int64_t pc = 0; pc < pn; ++pc) {
                    std::int64_t v = pc;
                    for (uint32_t i = 0; i < pl; ++i) { pbuf[i] = alpha[v % kA]; v /= kA; }
                    const bool got = ku::bytes_like(sbuf, sl, pbuf, pl);
                    const bool want = ref_like(sbuf, sl, pbuf, pl);
                    ++checked;
                    if (got != want) {
                        ++mismatches;
                        if (mismatches <= 3) {
                            ADD_FAILURE() << "s='" << std::string(sbuf, sl)
                                          << "' p='" << std::string(pbuf, pl)
                                          << "' got=" << got << " want=" << want;
                        }
                    }
                }
            }
        }
    }
    EXPECT_EQ(mismatches, 0);
    // The EXACT size of the space, not a magic lower bound. Strings are every
    // word of length 0..5 over a 4-symbol alphabet and patterns every word of
    // length 0..4, so:
    //     (4^0+...+4^5) * (4^0+...+4^4) = 1365 * 341 = 465465
    // The previous guard asserted `> 1000000`, which no sweep of this shape
    // can ever reach -- nobody did the arithmetic, so the test failed
    // permanently while the matcher underneath it was correct (mismatches
    // has always been 0). An exact count still catches the thing the guard
    // was for, a silently narrowed sweep, and additionally catches a widened
    // or double-counted one.
    constexpr std::int64_t kStrings  = 1 + 4 + 16 + 64 + 256 + 1024;   // 1365
    constexpr std::int64_t kPatterns = 1 + 4 + 16 + 64 + 256;          // 341
    EXPECT_EQ(checked, kStrings * kPatterns)
        << "the sweep is no longer the exhaustive space";
}


// ===========================================================================
// The COMPILED LIKE path (utf8_like_compile + utf8_like_match_one) is what
// chukonu's Utf8 filter now dispatches through, because the general
// backtracking matcher was the leaf frame in a profile of ClickBench Q21
// (`count(*) WHERE url LIKE '%google%'` over 100M rows). Two implementations
// of one semantic is exactly how the two engines in bolt_regex.h drifted
// apart, so pin them together: the compiled path must agree with bytes_like
// on EVERY case, over an alphabet that includes the wildcards themselves.
// ===========================================================================

bool compiled_like(const char* p, uint32_t pl, const char* s, uint32_t sl) {
    ku::CompiledLike cl{};
    bolt::StringView pv{};
    const char* base = nullptr;
    if (pl <= 12u) {
        pv = ku::sv_make_inline(p, pl);
    } else {
        pv.length = pl; pv.ref.buf_idx = 0; pv.ref.offset = 0; base = p;
    }
    if (!ku::utf8_like_compile(pv, &cl, base)) return ku::bytes_like(s, sl, p, pl);
    return ku::utf8_like_match_one(&cl, s, sl);
}

// Long values, several literals, '_', characters of two and three bytes and bytes that are no character: after a '%' the
// compiled matcher jumps to the literal instead of stepping (G2PERF-102). Half the patterns are cut out of the value, so
// that they match.
TEST_F(Utf8Test, CompiledLikeSeeksLikeTheGeneralMatcher) {
    const char* const units[] = {"a", "b", "c", "a", "b", "é", "日", "\xA9", "\xE6", "%", "_"};
    std::mt19937_64 rng(102);
    const auto below = [&rng](uint64_t n) { return static_cast<uint32_t>(rng() % n); };
    int64_t hits = 0, misses = 0;
    for (int round = 0; round < 400000; ++round) {
        std::string s, p;
        const uint32_t alphabet = 2u + below(10), n = below(round % 4 == 0 ? 150 : 30);
        for (uint32_t i = 0; i < n; ++i) s += units[below(alphabet)];
        const uint32_t parts = 1u + below(4);
        uint32_t at = 0;
        const bool cut = below(2) == 0;
        if (below(2) == 0) p += '%';
        for (uint32_t k = 0; k < parts; ++k) {
            const uint32_t len = 1u + below(5);
            if (cut && at < s.size()) {
                at += below(s.size() - at);
                p += s.substr(at, len);
                at += len;
            } else {
                for (uint32_t i = 0; i < len; ++i) p += units[below(alphabet)];
            }
            if (below(6) == 0) p += '_';
            if (k + 1 < parts || below(2) == 0) p += '%';
        }
        const uint32_t sl = static_cast<uint32_t>(s.size()), pl = static_cast<uint32_t>(p.size());
        const std::vector<char> exact(s.begin(), s.end());   // no byte to spare at either end
        const bool want = ku::bytes_like(exact.data(), sl, p.data(), pl);
        ASSERT_EQ(compiled_like(p.data(), pl, exact.data(), sl), want) << "'" << s << "' LIKE '" << p << "' round " << round;
        ++(want ? hits : misses);
    }
    EXPECT_GT(hits, 50000);
    EXPECT_GT(misses, 50000);
}

TEST_F(Utf8Test, CompiledLikeAgreesWithGeneralMatcherExhaustively) {
    const char alpha[] = {'a', 'b', '%', '_'};
    constexpr int kA = 4;
    char sb[6], pb[5];
    std::int64_t checked = 0, mism = 0;
    for (uint32_t sl = 0; sl <= 5u; ++sl) {
        const std::int64_t sn = static_cast<std::int64_t>(std::pow(kA, sl));
        for (std::int64_t sc = 0; sc < sn; ++sc) {
            std::int64_t t = sc;
            for (uint32_t i = 0; i < sl; ++i) { sb[i] = alpha[t % kA]; t /= kA; }
            for (uint32_t pl = 0; pl <= 4u; ++pl) {
                const std::int64_t pn = static_cast<std::int64_t>(std::pow(kA, pl));
                for (std::int64_t pc = 0; pc < pn; ++pc) {
                    std::int64_t v = pc;
                    for (uint32_t i = 0; i < pl; ++i) { pb[i] = alpha[v % kA]; v /= kA; }
                    const bool a = ku::bytes_like(sb, sl, pb, pl);
                    const bool b = compiled_like(pb, pl, sb, sl);
                    ++checked;
                    if (a != b) {
                        ++mism;
                        if (mism <= 3) {
                            ADD_FAILURE() << "s='" << std::string(sb, sl)
                                          << "' p='" << std::string(pb, pl)
                                          << "' general=" << a << " compiled=" << b;
                        }
                    }
                }
            }
        }
    }
    EXPECT_EQ(mism, 0);
    EXPECT_GT(checked, 400000);
}

TEST_F(Utf8Test, BytesFindMemchrScanMatchesNaive) {
    // bytes_find's first-byte scan is memchr, not a byte loop. Same answers,
    // including the last legal start position and needles that appear only as
    // a prefix of a longer near-match.
    auto naive = [](const char* h, uint32_t hl, const char* n, uint32_t nl) {
        if (nl == 0) return 0;
        if (nl > hl) return -1;
        for (uint32_t k = 0; k + nl <= hl; ++k)
            if (std::memcmp(h + k, n, nl) == 0) return static_cast<int>(k);
        return -1;
    };
    const char* hays[] = {"", "a", "abcabcabd", "aaaaa", "http://a.ru/b",
                          "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxab"};
    const char* ndls[] = {"", "a", "ab", "abd", "aaa", ".ru", "b", "zz", "ab"};
    for (const char* h : hays) {
        for (const char* n : ndls) {
            const uint32_t hl = static_cast<uint32_t>(std::strlen(h));
            const uint32_t nl = static_cast<uint32_t>(std::strlen(n));
            EXPECT_EQ(ku::bytes_find(h, hl, n, nl), naive(h, hl, n, nl))
                << "h='" << h << "' n='" << n << "'";
        }
    }
}


// ---------------------------------------------------------------------------
// bytes_find SIMD (first+last byte filter) differential gate.
//
// The vector lane only engages when the candidate-start span
// (hlen - nlen + 1) is >= 16, so the pre-existing small-literal tests above
// CANNOT reach one line of it. These three cases do: an exhaustive short
// sweep (scalar lane + the boundary into the vector lane), an exhaustive
// needle sweep over long haystacks (vector lane, every mask shape), and a
// randomized high-match-density sweep at every load alignment.
//
// The oracle is a plain byte loop + memcmp written here, independent of both
// bolt lanes; each case also asserts vector == scalar so a shared bug in the
// two bolt paths still shows as an oracle mismatch.
// ---------------------------------------------------------------------------
namespace {

int32_t bf_naive(const char* h, uint32_t hl, const char* n, uint32_t nl) {
    if (nl == 0) return 0;
    if (nl > hl) return -1;
    for (uint32_t k = 0; k + nl <= hl; ++k) {
        if (std::memcmp(h + k, n, nl) == 0) return static_cast<int32_t>(k);
    }
    return -1;
}

// Deterministic strings over an alphabet, indexed like a base-|A| numeral so
// a sweep is exhaustive by construction rather than sampled.
std::string bf_word(uint64_t idx, uint32_t len, const char* alpha,
                    uint32_t asz) {
    std::string s(len, alpha[0]);
    for (uint32_t i = 0; i < len; ++i) {
        s[i] = alpha[idx % asz];
        idx /= asz;
    }
    return s;
}

}  // namespace

TEST_F(Utf8Test, BytesFindExhaustiveShortVsNaive) {
    const char* A = "ab";
    std::size_t checked = 0, mism = 0;
    for (uint32_t hl = 0; hl <= 12; ++hl) {
        const uint64_t hn = 1ull << hl;
        for (uint64_t hi = 0; hi < hn; ++hi) {
            const std::string h = bf_word(hi, hl, A, 2);
            for (uint32_t nl = 0; nl <= 4; ++nl) {
                const uint64_t nn = 1ull << nl;
                for (uint64_t ni = 0; ni < nn; ++ni) {
                    const std::string n = bf_word(ni, nl, A, 2);
                    const int32_t want = bf_naive(h.data(), hl, n.data(), nl);
                    const int32_t got = ku::bytes_find(h.data(), hl,
                                                       n.data(), nl);
                    const int32_t sc = ku::bytes_find_scalar(h.data(), hl,
                                                             n.data(), nl);
                    ++checked;
                    if (got != want || sc != want) {
                        ++mism;
                        if (mism < 4) {
                            ADD_FAILURE() << "h='" << h << "' n='" << n
                                          << "' want=" << want
                                          << " simd=" << got
                                          << " scalar=" << sc;
                        }
                    }
                }
            }
        }
    }
    EXPECT_EQ(mism, 0u);
    EXPECT_GT(checked, 200000u);   // proves the sweep was not vacuous
}

TEST_F(Utf8Test, BytesFindVectorLaneExhaustiveNeedlesVsNaive) {
    // Haystacks long enough that span >= 16 for every needle tested, so the
    // SIMD lane runs on EVERY case here (asserted below via `reached`).
    const char* A = "abc";
    std::size_t checked = 0, mism = 0, reached = 0;
    // hl >= 19 so that even the longest needle here (4) leaves
    // span = hl - 4 + 1 >= 16 and therefore takes the vector lane.
    for (uint32_t hl = 19; hl <= 80; ++hl) {
        // Two deterministic haystacks per length: a dense {a,b} one (many
        // first/last-byte hits -> hammers the mask drain loop) and a sparser
        // {a,b,c} one.
        const std::string hays[2] = {
            bf_word(0x9E3779B97F4A7C15ull * (hl + 1), hl, "ab", 2),
            bf_word(0xD1B54A32D192ED03ull * (hl + 7), hl, A, 3)};
        for (const std::string& h : hays) {
            for (uint32_t nl = 2; nl <= 4; ++nl) {
                uint64_t nn = 1;
                for (uint32_t t = 0; t < nl; ++t) nn *= 3;
                for (uint64_t ni = 0; ni < nn; ++ni) {
                    const std::string n = bf_word(ni, nl, A, 3);
                    ASSERT_GE(hl - nl + 1u, 16u);
                    ++reached;
#if BOLT_SIMD_NEON || BOLT_SIMD_AVX2 || BOLT_SIMD_SSE42
                    // Drive the vector loop DIRECTLY as well: bytes_find is a
                    // hybrid (memchr anchor, then the vector loop on the
                    // remainder), so calling only bytes_find would leave the
                    // vector lane's own first block under-tested.
                    EXPECT_EQ(ku::bytes_find_simd(h.data(), hl, n.data(), nl),
                              bf_naive(h.data(), hl, n.data(), nl));
#endif
                    const int32_t want = bf_naive(h.data(), hl, n.data(), nl);
                    const int32_t got = ku::bytes_find(h.data(), hl,
                                                       n.data(), nl);
                    ++checked;
                    if (got != want) {
                        ++mism;
                        if (mism < 4) {
                            ADD_FAILURE() << "hl=" << hl << " h='" << h
                                          << "' n='" << n << "' want=" << want
                                          << " got=" << got;
                        }
                    }
                }
            }
        }
    }
    EXPECT_EQ(mism, 0u);
    EXPECT_GT(reached, 10000u);
    EXPECT_EQ(checked, reached);   // every case had a vector-eligible span
}

TEST_F(Utf8Test, BytesFindRandomizedAlignmentsAndPlantedMatches) {
    // Randomized, every load alignment 0..31, planted matches at the first,
    // middle and LAST legal start position (the overlapping tail block), plus
    // near-misses that match the first byte OR the last byte but not both --
    // the exact shape the first+last filter must reject.
    std::mt19937_64 rng(0xB017F19Du);
    std::vector<char> buf(1024);
    std::size_t checked = 0, mism = 0, hits = 0;
    for (int iter = 0; iter < 40000; ++iter) {
        const uint32_t hl = 16u + static_cast<uint32_t>(rng() % 240u);
        const uint32_t nl = 2u + static_cast<uint32_t>(rng() % 9u);
        const uint32_t off = static_cast<uint32_t>(rng() % 32u);
        const uint32_t asz = 2u + static_cast<uint32_t>(rng() % 3u);  // 2..4
        char* h = buf.data() + off;
        for (uint32_t i = 0; i < hl; ++i) {
            h[i] = static_cast<char>('a' + (rng() % asz));
        }
        std::string n(nl, 'a');
        for (uint32_t i = 0; i < nl; ++i) {
            n[i] = static_cast<char>('a' + (rng() % asz));
        }
        if (nl <= hl && (rng() & 3u) == 0u) {   // plant a real match
            const uint32_t span = hl - nl + 1u;
            const uint32_t where = (rng() % 3u) == 0u ? 0u
                                 : (rng() % 2u) == 0u ? span - 1u
                                                      : (rng() % span);
            std::memcpy(h + where, n.data(), nl);
        }
        const int32_t want = bf_naive(h, hl, n.data(), nl);
        const int32_t got = ku::bytes_find(h, hl, n.data(), nl);
        const int32_t sc = ku::bytes_find_scalar(h, hl, n.data(), nl);
        ++checked;
        if (want >= 0) ++hits;
        if (got != want || sc != want) {
            ++mism;
            if (mism < 4) {
                ADD_FAILURE() << "iter=" << iter << " hl=" << hl
                              << " nl=" << nl << " off=" << off
                              << " want=" << want << " simd=" << got
                              << " scalar=" << sc;
            }
        }
    }
    EXPECT_EQ(mism, 0u);
    EXPECT_EQ(checked, 40000u);
    EXPECT_GT(hits, 5000u);   // a sweep with no matches proves nothing
}

// G2CHK-259: LIKE escape. Postgres's default escape is '\', so
// `nspname LIKE 'pg\_%'` must NOT match pg_catalog-less names like "pgxcat"
// and must match "pg_catalog" only through a literal '_'.
bool ref_like_esc(const char* s, uint32_t slen,
                  const char* p, uint32_t plen, char esc) noexcept {
    if (plen == 0) return slen == 0;
    if (p[0] == esc) {
        if (plen < 2 || slen == 0 || s[0] != p[1]) return false;
        return ref_like_esc(s + 1, slen - 1, p + 2, plen - 2, esc);
    }
    if (p[0] == '%') {
        for (uint32_t k = 0; k <= slen; ++k) {
            if (ref_like_esc(s + k, slen - k, p + 1, plen - 1, esc)) return true;
        }
        return false;
    }
    if (slen == 0) return false;
    if (p[0] != '_' && p[0] != s[0]) return false;
    return ref_like_esc(s + 1, slen - 1, p + 1, plen - 1, esc);
}

bool compiled_like_esc(const char* p, uint32_t pl, const char* s, uint32_t sl,
                       int32_t esc, bool* compiled_ok) {
    ku::CompiledLike cl{};
    bolt::StringView pv{};
    const char* base = nullptr;
    if (pl <= 12u) {
        pv = ku::sv_make_inline(p, pl);
    } else {
        pv.length = pl; pv.ref.buf_idx = 0; pv.ref.offset = 0; base = p;
    }
    *compiled_ok = ku::utf8_like_compile(pv, &cl, base, esc);
    if (!*compiled_ok) return false;
    return ku::utf8_like_match_one(&cl, s, sl);
}

TEST_F(Utf8Test, LikeEscapeTicketCases) {
    const int32_t bs = '\\';
    EXPECT_FALSE(ku::bytes_like("pgxcat", 6, "pg\\_%", 5, bs));
    EXPECT_TRUE(ku::bytes_like("pg_catalog", 10, "pg\\_%", 5, bs));
    EXPECT_FALSE(ku::bytes_like("main", 4, "pg\\_%", 5, bs));
    EXPECT_TRUE(ku::bytes_like("50%", 3, "%\\%", 3, bs));
    EXPECT_FALSE(ku::bytes_like("50x", 3, "%\\%", 3, bs));
    EXPECT_TRUE(ku::bytes_like("a\\b", 3, "a\\\\b", 4, bs));
    EXPECT_FALSE(ku::bytes_like("a", 1, "a\\", 2, bs));     // trailing lone escape
    // No escape: backslash is an ordinary byte (unchanged default).
    EXPECT_TRUE(ku::bytes_like("pg\\_x", 5, "pg\\_%", 5));
    EXPECT_FALSE(ku::bytes_like("pg_x", 4, "pg\\_%", 5));

    ku::CompiledLike cl{};
    ASSERT_TRUE(ku::utf8_like_compile(make_inline("pg\\_%"), &cl, nullptr, bs));
    EXPECT_EQ(cl.kind, ku::LikeKind::Prefix);
    EXPECT_EQ(cl.literal_len, 3u);
    EXPECT_EQ(std::memcmp(cl.literal, "pg_", 3), 0);
    EXPECT_TRUE(ku::utf8_like_match_one(&cl, "pg_catalog", 10));
    EXPECT_FALSE(ku::utf8_like_match_one(&cl, "pgxcatalog", 10));
    ASSERT_TRUE(ku::utf8_like_compile(make_inline("%\\%%"), &cl, nullptr, bs));
    EXPECT_EQ(cl.kind, ku::LikeKind::Contains);
    ASSERT_TRUE(ku::utf8_like_compile(make_inline("%a\\_"), &cl, nullptr, bs));
    EXPECT_EQ(cl.kind, ku::LikeKind::Suffix);
    ASSERT_TRUE(ku::utf8_like_compile(make_inline("a\\%"), &cl, nullptr, bs));
    EXPECT_EQ(cl.kind, ku::LikeKind::Exact);
    EXPECT_FALSE(ku::utf8_like_compile(make_inline("ab\\"), &cl, nullptr, bs));
}

TEST_F(Utf8Test, LikeEscapeExhaustiveVsReference) {
    // Both matchers against the reference, over an alphabet holding both
    // wildcards and the escape byte itself.
    const char alpha[] = {'a', '%', '_', '\\'};
    constexpr int kA = 4;
    char sb[6], pb[6];
    std::int64_t checked = 0, mism = 0, hits = 0;
    for (uint32_t sl = 0; sl <= 5u; ++sl) {
        const std::int64_t sn = static_cast<std::int64_t>(std::pow(kA, sl));
        for (std::int64_t sc = 0; sc < sn; ++sc) {
            std::int64_t t = sc;
            for (uint32_t i = 0; i < sl; ++i) { sb[i] = alpha[t % kA]; t /= kA; }
            for (uint32_t pl = 0; pl <= 5u; ++pl) {
                const std::int64_t pn = static_cast<std::int64_t>(std::pow(kA, pl));
                for (std::int64_t pc = 0; pc < pn; ++pc) {
                    std::int64_t v = pc;
                    for (uint32_t i = 0; i < pl; ++i) { pb[i] = alpha[v % kA]; v /= kA; }
                    const bool want = ref_like_esc(sb, sl, pb, pl, '\\');
                    const bool a = ku::bytes_like(sb, sl, pb, pl, '\\');
                    bool ok = false;
                    const bool b = compiled_like_esc(pb, pl, sb, sl, '\\', &ok);
                    // Only a trailing lone escape may fail to compile.
                    const bool lone = pl > 0 && pb[pl - 1] == '\\' && [&] {
                        uint32_t k = 0; for (uint32_t i = pl; i > 0 && pb[i - 1] == '\\'; --i) ++k;
                        return (k & 1u) == 1u; }();
                    ++checked;
                    hits += want ? 1 : 0;
                    const bool bad = a != want || (ok ? b != want : !lone) ||
                                     (lone && ok);
                    if (bad) {
                        ++mism;
                        if (mism <= 3) {
                            ADD_FAILURE() << "s='" << std::string(sb, sl)
                                          << "' p='" << std::string(pb, pl)
                                          << "' want=" << want << " bytes=" << a
                                          << " compiled=" << b << " ok=" << ok;
                        }
                    }
                }
            }
        }
    }
    EXPECT_EQ(mism, 0);
    constexpr std::int64_t kWords = 1 + 4 + 16 + 64 + 256 + 1024;   // 1365
    EXPECT_EQ(checked, kWords * kWords);
    EXPECT_GT(hits, 1000);
}

}  // namespace
