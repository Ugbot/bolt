// bolt_unicode_case.cpp — case mapping, title casing, case folding and
// caseless matching D144/D145/D146 (G2CHK-1361; contract §8). See bolt_unicode_case.h for semantics.
//
// RULES: No exceptions, no heap, all fns noexcept, bounded loops.

#include "bolt/unicode/bolt_unicode_case.h"

#include <cstring>

#include "bolt/unicode/bolt_unicode_normalize.h"
#include "bolt/unicode/bolt_unicode_segment.h"

namespace bolt::unicode {

namespace {

enum class Op : uint8_t { kUpper, kLower, kFold };

struct CaseJob {
    Op op;
    bool full;          // kFull mapping / C+F folding
    bool turkic;        // fold only: the two T entries
    InvalidUtf8 inv;
};

// Output cursor. measure: dst == nullptr && cap == 0, count only.
struct Sink {
    char* dst;
    uint64_t cap;
    uint64_t n;
    bool measure;
};

inline constexpr uint32_t kSigmaUpper = 0x03A3;
inline constexpr uint32_t kSigmaFinal = 0x03C2;
inline constexpr char kReplacementUtf8[3] = {'\xEF', '\xBF', '\xBD'};

BOLT_FORCE_INLINE bool sink_put(Sink* BOLT_RESTRICT k, const char* BOLT_RESTRICT b, uint32_t m) noexcept {
    assert(k != nullptr && b != nullptr);
    assert(m >= 1 && m <= 4);
    if (!k->measure) {
        if (k->n + m > k->cap) return false;
        memcpy(k->dst + k->n, b, m);
    }
    k->n += m;
    return true;
}

BOLT_FORCE_INLINE bool sink_cp(Sink* BOLT_RESTRICT k, uint32_t cp) noexcept {
    assert(k != nullptr);
    if (!k->measure && k->n + 4 <= k->cap) {   // room for any scalar: encode in place
        const uint32_t m = utf8_encode(cp, k->dst + k->n);
        assert(m >= 1 && m <= 4);
        k->n += m;
        return true;
    }
    char enc[4];
    const uint32_t m = utf8_encode(cp, enc);
    assert(m >= 1 && m <= 4);
    return sink_put(k, enc, m);
}

// ASCII mapping. Callers route U+0049 under turkic folding to the general path.
BOLT_FORCE_INLINE uint8_t ascii_map(Op op, uint8_t c) noexcept {
    assert(c < 0x80u);
    const bool up = op == Op::kUpper;
    const uint8_t lo = up ? static_cast<uint8_t>('a') : static_cast<uint8_t>('A');
    const uint32_t hit = static_cast<uint32_t>(static_cast<uint8_t>(c - lo) < 26u);
    const uint8_t out = static_cast<uint8_t>(c ^ (hit << 5));
    assert(out < 0x80u);
    return out;
}

// Maps one scalar value (or U+FFFD) per the job into out (room for kCaseFullCp).
BOLT_FORCE_INLINE uint32_t map_cp(const CaseJob& j, uint32_t cp, uint32_t* BOLT_RESTRICT out) noexcept {
    assert(out != nullptr);
    assert(cp <= kLastCodePoint);
    switch (j.op) {
        case Op::kUpper:
            if (j.full) return full_upper(cp, out);
            out[0] = simple_upper(cp);
            return 1;
        case Op::kLower:
            if (j.full) return full_lower(cp, out);
            out[0] = simple_lower(cp);
            return 1;
        case Op::kFold:
            if (j.full) return j.turkic ? fold_turkic_full(cp, out) : full_fold(cp, out);
            out[0] = j.turkic ? fold_turkic_simple(cp) : simple_fold(cp);
            return 1;
    }
    out[0] = cp;
    return 1;
}

// Final_Sigma "after" half: true when s[pos..) is NOT (Case_Ignorable* Cased).
// Invalid subparts are U+FFFD: neither Cased nor Case_Ignorable.
bool sigma_not_followed_by_cased(const char* BOLT_RESTRICT s, uint32_t len, uint32_t pos) noexcept {
    assert(s != nullptr || len == 0);
    assert(pos <= len);
    for (uint32_t guard = 0; guard < len && pos < len; ++guard) {   // bounded: each step consumes >= 1 byte
        const Decoded d = utf8_decode(s, len, pos);
        const uint32_t cp = d.ok ? d.cp : kReplacementChar;
        if (has(cp, BinProp::Cased)) return false;
        if (!has(cp, BinProp::Case_Ignorable)) return true;
        pos += d.len;
    }
    return true;
}

// Final_Sigma "before" state after consuming cp: a Cased character followed
// only by Case_Ignorable characters so far.
BOLT_FORCE_INLINE bool sigma_before_next(bool before, uint32_t cp) noexcept {
    assert(cp <= kLastCodePoint);
    assert(cp != kReplacementChar || !has(cp, BinProp::Cased));   // invalid subparts never set the state
    if (has(cp, BinProp::Cased)) return true;
    return before && has(cp, BinProp::Case_Ignorable);
}

// Writes an invalid maximal subpart per the output policy. Returns false on overflow.
BOLT_FORCE_INLINE bool emit_invalid(Sink* BOLT_RESTRICT k, InvalidUtf8 inv, const char* BOLT_RESTRICT sub,
                                    uint32_t sublen) noexcept {
    assert(inv != InvalidUtf8::kReject);
    assert(sublen >= 1 && sublen <= 3);
    if (inv == InvalidUtf8::kCopy) return sink_put(k, sub, sublen);
    return sink_put(k, kReplacementUtf8, 3);
}

// Length of the ASCII prefix of s[0..n) (stops at U+0049 under turkic folding).
BOLT_FORCE_INLINE uint32_t ascii_run(bool turkic, const char* BOLT_RESTRICT s, uint32_t n) noexcept {
    assert(s != nullptr && n > 0);
    uint32_t i = 0;
    for (; i < n; ++i) {   // bounded: n
        const uint8_t c = static_cast<uint8_t>(s[i]);
        if (c >= 0x80u || (turkic && c == 'I')) break;
    }
    assert(i <= n);
    return i;
}

// Maps and writes an ASCII run; false on overflow (nothing written past cap).
BOLT_FORCE_INLINE bool sink_ascii(Sink* BOLT_RESTRICT k, Op op, const char* BOLT_RESTRICT s, uint32_t n) noexcept {
    assert(k != nullptr && s != nullptr);
    assert(n > 0);
    if (!k->measure) {
        if (k->n + n > k->cap) return false;
        char* BOLT_RESTRICT d = k->dst + k->n;
        for (uint32_t i = 0; i < n; ++i) d[i] = static_cast<char>(ascii_map(op, static_cast<uint8_t>(s[i])));  // bounded: n
    }
    k->n += n;
    return true;
}

// Final_Sigma "before" state after an ASCII run: decided by the last byte
// that is Cased or not Case_Ignorable, scanning back; unchanged if none.
bool sigma_before_ascii(bool before, const char* BOLT_RESTRICT s, uint32_t n) noexcept {
    assert(s != nullptr && n > 0);
    for (uint32_t i = n; i > 0; --i) {   // bounded: n
        const uint32_t c = static_cast<uint8_t>(s[i - 1]);
        assert(c < 0x80u);
        if (has(c, BinProp::Cased)) return true;
        if (!has(c, BinProp::Case_Ignorable)) return false;
    }
    return before;
}

// Whole-input ASCII fast path (no turkic 'I'): toggles bit 0x20.
int64_t ascii_case(Op op, const char* BOLT_RESTRICT s, uint32_t len, char* BOLT_RESTRICT dst, uint32_t cap) noexcept {
    assert(s != nullptr || len == 0);
    if (dst == nullptr && cap == 0) return len;
    if (cap < len) return kUnicodeOverflow;
    assert(dst != nullptr || len == 0);
    for (uint32_t i = 0; i < len; ++i) {   // bounded: len
        dst[i] = static_cast<char>(ascii_map(op, static_cast<uint8_t>(s[i])));
    }
    return len;
}

// One non-ASCII (or turkic 'I') step at s[pos]: decode, map, emit. Returns the
// bytes consumed, 0 on overflow, or -1 for kReject. Updates *before (Final_Sigma).
int32_t case_step(const CaseJob& j, Sink* BOLT_RESTRICT k, const char* BOLT_RESTRICT s, uint32_t len, uint32_t pos,
                  bool* BOLT_RESTRICT before) noexcept {
    assert(pos < len);
    assert(before != nullptr);
    const Decoded d = utf8_decode(s, len, pos);
    if (!d.ok) {
        if (j.inv == InvalidUtf8::kReject) return -1;
        *before = false;   // U+FFFD: neither Cased nor Case_Ignorable
        return emit_invalid(k, j.inv, s + pos, d.len) ? d.len : 0;
    }
    uint32_t out[kCaseFullCp];
    const uint32_t n = map_cp(j, d.cp, out);
    assert(n >= 1 && n <= kCaseFullCp);
    if (j.op == Op::kLower && j.full && d.cp == kSigmaUpper && *before &&
        sigma_not_followed_by_cased(s, len, pos + d.len)) {
        out[0] = kSigmaFinal;
    }
    if (j.op == Op::kLower && j.full) *before = sigma_before_next(*before, d.cp);
    for (uint32_t i = 0; i < n; ++i) {   // bounded: n <= kCaseFullCp
        if (!sink_cp(k, out[i])) return 0;
    }
    return d.len;
}

int64_t case_run(const CaseJob& j, const char* BOLT_RESTRICT s, uint32_t len, char* BOLT_RESTRICT dst,
                 uint32_t cap) noexcept {
    assert(s != nullptr || len == 0);
    assert(dst != nullptr || cap == 0);
    if (!j.turkic && utf8_is_ascii(s, len)) return ascii_case(j.op, s, len, dst, cap);
    Sink k{dst, cap, 0, dst == nullptr && cap == 0};
    const bool sigma = j.op == Op::kLower && j.full;
    bool before = false;   // Final_Sigma: Cased (Case_Ignorable)* seen just before pos
    uint32_t pos = 0;
    for (uint32_t guard = 0; guard < len && pos < len; ++guard) {   // bounded: each step consumes >= 1 byte
        const uint32_t run = ascii_run(j.turkic, s + pos, len - pos);
        if (run > 0) {
            if (!sink_ascii(&k, j.op, s + pos, run)) return kUnicodeOverflow;
            if (sigma) before = sigma_before_ascii(before, s + pos, run);
            pos += run;
            continue;
        }
        const int32_t used = case_step(j, &k, s, len, pos, &before);
        if (used < 0) return kUnicodeInvalid;
        if (used == 0) return kUnicodeOverflow;
        pos += static_cast<uint32_t>(used);
    }
    assert(pos == len);
    assert(k.n <= case_bound(len));
    return static_cast<int64_t>(k.n);
}

// D144 stream: full C+F fold, no T entries, invalid subpart = U+FFFD.
struct FoldCursor {
    const char* s;
    uint32_t len;
    uint32_t pos;
    uint32_t n;        // pending fold output
    uint32_t i;        // next pending index
    uint32_t buf[kCaseFullCp];
};

// Next folded code point into *cp; false at end of input.
BOLT_FORCE_INLINE bool fold_next(FoldCursor* BOLT_RESTRICT c, uint32_t* BOLT_RESTRICT cp) noexcept {
    assert(c != nullptr && cp != nullptr);
    assert(c->i <= c->n && c->pos <= c->len);
    if (c->i < c->n) {
        *cp = c->buf[c->i++];
        return true;
    }
    if (c->pos >= c->len) return false;
    const uint8_t b = static_cast<uint8_t>(c->s[c->pos]);
    if (b < 0x80u) {
        *cp = ascii_map(Op::kFold, b);
        ++c->pos;
        return true;
    }
    const Decoded d = utf8_decode(c->s, c->len, c->pos);
    c->pos += d.len;
    c->n = full_fold(d.ok ? d.cp : kReplacementChar, c->buf);
    assert(c->n >= 1 && c->n <= kCaseFullCp);
    c->i = 1;
    *cp = c->buf[0];
    return true;
}

// ---------------------------------------------------------------------------
// to_title (D139)
// ---------------------------------------------------------------------------

// D139 mapping of one valid scalar value inside a word. *seen: the word's
// first Cased character is behind us. Final_Sigma is applied by the caller.
BOLT_FORCE_INLINE uint32_t title_map_cp(bool full, uint32_t cp, bool* BOLT_RESTRICT seen,
                                        uint32_t* BOLT_RESTRICT out) noexcept {
    assert(seen != nullptr && out != nullptr);
    assert(cp <= kLastCodePoint);
    if (*seen) {
        if (full) return full_lower(cp, out);
        out[0] = simple_lower(cp);
        return 1;
    }
    if (!has(cp, BinProp::Cased)) {   // before the first Cased character: unchanged
        out[0] = cp;
        return 1;
    }
    *seen = true;
    if (full) return full_title(cp, out);
    out[0] = simple_title(cp);
    return 1;
}

// ASCII byte inside a word: the letters are exactly the ASCII Cased characters.
BOLT_FORCE_INLINE char title_ascii(uint8_t c, bool* BOLT_RESTRICT seen) noexcept {
    assert(c < 0x80u && seen != nullptr);
    const bool letter = static_cast<uint8_t>((c | 0x20u) - 'a') < 26u;
    assert(letter == has(c, BinProp::Cased));
    if (!letter) return static_cast<char>(c);
    const uint8_t out = *seen ? static_cast<uint8_t>(c | 0x20u) : static_cast<uint8_t>(c & ~0x20u);
    *seen = true;
    return static_cast<char>(out);
}

// Title-cases the ASCII run s[0..n) inside a word with one capacity check:
// title_ascii until the first letter, then a plain lower-case map. Returns
// false on overflow (nothing of the run is written then).
BOLT_FORCE_INLINE bool title_ascii_run(Sink* BOLT_RESTRICT k, const char* BOLT_RESTRICT s, uint32_t n,
                                       bool* BOLT_RESTRICT seen) noexcept {
    assert(k != nullptr && s != nullptr && seen != nullptr);
    assert(n > 0);
    uint32_t i = 0;
    if (k->measure) {
        for (; i < n && !*seen; ++i) (void)title_ascii(static_cast<uint8_t>(s[i]), seen);   // bounded: n
        k->n += n;
        return true;
    }
    if (k->n + n > k->cap) return false;
    char* BOLT_RESTRICT d = k->dst + k->n;
    for (; i < n && !*seen; ++i) d[i] = title_ascii(static_cast<uint8_t>(s[i]), seen);   // bounded: n
    for (; i < n; ++i) d[i] = static_cast<char>(ascii_map(Op::kLower, static_cast<uint8_t>(s[i])));   // bounded: n
    k->n += n;
    return true;
}

// Title-cases the word s[start..end) (end is a word boundary of the whole
// string). *before carries the Final_Sigma "before" state across words.
// Returns 0, kUnicodeOverflow or kUnicodeInvalid.
int64_t title_word(const CaseJob& j, Sink* BOLT_RESTRICT k, const char* BOLT_RESTRICT s, uint32_t len,
                   uint32_t start, uint32_t end, bool* BOLT_RESTRICT before) noexcept {
    assert(start < end && end <= len);
    assert(k != nullptr && before != nullptr);
    bool seen = false;
    uint32_t pos = start;
    for (uint32_t guard = start; guard < end && pos < end; ++guard) {   // bounded: each step consumes >= 1 byte
        const uint8_t c = static_cast<uint8_t>(s[pos]);
        if (c < 0x80u) {
            const uint32_t run = ascii_run(false, s + pos, end - pos);
            assert(run >= 1 && pos + run <= end);
            if (!title_ascii_run(k, s + pos, run, &seen)) return kUnicodeOverflow;
            if (j.full) *before = sigma_before_ascii(*before, s + pos, run);
            pos += run;
            continue;
        }
        const Decoded d = utf8_decode(s, len, pos);
        assert(pos + d.len <= end);   // word boundaries never split a maximal subpart
        if (!d.ok) {
            if (j.inv == InvalidUtf8::kReject) return kUnicodeInvalid;
            *before = false;   // U+FFFD: neither Cased nor Case_Ignorable; never the first Cased
            if (!emit_invalid(k, j.inv, s + pos, d.len)) return kUnicodeOverflow;
            pos += d.len;
            continue;
        }
        const bool lowering = seen;
        uint32_t out[kCaseFullCp];
        const uint32_t n = title_map_cp(j.full, d.cp, &seen, out);
        assert(n >= 1 && n <= kCaseFullCp);
        if (j.full && lowering && d.cp == kSigmaUpper && *before &&
            sigma_not_followed_by_cased(s, len, pos + d.len)) {
            out[0] = kSigmaFinal;
        }
        if (j.full) *before = sigma_before_next(*before, d.cp);
        for (uint32_t i = 0; i < n; ++i) {   // bounded: n <= kCaseFullCp
            if (!sink_cp(k, out[i])) return kUnicodeOverflow;
        }
        pos += d.len;
    }
    assert(pos == end);
    return 0;
}

// Title-cases the words that end at the boundaries b[0..n), advancing *start.
int64_t title_words(const CaseJob& j, Sink* BOLT_RESTRICT k, const char* BOLT_RESTRICT s, uint32_t len,
                    const uint64_t* BOLT_RESTRICT b, uint32_t n, uint32_t* BOLT_RESTRICT start,
                    bool* BOLT_RESTRICT before) noexcept {
    assert(start != nullptr && *start <= len);
    assert(b != nullptr || n == 0);
    for (uint32_t i = 0; i < n; ++i) {   // bounded: n boundaries
        assert(b[i] > *start && b[i] <= len);
        const uint32_t end = static_cast<uint32_t>(b[i]);
        const int64_t r = title_word(j, k, s, len, *start, end, before);
        if (r < 0) return r;
        *start = end;
    }
    return 0;
}

// UAX #29 word classes of the ASCII code points (WordBreakProperty 16.0.0).
// In all-ASCII text there is no Extend/Format/ZWJ (WB4 is the identity), no
// Hebrew_Letter (so Double_Quote acts as Other and Single_Quote only as part
// of MidNumLetQ), no Katakana and no Regional_Indicator. The TitleAscii*
// tests pin every ASCII byte in every rule context against segment_boundaries.
enum class AsciiWb : uint8_t {
    kOther, kCR, kLF, kNewline, kWSeg, kLetter, kNumeric, kExtNumLet, kMidLetter, kMidNumLetQ, kMidNum
};

constexpr AsciiWb ascii_wb(uint8_t c) noexcept {
    if (static_cast<uint8_t>((c | 0x20u) - 'a') < 26u) return AsciiWb::kLetter;
    if (static_cast<uint8_t>(c - '0') < 10u) return AsciiWb::kNumeric;
    switch (c) {
        case '\r': return AsciiWb::kCR;
        case '\n': return AsciiWb::kLF;
        case '\v':
        case '\f': return AsciiWb::kNewline;
        case ' ': return AsciiWb::kWSeg;
        case '_': return AsciiWb::kExtNumLet;
        case ':': return AsciiWb::kMidLetter;
        case '.':
        case '\'': return AsciiWb::kMidNumLetQ;
        case ',':
        case ';': return AsciiWb::kMidNum;
        default: return AsciiWb::kOther;
    }
}
static_assert(ascii_wb('@') == AsciiWb::kOther && ascii_wb('[') == AsciiWb::kOther &&
                  ascii_wb('`') == AsciiWb::kOther && ascii_wb('{') == AsciiWb::kOther,
              "ascii_wb: the bytes next to the letter ranges are Other");

// WB3..WB999 restricted to all-ASCII text: true when a word boundary falls
// between s[i-1] (class p) and s[i] (class c). pp is the class of s[i-2]
// (kOther before sot), nx that of s[i+1] (kOther at eot).
constexpr bool ascii_wb_break(AsciiWb pp, AsciiWb p, AsciiWb c, AsciiWb nx) noexcept {
    using W = AsciiWb;
    if (p == W::kCR && c == W::kLF) return false;                             // WB3
    if (p == W::kCR || p == W::kLF || p == W::kNewline) return true;          // WB3a
    if (c == W::kCR || c == W::kLF || c == W::kNewline) return true;          // WB3b
    if (p == W::kWSeg && c == W::kWSeg) return false;                         // WB3d
    const bool p_word = p == W::kLetter || p == W::kNumeric;
    const bool c_word = c == W::kLetter || c == W::kNumeric;
    if (p_word && c_word) return false;                                       // WB5, WB8, WB9, WB10
    const bool c_mid_l = c == W::kMidLetter || c == W::kMidNumLetQ;
    const bool p_mid_l = p == W::kMidLetter || p == W::kMidNumLetQ;
    if (p == W::kLetter && c_mid_l && nx == W::kLetter) return false;         // WB6
    if (pp == W::kLetter && p_mid_l && c == W::kLetter) return false;         // WB7
    const bool c_mid_n = c == W::kMidNum || c == W::kMidNumLetQ;
    const bool p_mid_n = p == W::kMidNum || p == W::kMidNumLetQ;
    if (pp == W::kNumeric && p_mid_n && c == W::kNumeric) return false;       // WB11
    if (p == W::kNumeric && c_mid_n && nx == W::kNumeric) return false;       // WB12
    if ((p_word || p == W::kExtNumLet) && c == W::kExtNumLet) return false;   // WB13a
    if (p == W::kExtNumLet && c_word) return false;                           // WB13b
    return true;                                                              // WB999
}

inline constexpr uint32_t kAsciiWbClasses = 11;   // AsciiWb::kOther .. kMidNum
static_assert(static_cast<uint32_t>(AsciiWb::kMidNum) + 1 == kAsciiWbClasses, "kAsciiWbClasses: one per AsciiWb");

// Byte -> word class, for the 128 ASCII bytes.
struct AsciiWbClassTable {
    AsciiWb v[128];
};
constexpr AsciiWbClassTable make_ascii_wb_class() noexcept {
    AsciiWbClassTable t{};
    for (uint32_t c = 0; c < 128; ++c) t.v[c] = ascii_wb(static_cast<uint8_t>(c));   // bounded: 128
    return t;
}
inline constexpr AsciiWbClassTable kAsciiWbClass = make_ascii_wb_class();

// Pair (p, c) -> kAsciiBreak / kAsciiKeep when ascii_wb_break(pp, p, c, nx)
// does not depend on pp or nx, else kAsciiCtx (only WB6/7/11/12 look past
// the pair: a letter or digit next to a Mid* class).
inline constexpr uint8_t kAsciiBreak = 0;
inline constexpr uint8_t kAsciiKeep = 1;
inline constexpr uint8_t kAsciiCtx = 2;
struct AsciiWbPairTable {
    uint8_t v[kAsciiWbClasses * kAsciiWbClasses];
};
constexpr AsciiWbPairTable make_ascii_wb_pair() noexcept {
    using W = AsciiWb;
    AsciiWbPairTable t{};
    for (uint32_t pi = 0; pi < kAsciiWbClasses; ++pi) {     // bounded: 11
        for (uint32_t ci = 0; ci < kAsciiWbClasses; ++ci) { // bounded: 11
            const W p = static_cast<W>(pi);
            const W c = static_cast<W>(ci);
            const bool p_mid_l = p == W::kMidLetter || p == W::kMidNumLetQ;
            const bool c_mid_l = c == W::kMidLetter || c == W::kMidNumLetQ;
            const bool p_mid_n = p == W::kMidNum || p == W::kMidNumLetQ;
            const bool c_mid_n = c == W::kMidNum || c == W::kMidNumLetQ;
            const bool ctx = (p == W::kLetter && c_mid_l) || (p_mid_l && c == W::kLetter) ||
                             (p == W::kNumeric && c_mid_n) || (p_mid_n && c == W::kNumeric);
            t.v[pi * kAsciiWbClasses + ci] =
                ctx ? kAsciiCtx : (ascii_wb_break(W::kOther, p, c, W::kOther) ? kAsciiBreak : kAsciiKeep);
        }
    }
    return t;
}
inline constexpr AsciiWbPairTable kAsciiWbPair = make_ascii_wb_pair();
static_assert(kAsciiWbPair.v[static_cast<uint32_t>(AsciiWb::kLetter) * kAsciiWbClasses +
                             static_cast<uint32_t>(AsciiWb::kLetter)] == kAsciiKeep &&
                  kAsciiWbPair.v[static_cast<uint32_t>(AsciiWb::kLetter) * kAsciiWbClasses +
                                 static_cast<uint32_t>(AsciiWb::kWSeg)] == kAsciiBreak,
              "kAsciiWbPair: letter-letter keeps, letter-space breaks");

// Whole-input ASCII to_title: the rules above with the title_ascii mapping,
// branch-free except for the rare WB6/7/11/12 context pairs. Final_Sigma
// cannot apply and every byte maps to one byte, so the output is len bytes.
int64_t title_ascii_all(const char* BOLT_RESTRICT s, uint32_t len, char* BOLT_RESTRICT dst, uint32_t cap) noexcept {
    assert(s != nullptr || len == 0);
    if (dst == nullptr && cap == 0) return len;
    if (cap < len) return kUnicodeOverflow;
    assert(dst != nullptr || len == 0);
    const uint8_t* BOLT_RESTRICT u = reinterpret_cast<const uint8_t*>(s);
    AsciiWb pp = AsciiWb::kOther;
    AsciiWb p = AsciiWb::kOther;
    bool seen = false;
    for (uint32_t i = 0; i < len; ++i) {   // bounded: len
        const uint8_t ch = u[i];
        assert(ch < 0x80u);
        const AsciiWb c = kAsciiWbClass.v[ch];
        const uint8_t r = kAsciiWbPair.v[static_cast<uint32_t>(p) * kAsciiWbClasses + static_cast<uint32_t>(c)];
        bool brk = r == kAsciiBreak;
        if (r == kAsciiCtx) {
            const AsciiWb nx = i + 1 < len ? kAsciiWbClass.v[u[i + 1]] : AsciiWb::kOther;
            brk = ascii_wb_break(pp, p, c, nx);
        }
        seen = seen && !brk;   // at i == 0 seen is already false (sot)
        const bool letter = static_cast<uint8_t>((ch | 0x20u) - 'a') < 26u;
        const uint8_t m = letter ? 0x20u : 0u;
        dst[i] = static_cast<char>((ch & static_cast<uint8_t>(~m)) | (seen ? m : 0u));
        seen = seen || letter;
        pp = p;
        p = c;
    }
    return len;
}

int64_t title_run(const CaseJob& j, const char* BOLT_RESTRICT s, uint32_t len, char* BOLT_RESTRICT dst,
                  uint32_t cap) noexcept {
    assert(s != nullptr || len == 0);
    assert(dst != nullptr || cap == 0);
    if (utf8_is_ascii(s, len)) return title_ascii_all(s, len, dst, cap);
    Sink k{dst, cap, 0, dst == nullptr && cap == 0};
    SegmentState st;
    segment_init(&st, BreakKind::kWord, nullptr);
    // Same chunking as the tokenizer cursor (contract §10): b[kTokenizeChunkBytes + 2]
    // holds segment_feed_bound(chunk) or segment_finish_bound() boundaries.
    constexpr uint32_t kChunk = kTokenizeChunkBytes;
    uint64_t b[kChunk + 2];
    constexpr uint32_t kB = static_cast<uint32_t>(sizeof b / sizeof b[0]);
    assert(segment_feed_bound(kChunk) <= kB && segment_finish_bound() <= kB);
    bool before = false;   // Final_Sigma, whole string
    uint32_t start = 0;
    for (uint32_t off = 0; off < len;) {   // bounded: off advances by >= 1 chunk byte per iteration
        const uint32_t n = len - off < kChunk ? len - off : kChunk;
        const uint32_t cnt = segment_feed(&st, s + off, n, b, kB);
        const int64_t r = title_words(j, &k, s, len, b, cnt, &start, &before);
        if (r < 0) return r;
        off += n;
    }
    const uint32_t cnt = segment_finish(&st, b, kB);
    const int64_t r = title_words(j, &k, s, len, b, cnt, &start, &before);
    if (r < 0) return r;
    assert(start == len);
    assert(k.n <= case_bound(len));
    return static_cast<int64_t>(k.n);
}

// ---------------------------------------------------------------------------
// caseless_equal_nf (D145 / D146)
// ---------------------------------------------------------------------------

// One side of a D145/D146 comparison: the stream-safe input, cut into
// caseless segments, each run through the whole pipeline into a[0..on).
struct NfSide {
    const char* s;
    uint32_t len;
    uint32_t pos;
    uint32_t ss;            // stream-safe non-starter count (contract §7)
    uint32_t q[2];          // stream-safe code points not yet in a segment (CGJ, cp)
    uint32_t qh, qn;        // queue head and size
    uint32_t on, oi;        // segment output a[0..on), next index oi
    bool compat;            // D146
    bool err;               // sticky: a size proof failed; the comparison answers "not equal"
    uint32_t a[kCaselessSegCp];
    uint32_t b[kCaselessSegCp];
};

// Full C+F fold of in[0..n) into out[0..cap); -1 on overflow (never on proven sizes).
int64_t fold_cps(const uint32_t* BOLT_RESTRICT in, uint32_t n, uint32_t* BOLT_RESTRICT out, uint32_t cap) noexcept {
    assert(in != nullptr && out != nullptr);
    assert(n <= cap);
    uint32_t m = 0;
    for (uint32_t i = 0; i < n; ++i) {   // bounded: n
        uint32_t f[kCaseFullCp];
        const uint32_t c = full_fold(in[i], f);
        assert(c >= 1 && c <= kCaseFullCp);
        if (m + c > cap) return kUnicodeOverflow;
        for (uint32_t x = 0; x < c; ++x) out[m + x] = f[x];   // bounded: c <= kCaseFullCp
        m += c;
    }
    return m;
}

// Runs the D145/D146 pipeline on the segment b[0..n); output in a[0..). Ping-pong a/b.
int64_t nf_pipeline(NfSide* BOLT_RESTRICT d, uint32_t n) noexcept {
    assert(d != nullptr);
    assert(n >= 1 && n <= kCaselessSegCp);
    int64_t m = detail::nf_decompose_ordered(false, d->b, n, d->a, kCaselessSegCp);          // NFD(X)
    if (m >= 0) m = fold_cps(d->a, static_cast<uint32_t>(m), d->b, kCaselessSegCp);          // toCasefold
    if (m >= 0) m = detail::nf_decompose_ordered(d->compat, d->b, static_cast<uint32_t>(m), d->a, kCaselessSegCp);
    if (d->compat) {                                                                           // D146 tail
        if (m >= 0) m = fold_cps(d->a, static_cast<uint32_t>(m), d->b, kCaselessSegCp);
        if (m >= 0) m = detail::nf_decompose_ordered(true, d->b, static_cast<uint32_t>(m), d->a, kCaselessSegCp);
    }
    assert(m >= 1 && "caseless segment exceeds the generator-proven kCaselessSegCp");
    return m;
}

// Single-code-point segment whose every D145/D146 stage is one starter: cp
// has no canonical decomposition, its C+F fold f is one code point with no
// canonical (D145) / compatibility (D146) decomposition, and under D146 f
// folds to itself. Then the pipeline image is exactly f; *out = f.
BOLT_FORCE_INLINE bool nf_trivial_image(bool compat, uint32_t cp, uint32_t* BOLT_RESTRICT out) noexcept {
    assert(out != nullptr);
    assert(cp <= kLastCodePoint);
    const CharProps& p = props(cp);
    if (p.ccc != 0 || detail::nf_record_qc(p, NormForm::kNFD) != QcValue::Yes) return false;
    uint32_t f[kCaseFullCp];
    if (full_fold(cp, f) != 1) return false;
    const CharProps& q = props(f[0]);
    if (q.ccc != 0 || detail::nf_record_qc(q, compat ? NormForm::kNFKD : NormForm::kNFD) != QcValue::Yes) return false;
    if (compat) {
        uint32_t g[kCaseFullCp];
        if (full_fold(f[0], g) != 1 || g[0] != f[0]) return false;
    }
    *out = f[0];
    return true;
}

// Segment whose NFD is "fold-stable": with x = NFD(b[0..n)) (canonically
// ordered), every x[i] C+F-folds to one code point e[i] with ccc(e[i]) ==
// ccc(x[i]) and NFD_QC (D145) / NFKD_QC (D146) Yes, and under D146 e[i]
// folds to itself. Then e is canonically ordered and fixed by every later
// stage, so the pipeline image is e. This is the common case for
// precomposed letters (U+0105 -> 0061 0328; U+0104 -> 0041 0328 -> 0061 0328) and saves
// the 2 (D145) or 4 (D146) remaining stages. Writes e to a[0..) and returns
// its length, or 0 when the shortcut does not apply (caller runs nf_pipeline
// on the untouched b[0..n)).
int64_t nf_fold_stable_image(NfSide* BOLT_RESTRICT d, uint32_t n) noexcept {
    assert(d != nullptr);
    assert(n >= 1 && n <= kCaselessSegCp);
    const int64_t m = detail::nf_decompose_ordered(false, d->b, n, d->a, kCaselessSegCp);
    if (m <= 0) return 0;
    const NormForm last = d->compat ? NormForm::kNFKD : NormForm::kNFD;
    for (int64_t i = 0; i < m; ++i) {   // bounded: m <= kCaselessSegCp
        const uint32_t x = d->a[i];
        uint32_t f[kCaseFullCp];
        if (full_fold(x, f) != 1) return 0;
        if (f[0] != x) {
            const CharProps& q = props(f[0]);
            if (q.ccc != props(x).ccc || detail::nf_record_qc(q, last) != QcValue::Yes) return 0;
            if (d->compat) {
                uint32_t g[kCaseFullCp];
                if (full_fold(f[0], g) != 1 || g[0] != f[0]) return 0;
            }
        } else if (d->compat && detail::nf_record_qc(props(x), last) != QcValue::Yes) {
            return 0;
        }
        d->a[i] = f[0];
    }
    return m;
}

// Decodes the next input code point into the queue, with the stream-safe step.
BOLT_FORCE_INLINE void nf_side_pull(NfSide* BOLT_RESTRICT d) noexcept {
    assert(d->qh == d->qn && d->pos < d->len);
    const Decoded x = utf8_decode(d->s, d->len, d->pos);
    d->pos += x.len;
    const uint32_t cp = x.ok ? x.cp : kReplacementChar;
    d->qh = 0;
    d->qn = 0;
    if (detail::nf_stream_safe_step(cp, &d->ss)) d->q[d->qn++] = kCgj;
    d->q[d->qn++] = cp;
    assert(d->qn <= 2);
}

// Fills a[0..on) with the next output; false at end of input or on d->err.
bool nf_side_refill(NfSide* BOLT_RESTRICT d) noexcept {
    assert(d != nullptr && d->oi >= d->on);
    d->on = 0;
    d->oi = 0;
    if (d->err) return false;
    // ASCII: a starter whose every pipeline stage is its one ASCII fold, so
    // each ASCII code point is a segment of its own (canonical ordering never
    // crosses it) and a run of them is a run of one-code-point segments. The
    // first may already be queued (pulled while the last segment looked for
    // its end), with its stream-safe step applied.
    uint32_t w = 0;
    if (d->qh < d->qn && d->q[d->qh] < 0x80u) {
        assert(d->qh + 1 == d->qn);   // a queued CGJ always precedes its code point
        d->a[w++] = ascii_map(Op::kFold, static_cast<uint8_t>(d->q[d->qh]));
        ++d->qh;
    }
    if (d->qh == d->qn) {
        for (; w < kCaselessSegCp && d->pos < d->len; ++w) {   // bounded: kCaselessSegCp
            const uint8_t c = static_cast<uint8_t>(d->s[d->pos]);
            if (c >= 0x80u) break;
            d->a[w] = ascii_map(Op::kFold, c);
            ++d->pos;
            d->ss = 0;   // a starter with no trailing non-starters
        }
    }
    if (w > 0) {
        d->on = w;
        return true;
    }
    uint32_t n = 0;
    for (uint32_t guard = 0; guard <= kCaselessSegCp; ++guard) {   // bounded: each pass adds a cp or stops
        if (d->qh == d->qn) {
            if (d->pos >= d->len) break;
            nf_side_pull(d);
        }
        const uint32_t cp = d->q[d->qh];
        if (n > 0 && caseless_boundary(cp)) break;
        if (n == kCaselessSegCp) {   // unreachable: the generator proves the segment size
            assert(false && "caseless segment exceeds kCaselessSegCp");
            d->err = true;           // fail closed in release: never cut a segment silently
            return false;
        }
        d->b[n++] = cp;
        ++d->qh;
    }
    if (n == 0) return false;
    if (n == 1 && nf_trivial_image(d->compat, d->b[0], &d->a[0])) {
        d->on = 1;
        return true;
    }
    const int64_t fs = nf_fold_stable_image(d, n);
    if (fs > 0) {
        d->on = static_cast<uint32_t>(fs);
        return true;
    }
    const int64_t m = nf_pipeline(d, n);
    if (m <= 0) {   // unreachable (generator-proven sizes); fail closed in release
        d->err = true;
        return false;
    }
    d->on = static_cast<uint32_t>(m);
    return true;
}

BOLT_FORCE_INLINE bool nf_side_next(NfSide* BOLT_RESTRICT d, uint32_t* BOLT_RESTRICT cp) noexcept {
    assert(d != nullptr && cp != nullptr);
    if (d->oi >= d->on && !nf_side_refill(d)) return false;
    assert(d->oi < d->on);
    *cp = d->a[d->oi++];
    return true;
}

void nf_side_init(NfSide* BOLT_RESTRICT d, const char* BOLT_RESTRICT s, uint32_t len, bool compat) noexcept {
    assert(d != nullptr);
    assert(s != nullptr || len == 0);
    d->s = s;
    d->len = len;
    d->pos = 0;
    d->ss = 0;
    d->qh = d->qn = 0;
    d->on = d->oi = 0;
    d->compat = compat;
    d->err = false;
}

// Both sides all ASCII: equal length and equal ASCII folds.
bool ascii_caseless_equal(const char* BOLT_RESTRICT a, const char* BOLT_RESTRICT b, uint32_t n) noexcept {
    assert(a != nullptr || n == 0);
    assert(b != nullptr || n == 0);
    for (uint32_t i = 0; i < n; ++i) {   // bounded: n
        if (ascii_map(Op::kFold, static_cast<uint8_t>(a[i])) != ascii_map(Op::kFold, static_cast<uint8_t>(b[i])))
            return false;
    }
    return true;
}

}  // namespace

int64_t to_upper(const char* BOLT_RESTRICT s, uint32_t len, char* BOLT_RESTRICT dst, uint32_t cap,
                 CaseMapping m, InvalidUtf8 inv) noexcept {
    assert(s != nullptr || len == 0);
    assert(dst != nullptr || cap == 0);
    return case_run(CaseJob{Op::kUpper, m == CaseMapping::kFull, false, inv}, s, len, dst, cap);
}

int64_t to_lower(const char* BOLT_RESTRICT s, uint32_t len, char* BOLT_RESTRICT dst, uint32_t cap,
                 CaseMapping m, InvalidUtf8 inv) noexcept {
    assert(s != nullptr || len == 0);
    assert(dst != nullptr || cap == 0);
    return case_run(CaseJob{Op::kLower, m == CaseMapping::kFull, false, inv}, s, len, dst, cap);
}

int64_t to_title(const char* BOLT_RESTRICT s, uint32_t len, char* BOLT_RESTRICT dst, uint32_t cap,
                 CaseMapping m, InvalidUtf8 inv) noexcept {
    assert(s != nullptr || len == 0);
    assert(dst != nullptr || cap == 0);
    return title_run(CaseJob{Op::kLower, m == CaseMapping::kFull, false, inv}, s, len, dst, cap);
}

int64_t case_fold(const char* BOLT_RESTRICT s, uint32_t len, char* BOLT_RESTRICT dst, uint32_t cap,
                  CaseFolding f, bool turkic, InvalidUtf8 inv) noexcept {
    assert(s != nullptr || len == 0);
    assert(dst != nullptr || cap == 0);
    return case_run(CaseJob{Op::kFold, f == CaseFolding::kFull, turkic, inv}, s, len, dst, cap);
}

bool caseless_equal(const char* BOLT_RESTRICT a, uint32_t alen, const char* BOLT_RESTRICT b,
                    uint32_t blen) noexcept {
    assert(a != nullptr || alen == 0);
    assert(b != nullptr || blen == 0);
    if (alen == blen && (alen == 0 || memcmp(a, b, alen) == 0)) return true;
    // Both sides all ASCII: every code point folds to one ASCII byte. (One
    // ASCII side alone is not enough: U+212A folds to 'k'.)
    if (utf8_is_ascii(a, alen) && utf8_is_ascii(b, blen)) return alen == blen && ascii_caseless_equal(a, b, alen);
    FoldCursor ca{a, alen, 0, 0, 0, {}};
    FoldCursor cb{b, blen, 0, 0, 0, {}};
    const uint64_t steps = (static_cast<uint64_t>(alen) + blen) * kCaseFullCp + 1;
    for (uint64_t guard = 0; guard < steps; ++guard) {   // bounded: each side yields <= kCaseFullCp cps per byte
        uint32_t x = 0, y = 0;
        const bool hx = fold_next(&ca, &x);
        const bool hy = fold_next(&cb, &y);
        if (hx != hy) return false;
        if (!hx) return true;
        if (x != y) return false;
    }
    assert(false && "caseless_equal: step bound exceeded");
    return false;
}

bool caseless_equal_nf(const char* BOLT_RESTRICT a, uint32_t alen, const char* BOLT_RESTRICT b, uint32_t blen,
                       Caseless k) noexcept {
    assert(a != nullptr || alen == 0);
    assert(b != nullptr || blen == 0);
    if (k == Caseless::kDefault) return caseless_equal(a, alen, b, blen);
    if (alen == blen && (alen == 0 || memcmp(a, b, alen) == 0)) return true;
    if (utf8_is_ascii(a, alen) && utf8_is_ascii(b, blen)) return alen == blen && ascii_caseless_equal(a, b, alen);
    const bool compat = k == Caseless::kCompatibility;
    NfSide x;
    NfSide y;
    nf_side_init(&x, a, alen, compat);
    nf_side_init(&y, b, blen, compat);
    // bounded: per input byte a side yields at most one CGJ plus one segment's
    // share (<= kLongestCaselessStarterCp code points).
    const uint64_t steps = (static_cast<uint64_t>(alen) + blen) * (kLongestCaselessStarterCp + 1) + 1;
    for (uint64_t guard = 0; guard < steps; ++guard) {
        uint32_t cx = 0, cy = 0;
        const bool hx = nf_side_next(&x, &cx);
        const bool hy = nf_side_next(&y, &cy);
        if (x.err || y.err) return false;   // fail closed: an impossible size never reads as end of input
        if (hx != hy) return false;
        if (!hx) return true;
        if (cx != cy) return false;
    }
    assert(false && "caseless_equal_nf: step bound exceeded");
    return false;
}

}  // namespace bolt::unicode
