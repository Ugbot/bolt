// bolt_unicode_case.cpp — case mapping, case folding and D144 caseless
// matching (G2CHK-1361; contract §8). See bolt_unicode_case.h for semantics.
//
// RULES: No exceptions, no heap, all fns noexcept, bounded loops.

#include "bolt/unicode/bolt_unicode_case.h"

#include <cstring>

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

}  // namespace bolt::unicode
