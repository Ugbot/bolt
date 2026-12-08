// unicode_fuzz_checks.h — property checks for every bolt::unicode entry point
// (G2CHK-1363; contract docs/research/unicode-core-contract.md §12).
//
// Shared by the seeded GTest driver (tests/test_bolt_unicode_fuzz.cpp) and the
// libFuzzer targets (tests/fuzz/fuzz_unicode_*.cpp), so both check exactly the
// same properties. Each check_* takes arbitrary bytes plus a 64-bit knob
// (chunk partitions, option choices) and returns "" when every property holds,
// or a description of the first one that failed.
//
// Properties:
// - bounds: every output is written into a buffer of exactly the documented
//   bound (segment_feed_bound, segment_finish_bound, nf_bound, case_bound,
//   token_scratch_bound) followed by guard bytes that must stay intact; an
//   output buffer one byte short of the exact size returns kUnicodeOverflow
//   and writes nothing past cap;
// - measure (dst == nullptr, cap == 0) equals the write length;
// - determinism: the same call twice gives the same bytes;
// - chunk-split invariance of the streaming segmenter (1-byte chunks, every
//   single split for short inputs, empty chunks, seeded random partitions);
// - idempotence: nf(nf(x)) == nf(x) for all four forms, fold(fold(x)) ==
//   fold(x) for every folding mode, NFC/NFD and NFKC/NFKD round trips;
// - InvalidUtf8 policies: kReject fails exactly on ill-formed input, kReplace
//   output is always well-formed, kCopy output is well-formed iff the input is;
// - cross-API agreement: grapheme_next / grapheme_count vs
//   segment_boundaries, caseless_equal vs caseless_equal_nf(kDefault), the
//   tokenizer's ASCII path vs its general path.
//
// Test code: std::string / std::vector are allowed here (bolt CLAUDE.md
// applies the kernel subset to library code only).

#pragma once

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "bolt/kernels/bolt_text_tokenize.h"
#include "bolt/unicode/bolt_unicode.h"

namespace bolt_ufz {

namespace uc = ::bolt::unicode;
namespace tx = ::bolt::kernels::text;

inline constexpr uint32_t kGuard = 16;
inline constexpr char kGuardByte = '\x5A';
inline constexpr uint64_t kGuardWord = 0xDEADBEEFCAFEF00Dull;

inline std::string fmt(const char* f, ...) {
    char b[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(b, sizeof b, f, ap);
    va_end(ap);
    return std::string(b);
}

#define UFZ_REQUIRE(cond, ...)                                                       \
    do {                                                                             \
        if (!(cond)) return ::bolt_ufz::fmt("%s:%d: ", __FILE__, __LINE__) +         \
                            ::bolt_ufz::fmt(__VA_ARGS__) + " [" #cond "]";           \
    } while (0)
#define UFZ_CHAIN(expr)                     \
    do {                                    \
        std::string ufz_e_ = (expr);        \
        if (!ufz_e_.empty()) return ufz_e_; \
    } while (0)

// splitmix64: the knob drives every choice, so a failure replays from (bytes, knob).
struct Rng {
    uint64_t s;
    uint64_t next() noexcept {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) noexcept { return n == 0 ? 0 : static_cast<uint32_t>(next() % n); }
};

inline uint32_t u32(const std::string& s) { return static_cast<uint32_t>(s.size()); }

// Byte offsets where a maximal-subpart decode walk starts a unit, plus len.
inline std::vector<uint8_t> unit_starts(const std::string& s) {
    std::vector<uint8_t> at(s.size() + 1, 0);
    uint32_t pos = 0;
    for (uint32_t g = 0; g <= u32(s) && pos < u32(s); ++g) {
        at[pos] = 1;
        pos += uc::utf8_decode(s.data(), u32(s), pos).len;
    }
    at[s.size()] = 1;
    return at;
}

// Decode units (valid scalars and maximal subparts), each counting 1.
inline uint32_t unit_count(const std::string& s) {
    uint32_t n = 0, pos = 0;
    for (uint32_t g = 0; g <= u32(s) && pos < u32(s); ++g, ++n) pos += uc::utf8_decode(s.data(), u32(s), pos).len;
    return n;
}

inline uint32_t count_cp(const std::string& s, uint32_t cp) {
    uint32_t n = 0, pos = 0;
    for (uint32_t g = 0; g <= u32(s) && pos < u32(s); ++g) {
        const uc::Decoded d = uc::utf8_decode(s.data(), u32(s), pos);
        n += (d.ok && d.cp == cp) ? 1u : 0u;
        pos += d.len;
    }
    return n;
}

// ---------------------------------------------------------------------------
// UTF-8 decode / validate / is_ascii.

inline std::string check_utf8(const std::string& s) {
    const uint32_t len = u32(s);
    bool all_ok = true, ascii = true;
    uint32_t pos = 0;
    for (uint32_t g = 0; g <= len && pos < len; ++g) {
        const uc::Decoded d = uc::utf8_decode(s.data(), len, pos);
        UFZ_REQUIRE(d.len >= 1 && d.len <= 4 && pos + d.len <= len, "decode len %u at %u of %u", d.len, pos, len);
        if (d.ok) {
            char e[4];
            const uint32_t n = uc::utf8_encode(d.cp, e);
            UFZ_REQUIRE(n == d.len && std::memcmp(e, s.data() + pos, n) == 0, "re-encode of U+%04X at %u differs",
                        d.cp, pos);
            UFZ_REQUIRE(d.cp <= uc::kLastCodePoint && (d.cp < 0xD800u || d.cp > 0xDFFFu), "bad scalar U+%X", d.cp);
        } else {
            UFZ_REQUIRE(d.cp == uc::kReplacementChar && d.len <= 3, "invalid unit cp %X len %u", d.cp, d.len);
            all_ok = false;
        }
        if (static_cast<uint8_t>(s[pos]) >= 0x80u) ascii = false;
        pos += d.len;
    }
    UFZ_REQUIRE(pos == len, "decode walk ended at %u of %u", pos, len);
    UFZ_REQUIRE(uc::utf8_valid(s.data(), len) == all_ok, "utf8_valid %d vs decode walk %d", !all_ok, all_ok);
    UFZ_REQUIRE(uc::utf8_is_ascii(s.data(), len) == ascii, "utf8_is_ascii disagrees");
    return "";
}

// ---------------------------------------------------------------------------
// Segmentation.

inline const uc::WordTailoring kTailorNone = {0, 0};
inline const uc::WordTailoring kTailorAll = {99, uc::kAllowedWbTailorMask};

inline std::string stream_segment(uc::BreakKind k, const uc::WordTailoring* t, const std::string& s,
                                  const std::vector<uint32_t>& cuts, std::vector<uint64_t>* got) {
    uc::SegmentState st;
    uc::segment_init(&st, k, t);
    uint32_t pos = 0;
    got->clear();
    for (size_t i = 0; i <= cuts.size(); ++i) {   // bounded: cuts.size() + 1 chunks
        const uint32_t end = i < cuts.size() ? cuts[i] : u32(s);
        const uint32_t n = end - pos;
        const uint32_t cap = uc::segment_feed_bound(n);
        UFZ_REQUIRE(cap >= n + 1, "segment_feed_bound(%u) = %u", n, cap);
        std::vector<uint64_t> b(cap + kGuard, kGuardWord);
        const uint32_t m = uc::segment_feed(&st, s.data() + pos, n, b.data(), cap);
        UFZ_REQUIRE(m <= cap, "segment_feed returned %u > cap %u", m, cap);
        for (uint32_t g = 0; g < kGuard; ++g) UFZ_REQUIRE(b[cap + g] == kGuardWord, "segment_feed wrote past cap");
        got->insert(got->end(), b.begin(), b.begin() + m);
        pos = end;
    }
    const uint32_t fcap = uc::segment_finish_bound();
    std::vector<uint64_t> b(fcap + kGuard, kGuardWord);
    const uint32_t m = uc::segment_finish(&st, b.data(), fcap);
    UFZ_REQUIRE(m <= fcap, "segment_finish returned %u > cap %u", m, fcap);
    for (uint32_t g = 0; g < kGuard; ++g) UFZ_REQUIRE(b[fcap + g] == kGuardWord, "segment_finish wrote past cap");
    got->insert(got->end(), b.begin(), b.begin() + m);
    return "";
}

inline std::string check_one_kind(uc::BreakKind k, const uc::WordTailoring* t, const std::string& s,
                                  const std::vector<uint8_t>& starts, Rng* r) {
    const uint32_t len = u32(s);
    const int kn = static_cast<int>(k);
    std::vector<uint32_t> whole(len + 1 + kGuard, 0xA5A5A5A5u);
    const uint32_t n = uc::segment_boundaries(k, t, s.data(), len, whole.data(), len + 1);
    UFZ_REQUIRE(n <= len + 1, "kind %d: %u boundaries for %u bytes", kn, n, len);
    for (uint32_t g = 0; g < kGuard; ++g) UFZ_REQUIRE(whole[len + 1 + g] == 0xA5A5A5A5u, "kind %d: past cap", kn);
    UFZ_REQUIRE(len == 0 ? n == 0 : (n >= 1 && whole[n - 1] == len), "kind %d: eot missing", kn);
    for (uint32_t i = 0; i < n; ++i) {
        UFZ_REQUIRE(whole[i] > (i ? whole[i - 1] : 0u) && whole[i] <= len, "kind %d: boundary %u not increasing", kn,
                    whole[i]);
        UFZ_REQUIRE(starts[whole[i]], "kind %d: boundary %u inside a UTF-8 unit", kn, whole[i]);
    }
    std::vector<uint64_t> want(whole.begin(), whole.begin() + n), got;
    std::vector<std::vector<uint32_t>> parts;
    parts.push_back({});                                    // one chunk
    {                                                       // 1-byte chunks (every length, incl. the long inputs)
        std::vector<uint32_t> c;
        for (uint32_t i = 1; i < len; ++i) c.push_back(i);
        parts.push_back(c);
    }
    if (len > uc::kTokenizeChunkBytes) {                    // the tokenizer's own kTokenizeChunkBytes stride
        std::vector<uint32_t> c;
        for (uint32_t i = uc::kTokenizeChunkBytes; i < len; i += uc::kTokenizeChunkBytes) c.push_back(i);
        parts.push_back(c);
    }
    if (len <= 48) for (uint32_t i = 0; i <= len; ++i) parts.push_back({i});   // every single split, incl. empty
    for (int p = 0; p < 3; ++p) {                           // seeded random partitions, some empty chunks
        std::vector<uint32_t> c;
        uint32_t at = 0;
        const uint32_t step = 1 + r->below(p == 0 ? 8 : 300);
        for (uint32_t g = 0; g < len + 4 && at < len; ++g) {
            at += r->below(step + 1);   // 0 = an empty chunk
            if (at > len) at = len;
            c.push_back(at);
        }
        parts.push_back(c);
    }
    for (const std::vector<uint32_t>& c : parts) {
        UFZ_CHAIN(stream_segment(k, t, s, c, &got));
        UFZ_REQUIRE(got == want, "kind %d: %zu-cut partition gives %zu boundaries, whole buffer %zu", kn, c.size(),
                    got.size(), want.size());
    }
    if (k == uc::BreakKind::kGrapheme) {
        UFZ_REQUIRE(uc::grapheme_count(s.data(), len) == n, "grapheme_count %u vs %u",
                    uc::grapheme_count(s.data(), len), n);
        uint32_t pos = 0, i = 0;
        for (; pos < len && i <= len; ++i) {
            const uint32_t nx = uc::grapheme_next(s.data(), len, pos);
            UFZ_REQUIRE(i < n && nx == whole[i], "grapheme_next(%u) = %u, segment_boundaries says %u", pos, nx,
                        i < n ? whole[i] : 0u);
            pos = nx;
        }
        UFZ_REQUIRE(i == n, "grapheme_next walk gave %u clusters, expected %u", i, n);
    }
    return "";
}

inline std::string check_segment(const std::string& s, uint64_t knob) {
    Rng r{knob};
    const std::vector<uint8_t> starts = unit_starts(s);
    UFZ_CHAIN(check_one_kind(uc::BreakKind::kGrapheme, nullptr, s, starts, &r));
    UFZ_CHAIN(check_one_kind(uc::BreakKind::kSentence, nullptr, s, starts, &r));
    UFZ_CHAIN(check_one_kind(uc::BreakKind::kWord, nullptr, s, starts, &r));
    const uc::WordTailoring* t[3] = {&kTailorNone, &tx::kSearchWordTailoringV1, &kTailorAll};
    UFZ_CHAIN(check_one_kind(uc::BreakKind::kWord, t[r.below(3)], s, starts, &r));
    return "";
}

// ---------------------------------------------------------------------------
// Normalisation.

struct NfOut {
    int64_t rc;
    std::string out;
};

// Measures, writes into exactly nf_bound bytes + guard, and checks both.
inline std::string nf_run(uc::NormForm f, const std::string& s, uc::InvalidUtf8 inv, uc::NfOverlong ol, NfOut* res) {
    const uint32_t len = u32(s);
    const uint64_t bound = uc::nf_bound(f, len);
    UFZ_REQUIRE(bound < (1ull << 31), "input too long for the harness");
    const uint32_t cap = static_cast<uint32_t>(bound);
    std::vector<char> b(cap + kGuard, kGuardByte);
    const int64_t w = uc::nf_normalize(f, s.data(), len, b.data(), cap, inv, ol);
    for (uint32_t g = 0; g < kGuard; ++g) UFZ_REQUIRE(b[cap + g] == kGuardByte, "nf_normalize wrote past nf_bound");
    UFZ_REQUIRE(w != uc::kUnicodeOverflow, "nf_normalize overflowed nf_bound (%u bytes in, cap %u)", len, cap);
    UFZ_REQUIRE(w == uc::kUnicodeInvalid || (w >= 0 && w <= int64_t(cap)), "nf_normalize rc %lld", (long long)w);
    const int64_t m = uc::nf_normalize(f, s.data(), len, nullptr, 0, inv, ol);
    UFZ_REQUIRE(m == w, "nf measure %lld != write %lld (form %d)", (long long)m, (long long)w, int(f));
    res->rc = w;
    res->out.assign(b.data(), w > 0 ? size_t(w) : 0u);
    return "";
}

// Exact-size and one-short buffers: rc == n at cap n; overflow at n - 1 with
// nothing past cap.
inline std::string nf_exact(uc::NormForm f, const std::string& s, uc::InvalidUtf8 inv, uc::NfOverlong ol,
                            const std::string& want) {
    const uint32_t n = u32(want);
    std::vector<char> b(n + kGuard, kGuardByte);
    const int64_t w = uc::nf_normalize(f, s.data(), u32(s), b.data(), n, inv, ol);
    UFZ_REQUIRE(w == int64_t(n) && std::memcmp(b.data(), want.data(), n) == 0, "exact-cap nf rc %lld want %u",
                (long long)w, n);
    for (uint32_t g = 0; g < kGuard; ++g) UFZ_REQUIRE(b[n + g] == kGuardByte, "exact-cap nf wrote past cap");
    if (n == 0) return "";
    std::vector<char> c(n - 1 + kGuard, kGuardByte);
    const int64_t o = uc::nf_normalize(f, s.data(), u32(s), c.data(), n - 1, inv, ol);
    UFZ_REQUIRE(o == uc::kUnicodeOverflow, "cap n-1 nf rc %lld (n %u)", (long long)o, n);
    for (uint32_t g = 0; g < kGuard; ++g) UFZ_REQUIRE(c[n - 1 + g] == kGuardByte, "overflowing nf wrote past cap");
    return "";
}

inline std::string check_normalize(const std::string& s, uint64_t knob) {
    Rng r{knob};
    const bool valid = uc::utf8_valid(s.data(), u32(s));
    const uc::NormForm forms[4] = {uc::NormForm::kNFC, uc::NormForm::kNFD, uc::NormForm::kNFKC, uc::NormForm::kNFKD};
    NfOut nf[4];
    for (int fi = 0; fi < 4; ++fi) {
        const uc::NormForm f = forms[fi];
        NfOut rep, rep2, cpy, rej, olr;
        UFZ_CHAIN(nf_run(f, s, uc::InvalidUtf8::kReplace, uc::NfOverlong::kStreamSafe, &rep));
        UFZ_REQUIRE(rep.rc >= 0, "kReplace/kStreamSafe failed rc %lld", (long long)rep.rc);
        UFZ_CHAIN(nf_run(f, s, uc::InvalidUtf8::kReplace, uc::NfOverlong::kStreamSafe, &rep2));
        UFZ_REQUIRE(rep2.out == rep.out, "nf_normalize not deterministic (form %d)", fi);
        UFZ_REQUIRE(uc::utf8_valid(rep.out.data(), u32(rep.out)), "kReplace output ill-formed (form %d)", fi);
        UFZ_CHAIN(nf_run(f, s, uc::InvalidUtf8::kCopy, uc::NfOverlong::kStreamSafe, &cpy));
        UFZ_REQUIRE(cpy.rc >= 0 && uc::utf8_valid(cpy.out.data(), u32(cpy.out)) == valid,
                    "kCopy output validity != input validity (form %d)", fi);
        if (valid) UFZ_REQUIRE(cpy.out == rep.out, "kCopy != kReplace on valid input (form %d)", fi);
        UFZ_CHAIN(nf_run(f, s, uc::InvalidUtf8::kReject, uc::NfOverlong::kStreamSafe, &rej));
        UFZ_REQUIRE(valid ? (rej.rc >= 0 && rej.out == rep.out) : rej.rc == uc::kUnicodeInvalid,
                    "kReject rc %lld on %s input (form %d)", (long long)rej.rc, valid ? "valid" : "invalid", fi);
        UFZ_CHAIN(nf_run(f, s, uc::InvalidUtf8::kReplace, uc::NfOverlong::kReject, &olr));
        // NfOverlong::kReject fails exactly when the stream-safe process inserts a CGJ.
        const bool cgj_added = count_cp(rep.out, uc::kCgj) > count_cp(s, uc::kCgj);
        if (olr.rc >= 0) {
            UFZ_REQUIRE(olr.out == rep.out, "NfOverlong::kReject output differs (form %d)", fi);
        } else {
            UFZ_REQUIRE(olr.rc == uc::kUnicodeInvalid, "NfOverlong::kReject rc %lld", (long long)olr.rc);
        }
        if (cgj_added) UFZ_REQUIRE(olr.rc == uc::kUnicodeInvalid, "a CGJ was inserted but kReject passed (form %d)", fi);
        // The two policies' outputs agree on CGJs, so kReject fires only when one was due:
        // a CGJ the stream-safe output gained, or one present in the input that it kept.
        if (olr.rc < 0) UFZ_REQUIRE(count_cp(rep.out, uc::kCgj) > 0, "kReject fired with no CGJ (form %d)", fi);
        const uc::InvalidUtf8 pick[3] = {uc::InvalidUtf8::kReplace, uc::InvalidUtf8::kCopy, uc::InvalidUtf8::kReject};
        const uc::InvalidUtf8 inv = pick[r.below(3)];
        const NfOut& ex = inv == uc::InvalidUtf8::kReplace ? rep : inv == uc::InvalidUtf8::kCopy ? cpy : rej;
        if (ex.rc >= 0) UFZ_CHAIN(nf_exact(f, s, inv, uc::NfOverlong::kStreamSafe, ex.out));
        // Idempotence, is_normalized and quick check on the output.
        NfOut again;
        UFZ_CHAIN(nf_run(f, rep.out, uc::InvalidUtf8::kReject, uc::NfOverlong::kReject, &again));
        UFZ_REQUIRE(again.rc >= 0 && again.out == rep.out, "nf(nf(x)) != nf(x) (form %d, rc %lld)", fi,
                    (long long)again.rc);
        UFZ_REQUIRE(uc::nf_is_normalized(f, rep.out.data(), u32(rep.out)), "nf_is_normalized(nf(x)) false (form %d)",
                    fi);
        UFZ_REQUIRE(uc::nf_quick_check(f, rep.out.data(), u32(rep.out)) != uc::QcValue::No,
                    "quick check No on nf(x) (form %d)", fi);
        const bool is_n = uc::nf_is_normalized(f, s.data(), u32(s));
        UFZ_REQUIRE(is_n == (rep.out == s), "nf_is_normalized %d but nf(x)==x is %d (form %d)", is_n, rep.out == s, fi);
        if (uc::nf_quick_check(f, s.data(), u32(s)) == uc::QcValue::Yes)
            UFZ_REQUIRE(rep.out == s, "quick check Yes but nf(x) != x (form %d)", fi);
        nf[fi] = rep;
    }
    // Cross-form round trips (UAX #15 §1.2 invariants, on well-formed outputs).
    NfOut t;
    UFZ_CHAIN(nf_run(uc::NormForm::kNFD, nf[0].out, uc::InvalidUtf8::kReject, uc::NfOverlong::kStreamSafe, &t));
    UFZ_REQUIRE(t.out == nf[1].out, "NFD(NFC(x)) != NFD(x)");
    UFZ_CHAIN(nf_run(uc::NormForm::kNFC, nf[1].out, uc::InvalidUtf8::kReject, uc::NfOverlong::kStreamSafe, &t));
    UFZ_REQUIRE(t.out == nf[0].out, "NFC(NFD(x)) != NFC(x)");
    UFZ_CHAIN(nf_run(uc::NormForm::kNFKD, nf[2].out, uc::InvalidUtf8::kReject, uc::NfOverlong::kStreamSafe, &t));
    UFZ_REQUIRE(t.out == nf[3].out, "NFKD(NFKC(x)) != NFKD(x)");
    UFZ_CHAIN(nf_run(uc::NormForm::kNFKC, nf[3].out, uc::InvalidUtf8::kReject, uc::NfOverlong::kStreamSafe, &t));
    UFZ_REQUIRE(t.out == nf[2].out, "NFKC(NFKD(x)) != NFKC(x)");
    UFZ_CHAIN(nf_run(uc::NormForm::kNFKC, nf[0].out, uc::InvalidUtf8::kReject, uc::NfOverlong::kStreamSafe, &t));
    UFZ_REQUIRE(t.out == nf[2].out, "NFKC(NFC(x)) != NFKC(x)");
    UFZ_CHAIN(nf_run(uc::NormForm::kNFKD, nf[1].out, uc::InvalidUtf8::kReject, uc::NfOverlong::kStreamSafe, &t));
    UFZ_REQUIRE(t.out == nf[3].out, "NFKD(NFD(x)) != NFKD(x)");
    return "";
}

// ---------------------------------------------------------------------------
// Case mapping, folding, caseless matching.

enum class CaseOp : uint8_t { kUpper, kLower, kTitle, kFold };

struct CaseCfg {
    CaseOp op;
    uint8_t mode;     // CaseMapping (upper/lower/title) or CaseFolding (fold)
    bool turkic;
    uc::InvalidUtf8 inv;
};

inline int64_t case_call(const CaseCfg& c, const char* s, uint32_t len, char* dst, uint32_t cap) {
    const uc::CaseMapping m = static_cast<uc::CaseMapping>(c.mode);
    switch (c.op) {
        case CaseOp::kUpper: return uc::to_upper(s, len, dst, cap, m, c.inv);
        case CaseOp::kLower: return uc::to_lower(s, len, dst, cap, m, c.inv);
        case CaseOp::kTitle: return uc::to_title(s, len, dst, cap, m, c.inv);
        case CaseOp::kFold: return uc::case_fold(s, len, dst, cap, static_cast<uc::CaseFolding>(c.mode), c.turkic, c.inv);
    }
    return -99;
}

inline std::string case_run(const CaseCfg& c, const std::string& s, NfOut* res) {
    const uint32_t len = u32(s);
    const uint64_t bound = uc::case_bound(len);
    UFZ_REQUIRE(uc::case_bound_fits(len) && bound < (1ull << 31), "input too long for the harness");
    const uint32_t cap = static_cast<uint32_t>(bound);
    std::vector<char> b(cap + kGuard, kGuardByte);
    const int64_t w = case_call(c, s.data(), len, b.data(), cap);
    const int op = int(c.op), md = int(c.mode);
    for (uint32_t g = 0; g < kGuard; ++g) UFZ_REQUIRE(b[cap + g] == kGuardByte, "case op %d wrote past case_bound", op);
    UFZ_REQUIRE(w == uc::kUnicodeInvalid || (w >= 0 && w <= int64_t(cap)), "case op %d mode %d rc %lld", op, md,
                (long long)w);
    const int64_t m = case_call(c, s.data(), len, nullptr, 0);
    UFZ_REQUIRE(m == w, "case op %d mode %d measure %lld != write %lld", op, md, (long long)m, (long long)w);
    res->rc = w;
    res->out.assign(b.data(), w > 0 ? size_t(w) : 0u);
    if (w > 0) {   // exact cap, then one byte short
        const uint32_t n = static_cast<uint32_t>(w);
        std::vector<char> e(n + kGuard, kGuardByte);
        UFZ_REQUIRE(case_call(c, s.data(), len, e.data(), n) == w && std::memcmp(e.data(), b.data(), n) == 0,
                    "case op %d exact-cap result differs", op);
        for (uint32_t g = 0; g < kGuard; ++g) UFZ_REQUIRE(e[n + g] == kGuardByte, "case op %d exact cap: past cap", op);
        std::vector<char> o(n - 1 + kGuard, kGuardByte);
        UFZ_REQUIRE(case_call(c, s.data(), len, o.data(), n - 1) == uc::kUnicodeOverflow,
                    "case op %d cap n-1 did not overflow", op);
        for (uint32_t g = 0; g < kGuard; ++g) UFZ_REQUIRE(o[n - 1 + g] == kGuardByte, "case op %d overflow: past cap", op);
    }
    return "";
}

// True when the UAX #15 §13 stream-safe process (counted in NFKD terms, as
// caseless_equal_nf runs it) inserts no CGJ into s and s holds none itself,
// i.e. caseless_equal_nf answers exactly D145/D146 for s.
inline bool ss_clean(const std::string& s) {
    if (count_cp(s, uc::kCgj) != 0) return false;
    NfOut r;
    if (!nf_run(uc::NormForm::kNFKD, s, uc::InvalidUtf8::kReplace, uc::NfOverlong::kReject, &r).empty()) return false;
    return r.rc >= 0;
}

inline std::string check_case(const std::string& s, const std::string& other) {
    const bool valid = uc::utf8_valid(s.data(), u32(s));
    const uint32_t units = unit_count(s);
    std::string folded_full;
    const CaseOp ops[4] = {CaseOp::kUpper, CaseOp::kLower, CaseOp::kTitle, CaseOp::kFold};
    for (CaseOp op : ops) {
        for (uint8_t mode = 0; mode < 2; ++mode) {
            for (int tk = 0; tk < (op == CaseOp::kFold ? 2 : 1); ++tk) {
                const int o = int(op);
                CaseCfg c{op, mode, tk != 0, uc::InvalidUtf8::kReplace};
                NfOut rep, rep2, cpy, rej;
                UFZ_CHAIN(case_run(c, s, &rep));
                UFZ_REQUIRE(rep.rc >= 0, "case op %d kReplace failed", o);
                UFZ_REQUIRE(uc::utf8_valid(rep.out.data(), u32(rep.out)), "case op %d kReplace output ill-formed", o);
                UFZ_CHAIN(case_run(c, s, &rep2));
                UFZ_REQUIRE(rep2.out == rep.out, "case op %d not deterministic", o);
                c.inv = uc::InvalidUtf8::kCopy;
                UFZ_CHAIN(case_run(c, s, &cpy));
                UFZ_REQUIRE(cpy.rc >= 0 && uc::utf8_valid(cpy.out.data(), u32(cpy.out)) == valid,
                            "case op %d kCopy validity", o);
                if (valid) UFZ_REQUIRE(cpy.out == rep.out, "case op %d kCopy != kReplace on valid input", o);
                c.inv = uc::InvalidUtf8::kReject;
                UFZ_CHAIN(case_run(c, s, &rej));
                UFZ_REQUIRE(valid ? (rej.rc >= 0 && rej.out == rep.out) : rej.rc == uc::kUnicodeInvalid,
                            "case op %d kReject rc %lld on %s input", o, (long long)rej.rc, valid ? "valid" : "invalid");
                // Simple mappings are 1:1 per decode unit (an invalid subpart is one U+FFFD).
                if (op != CaseOp::kFold && mode == static_cast<uint8_t>(uc::CaseMapping::kSimple)) {
                    UFZ_REQUIRE(unit_count(rep.out) == units, "case op %d kSimple changed the unit count %u -> %u", o,
                                units, unit_count(rep.out));
                }
                if (op == CaseOp::kFold) {   // fold(fold(x)) == fold(x)
                    NfOut again;
                    c.inv = uc::InvalidUtf8::kReject;
                    UFZ_CHAIN(case_run(c, rep.out, &again));
                    UFZ_REQUIRE(again.rc >= 0 && again.out == rep.out, "fold(fold(x)) != fold(x) (mode %d turkic %d)",
                                mode, tk);
                    if (mode == static_cast<uint8_t>(uc::CaseFolding::kSimple)) {
                        UFZ_REQUIRE(unit_count(rep.out) == units, "simple fold changed the unit count");
                    }
                    if (mode == static_cast<uint8_t>(uc::CaseFolding::kFull) && !tk) folded_full = rep.out;
                }
            }
        }
    }
    // D144: x matches its own full folding; caseless_equal is symmetric and
    // agrees with caseless_equal_nf(kDefault); every kind is reflexive and symmetric.
    UFZ_REQUIRE(uc::caseless_equal(s.data(), u32(s), folded_full.data(), u32(folded_full)), "x !~ fold(x)");
    UFZ_REQUIRE(uc::caseless_equal(folded_full.data(), u32(folded_full), s.data(), u32(s)), "fold(x) !~ x");
    const uc::Caseless kinds[3] = {uc::Caseless::kDefault, uc::Caseless::kCanonical, uc::Caseless::kCompatibility};
    const std::string* pair[3] = {&s, &other, &folded_full};
    for (int a = 0; a < 3; ++a) {
        const std::string& x = *pair[a];
        const std::string& y = *pair[(a + 1) % 3];
        const bool d = uc::caseless_equal(x.data(), u32(x), y.data(), u32(y));
        UFZ_REQUIRE(d == uc::caseless_equal(y.data(), u32(y), x.data(), u32(x)), "caseless_equal not symmetric");
        for (int k = 0; k < 3; ++k) {
            const bool e = uc::caseless_equal_nf(x.data(), u32(x), y.data(), u32(y), kinds[k]);
            UFZ_REQUIRE(e == uc::caseless_equal_nf(y.data(), u32(y), x.data(), u32(x), kinds[k]),
                        "caseless_equal_nf kind %d not symmetric", k);
            UFZ_REQUIRE(uc::caseless_equal_nf(x.data(), u32(x), x.data(), u32(x), kinds[k]),
                        "caseless_equal_nf kind %d not reflexive", k);
            if (k == 0) UFZ_REQUIRE(e == d, "caseless_equal_nf(kDefault) %d != caseless_equal %d", e, d);
            // No D144 => D145/D146 implication: D145/D146 apply NFD before
            // folding, so U+0345 (ccc 240) reorders. U+0345 U+0323 ~ U+03B9
            // U+0323 under D144 but not under D145 (regression in
            // test_bolt_unicode_case).
        }
        // D145 => D146: D146(X) = NFKD(CF(NFKD(D145-inner))) and NFKD(Z) =
        // NFKD(NFD(Z)), so D146 is a function of D145's value. Only exact when
        // neither side gets a stream-safe CGJ (the documented §8 deviation).
        if (ss_clean(x) && ss_clean(y) &&
            uc::caseless_equal_nf(x.data(), u32(x), y.data(), u32(y), uc::Caseless::kCanonical)) {
            UFZ_REQUIRE(uc::caseless_equal_nf(x.data(), u32(x), y.data(), u32(y), uc::Caseless::kCompatibility),
                        "D145 match but D146 says no");
        }
    }
    // D145 and D146 both start from NFD(X), so they accept every canonical
    // equivalent: x ~ NFD(x) and x ~ NFC(x) under kCanonical and
    // kCompatibility. Compatibility equivalents are NOT accepted in general:
    // D146 starts from NFD, not NFKD, so U+1FBC U+FF9F gives a i U+309A while
    // its NFKC form gives a U+309A i (regression in test_bolt_unicode_case).
    // Skipped when a stream-safe CGJ is involved (the documented deviation).
    NfOut nfd, nfc;
    UFZ_CHAIN(nf_run(uc::NormForm::kNFD, s, uc::InvalidUtf8::kReplace, uc::NfOverlong::kStreamSafe, &nfd));
    UFZ_CHAIN(nf_run(uc::NormForm::kNFC, s, uc::InvalidUtf8::kReplace, uc::NfOverlong::kStreamSafe, &nfc));
    if (ss_clean(s) && ss_clean(nfd.out) && ss_clean(nfc.out)) {
        const std::string* eqv[2] = {&nfd.out, &nfc.out};
        for (int q = 0; q < 2; ++q) {
            const std::string& t = *eqv[q];
            UFZ_REQUIRE(uc::caseless_equal_nf(s.data(), u32(s), t.data(), u32(t), uc::Caseless::kCanonical),
                        "D145: x !~ %s(x)", q ? "NFC" : "NFD");
            UFZ_REQUIRE(uc::caseless_equal_nf(s.data(), u32(s), t.data(), u32(t), uc::Caseless::kCompatibility),
                        "D146: x !~ %s(x)", q ? "NFC" : "NFD");
        }
    }
    return "";
}

// ---------------------------------------------------------------------------
// Search tokenizer (bolt_text_tokenize.h, G2CHK-1351).

struct Tok {
    std::string text;
    uint32_t b, e;
    uint8_t trunc;
    bool operator==(const Tok& o) const { return text == o.text && b == o.b && e == o.e && trunc == o.trunc; }
};

inline std::string tok_run(const std::string& s, const tx::TokenizerOptions& o, bool general, std::vector<Tok>* out) {
    tx::TokenCursor c;
    tx::token_cursor_init(&c);
    const uint32_t len = u32(s);
    const uint64_t bound = tx::token_scratch_bound(o);
    UFZ_REQUIRE(tx::tokenizer_options_valid(o, bound), "options invalid");
    const uint32_t cap = static_cast<uint32_t>(bound);
    if (general) tx::tokenize_detail::bind(&c, s.data(), len, o, cap, true);
    std::vector<char> buf(cap + kGuard, kGuardByte);
    out->clear();
    tx::Token t{};
    uint32_t prev_end = 0;
    for (uint32_t g = 0; g <= len + 1; ++g) {   // bounded: at most one token per byte
        if (!tx::tokenize_next(&c, s.data(), len, o, &t, buf.data(), cap)) break;
        UFZ_REQUIRE(t.len >= 1 && t.len <= o.max_token_bytes, "token len %u (max %u)", t.len, o.max_token_bytes);
        UFZ_REQUIRE(t.src_begin < t.src_end && t.src_end <= len && t.src_begin >= prev_end,
                    "token source [%u,%u) after %u of %u", t.src_begin, t.src_end, prev_end, len);
        UFZ_REQUIRE(uc::utf8_valid(buf.data(), t.len), "token bytes ill-formed");
        out->push_back(Tok{std::string(buf.data(), t.len), t.src_begin, t.src_end, t.truncated});
        prev_end = t.src_end;
    }
    UFZ_REQUIRE(tx::tokenize_next(&c, s.data(), len, o, &t, buf.data(), cap) == 0, "end is not idempotent");
    for (uint32_t g = 0; g < kGuard; ++g) UFZ_REQUIRE(buf[cap + g] == kGuardByte, "scratch written past bound");
    return "";
}

inline tx::TokenizerOptions pick_options(Rng* r) {
    tx::TokenizerOptions o;
    o.fold = static_cast<tx::TokenFold>(r->below(3));
    o.norm = static_cast<tx::TokenNorm>(r->below(3));
    o.strip_diacritics = static_cast<uint8_t>(r->below(2));
    const uint32_t maxes[8] = {1, 2, 3, 4, 7, 64, 255, 0};
    uint32_t m = maxes[r->below(8)];
    if (m == 0) m = 1 + r->below(r->below(8) == 0 ? uc::kTokenMaxBytesCap : 300);
    o.max_token_bytes = m;
    return o;
}

inline std::string check_tokenize(const std::string& s, uint64_t knob) {
    Rng r{knob};
    // Completeness: every word segment (search tailoring v1, rule 1) yields
    // exactly one token with that source range, so no word is dropped. The
    // word predicate needs a code point in {L*, N*, Pc}, which no fold or NF
    // form removes, so without the Mn strip the output is never empty. Two
    // drops are legitimate: a first code point wider than max_token_bytes,
    // possible only when max_token_bytes < 4 (bolt_text_tokenize.h header),
    // and a strip that empties the token, e.g. U+FF9F (Lm, WB Extend) alone,
    // whose NFKC is U+309A (Mn) (libFuzzer reproducer, 2026-12-08).
    std::vector<std::pair<uint32_t, uint32_t>> words;
    {
        const uint32_t len = u32(s);
        std::vector<uint32_t> bnd(size_t(len) + 1);
        const uint32_t n =
            uc::segment_boundaries(uc::BreakKind::kWord, &tx::kSearchWordTailoringV1, s.data(), len, bnd.data(), len + 1);
        uint32_t beg = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (tx::token_segment_is_word(s.data() + beg, bnd[i] - beg)) words.emplace_back(beg, bnd[i]);
            beg = bnd[i];
        }
    }
    for (int round = 0; round < 2; ++round) {
        const tx::TokenizerOptions o = round == 0 ? tx::TokenizerOptions{} : pick_options(&r);
        std::vector<Tok> a, b, g;
        UFZ_CHAIN(tok_run(s, o, false, &a));
        UFZ_CHAIN(tok_run(s, o, false, &b));
        UFZ_REQUIRE(a == b, "tokenizer not deterministic");
        if (uc::utf8_is_ascii(s.data(), u32(s))) {
            UFZ_CHAIN(tok_run(s, o, true, &g));
            UFZ_REQUIRE(g == a, "ASCII path (%zu tokens) != general path (%zu tokens)", a.size(), g.size());
        }
        size_t ti = 0;
        for (size_t wi = 0; wi < words.size(); ++wi) {
            if (ti < a.size() && a[ti].b == words[wi].first && a[ti].e == words[wi].second) {
                ++ti;
                continue;
            }
            UFZ_REQUIRE(o.max_token_bytes < 4u || o.strip_diacritics != 0,
                        "word segment [%u,%u) has no token (round %d, max %u)", words[wi].first, words[wi].second,
                        round, o.max_token_bytes);
        }
        UFZ_REQUIRE(ti == a.size(), "token %zu source [%u,%u) is not a word segment (round %d)", ti,
                    ti < a.size() ? a[ti].b : 0u, ti < a.size() ? a[ti].e : 0u, round);
        for (const Tok& t : a) {
            const std::string src = s.substr(t.b, t.e - t.b);
            UFZ_REQUIRE(tx::token_segment_is_word(src.data(), u32(src)), "token source [%u,%u) is not a word", t.b, t.e);
            if (tx::tokenize_detail::needs_nf(o)) {
                const uc::NormForm f = o.norm == tx::TokenNorm::kNFKC ? uc::NormForm::kNFKC : uc::NormForm::kNFC;
                UFZ_REQUIRE(uc::nf_is_normalized(f, t.text.data(), u32(t.text)), "token not normalised (form %d)",
                            int(f));
            } else if (o.fold != tx::TokenFold::kNone) {
                const uc::CaseFolding cf =
                    o.fold == tx::TokenFold::kFull ? uc::CaseFolding::kFull : uc::CaseFolding::kSimple;
                std::vector<char> fb(uc::case_bound(u32(t.text)) + 1);
                const int64_t w = uc::case_fold(t.text.data(), u32(t.text), fb.data(),
                                                 uint32_t(uc::case_bound(u32(t.text))), cf);
                UFZ_REQUIRE(w >= 0 && std::string(fb.data(), size_t(w)) == t.text, "token is not fold-stable");
            } else if (!t.trunc) {
                UFZ_REQUIRE(t.text == src || !uc::utf8_valid(src.data(), u32(src)), "unfolded token != its source");
            }
        }
    }
    return "";
}

// Everything, for one input. other: a second string for the binary predicates.
inline std::string check_all(const std::string& s, const std::string& other, uint64_t knob) {
    UFZ_CHAIN(check_utf8(s));
    UFZ_CHAIN(check_segment(s, knob));
    UFZ_CHAIN(check_normalize(s, knob));
    UFZ_CHAIN(check_case(s, other));
    UFZ_CHAIN(check_tokenize(s, knob));
    return "";
}

}  // namespace bolt_ufz
