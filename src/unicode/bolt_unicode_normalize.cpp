// bolt_unicode_normalize.cpp — UAX #15 normalisation (G2CHK-1360; contract §7).
//
// One pass over the input. Each code point is (1) passed through the
// Stream-Safe Text Process (UAX #15 §13, counted in NFKD terms), (2) fully
// decomposed (canonical for NFC/NFD, compatibility for NFKC/NFKD; Hangul
// algorithmically), and (3) pushed into a fixed canonical-ordering buffer that
// holds one starter followed by its non-starters. A non-starter is inserted in
// canonical order (stable insertion). A starter closes the buffer: for the
// composing forms the buffer is composed in place (UAX #15 D117, blocking per
// D115), and the new starter is composed with the buffer's starter when
// nothing is left between them (starter + starter pairs, Hangul LV/LVT);
// otherwise the buffer is emitted and the starter opens a new one.
//
// Buffer proof (contract §7, generator static_assert): one starter's
// decomposition (<= kLongestDecompositionCp) + at most kNfStreamSafeRun
// non-starters + the leading non-starters of the next character + 1 CGJ
// <= kNfReorderCp. A full buffer is impossible on valid tables; it is
// asserted, and a release build flushes rather than overrun.
//
// RULES: No exceptions, no heap, all fns noexcept, bounded loops.

#include "bolt/unicode/bolt_unicode_normalize.h"

#include <cassert>
#include <cstring>

#include "bolt/unicode/bolt_unicode_props.h"

namespace bolt::unicode {

namespace {

// ---------------------------------------------------------------------------
// Output sink: write into dst, measure only, or compare against expected bytes.
// ---------------------------------------------------------------------------

enum class SinkMode : uint8_t { kMeasure, kWrite, kCompare };

struct Sink {
    char*       dst;       // kWrite
    const char* cmp;       // kCompare: expected output
    uint64_t    n;         // bytes produced so far
    uint32_t    cap;       // kWrite capacity / kCompare expected length
    SinkMode    mode;
    uint8_t     failed;    // overflow (kWrite) or mismatch (kCompare)
};

BOLT_FORCE_INLINE bool sink_put(Sink* BOLT_RESTRICT k, const char* BOLT_RESTRICT b, uint32_t m) noexcept {
    assert(k != nullptr && b != nullptr);
    assert(k->mode == SinkMode::kMeasure || k->n <= k->cap);
    if (k->failed) return false;
    if (k->mode != SinkMode::kMeasure) {
        if (k->n + m > k->cap) {
            k->failed = 1;
            return false;
        }
        if (k->mode == SinkMode::kWrite) {
            if (m != 0) memcpy(k->dst + k->n, b, m);
        } else if (m != 0 && memcmp(k->cmp + k->n, b, m) != 0) {
            k->failed = 1;
            return false;
        }
    }
    k->n += m;
    return true;
}

BOLT_FORCE_INLINE bool sink_cp(Sink* BOLT_RESTRICT k, uint32_t cp) noexcept {
    assert(k != nullptr);
    assert(cp <= kLastCodePoint);
    char e[4];
    const uint32_t m = utf8_encode(cp, e);
    return sink_put(k, e, m);
}

// ---------------------------------------------------------------------------
// Form helpers.
// ---------------------------------------------------------------------------

BOLT_FORCE_INLINE bool form_compat(NormForm f) noexcept { return f == NormForm::kNFKC || f == NormForm::kNFKD; }
BOLT_FORCE_INLINE bool form_compose(NormForm f) noexcept { return f == NormForm::kNFC || f == NormForm::kNFKC; }

BOLT_FORCE_INLINE QcValue form_qc(NormForm f, uint32_t cp) noexcept {
    switch (f) {
        case NormForm::kNFC: return nfc_qc(cp);
        case NormForm::kNFD: return nfd_qc(cp);
        case NormForm::kNFKC: return nfkc_qc(cp);
        case NormForm::kNFKD: return nfkd_qc(cp);
    }
    assert(false && "unknown NormForm");
    return QcValue::No;
}

// ---------------------------------------------------------------------------
// Stream-Safe Text Process (UAX #15 §13), contract §7 pseudo-code, NFKD terms.
// Updates *count for cp and returns true when a CGJ goes before cp (the count
// is then restarted from cp's own leading non-starters).
// ---------------------------------------------------------------------------

BOLT_FORCE_INLINE bool ss_step(uint32_t cp, uint32_t* BOLT_RESTRICT count) noexcept {
    assert(count != nullptr && *count <= kNfStreamSafeRun);
    assert(cp <= kLastCodePoint);
    const uint32_t lead = nfkd_leading_nonstarters(cp);
    if (lead != 0) {
        uint32_t tmp[kNfDecompCp];
        uint32_t n = decompose(cp, true, tmp);
        if (n == 0) n = 1;
        if (lead == n) {   // NFKD(cp) consists only of non-starters
            const bool cgj = *count + lead > kNfStreamSafeRun;
            if (cgj) *count = 0;
            *count += lead;
            return cgj;
        }
    }
    *count = nfkd_trailing_nonstarters(cp);
    return false;
}

// ---------------------------------------------------------------------------
// Canonical-ordering buffer.
// ---------------------------------------------------------------------------

struct NfBuf {
    uint32_t cp[kNfReorderCp];
    uint8_t  cc[kNfReorderCp];
    uint32_t n;
    uint8_t  compat;    // compatibility decomposition (NFKC, NFKD)
    uint8_t  compose;   // recompose (NFC, NFKC)
    Sink*    out;
};

bool buf_emit(NfBuf* BOLT_RESTRICT b) noexcept {
    assert(b != nullptr && b->out != nullptr);
    assert(b->n <= kNfReorderCp);
    for (uint32_t i = 0; i < b->n; ++i) {   // bounded: n <= kNfReorderCp
        if (!sink_cp(b->out, b->cp[i])) return false;
    }
    b->n = 0;
    return true;
}

// Canonical composition of the buffer in place (UAX #15 D117). Index 0 is the
// only possible starter; the rest are non-starters in canonical order, so a
// candidate is blocked exactly when the last kept non-starter has its ccc.
void buf_compose(NfBuf* BOLT_RESTRICT b) noexcept {
    assert(b != nullptr);
    assert(b->n >= 1 && b->n <= kNfReorderCp);
    if (b->cc[0] != 0) return;   // no starter to compose onto
    uint32_t w = 1;
    uint8_t last = 0;
    for (uint32_t i = 1; i < b->n; ++i) {   // bounded: n <= kNfReorderCp
        const uint32_t c = b->cp[i];
        const uint8_t cc = b->cc[i];
        assert(cc != 0 && cc >= last);
        const bool blocked = w > 1 && last >= cc;
        const uint32_t comp = blocked ? kNoComposite : compose_pair(b->cp[0], c);
        if (comp != kNoComposite) {
            b->cp[0] = comp;
            b->cc[0] = combining_class(comp);
            continue;
        }
        b->cp[w] = c;
        b->cc[w] = cc;
        ++w;
        last = cc;
    }
    b->n = w;
}

bool buf_flush(NfBuf* BOLT_RESTRICT b) noexcept {
    assert(b != nullptr && b->n <= kNfReorderCp);
    if (b->n == 0) return true;
    if (b->compose) buf_compose(b);
    return buf_emit(b);
}

// Pushes one fully decomposed code point.
bool buf_push(NfBuf* BOLT_RESTRICT b, uint32_t cp) noexcept {
    assert(b != nullptr && b->n <= kNfReorderCp);
    assert(cp <= kLastCodePoint);
    const uint8_t cc = combining_class(cp);
    if (cc != 0) {
        assert(b->n < kNfReorderCp && "stream-safe proof violated");
        if (b->n == kNfReorderCp && !buf_flush(b)) return false;   // release: never overrun
        uint32_t i = b->n;
        for (; i > 0 && b->cc[i - 1] > cc; --i) {   // bounded: i <= n < kNfReorderCp
            b->cp[i] = b->cp[i - 1];
            b->cc[i] = b->cc[i - 1];
        }
        b->cp[i] = cp;
        b->cc[i] = cc;
        ++b->n;
        return true;
    }
    if (b->compose && b->n != 0) {
        buf_compose(b);
        if (b->n == 1 && b->cc[0] == 0) {
            const uint32_t comp = compose_pair(b->cp[0], cp);
            if (comp != kNoComposite) {
                b->cp[0] = comp;
                b->cc[0] = combining_class(comp);
                return true;
            }
        }
    }
    if (!buf_emit(b)) return false;
    b->cp[0] = cp;
    b->cc[0] = 0;
    b->n = 1;
    return true;
}

// Decomposes cp for the buffer's form and pushes every resulting code point.
BOLT_FORCE_INLINE bool buf_feed(NfBuf* BOLT_RESTRICT b, uint32_t cp) noexcept {
    assert(b != nullptr);
    assert(cp <= kLastCodePoint);
    uint32_t tmp[kNfDecompCp];
    const uint32_t n = decompose(cp, b->compat != 0, tmp);
    if (n == 0) return buf_push(b, cp);
    for (uint32_t i = 0; i < n; ++i) {   // bounded: n <= kNfDecompCp
        if (!buf_push(b, tmp[i])) return false;
    }
    return true;
}

// An invalid maximal subpart: U+FFFD for context (a starter that composes with
// nothing), so the buffer is closed and the subpart is written directly.
bool buf_invalid(NfBuf* BOLT_RESTRICT b, const char* BOLT_RESTRICT sub, uint32_t sub_len, InvalidUtf8 inv) noexcept {
    assert(b != nullptr && sub != nullptr);
    assert(sub_len >= 1 && sub_len <= 3 && inv != InvalidUtf8::kReject);
    if (!buf_flush(b)) return false;
    if (inv == InvalidUtf8::kCopy) return sink_put(b->out, sub, sub_len);
    return sink_cp(b->out, kReplacementChar);
}

// ---------------------------------------------------------------------------
// Slow path: normalises s[start..len) into k. ss is the stream-safe count
// before s[start]; s[start] is a starter (a restart point) or start == 0.
// Returns 0, kUnicodeInvalid, or kUnicodeOverflow (k->failed).
// ---------------------------------------------------------------------------

int64_t nf_run(NormForm f, const char* BOLT_RESTRICT s, uint32_t len, uint32_t start, uint32_t ss,
               InvalidUtf8 inv, NfOverlong ol, Sink* BOLT_RESTRICT k) noexcept {
    assert(s != nullptr && k != nullptr);
    assert(start <= len && ss <= kNfStreamSafeRun);
    NfBuf b;
    b.n = 0;
    b.compat = form_compat(f) ? 1 : 0;
    b.compose = form_compose(f) ? 1 : 0;
    b.out = k;
    uint32_t pos = start;
    for (uint32_t guard = start; guard < len && pos < len; ++guard) {   // bounded: each step consumes >= 1 byte
        const uint8_t c0 = static_cast<uint8_t>(s[pos]);
        bool ok;
        if (c0 < 0x80u) {
            ss = 0;
            ok = buf_push(&b, c0);
            ++pos;
        } else {
            const Decoded d = utf8_decode(s, len, pos);
            if (!d.ok) {
                if (inv == InvalidUtf8::kReject) return kUnicodeInvalid;
                ss = 0;   // U+FFFD: a starter with no decomposition
                ok = buf_invalid(&b, s + pos, d.len, inv);
            } else {
                ok = true;
                if (ss_step(d.cp, &ss)) {
                    if (ol == NfOverlong::kReject) return kUnicodeInvalid;
                    ok = buf_push(&b, kCgj);
                }
                ok = ok && buf_feed(&b, d.cp);
            }
            pos += d.len;
        }
        if (!ok) return kUnicodeOverflow;
    }
    assert(pos == len);
    return buf_flush(&b) ? 0 : kUnicodeOverflow;
}

// ---------------------------------------------------------------------------
// Quick-check scan (UAX #15 §9 plus canonical order and stream safety).
// ---------------------------------------------------------------------------

struct Scan {
    uint32_t stop;      // offset of the first code point that is not Yes (len if none)
    uint32_t restart;   // last earlier code point with ccc 0 and QC Yes (0 if none)
    uint32_t ss;        // stream-safe count before s[restart]
    QcValue  qc;        // Yes, Maybe (only when !stop_at_maybe) or No
};

// Advances over all-ASCII 8-byte blocks. Returns the new position; every byte
// skipped is a restart point, the last one at pos - 1.
BOLT_FORCE_INLINE uint32_t skip_ascii8(const char* BOLT_RESTRICT s, uint32_t len, uint32_t pos) noexcept {
    assert(s != nullptr && pos <= len);
    for (uint32_t guard = 0; guard < len && pos + 8u <= len; ++guard) {   // bounded: len / 8 iterations
        uint64_t w;
        memcpy(&w, s + pos, 8);
        if ((w & 0x8080808080808080ull) != 0) break;
        pos += 8u;
    }
    assert(pos <= len);
    return pos;
}

Scan qc_scan(NormForm f, const char* BOLT_RESTRICT s, uint32_t len, bool stop_at_maybe) noexcept {
    assert(s != nullptr || len == 0);
    Scan r{len, 0, 0, QcValue::Yes};
    uint32_t pos = 0, ss = 0;
    uint8_t last_cc = 0;
    for (uint32_t guard = 0; guard <= len && pos < len; ++guard) {   // bounded: each step consumes >= 1 byte
        const uint32_t p8 = skip_ascii8(s, len, pos);
        if (p8 != pos) {
            r.restart = p8 - 1;   // an ASCII byte preceded by ASCII: stream-safe count 0
            r.ss = 0;
            pos = p8;
            ss = 0;
            last_cc = 0;
            continue;
        }
        const Decoded d = utf8_decode(s, len, pos);
        // One record fetch: ccc, the form's QC and the NFKD non-starter counts.
        const CharProps& p = props(d.cp);
        const uint8_t cc = d.ok ? p.ccc : 0;
        const QcValue q = d.ok ? static_cast<QcValue>((p.qc >> (2u * static_cast<uint32_t>(f))) & 3u) : QcValue::No;
        assert(!d.ok || q == form_qc(f, d.cp));
        const uint32_t ss_before = ss;
        const bool reorder = cc != 0 && last_cc > cc;
        bool cgj = false;
        if (((p.digit_ns >> 4) & 3u) == 0) ss = static_cast<uint32_t>(p.digit_ns >> 6);   // starter-first NFKD
        else cgj = ss_step(d.cp, &ss);
        if (!d.ok || reorder || q == QcValue::No || cgj) {
            r.stop = pos;
            r.qc = QcValue::No;
            return r;
        }
        if (q == QcValue::Maybe) {
            r.qc = QcValue::Maybe;
            if (stop_at_maybe) {
                r.stop = pos;
                return r;
            }
        } else if (cc == 0) {
            r.restart = pos;
            r.ss = ss_before;
        }
        last_cc = cc;
        pos += d.len;
    }
    assert(pos == len && r.stop == len);
    return r;
}

// ASCII fast path, one pass: copies s to dst while OR-reducing the bytes.
// Returns true iff s is all ASCII (dst then holds the copy; otherwise its
// contents are scratch that the slow path overwrites).
bool copy_if_ascii(const char* BOLT_RESTRICT s, uint32_t len, char* BOLT_RESTRICT dst) noexcept {
    assert(s != nullptr || len == 0);
    assert(dst != nullptr || len == 0);
    uint64_t acc = 0;
    uint32_t i = 0;
    for (; i + 32u <= len; i += 32u) {   // bounded: len / 32 iterations
        uint64_t w[4];
        memcpy(w, s + i, 32);
        memcpy(dst + i, w, 32);
        acc |= w[0] | w[1] | w[2] | w[3];
        if ((i & 0xFFFu) == 0 && (acc & 0x8080808080808080ull) != 0) return false;   // early out per 4 KiB
    }
    for (; i < len; ++i) {   // bounded: < 32 iterations
        dst[i] = s[i];
        acc |= static_cast<uint8_t>(s[i]);
    }
    return (acc & 0x8080808080808080ull) == 0;
}

}  // namespace

QcValue nf_quick_check(NormForm f, const char* BOLT_RESTRICT s, uint32_t len) noexcept {
    assert(s != nullptr || len == 0);
    assert(static_cast<uint32_t>(f) <= static_cast<uint32_t>(NormForm::kNFKD));
    if (utf8_is_ascii(s, len)) return QcValue::Yes;
    return qc_scan(f, s, len, false).qc;
}

bool nf_is_normalized(NormForm f, const char* BOLT_RESTRICT s, uint32_t len) noexcept {
    assert(s != nullptr || len == 0);
    assert(static_cast<uint32_t>(f) <= static_cast<uint32_t>(NormForm::kNFKD));
    if (utf8_is_ascii(s, len)) return true;
    const Scan sc = qc_scan(f, s, len, true);
    if (sc.qc == QcValue::Yes) return true;
    // Maybe, or a No that only nf_normalize can confirm for the tail (ordering,
    // stream safety): compare the normalised tail against the input in place.
    Sink k{nullptr, s, sc.restart, len, SinkMode::kCompare, 0};
    const int64_t rc = nf_run(f, s, len, sc.restart, sc.ss, InvalidUtf8::kReject, NfOverlong::kReject, &k);
    return rc == 0 && !k.failed && k.n == len;
}

int64_t nf_normalize(NormForm f, const char* BOLT_RESTRICT s, uint32_t len, char* BOLT_RESTRICT dst,
                     uint32_t cap, InvalidUtf8 inv, NfOverlong ol) noexcept {
    assert(s != nullptr || len == 0);
    assert(dst != nullptr || cap == 0);
    assert(static_cast<uint32_t>(f) <= static_cast<uint32_t>(NormForm::kNFKD));
    const bool measure = dst == nullptr;
    if (!measure && len <= cap && copy_if_ascii(s, len, dst)) return len;
    if (measure && utf8_is_ascii(s, len)) return len;
    if (!measure && len > cap && utf8_is_ascii(s, len)) return kUnicodeOverflow;
    Sink k{dst, nullptr, 0, cap, measure ? SinkMode::kMeasure : SinkMode::kWrite, 0};
    const Scan sc = qc_scan(f, s, len, true);
    const uint32_t prefix = sc.qc == QcValue::Yes ? len : sc.restart;
    if (!sink_put(&k, s, prefix)) return kUnicodeOverflow;
    if (prefix != len) {
        const int64_t rc = nf_run(f, s, len, sc.restart, sc.ss, inv, ol, &k);
        if (rc < 0) return rc;
    }
    if (k.failed) return kUnicodeOverflow;
    assert(measure || cap < nf_bound(f, len) || k.n <= cap);
    assert(k.n <= nf_bound(f, len));
    return static_cast<int64_t>(k.n);
}

}  // namespace bolt::unicode
