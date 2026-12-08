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
// Fast-path resumption: the slow path flushes its buffer at the first restart
// point (ccc 0, QC Yes) past the last quick-check stop and runs the scan again
// from there, copying (or, for nf_is_normalized, comparing) the Yes prefix
// verbatim. Each scan starts past the previous stop, so every byte is scanned
// at most once and slow-pathed at most once.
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

BOLT_FORCE_INLINE QcValue form_qc(NormForm f, const CharProps& p) noexcept {
    return detail::nf_record_qc(p, f);
}

// A restart point: a code point with ccc 0 and QC Yes for the form. Nothing
// before it composes with or reorders against anything from it on
// (TablePropertiesBehindTheProofs: its decomposition starts with ccc 0, and
// QC Yes excludes every second element of a primary composite).
BOLT_FORCE_INLINE bool restart_point(NormForm f, const CharProps& p) noexcept {
    return p.ccc == 0 && form_qc(f, p) == QcValue::Yes;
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
    // nfkc_casefold stage A only: emitted code points go to stage B (next,
    // with its stream-safe count next_ss) instead of to out.
    NfBuf*    next;
    uint32_t* next_ss;
};

bool cf_stage_b(NfBuf* BOLT_RESTRICT b, uint32_t* BOLT_RESTRICT ss, uint32_t x) noexcept;

bool buf_emit(NfBuf* BOLT_RESTRICT b) noexcept {
    assert(b != nullptr && b->out != nullptr);
    assert(b->n <= kNfReorderCp);
    if (b->next != nullptr) {
        for (uint32_t i = 0; i < b->n; ++i) {   // bounded: n <= kNfReorderCp
            if (!cf_stage_b(b->next, b->next_ss, b->cp[i])) return false;
        }
        b->n = 0;
        return true;
    }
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
    // No primary composite pairs two starters where either is ASCII
    // (UnicodeNormalize.AsciiNeverComposesWithAStarter), so then the buffer
    // only has to be composed and emitted.
    if (b->compose && b->n != 0) {
        buf_compose(b);
        if (b->n == 1 && b->cc[0] == 0 && cp >= 0x80u && b->cp[0] >= 0x80u) {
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
// Quick-check scan (UAX #15 §9 plus canonical order and stream safety).
// ---------------------------------------------------------------------------

struct Scan {
    uint32_t stop;      // offset of the first code point that is not Yes (len if none)
    uint32_t restart;   // last code point at or after start with ccc 0 and QC Yes (start if none)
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

// Scans s[start..len). start is 0 or a restart point, nothing before start
// interacts with s[start..) and ss0 is the stream-safe count before s[start].
Scan qc_scan(NormForm f, const char* BOLT_RESTRICT s, uint32_t len, uint32_t start, uint32_t ss0,
             bool stop_at_maybe) noexcept {
    assert(s != nullptr || len == 0);
    assert(start <= len && ss0 <= kNfStreamSafeRun);
    Scan r{len, start, ss0, QcValue::Yes};
    uint32_t pos = start, ss = ss0;
    uint8_t last_cc = 0;
    for (uint32_t guard = start; guard <= len && pos < len; ++guard) {   // bounded: each step consumes >= 1 byte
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
        const QcValue q = d.ok ? form_qc(f, p) : QcValue::No;
        const uint32_t ss_before = ss;
        const bool reorder = cc != 0 && last_cc > cc;
        const bool cgj = detail::nf_stream_safe_step(d.cp, &ss);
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

// ---------------------------------------------------------------------------
// Slow path: normalises s[start..len) into k. ss is the stream-safe count
// before s[start]; s[start] is a restart point or start == 0. resume_from is
// the stop of the scan that sent us here: at the first restart point at or
// past it the buffer is flushed and qc_scan takes over again, the Yes prefix
// is copied (or compared) verbatim and the slow path restarts at that scan's
// restart point. Returns 0, kUnicodeInvalid, or kUnicodeOverflow (k->failed).
// ---------------------------------------------------------------------------

// Backoff for resumptions that gain little (dense decomposed text): the next
// resumption waits this many bytes past the stop, starting at kResumeMinGain
// and doubling up to kResumeBackoffCeiling. Private tuning, not data-derived
// and not a capacity (it sizes no buffer and bounds no loop; it only delays a
// retry of the quick-check scan), so it lives here rather than in
// bolt_unicode_limits.h (G2CHK-1360 review, contract §11 ownership).
constexpr uint32_t kResumeMinGain = 32;
constexpr uint32_t kResumeBackoffCeiling = 4096;
static_assert(kResumeMinGain <= kResumeBackoffCeiling, "backoff starts below its ceiling");

int64_t nf_run(NormForm f, const char* BOLT_RESTRICT s, uint32_t len, uint32_t start, uint32_t ss,
               uint32_t resume_from, InvalidUtf8 inv, NfOverlong ol, Sink* BOLT_RESTRICT k) noexcept {
    assert(s != nullptr && k != nullptr);
    assert(start <= len && ss <= kNfStreamSafeRun);
    assert(resume_from >= start);
    NfBuf b;
    b.n = 0;
    b.compat = form_compat(f) ? 1 : 0;
    b.compose = form_compose(f) ? 1 : 0;
    b.out = k;
    b.next = nullptr;
    b.next_ss = nullptr;
    uint32_t pos = start;
    uint32_t backoff = 0;
    for (uint32_t guard = start; guard < len && pos < len; ++guard) {   // bounded: each step consumes >= 1 byte
        uint32_t c0 = static_cast<uint8_t>(s[pos]);
        bool resume = false;
        bool have_d = false;   // d already holds the decode of s[pos]
        Decoded d{};
        if (pos >= resume_from) {
            resume = c0 < 0x80u;   // ASCII: ccc 0, QC Yes in every form
            if (!resume) {
                d = utf8_decode(s, len, pos);
                have_d = true;
                resume = d.ok && restart_point(f, props(d.cp));
            }
        }
        if (resume) {
            if (!buf_flush(&b)) return kUnicodeOverflow;
            const Scan sc = qc_scan(f, s, len, pos, ss, true);
            if (sc.qc == QcValue::Yes) return sink_put(k, s + pos, len - pos) ? 0 : kUnicodeOverflow;
            // stop == restart == pos when s[pos] itself needs a CGJ (e.g. U+FF9E).
            assert(sc.restart >= pos && sc.restart <= sc.stop && sc.stop < len);
            if (!sink_put(k, s + pos, sc.restart - pos)) return kUnicodeOverflow;
            const uint32_t gain = sc.restart - pos;
            backoff = gain >= kResumeMinGain ? 0 : (backoff == 0 ? kResumeMinGain : backoff * 2u);
            if (backoff > kResumeBackoffCeiling) backoff = kResumeBackoffCeiling;
            // > sc.restart: no second scan at the restart. Saturated at len:
            // stop + 1 + backoff can exceed UINT32_MAX for a ~4 GiB input.
            const uint64_t next = uint64_t(sc.stop) + 1u + backoff;
            resume_from = next > len ? len : static_cast<uint32_t>(next);
            pos = sc.restart;
            ss = sc.ss;
            c0 = static_cast<uint8_t>(s[pos]);
            have_d = false;
        }
        bool ok;
        if (c0 < 0x80u) {
            ss = 0;
            ok = buf_push(&b, c0);
            ++pos;
        } else {
            if (!have_d) d = utf8_decode(s, len, pos);
            assert(d.len >= 1 && pos + d.len <= len);
            if (!d.ok) {
                if (inv == InvalidUtf8::kReject) return kUnicodeInvalid;
                ss = 0;   // U+FFFD: a starter with no decomposition
                ok = buf_invalid(&b, s + pos, d.len, inv);
            } else {
                ok = true;
                if (detail::nf_stream_safe_step(d.cp, &ss)) {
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

BOLT_FORCE_INLINE uint64_t load8(const char* BOLT_RESTRICT p) noexcept {
    uint64_t w;
    memcpy(&w, p, 8);
    return w;
}

constexpr uint64_t kHighBits = 0x8080808080808080ull;

// Offset of the first 8-byte word at or after from (stepping by 8) that holds
// a byte >= 0x80, or of the first such byte in a final partial word; len if
// none. Every byte before the result is ASCII.
uint32_t first_non_ascii_word(const char* BOLT_RESTRICT s, uint32_t len, uint32_t from) noexcept {
    assert(s != nullptr && from <= len);
    uint32_t i = from;
    for (; i + 8u <= len; i += 8u) {   // bounded: (len - from) / 8 iterations
        if ((load8(s + i) & kHighBits) != 0) return i;
    }
    for (; i < len; ++i) {   // bounded: < 8 iterations
        if (static_cast<uint8_t>(s[i]) >= 0x80u) return i;
    }
    return len;
}

// Copies p[0..n) to d, n < 32, with word loads and stores (overlapping at the
// end, so no libc call for short column values), and returns the OR of the
// bytes; only the 0x80 bit of each byte lane is meaningful.
BOLT_FORCE_INLINE uint64_t copy_or_short(const char* BOLT_RESTRICT p, uint32_t n, char* BOLT_RESTRICT d) noexcept {
    assert(n < 32u && (p != nullptr || n == 0) && (d != nullptr || n == 0));
    if (n >= 8u) {
        const uint64_t last = load8(p + n - 8u);
        uint64_t acc = last;
        for (uint32_t j = 0; j + 8u <= n; j += 8u) {   // bounded: < 4 iterations
            const uint64_t w = load8(p + j);
            memcpy(d + j, &w, 8);
            acc |= w;
        }
        memcpy(d + n - 8u, &last, 8);
        return acc;
    }
    if (n >= 4u) {
        uint32_t a, b;
        memcpy(&a, p, 4);
        memcpy(&b, p + n - 4u, 4);
        memcpy(d, &a, 4);
        memcpy(d + n - 4u, &b, 4);
        return a | b;
    }
    uint64_t acc = 0;
    for (uint32_t j = 0; j < n; ++j) {   // bounded: < 4 iterations
        d[j] = p[j];
        acc |= static_cast<uint8_t>(p[j]);
    }
    return acc;
}

// ASCII fast path, one pass: copies s to dst while OR-reducing the bytes, with
// an early out per 4 KiB. Returns a with s[0..a) all ASCII and already in
// dst[0..a); a == len iff s is all ASCII. On a non-ASCII byte, a is the start
// of the 8-byte word that holds it (relative to the last clean 4 KiB check),
// so the caller resumes there and nothing is copied or scanned twice beyond
// that word. dst[a..len) is scratch that the caller overwrites.
uint32_t copy_ascii_prefix(const char* BOLT_RESTRICT s, uint32_t len, char* BOLT_RESTRICT dst) noexcept {
    assert(s != nullptr || len == 0);
    assert(dst != nullptr || len == 0);
    uint64_t acc = 0;
    uint32_t clean = 0;   // s[0..clean) checked ASCII
    uint32_t i = 0;
    for (; i + 32u <= len; i += 32u) {   // bounded: len / 32 iterations
        uint64_t w[4];
        memcpy(w, s + i, 32);
        memcpy(dst + i, w, 32);
        acc |= w[0] | w[1] | w[2] | w[3];
        if (i == 0 || (i & 0xFFFu) == 0xFE0u) {   // first block, then the end of each 4 KiB chunk
            if ((acc & kHighBits) != 0) return first_non_ascii_word(s, len, clean);
            clean = i + 32u;
        }
    }
    if (i < len) acc |= copy_or_short(s + i, len - i, dst + i);
    if ((acc & kHighBits) == 0) return len;
    const uint32_t a = first_non_ascii_word(s, len, clean);
    assert(a < len);
    return a;
}

// ---------------------------------------------------------------------------
// toNFKC_Casefold (G2CHK-1393). Stage A is an NfBuf (canonical, no
// composition) whose emitted code points go to cf_stage_b; stage B is an
// NfBuf (canonical, composing) that writes to the sink.
// ---------------------------------------------------------------------------

// Stage B: x is one NFD code point from stage A. Stream-safe step in E terms
// (a removed code point leaves *ss as it is), then E(x) into the buffer.
bool cf_stage_b(NfBuf* BOLT_RESTRICT b, uint32_t* BOLT_RESTRICT ss, uint32_t x) noexcept {
    assert(b != nullptr && ss != nullptr && b->next == nullptr);
    assert(x <= kLastCodePoint && *ss <= kNfStreamSafeRun);
    const NfkcCfRec& r = detail::nfkc_cf_rec(x);
    const bool mapped = (r.flags & detail::kNfkcCfMapped) != 0;
    if ((r.flags & detail::kNfkcCfAllNs) != 0) {
        const uint32_t lead = detail::nfkc_cf_lead_ns(r);
        if (*ss + lead > kNfStreamSafeRun) {
            *ss = 0;
            if (!buf_push(b, kCgj)) return false;
        }
        *ss += lead;
    } else if (!mapped || r.len != 0) {
        *ss = detail::nfkc_cf_trail_ns(r);
    }
    if (!mapped) return buf_push(b, x);
    assert(r.len <= kNfDecompCp && uint32_t(r.off) + r.len <= kNfkcCfPoolSize);
    for (uint32_t i = 0; i < r.len; ++i) {   // bounded: len <= kLongestNfkcCfCp
        if (!buf_push(b, kNfkcCfPool[r.off + i])) return false;
    }
    return true;
}

struct CfPipe {
    NfBuf    a;      // stage A: NFD
    NfBuf    b;      // stage B: E, canonical order, composition
    uint32_t ss_a;   // stage A stream-safe count (NFKD terms)
    uint32_t ss_b;   // stage B stream-safe count (E terms)
};

void cf_init(CfPipe* p, Sink* k) noexcept {
    assert(p != nullptr && k != nullptr);
    p->a.n = 0;
    p->a.compat = 0;
    p->a.compose = 0;
    p->a.out = k;
    p->a.next = &p->b;
    p->a.next_ss = &p->ss_b;
    p->b.n = 0;
    p->b.compat = 0;
    p->b.compose = 1;
    p->b.out = k;
    p->b.next = nullptr;
    p->b.next_ss = nullptr;
    p->ss_a = 0;
    p->ss_b = 0;
    assert(p->a.next == &p->b);
}

// Both stages flushed, in order: nothing after this point interacts with
// anything before it (the caller only does this before a restart point).
BOLT_FORCE_INLINE bool cf_flush(CfPipe* p) noexcept {
    assert(p != nullptr);
    const bool ok = buf_flush(&p->a) && buf_flush(&p->b);
    assert(!ok || (p->a.n == 0 && p->b.n == 0));
    return ok;
}

// One valid code point through stage A.
BOLT_FORCE_INLINE bool cf_feed(CfPipe* p, uint32_t cp) noexcept {
    assert(p != nullptr && cp <= kLastCodePoint);
    assert(p->a.next == &p->b && p->ss_a <= kNfStreamSafeRun);
    if (detail::nf_stream_safe_step(cp, &p->ss_a) && !buf_push(&p->a, kCgj)) return false;
    return buf_feed(&p->a, cp);
}

int64_t cf_run(const char* BOLT_RESTRICT s, uint32_t len, InvalidUtf8 inv, Sink* BOLT_RESTRICT k) noexcept {
    assert(s != nullptr || len == 0);
    assert(k != nullptr);
    CfPipe p;
    cf_init(&p, k);
    uint32_t pos = 0;
    for (uint32_t guard = 0; guard < len && pos < len; ++guard) {   // bounded: each step consumes >= 1 byte
        const uint8_t c0 = static_cast<uint8_t>(s[pos]);
        bool ok;
        if (c0 < 0x80u && (pos + 1u == len || static_cast<uint8_t>(s[pos + 1u]) < 0x80u)) {
            // ASCII followed by ASCII (or the end): a restart point that composes
            // with nothing after it, and NFKC_CF of ASCII is ASCII lowercase
            // (both proved by the generator). Written directly.
            const char lo = static_cast<char>((c0 >= 'A' && c0 <= 'Z') ? c0 + 32u : c0);
            ok = cf_flush(&p) && sink_put(k, &lo, 1);
            p.ss_a = 0;
            p.ss_b = 0;
            ++pos;
        } else {
            const Decoded d = utf8_decode(s, len, pos);
            assert(d.len >= 1 && pos + d.len <= len);
            if (!d.ok) {
                if (inv == InvalidUtf8::kReject) return kUnicodeInvalid;
                ok = cf_flush(&p);
                ok = ok && (inv == InvalidUtf8::kCopy ? sink_put(k, s + pos, d.len) : sink_cp(k, kReplacementChar));
                p.ss_a = 0;
                p.ss_b = 0;
            } else {
                ok = cf_feed(&p, d.cp);
            }
            pos += d.len;
        }
        if (!ok) return kUnicodeOverflow;
    }
    assert(pos == len);
    return cf_flush(&p) ? 0 : kUnicodeOverflow;
}

}  // namespace

int64_t nfkc_casefold(const char* BOLT_RESTRICT s, uint32_t len, char* BOLT_RESTRICT dst, uint32_t cap,
                      InvalidUtf8 inv) noexcept {
    assert(s != nullptr || len == 0);
    assert(dst != nullptr || cap == 0);
    const bool measure = dst == nullptr;
    Sink k{dst, nullptr, 0, cap, measure ? SinkMode::kMeasure : SinkMode::kWrite, 0};
    const int64_t rc = cf_run(s, len, inv, &k);
    if (rc < 0) return rc;
    if (k.failed) return kUnicodeOverflow;
    assert(k.n <= nfkc_casefold_bound(len));
    return static_cast<int64_t>(k.n);
}

QcValue nf_quick_check(NormForm f, const char* BOLT_RESTRICT s, uint32_t len) noexcept {
    assert(s != nullptr || len == 0);
    assert(static_cast<uint32_t>(f) <= static_cast<uint32_t>(NormForm::kNFKD));
    if (utf8_is_ascii(s, len)) return QcValue::Yes;
    return qc_scan(f, s, len, 0, 0, false).qc;
}

bool nf_is_normalized(NormForm f, const char* BOLT_RESTRICT s, uint32_t len) noexcept {
    assert(s != nullptr || len == 0);
    assert(static_cast<uint32_t>(f) <= static_cast<uint32_t>(NormForm::kNFKD));
    if (utf8_is_ascii(s, len)) return true;
    const Scan sc = qc_scan(f, s, len, 0, 0, true);
    if (sc.qc == QcValue::Yes) return true;
    // Maybe, or a No that only nf_normalize can confirm for the tail (ordering,
    // stream safety): compare the normalised tail against the input in place.
    Sink k{nullptr, s, sc.restart, len, SinkMode::kCompare, 0};
    const int64_t rc =
        nf_run(f, s, len, sc.restart, sc.ss, sc.stop + 1u, InvalidUtf8::kReject, NfOverlong::kReject, &k);
    return rc == 0 && !k.failed && k.n == len;
}

int64_t nf_normalize(NormForm f, const char* BOLT_RESTRICT s, uint32_t len, char* BOLT_RESTRICT dst,
                     uint32_t cap, InvalidUtf8 inv, NfOverlong ol) noexcept {
    assert(s != nullptr || len == 0);
    assert(dst != nullptr || cap == 0);
    assert(static_cast<uint32_t>(f) <= static_cast<uint32_t>(NormForm::kNFKD));
    const bool measure = dst == nullptr;
    // ASCII prefix already copied to dst (write mode with room for the input).
    uint32_t ascii = 0;
    if (!measure && len <= cap) {
        ascii = copy_ascii_prefix(s, len, dst);
        if (ascii == len) return len;
    } else if (utf8_is_ascii(s, len)) {
        return measure ? static_cast<int64_t>(len) : kUnicodeOverflow;
    }
    // The last ASCII byte before the first non-ASCII one is a restart point
    // (ccc 0, QC Yes, stream-safe count 0 after it); dst[0..start) holds s[0..start).
    const uint32_t start = ascii == 0 ? 0 : ascii - 1u;
    assert(start <= len && (measure || start <= cap));
    Sink k{dst, nullptr, start, cap, measure ? SinkMode::kMeasure : SinkMode::kWrite, 0};
    const Scan sc = qc_scan(f, s, len, start, 0, true);
    const uint32_t prefix = sc.qc == QcValue::Yes ? len : sc.restart;
    assert(prefix >= start);
    if (!sink_put(&k, s + start, prefix - start)) return kUnicodeOverflow;
    if (prefix != len) {
        const int64_t rc = nf_run(f, s, len, sc.restart, sc.ss, sc.stop + 1u, inv, ol, &k);
        if (rc < 0) return rc;
    }
    if (k.failed) return kUnicodeOverflow;
    assert(measure || cap < nf_bound(f, len) || k.n <= cap);
    assert(k.n <= nf_bound(f, len));
    return static_cast<int64_t>(k.n);
}

namespace detail {

int64_t nf_decompose_ordered(bool compat, const uint32_t* BOLT_RESTRICT in, uint32_t n,
                             uint32_t* BOLT_RESTRICT out, uint32_t cap) noexcept {
    assert(in != nullptr || n == 0);
    assert(out != nullptr || cap == 0);
    uint32_t w = 0;
    for (uint32_t i = 0; i < n; ++i) {   // bounded: n
        assert(in[i] <= kLastCodePoint && !(in[i] >= 0xD800u && in[i] <= 0xDFFFu));
        uint32_t tmp[kNfDecompCp];
        uint32_t m = decompose(in[i], compat, tmp);
        if (m == 0) tmp[m++] = in[i];
        if (w + m > cap) return kUnicodeOverflow;
        for (uint32_t j = 0; j < m; ++j) {   // bounded: m <= kNfDecompCp
            const uint32_t c = tmp[j];
            const uint8_t cc = combining_class(c);
            uint32_t at = w;
            if (cc != 0) {   // stable insertion within the trailing non-starter run
                for (; at > 0; --at) {   // bounded: at <= w <= cap
                    const uint8_t pc = combining_class(out[at - 1]);
                    if (pc == 0 || pc <= cc) break;
                    out[at] = out[at - 1];
                }
            }
            out[at] = c;
            ++w;
        }
    }
    assert(w <= cap);
    return static_cast<int64_t>(w);
}

}  // namespace detail

}  // namespace bolt::unicode
