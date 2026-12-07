// bolt_unicode_segment.cpp — UAX #29 rev 45 segmentation (G2CHK-1359; contract §6).
//
// One code point at a time: each step decides the boundary in front of the
// current code point from the state left by the previous ones, then updates
// the state. Lookahead rules (WB6, WB7b, WB12, SB8) hold the candidate in
// st->pending and the next deciding code point resolves it. Chunking only
// changes where a UTF-8 sequence is split, never the code points the steps
// see, so the output is chunk-split invariant by construction.
//
// RULES: no exceptions, no heap, all fns noexcept, bounded loops.

#include "bolt/unicode/bolt_unicode_segment.h"

#include <cassert>
#include <cstdint>
#include <type_traits>

#include "bolt/unicode/bolt_unicode_props.h"
#include "bolt/unicode/bolt_unicode_utf8.h"

namespace bolt::unicode {
namespace {

// ---- class sets -------------------------------------------------------------

constexpr uint8_t kNoClass = 0xFF;   // "no code point" (prev2 at sot)

constexpr uint32_t gb(GraphemeBreak g) noexcept { return 1u << static_cast<uint32_t>(g); }
constexpr uint32_t sb(SentenceBreak s) noexcept { return 1u << static_cast<uint32_t>(s); }
constexpr uint8_t  wv(WordBreak w) noexcept { return static_cast<uint8_t>(w); }
constexpr uint8_t  gv(GraphemeBreak g) noexcept { return static_cast<uint8_t>(g); }
constexpr uint8_t  sv(SentenceBreak s) noexcept { return static_cast<uint8_t>(s); }

// Membership; kNoClass (0xFF) is never a member of any set.
BOLT_FORCE_INLINE bool in(uint8_t c, uint32_t set) noexcept { return c < 32 && ((set >> c) & 1u) != 0; }

constexpr uint32_t kGbControls = gb(GraphemeBreak::Control) | gb(GraphemeBreak::CR) | gb(GraphemeBreak::LF);
constexpr uint32_t kGbAfterL = gb(GraphemeBreak::L) | gb(GraphemeBreak::V) | gb(GraphemeBreak::LV) |
                               gb(GraphemeBreak::LVT);

constexpr uint32_t kWbNewlines = wb_bit(WordBreak::Newline) | wb_bit(WordBreak::CR) | wb_bit(WordBreak::LF);
constexpr uint32_t kWbIgnorable = wb_bit(WordBreak::Extend) | wb_bit(WordBreak::Format) | wb_bit(WordBreak::ZWJ);
constexpr uint32_t kWbAHLetter = wb_bit(WordBreak::ALetter) | wb_bit(WordBreak::Hebrew_Letter);
constexpr uint32_t kWbMidNumLetQ = wb_bit(WordBreak::MidNumLet) | wb_bit(WordBreak::Single_Quote);
constexpr uint32_t kWbMidLetterQ = wb_bit(WordBreak::MidLetter) | kWbMidNumLetQ;
constexpr uint32_t kWbMidNumQ = wb_bit(WordBreak::MidNum) | kWbMidNumLetQ;
constexpr uint32_t kWbBeforeENL = kWbAHLetter | wb_bit(WordBreak::Numeric) | wb_bit(WordBreak::Katakana) |
                                  wb_bit(WordBreak::ExtendNumLet);
constexpr uint32_t kWbAfterENL = kWbAHLetter | wb_bit(WordBreak::Numeric) | wb_bit(WordBreak::Katakana);

constexpr uint32_t kSbParaSep = sb(SentenceBreak::Sep) | sb(SentenceBreak::CR) | sb(SentenceBreak::LF);
constexpr uint32_t kSbSATerm = sb(SentenceBreak::STerm) | sb(SentenceBreak::ATerm);
constexpr uint32_t kSbIgnorable = sb(SentenceBreak::Extend) | sb(SentenceBreak::Format);
constexpr uint32_t kSbUpperLower = sb(SentenceBreak::Upper) | sb(SentenceBreak::Lower);
// SB8: the classes that end the ( ¬(OLetter | Upper | Lower | ParaSep | SATerm) )* scan.
constexpr uint32_t kSbScanStop = sb(SentenceBreak::OLetter) | kSbUpperLower | kSbParaSep | kSbSATerm;

// Pending-candidate kinds (SegmentState::pend).
constexpr uint8_t kPendNone = 0;
constexpr uint8_t kPendWbAHLetter = 1;   // WB6/7: AHLetter (MidLetter | MidNumLetQ) ? AHLetter
constexpr uint8_t kPendWbHebrew = 2;     // WB7b/7c: Hebrew_Letter Double_Quote ? Hebrew_Letter
constexpr uint8_t kPendWbNumeric = 3;    // WB11/12: Numeric (MidNum | MidNumLetQ) ? Numeric
constexpr uint8_t kPendSb8 = 4;          // SB8: ATerm Close* Sp* ? (...)* Lower

// Sentence phases (SegmentState::aux0 for kSentence).
constexpr uint8_t kSbNone = 0;    // not after a terminator
constexpr uint8_t kSbTerm = 1;    // SATerm
constexpr uint8_t kSbClose = 2;   // SATerm Close+
constexpr uint8_t kSbSp = 3;      // SATerm Close* Sp+
constexpr uint8_t kSbScan = 4;    // SB8 scan after a candidate (pend == kPendSb8)

// Decision for the position in front of the current code point.
constexpr uint8_t kNoBreak = 0;
constexpr uint8_t kBreak = 1;
constexpr uint8_t kDefer = 2;     // candidate held in st->pending

// ---- output -----------------------------------------------------------------

// Sink<CountOnly> counts boundaries without storing them (grapheme_count).
struct CountOnly {};

template <class T>
struct Sink {
    T*       out;
    uint32_t cap;
    uint32_t n;
    uint64_t last;   // last offset put (debug ordering check; also used by CountOnly)
};

// Callers size out by the proven bound (asserted); release never writes past cap.
template <class T>
BOLT_FORCE_INLINE void sink_put(Sink<T>* BOLT_RESTRICT k, uint64_t off) noexcept {
    assert(k->n < k->cap);
    assert(k->n == 0 || k->last < off);
    k->last = off;
    if constexpr (std::is_same_v<T, CountOnly>) {
        ++k->n;
    } else {
        if (k->n < k->cap) k->out[k->n++] = static_cast<T>(off);
    }
}

template <class T>
BOLT_FORCE_INLINE void emit_pending(SegmentState* BOLT_RESTRICT st, Sink<T>* BOLT_RESTRICT k) noexcept {
    assert(st->pend != kPendNone);
    assert(st->pending > 0);   // offset 0 (sot) is never a candidate
    sink_put(k, st->pending);
    st->pend = kPendNone;
}

// ---- grapheme clusters (GB3-GB999) --------------------------------------------

BOLT_FORCE_INLINE bool gb_breaks(const SegmentState* BOLT_RESTRICT st, uint8_t c, uint8_t incb, bool ep) noexcept {
    const uint8_t p = st->raw_prev;
    assert(p < kGraphemeBreakCount && c < kGraphemeBreakCount);
    if (p == gv(GraphemeBreak::CR) && c == gv(GraphemeBreak::LF)) return false;            // GB3
    if (in(p, kGbControls) || in(c, kGbControls)) return true;                             // GB4, GB5
    if (p == gv(GraphemeBreak::L) && in(c, kGbAfterL)) return false;                       // GB6
    if ((p == gv(GraphemeBreak::LV) || p == gv(GraphemeBreak::V)) &&
        (c == gv(GraphemeBreak::V) || c == gv(GraphemeBreak::T))) return false;            // GB7
    if ((p == gv(GraphemeBreak::LVT) || p == gv(GraphemeBreak::T)) && c == gv(GraphemeBreak::T)) return false;  // GB8
    if (c == gv(GraphemeBreak::Extend) || c == gv(GraphemeBreak::ZWJ)) return false;      // GB9
    if (c == gv(GraphemeBreak::SpacingMark)) return false;                                 // GB9a
    if (p == gv(GraphemeBreak::Prepend)) return false;                                     // GB9b
    if (incb == static_cast<uint8_t>(IndicConjunctBreak::Consonant) && st->aux1 == 2) return false;  // GB9c
    if (p == gv(GraphemeBreak::ZWJ) && ep && st->aux0 == 2) return false;                  // GB11
    if (p == gv(GraphemeBreak::Regional_Indicator) && c == p && st->ri_odd) return false;  // GB12, GB13
    return true;                                                                            // GB999
}

BOLT_FORCE_INLINE void gb_update(SegmentState* BOLT_RESTRICT st, uint8_t c, uint8_t incb, bool ep) noexcept {
    // GB11 state: 1 = ExtPict Extend*, 2 = ExtPict Extend* ZWJ.
    if (ep) st->aux0 = 1;
    else if (st->aux0 == 1 && c == gv(GraphemeBreak::Extend)) st->aux0 = 1;
    else if (st->aux0 == 1 && c == gv(GraphemeBreak::ZWJ)) st->aux0 = 2;
    else st->aux0 = 0;
    // GB9c state: 1 = Consonant [Extend Linker]* without a Linker, 2 = with one.
    if (incb == static_cast<uint8_t>(IndicConjunctBreak::Consonant)) st->aux1 = 1;
    else if (st->aux1 != 0 && incb == static_cast<uint8_t>(IndicConjunctBreak::Linker)) st->aux1 = 2;
    else if (st->aux1 != 0 && incb == static_cast<uint8_t>(IndicConjunctBreak::Extend)) { /* keep */ }
    else st->aux1 = 0;
    const bool ri = c == gv(GraphemeBreak::Regional_Indicator);
    st->ri_odd = ri ? static_cast<uint8_t>(st->raw_prev == c ? !st->ri_odd : 1) : 0;
    st->raw_prev = c;
    assert(st->aux0 <= 2 && st->aux1 <= 2);
}

template <class T>
BOLT_FORCE_INLINE void gb_step(SegmentState* BOLT_RESTRICT st, uint32_t cp, uint64_t off,
                               Sink<T>* BOLT_RESTRICT k) noexcept {
    assert(cp <= kLastCodePoint);
    assert(st->kind == static_cast<uint8_t>(BreakKind::kGrapheme) && st->pend == kPendNone);
    const CharProps& pr = props(cp);
    const uint8_t c = pr.gcb_incb & 0x0Fu;
    const uint8_t incb = (pr.gcb_incb >> 4) & 0x03u;
    const bool ep = ((pr.bin >> static_cast<uint32_t>(BinProp::Extended_Pictographic)) & 1u) != 0;
    if (st->started == 0) {
        st->started = 1;   // raw_prev is kNoClass; ri_odd / aux0 / aux1 start from 0
        gb_update(st, c, incb, ep);
        return;
    }
    if (gb_breaks(st, c, incb, ep)) sink_put(k, off);
    gb_update(st, c, incb, ep);
}

// ---- words (WB3-WB999) --------------------------------------------------------

// WB5-WB999 for a non-ignored c with effective predecessors p (prev) and pp (prev2).
BOLT_FORCE_INLINE uint8_t wb_pair(const SegmentState* BOLT_RESTRICT st, uint8_t c, uint8_t* BOLT_RESTRICT pend) noexcept {
    const uint8_t p = st->prev, pp = st->prev2;
    assert(c < kWordBreakCount && p < kWordBreakCount);
    if (in(p, kWbAHLetter) && in(c, kWbAHLetter)) return kNoBreak;                          // WB5
    if (p == wv(WordBreak::Hebrew_Letter) && c == wv(WordBreak::Single_Quote)) return kNoBreak;  // WB6 or WB7a
    if (in(p, kWbAHLetter) && in(c, kWbMidLetterQ)) { *pend = kPendWbAHLetter; return kDefer; }  // WB6
    if (in(pp, kWbAHLetter) && in(p, kWbMidLetterQ) && in(c, kWbAHLetter)) return kNoBreak;      // WB7
    if (p == wv(WordBreak::Hebrew_Letter) && c == wv(WordBreak::Double_Quote)) { *pend = kPendWbHebrew; return kDefer; }  // WB7b
    if (pp == wv(WordBreak::Hebrew_Letter) && p == wv(WordBreak::Double_Quote) &&
        c == wv(WordBreak::Hebrew_Letter)) return kNoBreak;                                  // WB7c
    if (p == wv(WordBreak::Numeric) && c == wv(WordBreak::Numeric)) return kNoBreak;        // WB8
    if (in(p, kWbAHLetter) && c == wv(WordBreak::Numeric)) return kNoBreak;                 // WB9
    if (p == wv(WordBreak::Numeric) && in(c, kWbAHLetter)) return kNoBreak;                 // WB10
    if (pp == wv(WordBreak::Numeric) && in(p, kWbMidNumQ) && c == wv(WordBreak::Numeric)) return kNoBreak;  // WB11
    if (p == wv(WordBreak::Numeric) && in(c, kWbMidNumQ)) { *pend = kPendWbNumeric; return kDefer; }    // WB12
    if (p == wv(WordBreak::Katakana) && c == wv(WordBreak::Katakana)) return kNoBreak;      // WB13
    if (in(p, kWbBeforeENL) && c == wv(WordBreak::ExtendNumLet)) return kNoBreak;           // WB13a
    if (p == wv(WordBreak::ExtendNumLet) && in(c, kWbAfterENL)) return kNoBreak;            // WB13b
    if (p == wv(WordBreak::Regional_Indicator) && c == p && st->ri_odd) return kNoBreak;    // WB15, WB16
    return kBreak;                                                                           // WB999
}

// The next non-ignored code point c decides a held WB6/7b/12 candidate.
template <class T>
BOLT_FORCE_INLINE void wb_resolve(SegmentState* BOLT_RESTRICT st, uint8_t c, Sink<T>* BOLT_RESTRICT k) noexcept {
    assert(st->pend == kPendWbAHLetter || st->pend == kPendWbHebrew || st->pend == kPendWbNumeric);
    assert(in(st->prev, kWbMidLetterQ | kWbMidNumQ | wb_bit(WordBreak::Double_Quote)));
    bool joins;
    if (st->pend == kPendWbAHLetter) joins = in(c, kWbAHLetter);
    else if (st->pend == kPendWbHebrew) joins = c == wv(WordBreak::Hebrew_Letter);
    else joins = c == wv(WordBreak::Numeric);
    if (joins) st->pend = kPendNone;
    else emit_pending(st, k);
}

BOLT_FORCE_INLINE uint8_t wb_class(const SegmentState* BOLT_RESTRICT st, const CharProps& pr) noexcept {
    const uint8_t c = pr.wb;
    assert(c < kWordBreakCount);
    assert((st->wb_as_other & ~kAllowedWbTailorMask) == 0);
    return ((st->wb_as_other >> c) & 1u) != 0 ? wv(WordBreak::Other) : c;
}

BOLT_FORCE_INLINE void wb_advance(SegmentState* BOLT_RESTRICT st, uint8_t c) noexcept {
    assert(c < kWordBreakCount);
    assert(!in(c, kWbIgnorable) || in(st->raw_prev, kWbNewlines) || st->prev == kNoClass);
    const bool ri = c == wv(WordBreak::Regional_Indicator);
    st->ri_odd = ri ? static_cast<uint8_t>(st->prev == c ? !st->ri_odd : 1) : 0;
    st->prev2 = st->prev;
    st->prev = c;
    st->raw_prev = c;
}

template <class T>
BOLT_FORCE_INLINE void wb_step(SegmentState* BOLT_RESTRICT st, uint32_t cp, uint64_t off,
                               Sink<T>* BOLT_RESTRICT k) noexcept {
    assert(cp <= kLastCodePoint);
    assert(st->kind == static_cast<uint8_t>(BreakKind::kWord));
    const CharProps& pr = props(cp);
    const uint8_t c = wb_class(st, pr);
    if (st->started == 0) {
        st->started = 1;
        st->prev = kNoClass;
        st->prev2 = kNoClass;
        wb_advance(st, c);   // WB4 does not apply after sot
        return;
    }
    const uint8_t r = st->raw_prev;
    const bool ep = ((pr.bin >> static_cast<uint32_t>(BinProp::Extended_Pictographic)) & 1u) != 0;
    if (in(c, kWbIgnorable) && !in(r, kWbNewlines)) {   // WB3c or WB4: no break, c is absorbed
        st->raw_prev = c;
        return;
    }
    uint8_t d;
    if (r == wv(WordBreak::CR) && c == wv(WordBreak::LF)) d = kNoBreak;                      // WB3
    else if (in(r, kWbNewlines) || in(c, kWbNewlines)) d = kBreak;                           // WB3a, WB3b
    else if (r == wv(WordBreak::ZWJ) && ep) d = kNoBreak;                                    // WB3c
    else if (r == wv(WordBreak::WSegSpace) && c == wv(WordBreak::WSegSpace)) d = kNoBreak;   // WB3d
    else d = kBreak + 1;                                                                     // WB5..: below
    if (st->pend != kPendNone) wb_resolve(st, c, k);
    if (d > kBreak) {
        uint8_t pend = kPendNone;
        d = wb_pair(st, c, &pend);
        if (d == kDefer) {
            st->pend = pend;
            st->pending = off;
        }
    }
    if (d == kBreak) sink_put(k, off);
    wb_advance(st, c);
}

// ---- sentences (SB3-SB998) ----------------------------------------------------

// The position after SATerm Close* Sp* (phase kSbTerm/kSbClose/kSbSp) in front of c.
// Sets *phase to the phase after c (a terminator c is handled by sb_advance).
BOLT_FORCE_INLINE uint8_t sb_after_term(const SegmentState* BOLT_RESTRICT st, uint8_t c, uint8_t* BOLT_RESTRICT phase) noexcept {
    const uint8_t ph = st->aux0;
    const bool aterm = st->aux1 != 0;
    assert(ph == kSbTerm || ph == kSbClose || ph == kSbSp);
    assert(!in(c, kSbIgnorable));
    *phase = kSbNone;
    if (c == sv(SentenceBreak::Close) && ph != kSbSp) { *phase = kSbClose; return kNoBreak; }  // SB9
    if (c == sv(SentenceBreak::Sp)) { *phase = kSbSp; return kNoBreak; }                     // SB9, SB10
    if (in(c, kSbParaSep)) return kNoBreak;                                                  // SB9, SB10
    if (aterm && ph == kSbTerm && c == sv(SentenceBreak::Numeric)) return kNoBreak;          // SB6
    if (aterm && ph == kSbTerm && c == sv(SentenceBreak::Upper) && st->aux2 != 0) return kNoBreak;  // SB7
    if (aterm && c == sv(SentenceBreak::Lower)) return kNoBreak;                             // SB8
    // SB8a: no break either way, so SContinue never needs the SB8 lookahead.
    if (c == sv(SentenceBreak::SContinue) || in(c, kSbSATerm)) return kNoBreak;              // SB8a
    if (aterm && !in(c, kSbScanStop)) { *phase = kSbScan; return kDefer; }                   // SB8 lookahead
    return kBreak;                                                                            // SB11
}

BOLT_FORCE_INLINE void sb_advance(SegmentState* BOLT_RESTRICT st, uint8_t c, uint8_t phase) noexcept {
    assert(c < kSentenceBreakCount);
    assert(phase <= kSbScan);
    if (in(c, kSbSATerm)) {
        st->aux0 = kSbTerm;
        st->aux1 = c == sv(SentenceBreak::ATerm) ? 1 : 0;
        st->aux2 = in(st->prev, kSbUpperLower) ? 1 : 0;   // SB7 looks at the code point before the ATerm
    } else {
        st->aux0 = phase;
    }
    st->prev2 = st->prev;
    st->prev = c;
    st->raw_prev = c;
}

template <class T>
BOLT_FORCE_INLINE void sb_step(SegmentState* BOLT_RESTRICT st, uint32_t cp, uint64_t off,
                               Sink<T>* BOLT_RESTRICT k) noexcept {
    assert(cp <= kLastCodePoint);
    assert(st->kind == static_cast<uint8_t>(BreakKind::kSentence));
    const uint8_t c = static_cast<uint8_t>(sentence_break(cp));
    if (st->started == 0) {
        st->started = 1;
        st->prev = kNoClass;
        st->prev2 = kNoClass;
        sb_advance(st, c, kSbNone);   // SB5 does not apply after sot
        return;
    }
    const uint8_t r = st->raw_prev;
    if (r == sv(SentenceBreak::CR) && c == sv(SentenceBreak::LF)) { sb_advance(st, c, kSbNone); return; }  // SB3
    if (in(r, kSbParaSep)) {                                                                 // SB4
        assert(st->pend == kPendNone);
        sink_put(k, off);
        sb_advance(st, c, kSbNone);
        return;
    }
    if (in(c, kSbIgnorable)) { st->raw_prev = c; return; }                                   // SB5
    uint8_t phase = kSbNone, d = kNoBreak;
    if (st->aux0 == kSbScan) {
        assert(st->pend == kPendSb8);
        if (c == sv(SentenceBreak::Lower)) st->pend = kPendNone;                             // SB8 holds
        else if (in(c, kSbScanStop)) emit_pending(st, k);                                     // SB11
        else phase = kSbScan;
    } else if (st->aux0 != kSbNone) {
        d = sb_after_term(st, c, &phase);
    }
    if (d == kDefer) {
        st->pend = kPendSb8;
        st->pending = off;
    } else if (d == kBreak) {
        sink_put(k, off);
    }
    sb_advance(st, c, phase);                                                                 // else SB998
}

// ---- driver -------------------------------------------------------------------

template <class T, uint8_t K>
BOLT_FORCE_INLINE void step(SegmentState* BOLT_RESTRICT st, uint32_t cp, uint64_t off, Sink<T>* BOLT_RESTRICT k) noexcept {
    if constexpr (K == static_cast<uint8_t>(BreakKind::kGrapheme)) gb_step(st, cp, off, k);
    else if constexpr (K == static_cast<uint8_t>(BreakKind::kWord)) wb_step(st, cp, off, k);
    else sb_step(st, cp, off, k);
}

BOLT_FORCE_INLINE bool utf8_lead(uint8_t b) noexcept { return b >= 0xC2u && b <= 0xF4u; }

// ---- ASCII runs ---------------------------------------------------------------
//
// feed_impl steps the first ASCII byte of a run through the full rule chain
// (it sees whatever came before), then hands the rest of the run here. Each
// helper only takes bytes whose decision is fixed given that state, and leaves
// the state exactly as per-byte steps would: the run is a shortcut, never a
// different rule. The byte sets below are UCD facts for 16.0.0, checked over
// all 128 ASCII code points by UnicodeSegment.AsciiRunClassAssumptions; the
// debug asserts recheck each byte taken.
//
// Grapheme (GCB of ASCII is CR, LF, Control or Other; no ASCII is Extend, ZWJ,
// SpacingMark, Prepend, RI, Hangul, ExtPict or InCB): after an ASCII code
// point every following ASCII byte breaks (GB4/5/999) except LF after CR (GB3).
// Word: [A-Za-z0-9_] are ALetter, Numeric, ExtendNumLet and ' ' is WSegSpace.
// With no pending candidate and the previous code point in one of those
// classes, a word byte after a word byte never breaks or defers (WB5,
// WB8-WB10, WB13a/b), a space after a space never breaks (WB3d), and a change
// between the two always breaks (WB999). A tailoring cannot remap these classes.
// Sentence: outside a terminator sequence (phase kSbNone, nothing pending,
// previous not ParaSep) every ASCII byte except CR, LF, '.', '!', '?' is
// SB998 with no state change beyond prev2/prev/raw_prev.

BOLT_FORCE_INLINE bool ascii_word_byte(uint8_t b) noexcept {
    return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_';
}

BOLT_FORCE_INLINE bool ascii_sentence_plain(uint8_t b) noexcept {
    return b < 0x80u && b != '\r' && b != '\n' && b != '.' && b != '!' && b != '?';
}

constexpr uint32_t kWbRunPrev = kWbAHLetter | wb_bit(WordBreak::Numeric) | wb_bit(WordBreak::ExtendNumLet);
constexpr uint32_t kWbSpace = wb_bit(WordBreak::WSegSpace);

// u[i - 1] is ASCII and was just stepped; returns the end of the run taken.
template <class T, uint8_t K>
BOLT_FORCE_INLINE uint32_t ascii_run(SegmentState* BOLT_RESTRICT st, const uint8_t* BOLT_RESTRICT u, uint32_t n,
                                     uint32_t i, Sink<T>* BOLT_RESTRICT k) noexcept {
    assert(i >= 1 && i <= n && u[i - 1] < 0x80u);
    assert(st->started != 0);
    uint32_t j = i;
    if constexpr (K == static_cast<uint8_t>(BreakKind::kGrapheme)) {
        assert(st->aux0 == 0 && st->aux1 == 0 && st->ri_odd == 0);
        while (j < n && u[j] < 0x80u) {   // bounded: j advances by 1, j <= n
            if (!(u[j - 1] == '\r' && u[j] == '\n')) sink_put(k, st->base + j);
            ++j;
        }
        if (j > i) st->raw_prev = static_cast<uint8_t>(props(u[j - 1]).gcb_incb & 0x0Fu);
    } else if constexpr (K == static_cast<uint8_t>(BreakKind::kWord)) {
        if (st->pend != kPendNone || !in(st->prev, kWbRunPrev | kWbSpace) || st->raw_prev != st->prev) return i;
        bool space = st->prev == wv(WordBreak::WSegSpace);
        while (j < n) {   // bounded: j advances by 1, j <= n
            const bool sp = u[j] == ' ';
            if (!sp && !ascii_word_byte(u[j])) break;
            if (sp != space) sink_put(k, st->base + j);   // WB999 between word and space; WB3d / WB5.. inside
            space = sp;
            ++j;
        }
        if (j > i) {
            const uint8_t last = wb_class(st, props(u[j - 1]));
            st->prev2 = j - i >= 2 ? wb_class(st, props(u[j - 2])) : st->prev;
            st->prev = last;
            st->raw_prev = last;
            st->ri_odd = 0;
            assert(in(last, kWbRunPrev | kWbSpace) && in(st->prev2, kWbRunPrev | kWbSpace));
        }
    } else {
        if (st->aux0 != kSbNone || st->pend != kPendNone || in(st->raw_prev, kSbParaSep)) return i;
        while (j < n && ascii_sentence_plain(u[j])) ++j;   // bounded: j advances by 1, j <= n
        if (j > i) {
            const uint8_t last = static_cast<uint8_t>(sentence_break(u[j - 1]));
            st->prev2 = j - i >= 2 ? static_cast<uint8_t>(sentence_break(u[j - 2])) : st->prev;
            st->prev = last;
            st->raw_prev = last;
            assert(!in(last, kSbParaSep | kSbSATerm | kSbIgnorable));
        }
    }
    assert(j >= i && j <= n);
    return j;
}

// Completes the carried prefix with the head of chunk. Returns the chunk bytes
// consumed; when the prefix is still incomplete it absorbs the whole chunk.
template <class T, uint8_t K>
uint32_t feed_carry(SegmentState* BOLT_RESTRICT st, const char* BOLT_RESTRICT chunk, uint32_t n,
                    Sink<T>* BOLT_RESTRICT k) noexcept {
    const uint32_t m = st->carry_len;
    assert(m >= 1 && m <= 3);
    assert(utf8_lead(st->carry[0]));
    char tmp[4];
    for (uint32_t i = 0; i < m; ++i) tmp[i] = static_cast<char>(st->carry[i]);   // bounded: m <= 3
    const uint32_t take = n < 4 - m ? n : 4 - m;
    for (uint32_t i = 0; i < take; ++i) tmp[m + i] = chunk[i];                    // bounded: take <= 3
    const Decoded d = utf8_decode(tmp, m + take, 0);
    if (d.ok == 0 && d.len == m + take) {   // still a valid, incomplete prefix
        assert(take == n && m + take <= 3);
        for (uint32_t i = 0; i < take; ++i) st->carry[m + i] = static_cast<uint8_t>(chunk[i]);  // bounded: take <= 2
        st->carry_len = static_cast<uint8_t>(m + take);
        return n;
    }
    assert(d.len >= m);
    st->carry_len = 0;
    step<T, K>(st, d.cp, st->base - m, k);
    return d.len - m;
}

template <class T, uint8_t K>
void feed_impl(SegmentState* BOLT_RESTRICT st, const char* BOLT_RESTRICT chunk, uint32_t n,
               Sink<T>* BOLT_RESTRICT k) noexcept {
    assert(chunk != nullptr || n == 0);
    assert(st->kind == K);
    uint32_t i = 0;
    if (st->carry_len != 0 && n != 0) i = feed_carry<T, K>(st, chunk, n, k);
    const uint8_t* u = reinterpret_cast<const uint8_t*>(chunk);
    while (i < n) {   // bounded: i advances by >= 1 per iteration, i <= n
        if (u[i] < 0x80u) {
            step<T, K>(st, u[i], st->base + i, k);
            i = ascii_run<T, K>(st, u, n, i + 1, k);
            continue;
        }
        const Decoded d = utf8_decode(chunk, n, i);
        if (d.ok == 0 && d.len == n - i && utf8_lead(u[i])) {   // incomplete at the chunk end: carry
            assert(n - i <= 3);
            for (uint32_t j = 0; j < n - i; ++j) st->carry[j] = u[i + j];   // bounded: <= 3
            st->carry_len = static_cast<uint8_t>(n - i);
            break;
        }
        step<T, K>(st, d.cp, st->base + i, k);
        i += d.len;
    }
    st->base += n;
}

template <class T, uint8_t K>
void finish_impl(SegmentState* BOLT_RESTRICT st, Sink<T>* BOLT_RESTRICT k) noexcept {
    assert(st->kind == K);
    assert(st->carry_len <= 3);
    if (st->carry_len != 0) {   // a truncated sequence at eot is one maximal subpart: U+FFFD
        const uint32_t m = st->carry_len;
        st->carry_len = 0;
        step<T, K>(st, kReplacementChar, st->base - m, k);
    }
    if (st->pend != kPendNone) emit_pending(st, k);   // WB6/7b/12 and SB8 fail at eot
    if (st->base > 0) sink_put(k, st->base);
}

template <class T>
void feed_dispatch(SegmentState* BOLT_RESTRICT st, const char* BOLT_RESTRICT s, uint32_t n,
                   Sink<T>* BOLT_RESTRICT k) noexcept {
    switch (static_cast<BreakKind>(st->kind)) {
        case BreakKind::kGrapheme: feed_impl<T, 0>(st, s, n, k); break;
        case BreakKind::kWord: feed_impl<T, 1>(st, s, n, k); break;
        default: feed_impl<T, 2>(st, s, n, k); break;
    }
}

template <class T>
void finish_dispatch(SegmentState* BOLT_RESTRICT st, Sink<T>* BOLT_RESTRICT k) noexcept {
    switch (static_cast<BreakKind>(st->kind)) {
        case BreakKind::kGrapheme: finish_impl<T, 0>(st, k); break;
        case BreakKind::kWord: finish_impl<T, 1>(st, k); break;
        default: finish_impl<T, 2>(st, k); break;
    }
}

static_assert(static_cast<uint8_t>(BreakKind::kGrapheme) == 0 && static_cast<uint8_t>(BreakKind::kWord) == 1 &&
                  static_cast<uint8_t>(BreakKind::kSentence) == 2,
              "feed_dispatch template arguments");

}  // namespace

// ---- public API ---------------------------------------------------------------

void segment_init(SegmentState* st, BreakKind k, const WordTailoring* t) noexcept {
    assert(st != nullptr);
    assert(static_cast<uint8_t>(k) <= static_cast<uint8_t>(BreakKind::kSentence));
    assert(t == nullptr || k == BreakKind::kWord);
    assert(t == nullptr || (t->wb_as_other & ~kAllowedWbTailorMask) == 0);
    *st = SegmentState{};
    st->kind = static_cast<uint8_t>(k) <= static_cast<uint8_t>(BreakKind::kSentence)
                   ? static_cast<uint8_t>(k) : static_cast<uint8_t>(BreakKind::kGrapheme);
    st->raw_prev = kNoClass;
    st->prev = kNoClass;
    st->prev2 = kNoClass;
    const bool valid = t != nullptr && k == BreakKind::kWord && (t->wb_as_other & ~kAllowedWbTailorMask) == 0;
    st->tailoring = valid ? t : nullptr;           // release: an invalid tailoring is ignored
    st->wb_as_other = valid ? t->wb_as_other : 0;
}

uint32_t segment_feed_bound(uint32_t n) noexcept {
    assert(n <= UINT32_MAX - 2);
    return n + 2;   // pending + carried code point + one per code point starting in the chunk
}

uint32_t segment_finish_bound() noexcept { return 3; }   // pending + carried code point + eot

uint32_t segment_feed(SegmentState* BOLT_RESTRICT st, const char* BOLT_RESTRICT chunk, uint32_t n,
                      uint64_t* BOLT_RESTRICT out, uint32_t out_cap) noexcept {
    assert(st != nullptr && (out != nullptr || out_cap == 0));
    assert(out_cap >= segment_feed_bound(n));
    Sink<uint64_t> k{out, out_cap, 0, 0};
    feed_dispatch(st, chunk, n, &k);
    return k.n;
}

uint32_t segment_finish(SegmentState* BOLT_RESTRICT st, uint64_t* BOLT_RESTRICT out, uint32_t out_cap) noexcept {
    assert(st != nullptr && (out != nullptr || out_cap == 0));
    assert(out_cap >= segment_finish_bound());
    Sink<uint64_t> k{out, out_cap, 0, 0};
    finish_dispatch(st, &k);
    return k.n;
}

uint32_t segment_boundaries(BreakKind kind, const WordTailoring* t, const char* BOLT_RESTRICT s, uint32_t len,
                            uint32_t* BOLT_RESTRICT out, uint32_t out_cap) noexcept {
    assert(s != nullptr || len == 0);
    assert(out != nullptr && out_cap >= len + 1);
    SegmentState st;
    segment_init(&st, kind, t);
    Sink<uint32_t> k{out, out_cap, 0, 0};
    feed_dispatch(&st, s, len, &k);
    finish_dispatch(&st, &k);
    assert(k.n <= len);
    return k.n;
}

uint32_t grapheme_next(const char* BOLT_RESTRICT s, uint32_t len, uint32_t pos) noexcept {
    assert(s != nullptr || len == 0);
    assert(pos <= len);
    if (pos >= len) return len;
    SegmentState st;
    segment_init(&st, BreakKind::kGrapheme, nullptr);
    uint64_t b = 0;
    Sink<uint64_t> k{&b, 1, 0, 0};
    uint32_t i = pos;
    while (i < len) {   // bounded: i advances by >= 1 per iteration, i <= len
        const Decoded d = utf8_decode(s, len, i);
        gb_step(&st, d.cp, i, &k);
        if (k.n != 0) return static_cast<uint32_t>(b);
        i += d.len;
    }
    return len;
}

// One streaming pass with a counting sink: the boundaries excluding 0 and
// including len are exactly the clusters. All-ASCII input breaks everywhere
// except inside CR LF (GB3-GB5, GB999).
uint32_t grapheme_count(const char* BOLT_RESTRICT s, uint32_t len) noexcept {
    assert(s != nullptr || len == 0);
    if (len == 0) return 0;
    if (utf8_is_ascii(s, len)) {
        uint32_t crlf = 0;
        for (uint32_t i = 1; i < len; ++i) crlf += (s[i - 1] == '\r' && s[i] == '\n') ? 1u : 0u;   // bounded: len
        assert(crlf <= len / 2);
        return len - crlf;
    }
    SegmentState st;
    segment_init(&st, BreakKind::kGrapheme, nullptr);
    Sink<CountOnly> k{nullptr, UINT32_MAX, 0, 0};
    feed_impl<CountOnly, 0>(&st, s, len, &k);
    finish_impl<CountOnly, 0>(&st, &k);
    assert(k.n >= 1 && k.n <= len);
    return k.n;
}

}  // namespace bolt::unicode
