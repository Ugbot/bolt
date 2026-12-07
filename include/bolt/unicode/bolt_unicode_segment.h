// bolt_unicode_segment.h — UAX #29 (rev 45, Unicode 16.0.0) grapheme, word and
// sentence segmentation over UTF-8 (G2CHK-1359; contract
// docs/research/unicode-core-contract.md §6).
//
// Streaming: segment_init, then segment_feed any number of chunks, then
// segment_finish. Boundaries are absolute byte offsets from the first byte fed,
// strictly increasing; offset 0 is never emitted and the total length (eot) is
// emitted by segment_finish when it is > 0. The output is identical for every
// partition of the input into chunks, including 1-byte chunks and splits inside
// a UTF-8 sequence (a carry of at most 3 bytes is held in the state).
//
// Late emission: at most ONE candidate boundary is held pending, for WB6/7b/12
// and SB8 lookahead. It may be held for an unbounded number of bytes (WB4 lets
// any run of Extend/Format/ZWJ sit between the candidate and the deciding
// character; SB8 scans any run of non-deciding characters). Later input or
// segment_finish resolves it. Consumers must not assume a boundary is emitted
// within a fixed distance of where it falls.
//
// Invalid UTF-8 (contract §5): every maximal subpart is exactly U+FFFD with all
// its properties (GCB/WB/SB Other), so GB9/WB4/SB5 attach following marks to it:
// "80 CC 81" is one grapheme cluster.
//
// Output capacity (contract §6 as corrected by G2CHK-1359; see its
// Implementation notes): revision 2 gave segment_feed_bound(n) == n + 1 and
// segment_finish out_cap >= 2. Both miss the UTF-8 carry: a pending candidate, the boundary before a carried
// invalid subpart and the boundaries inside the chunk (or eot) can all fall due
// in one call (word: "a." E1 80 | "b" emits 2, 4 and the pending 1 when "b"
// arrives). The proven bounds are n + 2 and 3; segment_feed_bound and
// segment_finish_bound return them. Size buffers with these functions, never
// with literal numbers. The 1351 cursor's
// b[kTokenizeChunkBytes + 2] holds either.
//
// RULES: no exceptions, no heap, all fns noexcept, bounded loops, caller-owned
// output. Layering: includes only bolt/bolt_*.h leaf headers and bolt/unicode/*.

#pragma once

#include <cstdint>

#include "bolt/bolt_port.h"
#include "bolt/unicode/bolt_unicode_data.h"
#include "bolt/unicode/bolt_unicode_limits.h"

namespace bolt::unicode {

enum class BreakKind : uint8_t { kGrapheme, kWord, kSentence };

constexpr uint32_t wb_bit(WordBreak w) noexcept { return 1u << static_cast<uint32_t>(w); }

// The only WordBreak classes a tailoring may remap to Other. Remapping any
// other class would change WB3-WB4 or WB15/16 behaviour.
inline constexpr uint32_t kAllowedWbTailorMask =
    wb_bit(WordBreak::MidLetter) | wb_bit(WordBreak::MidNum) | wb_bit(WordBreak::MidNumLet) |
    wb_bit(WordBreak::Single_Quote) | wb_bit(WordBreak::Double_Quote);

// Data-only tailoring hook for word segmentation; untailored = nullptr.
struct WordTailoring {
    uint32_t version;       // persisted by consumers via their own rule version
    uint32_t wb_as_other;   // subset of kAllowedWbTailorMask: these classes are treated as Other
};

// POD; fields are private by convention (only bolt_unicode_segment.cpp reads them).
struct SegmentState {
    uint64_t base;          // absolute offset of the next byte to be fed
    uint64_t pending;       // absolute offset of the pending candidate (valid when pend != 0)
    const WordTailoring* tailoring;   // as passed to segment_init (nullptr when ignored)
    uint32_t wb_as_other;   // sanitised copy of tailoring->wb_as_other (0 = untailored)
    uint8_t  carry[3];      // incomplete UTF-8 prefix from the previous chunk
    uint8_t  carry_len;     // 0..3
    uint8_t  kind;          // BreakKind
    uint8_t  started;       // 1 once the first code point is seen (sot handled)
    uint8_t  pend;          // pending-candidate kind (0 = none)
    uint8_t  raw_prev;      // class of the previous code point (GCB / WB / SB value)
    uint8_t  prev;          // class of the previous non-ignored code point (WB4 / SB5)
    uint8_t  prev2;         // the non-ignored class before prev
    uint8_t  ri_odd;        // 1 when the run of RI ending at prev has odd length
    uint8_t  aux0;          // GB11 ExtPict state / SB phase
    uint8_t  aux1;          // GB9c InCB state / SB: the terminator was ATerm
    uint8_t  aux2;          // SB7: the code point before the ATerm was Upper or Lower
    uint8_t  pad_[2];
};
static_assert(sizeof(SegmentState) <= kSegStateBytes, "SegmentState exceeds kSegStateBytes");

// Preconditions (asserted in debug; in release an invalid tailoring is ignored
// and the segmenter behaves untailored): t == nullptr unless k == kWord, and
// (t->wb_as_other & ~kAllowedWbTailorMask) == 0.
void segment_init(SegmentState* st, BreakKind k, const WordTailoring* t) noexcept;

// Proven worst case of boundaries one segment_feed of n bytes emits: n + 2.
uint32_t segment_feed_bound(uint32_t n) noexcept;
// Proven worst case of boundaries segment_finish emits: 3.
uint32_t segment_finish_bound() noexcept;

// Feeds n bytes; writes the boundaries now decided to out, returns their count.
// out_cap >= segment_feed_bound(n) (asserted; release never writes past out_cap).
uint32_t segment_feed(SegmentState* BOLT_RESTRICT st, const char* BOLT_RESTRICT chunk, uint32_t n,
                      uint64_t* BOLT_RESTRICT out, uint32_t out_cap) noexcept;

// Ends the input: flushes the carry (as U+FFFD), resolves the pending candidate
// and emits eot (when the total length > 0). out_cap >= segment_finish_bound().
// The state may be re-initialised with segment_init afterwards.
uint32_t segment_finish(SegmentState* BOLT_RESTRICT st, uint64_t* BOLT_RESTRICT out, uint32_t out_cap) noexcept;

// Whole buffer: boundaries of s[0..len) excluding 0, including len (when len > 0).
// out_cap >= len + 1. Returns the count.
uint32_t segment_boundaries(BreakKind k, const WordTailoring* t, const char* BOLT_RESTRICT s, uint32_t len,
                            uint32_t* BOLT_RESTRICT out, uint32_t out_cap) noexcept;

// Grapheme boundaries are context-free at a boundary. pos must be 0 or a
// grapheme boundary, pos < len; returns the next boundary > pos (at most len).
uint32_t grapheme_next(const char* BOLT_RESTRICT s, uint32_t len, uint32_t pos) noexcept;
// Number of extended grapheme clusters in s[0..len).
uint32_t grapheme_count(const char* BOLT_RESTRICT s, uint32_t len) noexcept;

}  // namespace bolt::unicode
