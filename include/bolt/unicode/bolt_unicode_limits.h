// bolt_unicode_limits.h — every capacity of the bolt::unicode epic (G2CHK-1358).
//
// Written once by G2CHK-1350; contract docs/research/unicode-core-contract.md §3. Each
// data-derived value is proven by tools/gen_unicode.py against the pinned UCD
// and repeated as a named static_assert in bolt_unicode_data.h. If the data
// needs more, the generator fails and the cap is raised here in the same commit.

#pragma once

#include <cstdint>

namespace bolt::unicode {

inline constexpr uint32_t kCaseFullCp          = 3;     // max code points in a full case mapping / full fold
inline constexpr uint32_t kCaseExpansion       = 3;     // max output bytes per input byte for any case op (generator proves)
inline constexpr uint32_t kNfDecompCp          = 18;    // max full (compat) decomposition length (U+FDFA)
inline constexpr uint32_t kNfStreamSafeRun     = 30;    // UAX #15 §13 non-starter limit
inline constexpr uint32_t kNfReorderCp         = 64;    // canonical-ordering buffer (proof in contract §7)
inline constexpr uint32_t kNfExpansionCanon    = 3;     // UTF-8 byte expansion NFC/NFD (UAX #15 §9; generator proves)
inline constexpr uint32_t kNfExpansionCompat   = 11;    // UTF-8 byte expansion NFKC/NFKD (generator proves)
inline constexpr uint32_t kNfkcCfExpansion     = 11;    // UTF-8 byte expansion of nfkc_casefold before the CGJ allowance (generator proves)
inline constexpr uint32_t kCaselessSegCp       = 256;   // per-side segment buffer for caseless_equal_nf (§8)
inline constexpr uint32_t kScriptExtCap        = 32;    // max scripts in one Script_Extensions set
inline constexpr uint32_t kSegStateBytes       = 64;    // static_assert(sizeof(SegmentState) <= this)
inline constexpr uint32_t kTokenizeChunkBytes  = 256;   // bytes per segment_feed call inside the tokenizer
inline constexpr uint32_t kTokenMaxBytesCap    = 1024;  // upper bound on TokenizerOptions::max_token_bytes
inline constexpr uint32_t kTokenSrcFactor      = 4;     // source prefix examined = factor * max_token_bytes
inline constexpr uint32_t kTokenStackScratchBytes = 16384; // cursor + scratch budget for stack-only consumers (§10)
inline constexpr uint32_t kTokenCfUnitBytes    = 64;    // word rule 2: source bytes per NFKC_CF unit before a forced cut (G2CHK-1393)
inline constexpr uint32_t kTokenCfWindowUnits  = 128;   // word rule 2: NFKC_CF units per tokenizer window (G2CHK-1393)

}  // namespace bolt::unicode
