<!-- In-repo copy of the bolt::unicode contract, revision 3 (G2CHK-1358), first committed at
revision 2 by G2CHK-1350 and updated to revision 3 by G2CHK-1362, so the binding design lives
with the code and the engineering KB can ingest it. The working copy the lanes were briefed from
was ~/g2work/unicode/CONTRACT.md; this file is that text below the "Implementation notes"
appendix at the end, which records clarifications made while implementing, with one exception:
the two §6 segment output bounds (segment_feed_bound, segment_finish) were corrected in place by
G2CHK-1359 and the appendix says why. Revision 3 (owner decision 2026-12-06: no runtime
profiles; DuckDB is a test oracle only) changes §1, §1.1, §2, §9, §11, §12 (1362) and §13.
Later revisions replace this file. -->

# bolt::unicode contract (G2CHK-1358, G2CHK-1351), revision 3

Status: binding for G2CHK-1350, 1359, 1360, 1361, 1362, 1363 and 1351. Written 2026-12-06 against bolt `b4fef1e` (Gestalt2 `extern/bolt`); revision 2 the same day, after review. The survey was read-only; nothing in the Gestalt2 checkouts was edited. Appendix A maps each review issue to its resolution.

KB: `kb_ask` ("bolt unicode UCD segmentation normalisation case folding word tokenizer generator pinned tables") returned nothing on Unicode segmentation or normalisation. Related records: G2CHK-344 (done: lower/upper non-ASCII via G2CHK-294, bolt 5f2ed51, DuckDB-generated case tables) and the bolt Decision Log (decided: arena/no-heap rules, https://github.com/Ugbot/bolt/blob/b4fef1e37a512a06c66a12e8441c9a77ac425db3/docs/BOLT_DECISION_LOG.md). BMUX-19 (boggart) is the prior art for pinning.

Owner decision 2026-12-06: no Spark/JDK compatibility profile ("we don't need spark, we have our own ones"). Spark-facing kernels use the core directly.

Owner decision 2026-12-06, revision 3: **no runtime profiles at all.** Gestalt2 never runs Apache Spark or DuckDB: chukonu is the SQL engine, and PySpark only drives chukonu workers through a conversion layer. DuckDB is used only as a test oracle. So bolt ships no DuckDB profile: every kernel uses the UCD 16.0.0 core, and DuckDB 1.5.5 output survives only as checked-in test data for a differential test (§9). Revision 3 changes §1, §1.1, §2, §9, §11, §12 (1362) and §13; nothing else.

---

## 0. Ground rules (all tickets)

- The kernel rules in bolt `CLAUDE.md` apply to every library file below:
  - no exceptions, and everything `noexcept`;
  - no heap, and no `std::string` or `std::vector` in library code;
  - no RTTI and no virtuals;
  - bounded loops, each carrying a `// bounded: ...` comment;
  - at least 2 asserts per hot function;
  - functions of 70 lines or fewer;
  - `BOLT_RESTRICT` on kernel pointer parameters;
  - caller-owned output buffers.
  Tests and the Python generator are exempt from the C++ subset. Test code may use `std::string`, `std::vector` and `std::ifstream`.
- No capacity literal may appear outside a `*limits.h` header. `scripts/limits_lint.py` is a ctest gate. All caps for the epic live in `include/bolt/unicode/bolt_unicode_limits.h` (§3), which G2CHK-1350 writes once. No function-scope stack array may exceed 16 KiB.
- The namespace is `bolt::unicode`. Until G2CHK-1362 deletes the old `bolt::kernels::unicode` (bolt_unicode_class.h), code inside `namespace bolt::kernels` must spell the new one `::bolt::unicode::`.
- **Layering:** nothing under `include/bolt/unicode/` or `src/unicode/` may include a `bolt/kernels/*` header. The core depends only on `bolt::core` (`bolt/bolt_*.h` leaf headers). Kernels may include the core; the core never includes kernels.
- Enum numeric values are **not** an on-disk format. Anything persisted stores names, `kWordRuleVersion` or `kUnicodeTableVersion`.
- Work happens in clones made with `python3 ~/gestalt2/scripts/g2ctl.py clone bolt ~/g2work/unicode/<lane> --branch feat/g2chk-<n>-<slug>`.
  - Heavy builds run as `~/gestalt2/scripts/with-lock build -- cmake --build ...`. Full ctest runs as `with-lock fullctest -- ctest ...`.
  - Commits name the ticket and end with the Co-Authored-By line.
  - Push only the feature branch, with `--force-with-lease` if it must be forced. Never run `g2ctl land` by hand.
- **Pre-push checklist for every ticket:**
  1. A macOS/Clang build and `ctest -L unicode`, plus the affected existing tests.
  2. An ASan/UBSan build dir (§12, 1363) and `ctest -L unicode`.
  3. An MSVC build plus `ctest -L unicode` (Windows is merge-blocking under bolt CLAUDE.md; use the `build-windows` skill/host).
  4. `bolt_limits_lint`.
  If no Windows host is reachable, say so in the ticket. The push still happens, but the lander must not land until the MSVC run is recorded.
- Python: the generator and its tests must run on **Python 3.9** with the stdlib only. 3.9.6 is the PATH `python3` on this machine and in ctest. That rules out `match`, `X | Y` type unions at runtime, `zip(strict=)` and other 3.10+ features. Scripts run as `python3 -I`. UCD files are data and are never executed or imported. The stdlib `unicodedata` module (UCD 13.0 on 3.9) must never be consulted, not even as a cross-check.

## 1. Directory and file layout

```
NOTICE                                            (1350) gains a Unicode section, §1.1
THIRD_PARTY/unicode-LICENSE                      Unicode License V3 (sha256 e7a93b00...3d96), SPDX Unicode-3.0
THIRD_PARTY/unicode/manifest.json                version, specs, licence hash, per-file source URL + sha256
THIRD_PARTY/unicode/16.0.0/                      pinned UCD inputs (byte copies of ~/g2work/ucd/16.0.0/ucd)
  UnicodeData.txt  DerivedCoreProperties.txt  PropList.txt  Scripts.txt  ScriptExtensions.txt
  PropertyValueAliases.txt  EastAsianWidth.txt  DerivedAge.txt
  CaseFolding.txt  SpecialCasing.txt
  CompositionExclusions.txt  DerivedNormalizationProps.txt  NormalizationTest.txt
  auxiliary/GraphemeBreakProperty.txt  auxiliary/GraphemeBreakTest.txt
  auxiliary/WordBreakProperty.txt      auxiliary/WordBreakTest.txt
  auxiliary/SentenceBreakProperty.txt  auxiliary/SentenceBreakTest.txt
  emoji/emoji-data.txt  emoji/emoji-variation-sequences.txt
tools/gen_unicode.py                             generator (python3.9, stdlib only), --check
tools/gen_unicode_duckdb_oracle.py               (1362) manual-only test-oracle dump, needs duckdb==1.5.5; never in a build
tests/oracle/duckdb-1.5.5-case.tsv              (1362) test data only: DuckDB 1.5.5 upper/lower per scalar value
tests/oracle/duckdb-1.5.5-case-expected-diff.tsv (1362) reviewed list of code points where the core differs from DuckDB
tests/gen_unicode_test.py                        generator self-test (unittest)
include/bolt/unicode/
  bolt_unicode.h                 umbrella (1350): includes limits, data, props, utf8, segment, normalize, case.
                                 There are no profiles (§9).
  bolt_unicode_limits.h          (1350) every cap of the epic, §3
  bolt_unicode_data.h            GENERATED (1350): constants, enums, record structs, extern table decls
  bolt_unicode_props.h           (1350) inline property lookups, §4
  bolt_unicode_utf8.h            (1350) decode/encode/ASCII scan + invalid-UTF-8 policy, §5
  bolt_unicode_segment.h         (1359) §6
  bolt_unicode_normalize.h       (1360) §7
  bolt_unicode_case.h            (1361) §8
src/unicode/
  bolt_unicode_data.cpp          GENERATED (1350): table definitions
  bolt_unicode_segment.cpp       (1359)
  bolt_unicode_normalize.cpp     (1360)
  bolt_unicode_case.cpp          (1361)
include/bolt/kernels/bolt_text_tokenize.h       (1351) search tokenizer, §10
```

All 21 UCD files are staged in `~/g2work/unicode/data/THIRD_PARTY` (the in-progress 1350 lane). That set is the contract set. The 7 files boggart pins are byte-identical to boggart's copies, and 1350 records that in its commit message. Nothing else from UCD.zip is checked in. `extracted/*` is not needed, because UnicodeData.txt is the source for gc, ccc, decomposition and simple case mappings.

### 1.1 Licence attribution

Unicode License V3 requires its notice to accompany copies of the Data Files and of derived works.
- **1350** edits `NOTICE`:
  - It replaces the sentence "No third-party source is vendored into this repository." with: "Bolt vendors Unicode Character Database 16.0.0 data files under THIRD_PARTY/unicode and generates tables from them (include/bolt/unicode/bolt_unicode_data.h, src/unicode/bolt_unicode_data.cpp). That data is © Unicode, Inc., licensed under the Unicode License V3 (SPDX: Unicode-3.0); see THIRD_PARTY/unicode-LICENSE. No other third-party source is vendored."
  - It adds a "Unicode (Unicode-3.0)" section that lists the 21 files and the generated outputs and points to `THIRD_PARTY/unicode-LICENSE`.
- **1362** removes any NOTICE wording that says bolt's case tables come from DuckDB. The oracle TSVs under `tests/oracle/` carry a header comment naming DuckDB 1.5.5 (MIT) as the program that produced them; they are test data, not shipped.
- Every generated file carries `SPDX-License-Identifier: Unicode-3.0`.
- `gen_unicode_test.py` asserts that NOTICE mentions `THIRD_PARTY/unicode-LICENSE` and `Unicode-3.0`.

### 1.2 Library target

The tables and the out-of-line algorithms compile into a new static library, following the `bolt_datetime` precedent: cold tables live in one TU, not in every includer. 1350 makes this shared CMake edit once (§11):
```cmake
add_library(bolt_unicode STATIC src/unicode/bolt_unicode_data.cpp src/unicode/bolt_unicode_segment.cpp
            src/unicode/bolt_unicode_normalize.cpp src/unicode/bolt_unicode_case.cpp)
add_library(bolt::unicode ALIAS bolt_unicode)
target_link_libraries(bolt_unicode PUBLIC bolt::core)
target_include_directories(bolt_unicode PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                               $<INSTALL_INTERFACE:include>)     # copy the bolt_datetime block
set_target_properties(bolt_unicode PROPERTIES POSITION_INDEPENDENT_CODE ON)
bolt_apply_hardening(bolt_unicode)
target_link_libraries(bolt_kernels INTERFACE bolt::unicode)   # kernels forward into the core after 1362
target_link_libraries(bolt INTERFACE bolt::unicode)
```
- `bolt_unicode` is appended to `_bolt_exportable` (CMakeLists.txt ~l.1449) next to `bolt_datetime`. Its EXPORT_NAME must come out as `unicode` under the existing ONE VOCABULARY rule.
- 1350 runs an install smoke test before pushing: `cmake --install` into a temp prefix, then a 10-line consumer project doing `find_package(bolt)` + `target_link_libraries(x bolt::bolt)` that calls `bolt::unicode::general_category`. The test configures, builds and runs it.
- Property lookups and ASCII fast paths are `BOLT_FORCE_INLINE` in headers and read `extern const` tables. Whole-string algorithms are declared in headers and defined in the ticket's `.cpp`.

## 2. Generator: tools/gen_unicode.py

- **Usage.** `python3 -I tools/gen_unicode.py` regenerates the outputs. `python3 -I tools/gen_unicode.py --check` verifies and writes nothing. Optional flags: `--data-dir` and `--out-root` (for tests). The generator runs on Python 3.9 (§0).
- **`verify()`** behaves like boggart `genwidth.verify`, with these checks:
  - `manifest["version"] == "16.0.0"`.
  - The file list equals the required set exactly: no omission, no duplicate, no extra.
  - Each `source == "https://www.unicode.org/Public/16.0.0/ucd/" + relpath`.
  - Each sha256 matches.
  - `license_file == "THIRD_PARTY/unicode-LICENSE"` and its sha256 is e7a93b00...d96.
  - The provenance fields `archive_source` (`.../16.0.0/ucd/UCD.zip`) and `archive_sha256` (c86dd81f...4eb2) are recorded but not re-verified, because the zip is not checked in.
  - `specifications` lists UAX #29 rev 45 (tr29-45), UAX #15 rev 56 (tr15-56) and UAX #44 rev 34, with URLs.
- **UCD parsing rules.** The generator and the independent C++ test reader (§12) must both follow these:
  - Every `# @missing: <range>; <value>` line is applied in file order **before** the explicit entries of that file, overwriting earlier `@missing` lines for the ranges they name. This covers GCB/WB/SB Other, InCB None, EAW N (and the `@missing` W ranges), Script Unknown, Script_Extensions `<script>`, the DerivedNormalizationProps QC defaults (Yes) and the Age default.
  - A code point not listed in UnicodeData is gc Cn, ccc 0, with no decomposition and no case mapping.
  - UnicodeData `<..., First>`/`<..., Last>` pairs expand to the whole range.
  - Hangul syllables (AC00..D7A3) get algorithmic decompositions and are never stored.
  - A self-test fails when a file contains an `@missing` line the generator did not apply, and when a First/Last pair is unpaired.
- **Output.** Output is deterministic: no timestamps, sorted, LF endings. Every generated file starts with these lines:
  1. `// GENERATED by tools/gen_unicode.py; do not edit.`
  2. `Unicode 16.0.0`
  3. the SPDX line
  4. the manifest sha256
  5. the table byte count

  Large initializers are emitted one row per line, and no single initializer exceeds 65,535 elements, so the generator splits tables into arrays when it would. No string literal exceeds 16 KiB. Both rules keep MSVC (C2026/C1091) happy.
- **`--check`** verifies the inputs, regenerates every output in memory and byte-compares it with the checked-in file. It exits 1 with a message naming the first failing input or stale output. It runs offline.
- **Self-checks before writing:**
  - Exhaustive reconstruction of every two-stage table over 0..0x10FFFF.
  - All enum values found in the data exist in the generator's fixed enum lists. An unknown value is an error, cross-checked against PropertyValueAliases.
  - Every data-derived bound is asserted against its cap in §3, and the generated header repeats each one as a `static_assert`, by name:
    - `kLongestDecompositionCp <= kNfDecompCp`
    - `kLongestCaseMappingCp <= kCaseFullCp`
    - `kLongestScriptExtensions <= kScriptExtCap`
    - `kLongestLeadingNonStarters + kNfStreamSafeRun + kLongestDecompositionCp + 1 <= kNfReorderCp`
    - `kLongestCaselessStarterCp + kNfStreamSafeRun * kLongestCaselessNonStarterCp <= kCaselessSegCp`
    - the case and NF byte-expansion proofs (`kWorstCaseExpansion <= kCaseExpansion`, and so on).
- **Naming.** No generated or hand-written constant outside a `*limits.h` may match `limits_lint.CAP_NAME`. Use `kLongest*` and `kLast*` names. `gen_unicode_test.py` loads `scripts/limits_lint.py` by path and asserts that every emitted constant name fails `CAP_NAME`.
- **Test loading.** `gen_unicode_test.py` loads the generator with `importlib.util.spec_from_file_location`, as boggart `tests/genwidth_test.py` does, because `-I` keeps the script's directory off `sys.path`.
- **ctest registration** (1350, in `tests/CMakeLists.txt`): PATH `python3`, as `bolt_limits_lint` does, so a missing interpreter fails the test rather than skipping it.
```cmake
add_test(NAME bolt_unicode_gen_check COMMAND python3 -I ${CMAKE_CURRENT_SOURCE_DIR}/../tools/gen_unicode.py --check)
add_test(NAME bolt_unicode_gen_selftest COMMAND python3 -I ${CMAKE_CURRENT_SOURCE_DIR}/../tests/gen_unicode_test.py)
set_tests_properties(bolt_unicode_gen_check bolt_unicode_gen_selftest PROPERTIES LABELS unicode)
```
  On Windows the same commands run, with `python3` resolved from PATH. If the Windows host only has `py`/`python`, 1350 adds a `find_program(BOLT_PYTHON3 NAMES python3 python REQUIRED)` and uses it in both tests. A missing interpreter still fails.
- **Table gaps found later.** Any ticket may make a small additive edit to `gen_unicode.py` and regenerate. Generated files are deterministic, so a merge conflict is resolved by merging origin/main and re-running the generator, never by hand-merging generated text. Bump `kUnicodeTableVersion` when the generated layout or the derivation changes.

## 3. Limits: include/bolt/unicode/bolt_unicode_limits.h (1350 writes all of it)

```cpp
namespace bolt::unicode {
inline constexpr uint32_t kCaseFullCp          = 3;     // max code points in a full case mapping / full fold
inline constexpr uint32_t kCaseExpansion       = 3;     // max output bytes per input byte for any case op (generator proves)
inline constexpr uint32_t kNfDecompCp          = 18;    // max full (compat) decomposition length (U+FDFA)
inline constexpr uint32_t kNfStreamSafeRun     = 30;    // UAX #15 §13 non-starter limit
inline constexpr uint32_t kNfReorderCp         = 64;    // canonical-ordering buffer (proof in §7)
inline constexpr uint32_t kNfExpansionCanon    = 3;     // UTF-8 byte expansion NFC/NFD (UAX #15 §9; generator proves)
inline constexpr uint32_t kNfExpansionCompat   = 11;    // UTF-8 byte expansion NFKC/NFKD (generator proves)
inline constexpr uint32_t kCaselessSegCp       = 256;   // per-side segment buffer for caseless_equal_nf (§8)
inline constexpr uint32_t kScriptExtCap        = 32;    // max scripts in one Script_Extensions set
inline constexpr uint32_t kSegStateBytes       = 64;    // static_assert(sizeof(SegmentState) <= this)
inline constexpr uint32_t kTokenizeChunkBytes  = 256;   // bytes per segment_feed call inside the tokenizer
inline constexpr uint32_t kTokenMaxBytesCap    = 1024;  // upper bound on TokenizerOptions::max_token_bytes
inline constexpr uint32_t kTokenSrcFactor      = 4;     // source prefix examined = factor * max_token_bytes
inline constexpr uint32_t kTokenStackScratchBytes = 16384; // cursor + scratch budget for stack-only consumers (§10)
}
```
If the data needs a bigger value, the generator fails, and the cap is raised here in the same commit.

## 4. Data and lookup (G2CHK-1350)

**Constants (bolt_unicode_data.h, generated):**
```cpp
inline constexpr char     kUnicodeVersion[] = "16.0.0";
inline constexpr uint32_t kUnicodeVersionMajor = 16, kUnicodeVersionMinor = 0, kUnicodeVersionUpdate = 0;
inline constexpr uint32_t kUnicodeTableVersion = 1;          // bump on layout/derivation change
inline constexpr char     kUnicodeManifestSha256[] = "...";
inline constexpr uint32_t kLastCodePoint = 0x10FFFF;          // NOT kMaxCodePoint (limits_lint CAP_NAME)
inline constexpr uint32_t kReplacementChar = 0xFFFD;
inline constexpr uint32_t kNoComposite = 0xFFFFFFFF;
// data-derived maxima (names chosen to avoid CAP_NAME), each static_asserted against §3:
// kLongestDecompositionCp, kLongestCaseMappingCp, kLongestScriptExtensions,
// kLongestLeadingNonStarters (16.0.0: 2, U+0344), kLongestTrailingNonStarters (16.0.0: 3),
// kLongestCaselessStarterCp, kLongestCaselessNonStarterCp
```

**Enums.** All are generated as `enum class X : uint8_t`, in a fixed order kept in the generator:
- `GeneralCategory`: Lu Ll Lt Lm Lo Mn Mc Me Nd Nl No Pc Pd Ps Pe Pi Pf Po Sm Sc Sk So Zs Zl Zp Cc Cf Cs Co Cn. Also `using GcMask = uint32_t`, with `constexpr gc_bit(gc)` and the group masks `kGcL kGcLC kGcM kGcN kGcP kGcS kGcZ kGcC`.
- `Script`: in PropertyValueAliases `sc` order (all scripts in 16.0.0, including Zyyy, Zinh and Zzzz).
- `GraphemeBreak`: Other CR LF Control Extend ZWJ Regional_Indicator Prepend SpacingMark L V T LV LVT (boggart order).
- `IndicConjunctBreak`: None Consonant Extend Linker.
- `WordBreak`: Other CR LF Newline Extend ZWJ Regional_Indicator Format Katakana Hebrew_Letter ALetter Single_Quote Double_Quote MidNumLet MidLetter MidNum Numeric ExtendNumLet WSegSpace.
- `SentenceBreak`: Other CR LF Extend Sep Format Sp Lower Upper OLetter Numeric ATerm SContinue STerm Close.
- `EastAsianWidth`: N A H F Na W.
- `QcValue`: Yes No Maybe.
- `BinProp` (a bit index into a uint64): Alphabetic, Lowercase, Uppercase, Cased, Case_Ignorable, Default_Ignorable_Code_Point, White_Space, Math, Hex_Digit, ASCII_Hex_Digit, Dash, Quotation_Mark, Terminal_Punctuation, Sentence_Terminal, Diacritic, Extender, Ideographic, Noncharacter_Code_Point, ID_Start, ID_Continue, XID_Start, XID_Continue, Changes_When_Lowercased, Changes_When_Uppercased, Changes_When_Titlecased, Changes_When_Casefolded, Changes_When_Casemapped, Full_Composition_Exclusion, Extended_Pictographic, Emoji, Emoji_Presentation, Emoji_Modifier, Emoji_Modifier_Base, Emoji_Component, Regional_Indicator, Emoji_Variation_Base (from emoji-variation-sequences). 1350 may append to this list but must not reorder it.

**Tables.** All of them cover 17 planes, are `extern const` and are defined in `src/unicode/bolt_unicode_data.cpp`.
- **Main properties.** A two-stage table with 256-cp blocks:
  - `uint16_t kPropStage1[0x1100]`;
  - `uint16_t kPropStage2[N][256]`, with deduplicated blocks;
  - `CharProps kPropRecords[M]`, with deduplicated records. The generator asserts M ≤ 65535.

  Lookup is `kPropRecords[kPropStage2[kPropStage1[cp >> 8]][cp & 0xFF]]`. `CharProps` is 16 bytes and its packing belongs to 1350. It holds:
  - gc, script, ccc, gcb+InCB, wb, sb, eaw;
  - the decimal digit value (4 bits, 0xF = none);
  - NFC/NFD/NFKC/NFKD QC;
  - the NFKD leading and trailing non-starter counts (2 bits each; the generator asserts ≤ 3);
  - a `caseless_boundary` bit (§8);
  - `uint64_t bin`.
- **Case.** A second two-stage table gives a uint16 index into `CaseRec { int32_t d_upper, d_lower, d_title, d_fold_simple; uint16_t full_upper, full_lower, full_title, full_fold; }`.
  - The deltas come from UnicodeData and CaseFolding C+S.
  - `full_*` are offsets into `uint32_t kCasePool[]`, which holds (len, cps...). An offset of 0 means the same as simple.
  - SpecialCasing contributes **unconditional** entries only. The language-conditional entries (lt, tr, az) are excluded. Final_Sigma is handled in code (1361).
  - Turkic folding (status T) is a 2-entry `kFoldTurkic` table.
- **Decomposition.** A third two-stage table gives an index into `DecompRec { uint16_t canon_off; uint8_t canon_len; uint16_t compat_off; uint8_t compat_len; }` over `uint32_t kDecompPool[]`. These are **fully recursive** decompositions, precomputed by the generator. Hangul syllables are not stored, because they are algorithmic.
- **Composition.** `uint64_t kCompKeys[]` (key = first<<21 | second, sorted) with a parallel `uint32_t kCompValues[]`, holding primary composites only (Full_Composition_Exclusion removed). Hangul is composed in code.
- **Script_Extensions.** A sorted `ScxRange { uint32_t lo, hi; uint16_t off; uint8_t len; }` over `uint8_t kScxPool[]`. A code point without an entry falls back to `{script(cp)}`.

**Accessors (bolt_unicode_props.h).** All of them are `BOLT_FORCE_INLINE ... noexcept`. The precondition `cp <= kLastCodePoint` is asserted. A release build clamps out-of-range input to the Cn record.
```cpp
const CharProps&   props(uint32_t cp);
GeneralCategory    general_category(uint32_t cp);
bool               gc_in(uint32_t cp, GcMask m);
Script             script(uint32_t cp);
uint32_t           script_extensions(uint32_t cp, Script* out, uint32_t cap);   // returns count; cap >= kScriptExtCap
uint8_t            combining_class(uint32_t cp);
GraphemeBreak      grapheme_break(uint32_t cp);
IndicConjunctBreak indic_conjunct_break(uint32_t cp);
WordBreak          word_break(uint32_t cp);
SentenceBreak      sentence_break(uint32_t cp);
EastAsianWidth     east_asian_width(uint32_t cp);
bool               has(uint32_t cp, BinProp p);
QcValue            nfc_qc(uint32_t cp), nfd_qc(uint32_t cp), nfkc_qc(uint32_t cp), nfkd_qc(uint32_t cp);
uint32_t           nfkd_leading_nonstarters(uint32_t cp), nfkd_trailing_nonstarters(uint32_t cp);
int32_t            decimal_digit_value(uint32_t cp);           // UnicodeData field 6, -1 if none (replaces numfmt kDigit)
uint32_t           simple_upper(uint32_t cp), simple_lower(uint32_t cp), simple_title(uint32_t cp), simple_fold(uint32_t cp);
uint32_t           full_upper(uint32_t cp, uint32_t out[kCaseFullCp]);   // unconditional only; returns count >= 1
uint32_t           full_lower(uint32_t cp, uint32_t out[kCaseFullCp]);   // U+03A3 -> U+03C3 here; Final_Sigma is 1361's
uint32_t           full_title(uint32_t cp, uint32_t out[kCaseFullCp]);
uint32_t           full_fold (uint32_t cp, uint32_t out[kCaseFullCp]);   // C+F
uint32_t           fold_turkic_simple(uint32_t cp);                      // T entry for U+0049/U+0130, else simple_fold
uint32_t           fold_turkic_full(uint32_t cp, uint32_t out[kCaseFullCp]); // T entry for U+0049/U+0130, else full_fold
uint32_t           decompose(uint32_t cp, bool compat, uint32_t out[kNfDecompCp]); // 0 = no decomposition; Hangul algorithmic
uint32_t           compose_pair(uint32_t a, uint32_t b);                 // kNoComposite if none; Hangul algorithmic
```
Array parameters are spelled `uint32_t* out` in the declarations, with a documented minimum length. That avoids MSVC/Clang array-parameter warnings. The `[kCaseFullCp]` above is documentation.

## 5. UTF-8 decode policy (G2CHK-1350, bolt_unicode_utf8.h)

The policy is Unicode 16.0 ch. 3 §3.9 "U+FFFD Substitution of Maximal Subparts", which is the WHATWG behaviour.
```cpp
struct Decoded { uint32_t cp; uint8_t len; uint8_t ok; uint16_t _pad; };
BOLT_FORCE_INLINE Decoded utf8_decode(const char* BOLT_RESTRICT s, uint32_t len, uint32_t pos) noexcept;
```
- `pos < len` is a precondition. `len` (1..4) is always at least 1.
- On a well-formed scalar value: `ok = 1`.
- Otherwise: `ok = 0`, `cp = 0xFFFD`, and `len` is the length of the maximal subpart. That is the longest prefix of a well-formed sequence, or 1 for a byte that cannot start one. Overlongs (C0, C1, E0 80..9F, F0 80..8F), surrogates (ED A0..BF), values above U+10FFFF (F4 90.., F5..FF) and lone continuation bytes all fall here.
- Truncation at `len` follows the same rule.

Other functions in the header:
```cpp
BOLT_FORCE_INLINE uint32_t utf8_encode(uint32_t cp, char* out /*>=4*/) noexcept;      // asserts scalar value
BOLT_FORCE_INLINE bool     utf8_is_ascii(const char* s, uint32_t len) noexcept;   // own implementation in the core
BOLT_FORCE_INLINE bool     utf8_valid(const char* s, uint32_t len) noexcept;
enum class InvalidUtf8 : uint8_t { kReplace, kCopy, kReject };
inline constexpr int64_t kUnicodeOverflow = -1;  // dst capacity too small; dst contents unspecified, nothing written past cap
inline constexpr int64_t kUnicodeInvalid  = -2;  // invalid UTF-8 under InvalidUtf8::kReject, or NfOverlong::kReject
```
`bolt::unicode::utf8_is_ascii` has its own word-at-a-time implementation and must not include `bolt_utf8_cp.h` (§0 layering). `kernels::utf8::utf8_is_ascii` stays as it is. It may later forward to the core, but never the reverse.

**`InvalidUtf8` is the output policy for transforming APIs:**
- `kReplace` (the default) emits EF BF BD per maximal subpart.
- `kCopy` copies the subpart bytes unchanged.
- `kReject` returns `kUnicodeInvalid`.

**Context semantics (normative, whatever the output policy).** For every property lookup and every context decision, an invalid maximal subpart **is exactly U+FFFD with all its properties**:
- gc So, GCB Other, InCB None, WB Other, SB Other, ccc 0, NFC/NFD QC Yes;
- not Cased and not Case_Ignorable;
- no decomposition.

This governs segmentation, Final_Sigma, title-casing word boundaries, normalisation reordering and composition blocking, and the tokenizer. In segmentation it means GB9, WB4 and SB5 may attach following Extend, ZWJ, SpacingMark or Format to an invalid subpart, exactly as they would to U+FFFD. For example, `80 CC 81` is **one** grapheme. There is no "own grapheme" rule.

The existing `kernels::utf8::utf8_cp_decode` (unit = lead byte + continuation run) stays unchanged for the G2CHK-294 kernels, on which LENGTH and SUBSTRING agree. The core never uses it.

**Transform output convention (1360, 1361, 1351):**
- Return `int64_t` bytes written (≥ 0), or `kUnicodeOverflow` / `kUnicodeInvalid`.
- `dst == nullptr` with `cap == 0` measures the exact size (the size-first pattern that `utf8_case_map` already uses).
- Each op has a `*_bound(len)` that is a proven worst case. Writing into `cap >= bound` never overflows, which is asserted.
- `src` and `dst` must not overlap.

## 6. Segmentation, UAX #29 (G2CHK-1359)

```cpp
enum class BreakKind : uint8_t { kGrapheme, kWord, kSentence };
constexpr uint32_t wb_bit(WordBreak w) noexcept { return 1u << static_cast<uint32_t>(w); }
inline constexpr uint32_t kAllowedWbTailorMask =
    wb_bit(WordBreak::MidLetter) | wb_bit(WordBreak::MidNum) | wb_bit(WordBreak::MidNumLet) |
    wb_bit(WordBreak::Single_Quote) | wb_bit(WordBreak::Double_Quote);
struct WordTailoring {                 // data-only hook; untailored = nullptr
    uint32_t version;                  // persisted by consumers via their own rule version
    uint32_t wb_as_other;              // subset of kAllowedWbTailorMask: these classes are treated as Other
};
struct SegmentState { /* POD, fields private by convention: base offset, kind, tailoring ptr,
                         UTF-8 carry[3]+len, rule state (prev classes, RI parity, ExtPict/ZWJ, InCB,
                         one pending-candidate offset for WB6/7/11/12 and SB8 lookahead) */ };
static_assert(sizeof(SegmentState) <= kSegStateBytes);

void     segment_init  (SegmentState* st, BreakKind k, const WordTailoring* t) noexcept;
uint32_t segment_feed_bound(uint32_t n) noexcept;                                         // == n + 2 (G2CHK-1359 note)
uint32_t segment_finish_bound() noexcept;                                                  // == 3 (G2CHK-1359 note)
uint32_t segment_feed  (SegmentState* BOLT_RESTRICT st, const char* BOLT_RESTRICT chunk, uint32_t n,
                        uint64_t* BOLT_RESTRICT out, uint32_t out_cap) noexcept;           // out_cap >= segment_feed_bound(n)
uint32_t segment_finish(SegmentState* BOLT_RESTRICT st, uint64_t* BOLT_RESTRICT out, uint32_t out_cap) noexcept; // out_cap >= segment_finish_bound()
// convenience, whole buffer:
uint32_t segment_boundaries(BreakKind k, const WordTailoring* t, const char* s, uint32_t len,
                            uint32_t* out, uint32_t out_cap) noexcept;                     // out_cap >= len + 1; includes len, excludes 0
uint32_t grapheme_next (const char* s, uint32_t len, uint32_t pos) noexcept;  // pos == 0 or a grapheme boundary; returns next > pos (or len)
uint32_t grapheme_count(const char* s, uint32_t len) noexcept;
```

**`segment_init` preconditions** (asserted in debug builds; in release, an invalid tailoring is ignored and the segmenter behaves untailored):
- `t` must be nullptr unless `k == kWord`.
- `(t->wb_as_other & ~kAllowedWbTailorMask) == 0`.

Tailoring CR, LF, Newline, Extend, Format, ZWJ, RI, Katakana, the letters, Numeric, ExtendNumLet or WSegSpace is not allowed, because it would change WB3–WB4 and WB15/16 behaviour.

**Semantics:**
- Boundaries are absolute byte offsets from the first byte fed, and they are strictly increasing.
- `feed` emits interior boundaries only, never offset 0. `finish` emits any pending boundary, plus eot (the total length) when the total length is greater than 0.
- **Late emission.** At most **one** pending candidate boundary is held, for WB6/7, WB11/12 and SB8 lookahead. It may be held for an **unbounded number of bytes**: WB4 lets an arbitrarily long Extend/Format/ZWJ run sit between the candidate and the deciding character, and SB8 looks across an unbounded run of non-deciding characters. It is resolved by later input or by `segment_finish`. The UTF-8 carry is at most 3 bytes. A consumer must not assume a boundary is emitted within any fixed distance of where it falls.
- **Chunk-split invariance.** The concatenated output is identical for every partition of the input into chunks, including 1-byte chunks and splits inside a UTF-8 sequence.
- The rules are UAX #29 rev 45 exactly: GB9c (InCB), GB11, GB12/13, WB3c/3d/4/5–13b/15/16, and SB1–SB11. Tailoring only remaps WB classes in the allowed mask to Other before the rules run. It never changes rule logic.
- Invalid subparts follow §5: they are U+FFFD.
- Grapheme boundaries are context-free at a boundary, which is why `grapheme_next` exists. Word and sentence segmentation have no random-access `next`: use the state API or `segment_boundaries`.

## 7. Normalisation, UAX #15 (G2CHK-1360)

```cpp
enum class NormForm : uint8_t { kNFC, kNFD, kNFKC, kNFKD };
enum class NfOverlong : uint8_t { kStreamSafe, kReject };
QcValue  nf_quick_check(NormForm f, const char* s, uint32_t len) noexcept;     // invalid UTF-8 -> No
bool     nf_is_normalized(NormForm f, const char* s, uint32_t len) noexcept;   // resolves Maybe; invalid -> false
uint64_t nf_bound(NormForm f, uint32_t len) noexcept;
int64_t  nf_normalize(NormForm f, const char* BOLT_RESTRICT s, uint32_t len, char* BOLT_RESTRICT dst, uint32_t cap,
                      InvalidUtf8 inv = InvalidUtf8::kReplace, NfOverlong ol = NfOverlong::kStreamSafe) noexcept;
```

**Stream-Safe Text Process (UAX #15 §13), normative for all four forms.** Counts are in **NFKD** terms for every form. The generator emits per-cp `lead = nfkd_leading_nonstarters(cp)` and `trail = nfkd_trailing_nonstarters(cp)`: the number of ccc≠0 code points at the start and end of cp's full NFKD decomposition, or 1/1 for a non-starter without a decomposition and 0/0 for a starter. It asserts the maxima: on 16.0.0, lead ≤ 2 (U+0344) and trail ≤ 3.
```
nonStarterCount = 0
for each code point C of the input (invalid subpart = U+FFFD, a starter):
    if NFKD(C) consists only of non-starters (lead == length of NFKD(C)):
        if nonStarterCount + lead > kNfStreamSafeRun:      // 30
            emit U+034F CGJ; nonStarterCount = 0           // CGJ is a starter, ccc 0
        nonStarterCount += lead
    else:
        nonStarterCount = trail
    emit C
```
- `kStreamSafe` runs this transformation on the input, then normalises the result. The output equals the true normal form whenever the process inserts no CGJ, which covers every line of NormalizationTest.
- `kReject` returns `kUnicodeInvalid` exactly when the process **would** insert a CGJ.
- `nf_bound(f, len) = uint64_t(len) * E + 2 * (len / kNfStreamSafeRun + 1)`, where E = `kNfExpansionCanon` for NFC/NFD and `kNfExpansionCompat` for NFKC/NFKD. The second term is the CGJ allowance: a CGJ needs more than 30 counted non-starters, the minimum is 1 source byte per counted non-starter (U+0344 is 2 bytes and 2 non-starters), and each CGJ is 2 bytes. The generator proves E per form over every code point, counting an invalid byte as 3 output bytes under kReplace. The test checks the bound at the worst inputs.
- **Working state** is a fixed `uint32_t[kNfReorderCp]` canonical-ordering buffer on the stack. The generator proves `kLongestDecompositionCp (18) + kNfStreamSafeRun (30) + kLongestLeadingNonStarters (2) + 1 (CGJ) <= kNfReorderCp (64)`: one starter's decomposition, plus at most 30 non-starters in the run that follows, plus the leading non-starters of the character that triggers a flush.

**Fast paths:**
1. ASCII → memcpy.
2. Quick-check scan. Find the first code point whose `{form}_QC != Yes`. The **restart point** is the last code point before it with `ccc == 0` **and** `{form}_QC == Yes`. The prefix before the restart point is copied verbatim, and only the tail from the restart point is processed. A ccc=0 code point with QC=Maybe is never a restart point, since it may compose with what precedes it (Hangul V/T jamo, U+0CD5).

**Algorithms.** Canonical ordering, composition with exclusions (pairs excluded by the generator) and Hangul (SBase AC00, LBase 1100, VBase 1161, TBase 11A7, LCount 19, VCount 21, TCount 28) are algorithmic.

**`kCopy`.** Invalid bytes act as U+FFFD for context (§5): they are starters with ccc 0, they block composition across them, and their original bytes are copied to the output.

## 8. Case operations (G2CHK-1361)

```cpp
enum class CaseMapping : uint8_t { kFull, kSimple };
enum class CaseFolding : uint8_t { kSimple /*C+S*/, kFull /*C+F*/ };
enum class Caseless    : uint8_t { kDefault /*D144*/, kCanonical /*D145*/, kCompatibility /*D146*/ };
uint64_t case_bound(uint32_t len) noexcept;   // == uint64_t(len) * kCaseExpansion
int64_t  to_upper(const char* s, uint32_t len, char* dst, uint32_t cap,
                  CaseMapping m = CaseMapping::kFull, InvalidUtf8 inv = InvalidUtf8::kReplace) noexcept;
int64_t  to_lower(...same...) noexcept;
int64_t  to_title(...same...) noexcept;
int64_t  case_fold(const char* s, uint32_t len, char* dst, uint32_t cap,
                   CaseFolding f = CaseFolding::kFull, bool turkic = false,
                   InvalidUtf8 inv = InvalidUtf8::kReplace) noexcept;
bool     caseless_equal(const char* a, uint32_t alen, const char* b, uint32_t blen) noexcept;          // D144
bool     caseless_equal_nf(const char* a, uint32_t alen, const char* b, uint32_t blen, Caseless k) noexcept; // D144/5/6
```
The earlier `caseless_scratch_bound` and the scratch-taking `caseless_equal_nf` are **withdrawn**. Caseless comparison needs no caller scratch (below).

**Mapping rules:**
- Mappings are locale-independent: the language-conditional SpecialCasing entries are never applied.
- An ASCII fast path toggles bit 0x20, as `utf8_case_map` does today.
- Simple variants never change the code-point count.
- `turkic` affects folding only. `turkic = true` replaces **only** the two T entries: U+0049 → U+0131, and U+0130 → U+0069. Every other code point follows the selected `CaseFolding` mode (C+S or C+F). Under `turkic = false`, U+0130 folds to `0069 0307` (kFull) or to itself (kSimple; CaseFolding has no C/S entry for U+0130).
- **Final_Sigma** (ch. 3 Table 3-17) applies under `to_lower(kFull)` and inside `to_title(kFull)`. U+03A3 maps to U+03C2 when it is preceded by a Cased character followed by zero or more Case_Ignorable characters, **and** it is not followed by zero or more Case_Ignorable characters followed by a Cased character. Otherwise it maps to U+03C3. The context is evaluated over the **whole input string**, not per word, and invalid subparts count as U+FFFD (neither Cased nor Case_Ignorable). `kSimple` never applies Final_Sigma.
- **to_title (D139, spelled out).** Compute the untailored UAX #29 word boundaries of the whole string (1359). Within each word:
  1. Characters before the first Cased character are left unchanged.
  2. The first Cased character maps to its Titlecase_Mapping: full_title under kFull, simple_title under kSimple.
  3. Every later character in the word maps to its Lowercase_Mapping: full lowercase with Final_Sigma under kFull, simple_lower under kSimple.
- **Caseless matching (Unicode 16.0 ch. 3 §3.13, verbatim definitions).** toCasefold is full C+F folding without T entries:
  - D144 default: `toCasefold(X) == toCasefold(Y)`.
  - D145 canonical: `NFD(toCasefold(NFD(X))) == NFD(toCasefold(NFD(Y)))`.
  - D146 compatibility: `NFKD(toCasefold(NFKD(toCasefold(NFD(X))))) == NFKD(toCasefold(NFKD(toCasefold(NFD(Y)))))`.
- **Strategy: streaming, fixed stack buffers.**
  - D144 compares the two fold streams code point by code point, holding at most `kCaseFullCp` pending per side.
  - D145 and D146 cut each side into segments that begin before a source code point with the generated `caseless_boundary` bit. That bit means the first code point of the full D146 pipeline applied to cp alone has ccc 0, and no non-starter it produces can reorder across it. The generator proves that property for every bit it sets.
  - The stream-safe process (§7) is applied to each side first, identically, so a segment holds at most one starter's expansion plus 30 non-starter expansions. The generator proves `kLongestCaselessStarterCp + kNfStreamSafeRun * kLongestCaselessNonStarterCp <= kCaselessSegCp`.
  - Each side uses two `uint32_t[kCaselessSegCp]` stack buffers (ping-pong between stages, 4 KiB total for both sides). The output of each completed segment is compared against the other side's pending output, and only the unmatched remainder (at most one segment) is kept.
  - Inputs with a run of more than 30 non-starters are compared in stream-safe form. The result can differ from strict D145/D146 only on such inputs. This is documented.
- **Invalid UTF-8.** Both caseless functions treat each invalid maximal subpart as U+FFFD, so `"\x80"` equals `"\xFF"`. This is documented and tested.
- **Delivery order inside 1361.** Upper, lower, fold and `caseless_equal` (D144) land first. `to_title` follows 1359 on main, and `caseless_equal_nf` follows 1360 on main, each landing as its own green slice.

## 9. G2CHK-1362: one Unicode source, no runtime profiles

- **Kernel case mapping uses the core.** `kernels::utf8::utf8_cp_upper` and `utf8_cp_lower` in `bolt_utf8_cp.h` become thin forwards to the core simple mappings (UnicodeData fields 12/13). `utf8_cp_has_special_casing` forwards to a generated core predicate, `bool has_special_casing(uint32_t cp)` = `(full_upper(cp) != [upper(cp)]) || (full_lower(cp) != [lower(cp)]) || cp == U+03A3` (title and fold not considered). It drives the XPath full-mapping refusal; the commit and the ticket list the set difference against today's 94-entry `kSpecialCasing`.
  - `utf8_case_map`, `utf8_upper` and `utf8_lower` keep their signatures, their copy-through of invalid units and their bound.
  - **Byte-growth proof.** `gen_unicode.py` asserts, for every simple upper/lower mapping in UCD 16.0.0, that `utf8_len(mapped) <= utf8_len(cp)` or `utf8_len(cp) == 2 && utf8_len(mapped) == 3`, so `utf8_case_map_bound(len) = len + len/2` stays valid. If UCD violates it, the generator fails and 1362 stops to ask the owner; it does not silently change the bound.
  - Deleted: `bolt_utf8_case_tables.h` and `scripts/gen_utf8_case_tables.py`. No DuckDB-derived table, header or namespace ships in bolt.
- **DuckDB is a test oracle only.**
  - `tools/gen_unicode_duckdb_oracle.py` runs only by hand, needs `duckdb==1.5.5`, and writes `tests/oracle/duckdb-1.5.5-case.tsv` (upper/lower for every scalar value). It is never called by CMake, ctest or `gen_unicode.py`, and `--check` stays offline and duckdb-free.
  - `test_bolt_unicode_duckdb_oracle` (GTest, label `unicode`) compares the kernel answers against the TSV and asserts that the set of differing code points equals `tests/oracle/duckdb-1.5.5-case-expected-diff.tsv` exactly. That file is the reviewed list of where UCD 16.0.0 and DuckDB 1.5.5 disagree (version skew, dense-range gaps); a new difference fails the test, so drift is visible, but the core is the authority, not DuckDB.
  - Where existing tests (`test_bolt_utf8_cp`, `test_bolt_utf8`, `test_bolt_text_fn`, `test_bolt_strtemp`) encode a DuckDB answer that differs from UCD, the expectation changes to the UCD answer, and every such change is in the changed-answer list in the commit and the ticket. ASCII and all unchanged answers must stay byte-identical.
- **Spark-facing kernels use the core directly.**
  - In `bolt_text_spark.h`, `mask()` uses `general_category` with Lu, Ll and Nd over all planes. A supplementary code point is classified and emits **one** replacement character, not the UTF-16-pair behaviour.
  - In `bolt_text_numfmt.h`, `digit_cp_value` becomes `decimal_digit_value`.
  - Deleted: `bolt_unicode_class.h` and `tools/GenUnicodeClass.java`.
  - The test expectations in `test_bolt_text_spark.cpp` are updated, and the changed code points are listed (Unicode 15 → 16, BMP → all planes).
  - Chukonu callers built against the branch must pass.
- **pycase is removed (G2CHK-1370, owner decision 2026-12-07).** The CPython-derived tables (`bolt_utf8_pycase_tables.h`, Unicode 15.1) and their generator `tools/gen_pycase_tables.py` are deleted; bolt main was tagged `before-removal/2026-12-07/pycase` first. Python's *rules* stay, on the core's UCD 16.0.0 *data*: `utf8_case_map_python` (same name, signature, `utf8_pycase_bound = 6*len` and invalid-unit copy-through) applies `full_upper` / `full_lower` and, in lower() only, Final_Sigma for U+03A3 as CPython's `handle_capital_sigma` evaluates it (skip Case_Ignorable, then test Cased). `py_isspace` / `py_strip` in `bolt_pystr.h` read `bolt::unicode::kPySpace`, which `gen_unicode.py` derives from UnicodeData.txt with CPython's rule (Bidi_Class WS, B or S, or gc Zs; 29 code points in 16.0.0). Answers follow `bolt::unicode::kUnicodeVersion` (16.0.0); against a Unicode 15.1 interpreter they differ only through Unicode 16.0 changes (54 case mappings, 200 Final_Sigma context code points, no whitespace change), listed in the G2CHK-1370 commit.

## 10. Search tokenizer (G2CHK-1351, include/bolt/kernels/bolt_text_tokenize.h, namespace bolt::kernels::text)

```cpp
// Word-rule versions are their own number space, separate from Bloom algorithm tags.
inline constexpr uint32_t kWordRuleVersionAsciiV0 = 0;            // legacy [A-Za-z0-9_] runs, ASCII-lowered
inline constexpr char     kWordRuleNameAsciiV0[]  = "ascii-word-v0";
inline constexpr uint32_t kWordRuleVersion = 1;                   // this rule; persisted by every consumer
inline constexpr char     kWordRuleName[]  = "uax29-16.0.0-search-v1";
inline constexpr ::bolt::unicode::WordTailoring kSearchWordTailoringV1 = {
    1,
    ::bolt::unicode::wb_bit(::bolt::unicode::WordBreak::MidLetter) |
    ::bolt::unicode::wb_bit(::bolt::unicode::WordBreak::MidNum) |
    ::bolt::unicode::wb_bit(::bolt::unicode::WordBreak::MidNumLet) |
    ::bolt::unicode::wb_bit(::bolt::unicode::WordBreak::Single_Quote) };   // all such cps -> Other
enum class TokenFold : uint8_t { kNone, kSimple, kFull };
enum class TokenNorm : uint8_t { kNone, kNFC, kNFKC };
struct TokenizerOptions { TokenFold fold = TokenFold::kFull; TokenNorm norm = TokenNorm::kNone;
                          uint8_t strip_diacritics = 0; uint32_t max_token_bytes = 255; };   // 1..kTokenMaxBytesCap
struct Token { uint32_t src_begin, src_end; uint32_t len; uint8_t truncated; };
struct TokenCursor {
    ::bolt::unicode::SegmentState seg;
    const char* s; uint32_t len;          // bound on the first tokenize_next; later calls must pass the same (asserted)
    uint32_t pos;                         // next source byte to feed
    uint32_t nb, ib;                      // boundaries in b[], next unread index
    uint32_t seg_start;                   // start of the current, not yet closed segment (carried across chunks)
    uint32_t buf_cap;                     // latched at bind; later calls must pass at least this much
    TokenizerOptions o;                   // latched at bind; later calls must pass the same options
    uint8_t  bound, ascii, finished, _pad;// bound: s/len/o latched; ascii: whole-value utf8_is_ascii result; finished: segment_finish done
    uint64_t b[kTokenizeChunkBytes + 2];  // segment_feed_bound(chunk) or segment_finish output; last member
};
void     token_cursor_init(TokenCursor* c) noexcept;                  // zeroes the fields before b[] only (b[] is last)
constexpr uint64_t token_scratch_bound(const TokenizerOptions& o) noexcept;   // exact formula below
constexpr bool tokenizer_options_valid(const TokenizerOptions& o, uint64_t buf_cap) noexcept;   // fold <= kFull && norm <= kNFKC && strip_diacritics <= 1 && 1 <= max_token_bytes <= kTokenMaxBytesCap && buf_cap >= token_scratch_bound(o)
uint32_t tokenize_next(TokenCursor* BOLT_RESTRICT c, const char* BOLT_RESTRICT s, uint32_t len,
                       const TokenizerOptions& o, Token* out, char* buf, uint32_t buf_cap) noexcept; // 1 = token in buf[0..len), 0 = end
bool     token_segment_is_word(const char* seg, uint32_t n) noexcept;   // the gc rule below; exposed for tests
```

**Cursor protocol:**
- The first `tokenize_next` after `token_cursor_init` binds `(s, len)` and runs `utf8_is_ascii` once over the whole value, caching the result in `c->ascii`.
- Every later call must pass the same `s` and `len`, which is asserted.
- In the general path, the cursor feeds `kTokenizeChunkBytes` pieces from `pos`, consumes boundaries from `b[]`, and carries `seg_start` across chunks. At `pos == len` it calls `segment_finish` once (`finished = 1`), which yields any pending boundary and eot.
- A return of 0 means end, and it is idempotent.
- `token_cursor_init` zeroes only the fields before `b[]`: `b[]` is always written by a refill before it is read, and zeroing its ~2 KiB per row doubled the ASCII path's cost on short values.
- In a release build `tokenize_next` also returns 0 when `tokenizer_options_valid(o, buf_cap)` fails, which reads as "no words". `tokenizer_options_valid` also rejects out-of-range enum values and `strip_diacritics` > 1, so a corrupt or forward-version persisted tuple is refused instead of being tokenized under another rule. Consumers call `tokenizer_options_valid` once per column, before the row loop, and refuse the column when it is false.
- The options and `buf_cap` are checked once, on the binding call, and latched in the cursor. Every later call must pass the same options and a `buf_cap` no smaller (asserted; a release build returns 0).
- Single-needle matching (has_word and similar): tokenize the needle once with the column's options, tokenize each row with the same options, and compare tokens. Searching the raw haystack for the needle's folded bytes is **not** a valid filter, because the haystack is unfolded and unnormalised ("latency_ms" is not a substring of "LATENCY_MS=3", and "strasse" is not in "x Straße y"). Rule-1 boundaries cannot be confirmed locally around a byte hit either: WB4 skips Extend/Format backwards, RI pairs (WB15/16) count from the start of the run, and WB6/7/11/12 hold a pending candidate for an unbounded number of bytes. No API does that confirmation; a boundary-confirmation helper would need its own ticket. The one valid prefilter today is the ASCII word search `token_match_one` (bolt_text_search.h), compiled with `ci = (fold != kNone)`. It decides an ASCII row exactly only when **all** of these hold: the needle is one `[A-Za-z0-9_]+` run, so it tokenizes to exactly one token; its length is `< max_token_bytes`; and its length is `<= kTokenMaxNeedle`. Otherwise it is not exact. "e.g.", "latency ms" and "user_id=4711" each tokenize to 2 tokens, while `token_match_one` matches them as a bounded phrase. A needle of `max_token_bytes` or more bytes matches a longer row word that truncates to the same bytes (at 64, "x"*64 is a token of "x"*65), which `token_match_one` rejects. Every other row, and every other needle, is tokenized. has_word defines its needle as exactly one token; a needle that tokenizes to 0 or 2+ tokens is for the consumer to define (phrase or AND semantics) in its own ticket. Test: `SingleNeedlePrefilterExactness`. Measured cost (bench_text_tokenize, Release, Apple M-series, 96 B rows; varies with host load): tokenizing every row is about 0.7-1.1 ns/B on the ASCII path and 3.8 ns/B on the general path, against about 0.17 ns/B for `token_match_one`.

**Rule (persisted as word rule 1):**
- Segments come from the UAX #29 word segmenter with `kSearchWordTailoringV1`.
- A segment is a token iff it contains a code point with gc in {L*, Nd, Nl, No, Pc} (`token_segment_is_word`).
- Each token's source is first cut to its longest grapheme-boundary prefix of at most S = `kTokenSrcFactor * max_token_bytes` bytes, using `grapheme_next` (the segment read as a string of its own). When the first grapheme alone is longer than S, so that prefix would be empty, the source is instead cut to its longest code-point-boundary prefix of at most S bytes (for example "a" + 700 x U+0301 at `max_token_bytes` = 64: the source is cut to "a" + 127 marks, 255 bytes, step 5 then keeps "a" + 31 marks, 63 bytes, and `truncated` is 1). Then, in order:
  1. If `norm != kNone` or `strip_diacritics`: NFD (NFKD when `kNFKC`).
  2. If `strip_diacritics`: drop every code point with gc = **Mn**, and only those. This is a documented part of rule v1: it also removes Mn vowel signs, viramas and other nonspacing marks in Indic, Thai and Hebrew text, not only Latin diacritics. Mc and Me are kept.
  3. Case fold (`kSimple` = C+S, `kFull` = C+F, `kNone` = no fold).
  4. If `norm != kNone` or `strip_diacritics`: a **full** `nf_normalize(kNFC, or kNFKC when norm == kNFKC)` of the folded text, not composition alone. Folding can break canonical order: U+0345 (ccc 240) folds to U+03B9 (ccc 0).
  5. Truncate to `max_token_bytes` at a code-point boundary, setting `truncated`.
- A token whose output is empty after step 5 is dropped, so every emitted token has `len >= 1`. That happens exactly when the word's first output code point (or the EF BF BD of an invalid subpart) is wider than `max_token_bytes`, which needs `max_token_bytes < 4`: at 1, "ą" and "中" are dropped; at 2, "中" is. ASCII words are never dropped. Consumers use 64 or 255.
- Invalid subparts are U+FFFD (§5): gc So, so they are not word characters, but WB4 may attach marks to them. An invalid subpart reaches a token only when a word character joins its segment after it: the WB4 Extend letters U+FF9E and U+FF9F (gc Lm), or WB4 ZWJ followed by an Extended_Pictographic letter under WB3c (U+2139 is Ll). In the output it is then emitted as EF BF BD (kReplace).

**Scratch.** `buf` is partitioned internally into two halves of H bytes each, ping-ponged between stages. The final token is copied to `buf[0..len)`.
```
S  = kTokenSrcFactor * max_token_bytes
D  = (norm|strip) ? nf_bound(kNFD or kNFKD, S) : S           // stage 1 output
F  = (fold != kNone) ? D * kCaseExpansion : D                 // stage 3 output
C  = (norm|strip) ? nf_bound(kNFC or kNFKC, F) : F            // stage 4 output
H  = max(D, F, C)
token_scratch_bound(o) = 2 * H                                // buf_cap >= this (asserted)
```
- For the default options (`fold = kFull`, no norm, no strip) at `max_token_bytes = kBloomWordMaxBytes` (64): S = 256, H = 768, so the bound is 1,536 bytes. `sizeof(TokenCursor)` is about 2.2 KiB.
- `bolt_text_tokenize.h` includes `bolt/bolt_kernel_limits.h` and carries this assertion:
  ```cpp
  static_assert(sizeof(TokenCursor) + token_scratch_bound(TokenizerOptions{TokenFold::kFull, TokenNorm::kNone, 0, kBloomWordMaxBytes})
                <= kTokenStackScratchBytes);
  ```
  So G2CHK-1353's `Rule::add_bytes(const uint8_t*, uint32_t, WordSet*) noexcept`, which has no scratch parameter, can keep the cursor and scratch on the stack **for the default options only**. That is the configuration behind its Unicode Bloom tag.
- `norm`/`strip` options can exceed the stack budget: NFKC at 64 bytes needs `token_scratch_bound` = 188,180 B (2 × 94,090, about 188 KB; pinned by a static_assert in the header). Consumers that enable them must supply arena scratch of `token_scratch_bound(o)` bytes. 1353, 1354 and 1356 must either use default options or add a scratch parameter in their own tickets.

**ASCII path.** When `c->ascii` is set, the value is scanned as `[A-Za-z0-9_]+` runs, ASCII-lowered when `fold != kNone`. The output must be byte-identical to the general path, and the tests prove it.
- Cost, an input to G2CHK-1353 (bench_text_tokenize, Release, Apple M-series, interleaved runs on a shared host, 2026-12-07): the ASCII path plus hashing is about 1.3-1.5x today's `words_add_bytes` on 96 B rows and 1.5-2x on 8-32 B rows. The remaining gap is the separate `utf8_is_ascii` pass over the value at bind and the copy of each token into `buf`. Latching the options check at bind made no measurable difference. Fusing the ASCII check into the scan is the follow-up if 1353 needs it.

**ASCII invariant.** For ASCII-only input, the tokens are exactly the legacy `[A-Za-z0-9_]` runs, ASCII-lowered when fold ≠ kNone. This holds because the only ASCII classes left joining are ALetter, Numeric and ExtendNumLet ('_'), and every other ASCII class is either not a token or now Other. Note that `"` (Double_Quote) only joins inside Hebrew_Letter sequences (WB7b/7c), which never occur in ASCII.

**Persistence.** Consumers persist `kWordRuleVersion` (or name) **plus** the option tuple (fold, norm, strip_diacritics, max_token_bytes), and refuse a mismatch by name. Bloom algorithm tags are a separate number space: the Unicode rule can be Bloom tag 2 while it is word rule 1, and the legacy `kBloomWordsAsciiV1 = 1` corresponds to word rule 0 (`ascii-word-v0`). As built (G2CHK-1353, 2026-12-15): Bloom tag 2 `kBloomWordsUnicodeV2` (`bloom-words-uax29-nfkccf-v2`) is word rule **2** at `kBloomV2TokenOptions` (fold kFull, norm kNone, strip 0, `max_token_bytes = kBloomWordMaxBytes` = 64); see `bolt_text_bloom.h` and BOLT_DECISION_LOG.

**Known effects of v1:**
- "can't" and "can’t" both split into two tokens.
- Catalan "l·l" splits.
- Han and Hiragana give one code point per token (WB Other / Ideographic, untailored). Thai and Lao give one base character **plus its attached Extend marks** per token (WB4), not whole words.
- "ł" has no decomposition, so stripping diacritics from "Łódź" gives "łodz".
- `strip_diacritics` removes every Mn, including Indic vowel signs and viramas (see step 2).
- `kNFKC` runs per token, after segmentation (steps 1 and 4), so compatibility-equivalent text can tokenize differently: with `fold = kFull, norm = kNFKC`, "x²x" gives [x, 2, x] ('²' is No and WB Other) while "x2x" gives [x2x]. NFKC tokens can also hold non-word characters: "⑴" gives "(1)", U+2488 gives "1." and U+00BD gives "1⁄2". Such tokens are not fixed points, since "(1)" tokenizes to [1]. Canonical forms (NFC, with or without strip, every fold mode) have neither effect. Making compatibility-equivalent text match needs NFKD before segmentation, which is a different rule; the owner decides that before rule 1 is persisted by any consumer.
- Default-ignorable format characters (Cf) that WB4 attaches inside a word stay in the token under every option combination, because strip drops only Mn and NFC/NFKC keep Cf. "pra<U+00AD>wo" (soft hyphen, common in scraped or hyphenated HTML) gives "pra<U+00AD>wo" and never matches "prawo"; U+200C, U+200D, U+2060 and U+FEFF behave the same way. Dropping Default_Ignorable_Code_Point (the NFKC_Casefold approach) is an owner decision for a new rule version.
- With `norm` set and `strip_diacritics` off, a run of more than 30 non-starters gets a U+034F CGJ inserted by the UAX #15 §13 stream-safe process (the `nf_normalize` default), so tokens can contain a CGJ: "a" + 40 × U+0301 under `kNFC` gives U+00E1, 29 × U+0301, U+034F, 10 × U+0301. `strip_diacritics` removes it, since CGJ is Mn.

## 11. Ticket ownership and order

| Ticket | Owns (creates/edits) | Depends on |
|---|---|---|
| 1350 | THIRD_PARTY/unicode*, NOTICE (Unicode section), tools/gen_unicode.py, tests/gen_unicode_test.py, bolt_unicode.h, _limits.h, _data.h (gen), _props.h, _utf8.h, src/unicode/bolt_unicode_data.cpp (gen), tests/test_bolt_unicode_props.cpp, tests/test_bolt_unicode_headers (CMake-generated TUs, below), benchmarks/bench_unicode_props.cpp. **Also all shared CMake edits, once (below), and placeholder files for 1359/1360/1361/1351/1363.** | none: lands first |
| 1359 | bolt_unicode_segment.h (incl. `wb_bit`, `kAllowedWbTailorMask`), src/unicode/bolt_unicode_segment.cpp, tests/test_bolt_unicode_segment.cpp, benchmarks/bench_unicode_segment.cpp | 1350 on main |
| 1360 | bolt_unicode_normalize.h, src/unicode/bolt_unicode_normalize.cpp, tests/test_bolt_unicode_normalize.cpp, benchmarks/bench_unicode_normalize.cpp | 1350 on main |
| 1361 | bolt_unicode_case.h, src/unicode/bolt_unicode_case.cpp, tests/test_bolt_unicode_case.cpp, benchmarks/bench_unicode_case.cpp | 1350; to_title needs 1359 on main; caseless_equal_nf needs 1360 on main |
| 1362 | core `has_special_casing` generation + byte-growth assertion in gen_unicode.py, tools/gen_unicode_duckdb_oracle.py, tests/oracle/*.tsv, tests/test_bolt_unicode_duckdb_oracle.cpp, NOTICE cleanup, bolt_utf8_cp.h, bolt_text_spark.h, bolt_text_numfmt.h, test_bolt_text_spark.cpp, deletions (§9) | 1350 on main (runs in parallel with 1359–1361) |
| 1351 | include/bolt/kernels/bolt_text_tokenize.h, tests/test_bolt_text_tokenize.cpp, benchmarks/bench_text_tokenize.cpp | 1359 + 1361 on main (+1360 for norm/strip) |
| 1363 | tests/test_bolt_unicode_fuzz.cpp, tests/fuzz/fuzz_unicode_*.cpp, the `BOLT_BUILD_FUZZERS` CMake block, the "Unicode" section of docs/BOLT_PERFORMANCE.md | all of the above |

**1350 makes the only shared-file edits, in one commit:**
1. `CMakeLists.txt`: the `bolt_unicode` target with all four `src/unicode/*.cpp`, `target_link_libraries(bolt_kernels INTERFACE bolt::unicode)`, `target_link_libraries(bolt INTERFACE bolt::unicode)`, and `bolt_unicode` in `_bolt_exportable` (§1.2).
2. `tests/CMakeLists.txt`:
   - the gen check and the selftest;
   - `test_bolt_unicode_{props,segment,normalize,case,fuzz}` and `test_bolt_text_tokenize`, each with `bolt_apply_hardening`, `LABELS unicode` and `target_compile_definitions(... PRIVATE BOLT_UNICODE_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../THIRD_PARTY/unicode/16.0.0")`;
   - **the header check.** A `file(GLOB CONFIGURE_DEPENDS include/bolt/unicode/*.h)` loop writes one TU per header that includes only that header, plus two order TUs: `bolt_utf8_cp.h` then `bolt/unicode/bolt_unicode.h`, and the reverse. They compile into object library `bolt_unicode_header_check`, which is part of the test build. The order TUs are generated from a list in the same block. 1362 adds no headers under include/bolt/unicode/; its one permitted tests/CMakeLists.txt edit is registering `test_bolt_unicode_duckdb_oracle`.
3. `benchmarks/CMakeLists.txt`: the five `bench_unicode_*` executables and `bench_text_tokenize`.

**Placeholders.** Placeholder `.h`/`.cpp`/test/bench files hold only the namespace, an owner comment (`// owned by G2CHK-13xx`) and, for tests, one trivial `TEST(..., Placeholder)`. Each later ticket replaces only its own files. The exceptions are:
- the 1362 edits to the generator (has_special_casing, byte-growth assertion) and NOTICE;
- the 1363 fuzzer CMake block.

1362 adds tests/test_bolt_unicode_duckdb_oracle.cpp to tests/CMakeLists.txt itself (label unicode).

**Order and landing.** The dependent lanes branch from main **after 1350 lands**. No lane stacks on an unlanded branch. Each lane merges origin/main at least daily and is handed to the lander when green.

## 12. Test plan

The official test files are read at runtime from `BOLT_UNICODE_DATA_DIR`, the pinned checked-in copies. A missing file **fails** the test and never skips it.

- **1350**
  - `bolt_unicode_gen_check`.
  - `gen_unicode_test.py` (boggart pattern) rejects:
    - a missing, duplicate or extra file;
    - a wrong source, a wrong version, a tampered input hash, a tampered licence hash, and a stale output;
    - an unhandled `@missing` line and an unpaired First/Last.

    It also validates `span` and First/Last ranges, asserts that no emitted constant matches `CAP_NAME`, and asserts the NOTICE mention (§1.1).
  - `test_bolt_unicode_props`: an **independent C++ reader** of UnicodeData, DerivedCoreProperties, PropList, Scripts, ScriptExtensions, the Grapheme/Word/SentenceBreakProperty files, EastAsianWidth, emoji-data, emoji-variation-sequences, DerivedNormalizationProps, CaseFolding and SpecialCasing checks **every code point 0..0x10FFFF** for every accessor in §4. The reader applies `@missing` lines in file order and expands First/Last ranges, exactly as §2 says, and it is written independently of the generator.
  - Spot tests across scripts and planes:
    - A, ą, ł, Σ/σ/ς.
    - U+0130/U+0131.
    - ß full upper is "SS".
    - U+4E00, Hangul U+AC00 (algorithmic decomposition), and U+00C5 ↔ A+U+030A.
    - The exclusion U+0958 is not recomposed.
    - U+FDFA has an 18-cp compat decomposition.
    - U+0344 has lead 2.
    - U+0951 Script_Extensions.
    - U+0660 and U+1D7CE are digit 0.
    - U+10400 → U+10428.
    - U+1F600 is ExtPict and Emoji_Presentation.
    - U+E0001 is Cf, U+F0000 is Co, U+10FFFF is a noncharacter Cn, U+D800 is Cs.
    - A Unicode-16-new character (Garay block, U+10D40).
  - UTF-8 decode table tests:
    - The Unicode ch.3 Table 3-8 example `61 F1 80 80 E1 80 C2 62 80 63 80 BF 64` decodes to exactly **10** units: cps `[0x61, 0xFFFD, 0xFFFD, 0xFFFD, 0x62, 0xFFFD, 0x63, 0xFFFD, 0xFFFD, 0x64]` with lens `[1, 3, 2, 1, 1, 1, 1, 1, 1, 1]` (verified against Python's decoder, which uses the same policy).
    - Each overlong, surrogate, >10FFFF and truncated class is covered.
    - Decoding is exhaustive over all 1- and 2-byte inputs and sampled over 3- and 4-byte inputs.
  - The header-check object library builds.
  - The install/find_package smoke test (§1.2) runs before push.
- **1359**
  - Every line of GraphemeBreakTest, WordBreakTest and SentenceBreakTest gives exactly the ÷ positions.
  - For each line, every single split point, every 2-split, chunk size 1 and seeded random partitions all give identical boundaries.
  - **Long-lookahead tests:**
    - an SB8 case (`"etc. " + Close/Sp run + 5,000 non-deciding characters + lowercase`);
    - a WB6/7 case (`"a" + MidLetter + 5,000 × U+0308 + "b"`);
    - a WB11/12 case;
    - each spanning many chunks, with chunk-split invariance, and checking that only one candidate is pending.
  - Invalid UTF-8 follows §5: `80 CC 81` is one grapheme, `80 41` is two.
  - The tailoring hook:
    - a mask equal to `kSearchWordTailoringV1` changes only boundaries adjacent to the remapped classes;
    - a disallowed bit (e.g. Extend) trips the assert in debug builds and is ignored in release;
    - a WordBreakTest line with no remapped-class code point gives identical output tailored and untailored.
  - `grapheme_next` agrees with `segment_boundaries`.
  - Bench: ASCII and mixed MB/s per kind.
- **1360**
  - NormalizationTest parts 0–3: all five columns and the c1..c5 invariants, for all four forms.
  - The Part 1 complement: every code point not listed (excluding surrogates) normalises to itself in all forms.
  - QC consistency: `Yes` implies normalise(x) == x.
  - Stream-safe tests:
    - 40 × U+0301 after "a", under both `NfOverlong` modes;
    - 15 × U+0344 (30 non-starters, no CGJ) and 16 × U+0344 (CGJ inserted, kReject fires);
    - the exact CGJ positions are checked against the §7 pseudo-code reimplemented in the test.
  - The fast-path restart: Hangul L (U+1100) as the last Yes code point followed by V (U+1161, NFC_QC Maybe) composes to U+AC00. So do `"x" + U+0CC6 + U+0CD5` and the same with the split placed at every byte.
  - Overflow returns −1 with guard bytes past `cap` intact.
  - Measure mode equals the write length.
  - All three `InvalidUtf8` policies.
  - `nf_bound` is checked at U+FDFA, U+0390-class, U+0344 runs at the CGJ density, and invalid-byte worst cases.
  - Bench: ASCII and already-NFC input take the fast path (within a few % of memcpy), plus non-ASCII throughput.
- **1361**
  - Every CaseFolding.txt entry (C, S, F, T) under each mode.
  - U+0130 under all four combinations of {kSimple, kFull} × turkic {false, true}: `U+0130`, `0069 0307`, `0069`, `0069`. U+0049 the same way.
  - Every unconditional SpecialCasing.txt entry, for lower, title and upper.
  - The simple mappings of UnicodeData for all code points under `kSimple`.
  - Final_Sigma:
    - "ΣΑΣ" → "σας";
    - "Σ" alone → "σ";
    - a sigma before a case-ignorable ("ΑΣ'" → "ας'");
    - a sigma across a word boundary ("ΑΣ Β" → "ας β");
    - a Σ next to a lone 0x80 under all three `InvalidUtf8` policies (0x80 = U+FFFD, not Cased, not Case_Ignorable).
  - `to_title`:
    - "ǆemal" → "ǅemal";
    - "’hello" → "’Hello";
    - "ΌΣΟΣ ΣΑΣ" → "Όσος Σας";
    - "ŉ" → "ʼN" (kFull) and "ŉ" unchanged (kSimple);
    - "123abc" → "123Abc".
  - `caseless_equal("Straße","STRASSE")` and `("ΣΑΣ","σας")`.
  - `caseless_equal_nf`:
    - U+0345 cases (`"ᾼ"` vs `"αι"` under D145);
    - U+0390 vs `"ΐ"`;
    - "ﬁ" vs "FI" (D144 true);
    - "Å" (U+212B) vs "å" (D145 true);
    - "㎒" vs "mhz" (D146 true, D145 false);
    - segment boundaries split at every position;
    - 40-mark runs.
  - fold(fold(x)) == fold(x) over all code points.
  - `case_bound` is checked at worst inputs.
  - Bench: ASCII against today's `utf8_case_map`.
- **1362**
  - `test_bolt_utf8_cp`, `test_bolt_utf8`, `test_bolt_text_fn` and `test_bolt_strtemp` pass; any expectation changed from a DuckDB answer to the UCD answer is in the changed-answer list (§9). ASCII answers are unchanged.
  - `test_bolt_unicode_duckdb_oracle` passes with the reviewed expected-diff list.
  - `test_bolt_text_spark` is updated, with the changed-answer list in the commit and the ticket.
  - The generator's byte-growth assertion (§9) passes.
  - The chukonu suite runs against the bolt branch.
  - **Acceptance greps:**
    1. `grep -rn "GenUnicodeClass\|bolt_unicode_class\|bolt_utf8_case_tables\|gen_utf8_case_tables\|kernels::unicode::\|profile::duckdb\|bolt_unicode_profile" include src tools scripts tests benchmarks` is empty.
    1b. `grep -rln -i duckdb include src` lists no file that holds Unicode data or mappings.
    2. `grep -n "JDK\|Character\.\|UnicodeClass\|kSparkUnicode" include/bolt/kernels/bolt_text_numfmt.h include/bolt/kernels/bolt_text_spark.h` shows no Unicode-classification references. Each remaining hit is justified in the commit as not Unicode data.
    3. Other `JDK` mentions in bolt (bolt_math_spark.h, bolt_encode_spark.h, bolt_json_spark*.h, bolt_hash_spark.h, bolt_fdlibm_base.h, bolt_url.h) are out of scope and left alone.
- **1351**
  - ASCII byte-identity against an in-test reimplementation of the old `[A-Za-z0-9_]` rule. Inputs are all the test_bolt_text_search fixtures plus 10^6 seeded random ASCII strings biased toward `'.:,;_"` and digits, checked for each fold mode and `max_token_bytes`, through both the ASCII path and the general path (forced).
  - **WordBreakTest oracle, in three parts:**
    - (a) for every WordBreakTest line, `token_segment_is_word` applied to each segment of the **untailored** `segment_boundaries` output matches the gc rule computed independently in the test;
    - (b) for every line that contains no MidLetter/MidNum/MidNumLet/Single_Quote code point, the tokenizer's tailored segments equal the WordBreakTest ÷ positions;
    - (c) a hand-written table of at least 30 cases covers the remapped classes: "can't", "can’t", "l·l", "3.14", "1,000", "a:b", "e.g.", "rock'n'roll", "U.S.A.", Hebrew `״`/`׳` cases, and mixed-script cases.
  - "Kradzież" and "kradzież" give equal tokens. "Łódź" gives "łódź" (fold) and "łodz" (strip). "Müller" and "MÜLLER" are equal.
  - The U+0345 + norm case gives a stable NFC token.
  - Truncation never splits a code point. A token source with a 300-mark grapheme is cut at a grapheme boundary.
  - The `static_assert` on stack scratch compiles. `buf_cap < token_scratch_bound(o)` asserts.
  - Cursor rebinding with a different `s` asserts in debug builds.
  - Bench: the ASCII path against today's `words_add_bytes` and the `token_compile` path.
- **1363**
  - `test_bolt_unicode_fuzz`: a seeded, deterministic, iteration-bounded GTest (`BOLT_UNICODE_FUZZ_ITERS`; the default runs in 30 s or less) over every entry point.
    - Inputs cover invalid sequences, overlongs, surrogates, > U+10FFFF, truncation, combining runs over 30, U+0344 runs, long ZWJ chains, RI runs, long SB8/WB6 lookahead, and max-length buffers.
    - It checks bounds (guard bytes), determinism, chunk-split invariance, idempotence of normalise and fold, and that measure == write.
  - libFuzzer targets `tests/fuzz/fuzz_unicode_{segment,normalize,case,tokenize}.cpp` sit behind a new `option(BOLT_BUILD_FUZZERS OFF)`, Clang only. 1363 owns that one CMake block. They run under `with-lock fuzz`.
  - Sanitizers: a separate build dir configured with `-DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all"`, then `ctest -L unicode`. Every ticket runs this before pushing (§0). 1363 runs it as a recorded gate.
  - An MSVC build plus `ctest -L unicode` is recorded.
  - Benchmark numbers (1-thread ns/byte, ASCII and non-ASCII, per kernel) go in `docs/BOLT_PERFORMANCE.md` under a "Unicode" section.

## 13. Acceptance roll-up (epic)

- 100% of GraphemeBreakTest, WordBreakTest, SentenceBreakTest and NormalizationTest pass.
- The CaseFolding and SpecialCasing checks pass.
- The DuckDB oracle test passes against its reviewed expected-diff list; no DuckDB-derived data ships in include/ or src/.
- The 1362 acceptance greps (§12) pass. No JDK Unicode-class or DuckDB-table artefact remains, and unrelated JDK mentions are out of scope.
- `bolt_unicode_gen_check` and `bolt_unicode_gen_selftest` are in bolt's ctest gate.
- `bolt_unicode` is exported, and the find_package smoke test passes.
- NOTICE carries the Unicode-3.0 attribution and no DuckDB data claim.
- ASan/UBSan are clean, and the MSVC build and `ctest -L unicode` are green.
- Fuzzers run for a bounded time without findings.
- Benchmarks are recorded.
- After landing, trigger `eng_kb.ingest`.

---

## Appendix A: review issues and resolutions

1. **Table 3-8 example count (major).** Accepted. The expectation is now 10 units with explicit cps and lens (§12, 1350), checked against Python's decoder.
2. **Stream-safe under-specified (major).** Accepted. §7 quotes the process in NFKD terms. The generator emits lead/trail counts (16.0.0: max 2 and 3) and asserts them. kReject is defined as "would insert a CGJ". The nf_bound CGJ allowance is a formula. The kNfReorderCp proof is 18 + 30 + 2 + 1 ≤ 64.
3. **Invalid subpart vs own grapheme (major).** Accepted. An invalid subpart is exactly U+FFFD, and the "own grapheme" clause is dropped (§5). Tested with `80 CC 81` (§12, 1359).
4. **Bounded late emission false (major).** Accepted. §6 now says one candidate, held for an unbounded number of bytes. Multi-chunk SB8/WB6/WB11 tests were added.
5. **D145/D146 unspecified, scratch overflow (major).** Accepted. The formulas are verbatim (C+F, no T). The scratch API is withdrawn in favour of streaming with `kCaselessSegCp` stack buffers and generator-proven segment sizes. Invalid input = U+FFFD. U+0345/U+0390 and ch.3 example tests were added.
6. **Licence attribution (major).** Accepted. The NOTICE edits are in §1.1 (1350 and 1362), with a self-test check.
7. **@missing defaults (minor).** Accepted. §2 sets the parsing rules for the generator and the C++ reader, with a self-test.
8. **to_title D139 detail (minor).** Accepted. §8 spells it out, with whole-string Final_Sigma scope and the kSimple variant. Tests were added.
9. **Turkic + full fold (minor).** Accepted. §8 says only the T entries are replaced. `fold_turkic_simple/full` replace `fold_turkic`. There is a four-combination test.
10. **NFC restart point (minor).** Accepted. The restart point is ccc == 0 and QC == Yes. The Hangul L/V and U+0CD5 tests were added.
11. **Tailoring mask unrestricted (minor).** Accepted. `kAllowedWbTailorMask`, asserted in segment_init, with a test. Double_Quote is allowed but not used by v1.
12. **Tokenizer recompose/Thai/strip scope (minor).** Accepted. Step 4 is a full nf_normalize. The Thai note is corrected. The Mn scope is documented as part of rule v1.
13. **kCopy context in case ops (minor).** Accepted. Context always sees U+FFFD (§5, §8), tested under all three policies.
14. **JDK grep cannot pass (blocker).** Accepted. It is replaced by targeted greps plus a by-name check of numfmt/text_spark (§12, 1362).
15. **bolt_unicode not exported (blocker).** Accepted. It is added to `_bolt_exportable`, with the datetime-style include and PIC block and an install/find_package smoke test (§1.2).
16. **Include cycle core↔kernels (major).** Accepted. The §0 layering rule: the core never includes kernels, and `utf8_is_ascii` has its own implementation in the core. The header-check object library covers standalone and both include orders.
17. **kMaxCodePoint violates lint (major).** Accepted. It is renamed `kLastCodePoint`. The generator test checks every name against `CAP_NAME`. §2 names the real static_asserts.
18. **Python version / -I import (major).** Accepted. Python 3.9 stdlib, `importlib.util.spec_from_file_location`, and `unicodedata` never used (§0, §2).
19. **Tokenizer scratch budget vs 1353 (major).** Accepted. There is an exact `token_scratch_bound` formula with two-half partitioning. `kTokenizeChunkBytes` is lowered to 256 (cursor about 2.2 KiB). `kTokenStackScratchBytes` is added, with a static_assert for the default options at `kBloomWordMaxBytes` = 64. Norm/strip options require arena scratch, and 1353/1354/1356 are named.
20. **WordBreakTest oracle ambiguous (major).** Accepted. There is a three-part oracle (§12, 1351).
21. **Umbrella vs profile ownership (major).** Accepted (moot after revision 3: there are no profiles). The umbrella does not include profiles, so no profile placeholder is needed. The header-check glob picks the profile up. This is recorded in §1 and §11.
22. **DuckDB bound proof / has_special_casing (minor).** Accepted; revision 3 moves both onto the UCD core. The generator asserts byte growth (§9), has_special_casing is defined exactly, and the diff against the 94-entry set goes in the commit.
23. **Link propagation (minor).** Accepted. `target_link_libraries(bolt_kernels INTERFACE bolt::unicode)` (§1.2).
24. **Cursor ASCII binding (minor).** Accepted. The binding protocol and the cursor fields are spelled out (§10).
25. **Legacy rule unnamed (minor).** Accepted. Word rule 0 is `ascii-word-v0`, and word-rule versions are separate from Bloom tags (§10).
26. **bit() helper undefined (minor).** Accepted. 1359 provides `constexpr wb_bit` in segment.h, and §10 spells it in full.
27. **MSVC not mentioned (minor).** Accepted. MSVC is in the pre-push checklist (§0), the generator splits large initializers (§2), and array parameters are spelled as pointers (§4).

No issue was rejected.

## Appendix B: open questions (for the owner)

1. ~~Should the CPython-derived pycase tables move onto the core?~~ Resolved 2026-12-07 (owner): pycase is removed and Python str.lower/upper/isspace/strip run on the core (G2CHK-1370, §9).
2. Should a Windows run be mandatory before landing even when no Windows host is free? This contract says yes: the lander waits.
3. `TokenizerOptions` defaults (`kFull` fold, no norm, `max_token_bytes` 255): should the Bloom consumer (1353) fix `max_token_bytes = kBloomWordMaxBytes` = 64 as part of its tag-2 definition? Answered (G2CHK-1353): yes, tag 2 fixes 64.

---

## Implementation notes (G2CHK-1350, 2026-12-06)

- §4 release clamp, made exact: for `cp > kLastCodePoint` (asserted in debug) a release build reads
  property record 0 (gc Cn, script Unknown, ccc 0, no decomposition, Script_Extensions {Unknown}).
  The case accessors (`simple_*`, `full_*`, `fold_turkic_*`) return U+FFFD rather than echoing the
  invalid input, so their output is always a scalar value that `utf8_encode` accepts.
  `compose_pair` returns `kNoComposite` when either argument is out of range (its 21-bit key would
  otherwise alias a real pair). `script_extensions(cp, out, cap)` never writes more than `cap`
  entries in release (it truncates; `cap >= kScriptExtCap` stays asserted). The release behaviour
  is covered by the `UnicodeRelease.OutOfRangeClamp` test, compiled only under `NDEBUG`.
- §5 `utf8_valid` skips all-ASCII 16-byte blocks with the `utf8_is_ascii` OR reduction and drops
  to `utf8_decode` only inside a block that holds a byte >= 0x80. `benchmarks/bench_unicode_props`
  prints each UTF-8 function beside its `kernels::utf8` / `kernels::encx` equivalent.

## Implementation notes (G2CHK-1359, 2026-12-07)

- §6 output bounds, corrected in place above. Revision 2 gave `segment_feed_bound(n) == n + 1`
  and `segment_finish` `out_cap >= 2`. Both miss the UTF-8 carry. In one call, three things can
  fall due together: the pending candidate, the boundary in front of a carried code point (or a
  carried invalid subpart, which is U+FFFD), and one boundary per code point that starts in the
  chunk (or eot, for finish). Example, word: feed `"a." E1 80`, then feed `"b"` (1 byte). The second
  feed emits 1 (pending WB6 candidate after "a" fails), 2 (before the U+FFFD from `E1 80`) and 4
  (before "b"): 3 boundaries from n = 1. The proven bounds are `segment_feed_bound(n) == n + 2`
  and `segment_finish_bound() == 3` (pending + carried code point + eot).
  `UnicodeSegment.FeedAndFinishBounds` covers the worst cases. **Consumers size buffers with
  `segment_feed_bound()` / `segment_finish_bound()` and never with literal numbers.** The §10
  cursor's `b[kTokenizeChunkBytes + 2]` holds either bound.
- ASCII run shortcut (performance, no behaviour change). `feed_impl` steps the first ASCII byte of
  a run through the full rule chain, then takes the rest of the run without a property lookup per
  byte, but only where the decision is fixed. Grapheme: every ASCII byte breaks except LF after
  CR. Word: `[A-Za-z0-9_]` and `' '` runs with nothing pending, breaking only where word changes
  to space or back. Sentence: outside a terminator sequence, every ASCII byte except CR, LF, `.`,
  `!` and `?`. The UCD facts this relies on are checked over all 128 ASCII code points by
  `UnicodeSegment.AsciiRunClassAssumptions`. `UnicodeSegment.AsciiRunShortcutMatchesRuleChain`
  checks the shortcut (whole-buffer feeds) against the rule chain (1-byte feeds, which never take
  it) on 4,000 ASCII-heavy random inputs. `grapheme_count` is one streaming pass with a counting
  sink, and all-ASCII input returns `len` minus the number of CR LF pairs.
  `bench_unicode_segment` (Release, Apple M-series, 1 thread, 1 MiB, `with-lock bench`), in ns/byte
  before → after: grapheme ascii 2.85 → 0.49, mixed 2.21 → 1.71; word ascii 4.50 → 2.15, mixed
  2.64 → 2.43; sentence ascii 1.92 → 0.94, mixed 1.40 → 1.33; grapheme_count ascii 5.52 → 0.28,
  mixed 4.61 → 1.7-2.2. The `docs/BOLT_PERFORMANCE.md` Unicode section belongs to G2CHK-1363 and
  should carry these numbers. Word segmentation of ASCII prose is still about 4x slower than a
  plain `[A-Za-z0-9_]` scan (0.48 ns/byte), because punctuation goes through the full rule chain.
  A per-pair ASCII decision table is the follow-up if a consumer needs more.
- MSVC: no Windows host was available, so the §0 MSVC build and `ctest -L unicode` on MSVC were
  not run for this branch. The lander runs them before landing (§0, open question 2).

## Implementation notes (G2CHK-1362, 2026-12-07)

- §9 `has_special_casing` is computed from the generated case records: `full_upper != 0 ||
  full_lower != 0 || cp == U+03A3` (the generator stores a full mapping only when it differs from
  the simple one). The generator emits `kSpecialCasingCount` (104 for 16.0.0) and the oracle test
  checks the definition over every code point. Against the retired 94-entry `kSpecialCasing`:
  added U+FB00..FB06 and U+FB13..FB17 (ligatures, outside the old DuckDB dense ranges); removed
  U+019B and U+0264 (Unicode 16 gave them simple upper mappings U+A7DC and U+A7CB).
- §9 byte-growth proof: `Tables._kernel_case` in tools/gen_unicode.py checks every simple
  upper/lower mapping; 22 mappings grow 2 -> 3 bytes, none grows otherwise.
- Kernel answers that changed (UCD 16.0.0 replaces DuckDB 1.5.5 / JDK 21): `utf8_cp_upper(U+00DF)`
  is U+00DF (DuckDB: U+1E9E); U+019B and U+0264 now upper-case; 1,527 further (code point,
  direction) pairs outside the retired tables' dense ranges (U+0000..058F, U+1E00..1FFF, three
  letterlike signs) now map instead of being identity. The 1,527 is measured against the retired
  bolt `bolt_utf8_case_tables.h` at bolt `63cd190` (which covered only those ranges), not against
  DuckDB itself, which maps all planes and differs from the core in only the 55 expected-diff
  rows below. Method: parse kUpperA/kLowerA/kUpperB/kLowerB/kLowerSparse from
  `git show 63cd190:include/bolt/kernels/bolt_utf8_case_tables.h`, and for every scalar value
  and direction compare with UnicodeData.txt fields 12/13 (16.0.0); 3 pairs differ inside the old
  ranges (the three above) and 1,527 outside. `mask()` classifies all planes with one
  replacement per code point (726 Lu, 810 Ll, 390 Nd supplementary code points newly classified;
  BMP Lu gains U+1C89 U+A7CB U+A7CC U+A7DA U+A7DC, Ll gains U+1C8A U+A7CD U+A7DB, Nd unchanged).
  `to_number` accepts the 390 supplementary Nd digits; BMP digit values are unchanged.
- `mask()` replacements that are not scalar values (a surrogate, or above U+10FFFF, other than
  `kMaskKeep`) assert in debug builds and are written as U+FFFD in release builds, so the output
  stays well-formed (`test_bolt_text_spark_ndebug`).
- `mask_bound(slen)` is now `slen * 4` (one replacement of at most 4 bytes per unit; it was
  `slen * 8` for the UTF-16 surrogate-pair behaviour).
- The DuckDB oracle (`tests/oracle/`) stores only rows where DuckDB's answer is not the input
  (2,880 rows); the expected-diff list has 55 rows: U+00DF upper, and Unicode 16 additions DuckDB
  1.5.5 does not know (U+019B, U+0264, U+1C89/1C8A, U+A7CB..A7DC pairs, Garay U+10D50..10D85).
- §11 deviation: besides registering `test_bolt_unicode_duckdb_oracle`, 1362 edits
  tests/CMakeLists.txt twice more. It adds `test_bolt_text_spark_ndebug` (the same source built
  with `NDEBUG`, so the release-mode U+FFFD guard in `mask()` runs in Debug and sanitizer builds,
  where `test_bolt_text_spark` hits the debug assert instead). It also labels both spark targets
  `unicode`, so `ctest -L unicode` covers them. In a Release build the two binaries are the same.
- `utf8_cp_upper`/`utf8_cp_lower` assert the §9 byte-growth invariant per mapping
  (`utf8_cp_case_growth_ok`), as well as the range check. The generator proves the same invariant
  offline, and the per-call assert also catches a table/generator mismatch.
- Performance (review of c6b6dcd, `bench_unicode_case`, Release, 1 thread, bench lock, shared
  box, 5 runs each). On mixed non-ASCII input, `kernels::utf8_case_map upper` gave 765, 592,
  780, 720 and 660 MB/s on main `63cd190`, and 642, 616, 678, 580 and 578 MB/s on the branch,
  about 10-15% slower. ASCII rows did not change (about 1.1-1.19 GB/s on both): the per-byte path
  is the same code. The cost is the two-stage `case_rec` lookup plus `apply_delta`, which replace
  the old dense-array index. That buys coverage of every plane, and main gave wrong answers for
  part of the bench buffer (Deseret). If it matters, a follow-up can add a Latin-1/BMP direct-index
  fast path in `utf8_cp_upper`/`utf8_cp_lower`. G2CHK-1363 copies these numbers into
  docs/BOLT_PERFORMANCE.md.
- Not verified on the macOS host: the MSVC (or clang-cl) build and `ctest -L unicode` on MSVC.
  The lander runs them before landing (`bolt_unicode`, `bolt_unicode_header_check`,
  `test_bolt_unicode_duckdb_oracle`, `test_bolt_text_spark`, `test_bolt_text_spark_ndebug`). The
  oracle TSV is read at run time, not compiled, so the MSVC literal and initializer limits do not
  apply to it.
- Cross-repo landing: the case and `mask()` answers change chukonu's expectations (chukonu
  `tests/test_g2chk294_utf8_strings.cpp` "STRAẞE" -> "STRAßE", and the `mask()` rows). bolt and
  chukonu `feat/g2chk-1362-unicode-profiles` land together, bottom-up, in one landing. Do not bump
  a chukonu or Gestalt2 bolt pin to this branch without the chukonu commit.
- The CPython 3.13 / Unicode 15.1 pycase tables (`bolt_utf8_pycase_tables.h`) are outside 1362's
  greps. G2CHK-1370 removes them (§9), and until then bolt carries a second Unicode version for
  Python `str` case mapping.

## Implementation notes (G2CHK-1351, 2026-12-07)

- MSVC: no Windows host was available, so the §0 MSVC build and `ctest -L unicode` (including
  `bolt_unicode_header_check`) were not run for this branch. `bolt_text_tokenize.h` uses
  `offsetof` on `TokenCursor` and is a forced-inline header included by kernel TUs, so MSVC is the
  likeliest place for surprises. The lander runs both before landing, and G2CHK-1351 is not done
  until they pass.
- Owner decisions before any consumer persists word rule 1 (§10 Known effects): whether
  compatibility-equivalent text should match (NFKD before segmentation, a different rule), and
  whether Default_Ignorable_Code_Point characters such as U+00AD should be dropped. Rule 1 as
  shipped does neither, and the tests pin that behaviour.
- `test_bolt_text_tokenize` runs its ASCII sweep at 10^5 strings without `NDEBUG` (10^6 in
  release) and carries a 1,200 s ctest TIMEOUT for slow sanitizer runners.

## Implementation notes (G2CHK-1393, 2026-12-08): word rule 2

Owner decision 2026-12-08 answers the two §10 questions above: compatibility variants match
(NFKC_Casefold) and default-ignorable code points are dropped before word splitting. That is word
rule 2, `"uax29-16.0.0-nfkccf-v2"`, and it is the default for new indexes. KB: `kb_ask` on the
tokenizer, NFKC_Casefold and word-rule versions returned this contract and the Bolt Decision Log
(decided: no heap in kernels); nothing on NFKC_Casefold itself.

- Constants (`bolt_text_tokenize.h`): `kWordRuleVersionAsciiV0 = 0` / `"ascii-word-v0"`,
  `kWordRuleVersionV1 = 1` / `"uax29-16.0.0-search-v1"`, `kWordRuleVersionV2 = 2` /
  `"uax29-16.0.0-nfkccf-v2"`; `kWordRuleVersion` / `kWordRuleName` now name rule 2.
  `TokenizerOptions::word_rule` (default `kWordRuleVersion`) selects rule 1 or 2, so the persisted
  tuple is (word_rule, fold, norm, strip_diacritics, max_token_bytes). Rule 2 fixes fold = kFull,
  norm = kNone, strip = 0; `tokenizer_options_valid` refuses any other rule-2 tuple and any
  word_rule other than 1 or 2. Rule 1 is unchanged byte for byte (its tests now set
  `word_rule = 1`).
- Data: NFKC_CF comes from the pinned `DerivedNormalizationProps.txt` (already in the §1 file set;
  sha256 4d4c0389...abddc equals the staged `~/g2work/ucd/16.0.0/ucd` copy and the manifest, and the
  staged UCD.zip matches the manifest's archive_sha256 c86dd81f...4eb2). `tools/gen_unicode.py`
  parses the NFKC_CF field (its `@missing <code point>` line is now applied, not declared unused)
  and emits `kNfkcCf{Stage1,Stage2,Records,Pool}`: for each code point x, E(x) = NFD(NFKC_CF(x))
  plus flags (restart point, leading/trailing non-starters of E, all-non-starter). New proofs:
  `kLongestNfkcCfCp` (18) <= `kNfDecompCp`, the stage-B reorder-buffer bound
  `kLongestNfkcCfLeadingNonStarters + kNfStreamSafeRun + kLongestNfkcCfCp + 1 <= kNfReorderCp`,
  and `kWorstNfkcCfExpansion` (11) <= the new cap `kNfkcCfExpansion` (11). The generator also
  proves that NFKC_CF of ASCII is ASCII lowercase at a restart point and that no code point yields
  more non-starters than its UTF-8 length. `kUnicodeTableVersion` is 3.
- Core: `bolt::unicode::nfkc_casefold` (`bolt_unicode_normalize.h`) is toNFKC_Casefold (UAX #44
  §5.7.5: NFD, map each code point by NFKC_CF, NFC) in two fixed-buffer stages. Stage A is NFD;
  stage B maps and composes. Each stage runs the stream-safe process on its own input; stage B
  counts in E terms and a removed code point leaves the count as it is (removing U+00AD between two
  30-mark runs would otherwise overrun the reorder buffer). Bound:
  `nfkc_casefold_bound(len) = len * kNfkcCfExpansion + 2 * (len / 16 + 1)`. `nfkc_cf_restart(cp)`
  marks where input may be cut; `nfkc_cf_removes(cp)` is true iff NFKC_CF maps cp to nothing (the
  Default_Ignorable_Code_Point set; G2CHK-1352 compares source text with them skipped). U+0345 is why stage A must reorder before mapping:
  "a" U+0345 U+0301 is "á" + "ι", not "a" + "ί".
- Tokenizer: the value is mapped unit by unit (a unit runs from one restart point to the next and
  is force-cut after `kTokenCfUnitBytes` = 64 source bytes), into a window of at most
  `kTokenizeChunkBytes - 1 + nfkc_casefold_bound(64)` = 969 bytes with a unit table of
  `kTokenCfWindowUnits` = 128 entries. A segment that began in an earlier window is rebuilt by
  mapping its units again from its first unit, so state is bounded and work is linear. Source
  ranges are exact at unit granularity and non-decreasing; two tokens from one unit ("½" -> "1",
  "2") share its range. `token_scratch_bound` for rule 2 is `max_token_bytes + 714`;
  `sizeof(TokenCursor)` grew from 2,160 B (rule 0/1 prefix) to 3,952 B (arm64 clang), and cursor + scratch for both
  rules at `kBloomWordMaxBytes` stay under `kTokenStackScratchBytes` (static_asserts for both).
  `token_cursor_init` still zeroes only the rule 0/1 prefix; rule-2 fields are set at bind.
- Tests: `test_bolt_text_tokenize_v2` (conformance of nfkc_casefold over every scalar against an
  independent reader of DerivedNormalizationProps.txt; restart-point soundness; WordBreakTest on
  the 1,182 NFKC_CF-stable lines, 100%; the ticket's examples; ASCII byte-identity with rule 1; a
  reference model; window-size invariance 1..256; forced unit cuts), plus `check_nfkc_casefold`
  and `check_tokenize_v2` in `tests/fuzz/unicode_fuzz_checks.h` (seeded GTest and libFuzzer).
- Bench (`bench_text_tokenize`, Release, Apple M-series, 96 B rows, 1 thread, shared host, two
  runs): mixed Polish/German/Greek/CJK rows 12.1-14.2 ns/B under rule 2 against 5.8-6.0 ns/B under
  rule 1, about the cost of rule 1 with NFC + strip_diacritics (12.4-14.4 ns/B). ASCII rows take
  the shared ASCII path (2.0 ns/B under both). The forced general path on ASCII is 7.9-8.5 against
  5.9 ns/B.
- Known effects of rule 2: see the `bolt_text_tokenize.h` header. NFKC_CF removes no Mn, so
  "kradzież" does not match "kradziez"; diacritic folding would be a later rule.
- CI (bolt PR #7, CI only; run 48027883106): `windows-msvc` built `bolt_unicode_tests` and ran
  `ctest -L unicode` green, 14 of 14 including `test_bolt_text_tokenize_v2`. As on main, the full
  MSVC build still fails outside bolt::unicode. `unicode-asan-ubsan-fuzz` (ASan + UBSan ctest and
  60 s per libFuzzer target) passed. `linux-clang` built and passed every test; only the perf gate
  failed, as it already does on main (run 47980236131). `macos-clang` failed only
  `BoltHttpClient.StreamDeadlineIsRenewedByProgressButBoundsAStall`, a timing test of the HTTP
  client that this change does not touch.
