# Bolt Decision Log

## Why each design decision was made, with references.

Each entry records the problem, the choice, and the microbenchmark that
supported it. The measurements are isolated single-operation timings on one
machine — they justify the decision that follows them, and are not end-to-end
speedups. See [`BOLT_PERFORMANCE.md`](BOLT_PERFORMANCE.md) for methodology.

---

### Decision 1: Arena allocation instead of malloc/shared_ptr

**Problem:** Arrow uses `std::shared_ptr` for every buffer, requiring atomic
increment/decrement on every copy/destroy. In a pipeline with 8 operators
processing 100K batches/sec, that's 1.6M atomic ops/sec pure overhead.
Arrow's `MemoryPool` wraps `malloc` which contends across threads.

**Decision:** Per-thread bump allocators (arenas) that reset per morsel epoch.
Allocation is pointer arithmetic (~3ns). Deallocation is a pointer reset (~5ns).
No per-object refcounting. No cross-thread allocator contention.

**Measured:** 2.6 ns arena bump vs 24,982 ns malloc+free, for 16KB
allocations.

**Precedent:** Game engine frame allocators (Venus), Chronicle Queue off-heap
allocation, LMAX Disruptor pre-allocated ring buffers.

---

### Decision 2: Double-buffered clone-on-write (Venus tick-tock)

**Problem:** Arrow buffers are immutable. Any mutation requires allocating a
new buffer, copying all data, modifying, then freezing. For CDC/streaming
workloads modifying 3 of 20 columns per batch, this copies 17 columns
unnecessarily.

**Decision:** Two physical buffers per batch. Read from epoch 0, write to
epoch 1. First write to a column triggers a single memcpy (clone-on-write).
Subsequent writes within the epoch are direct pointer writes. Epoch swap
is an index flip (~1.3ns).

**Measured:** Dirty mask COW for 3/20 columns: 40.5ns (vs 76.5ns Arrow
equivalent of 3x new array + RecordBatch reconstruction).

**Precedent:** Venus ECS `entity_db` with `MARK_DIRTY` macro, game engine
double-buffered simulation state.

---

### Decision 3: Multi-format columns (Flat/Constant/Dict/Sequence/View)

**Problem:** Arrow has one physical representation per logical type. A column
where all 16K values are 42 still stores 16K × 8 bytes. A dictionary-encoded
column must be materialized to flat before most compute kernels can operate.

**Decision:** Five physical formats that the execution engine operates on
directly. A constant column is a single value + length. An aggregation over
a constant column is a single multiply, not a 16K-element loop.

**Measured:** Constant column scan: 0.7ns for the folded multiply, vs 1,783ns
to iterate every row of the equivalent flat column. Different amounts of work
— the constant format avoids the scan rather than speeding it up.

**Precedent:** DuckDB Vector (Flat, Constant, Dictionary, Sequence, FSST),
QuestDB Symbol type (dictionary + optional bitmap index).

---

### Decision 4: Inline column statistics (64-byte ColumnStats)

**Problem:** Arrow IPC has column stats in serialized metadata, but
in-memory Arrays carry nothing. Every filter/join scans blind. There's
no way to skip a morsel because all values are below the filter threshold.

**Decision:** Every BoltColumn carries a 64-byte ColumnStats block inline:
min/max (zone map), null_count, distinct_count, cardinality class, sort
order, string-specific stats. Computed on ingestion, propagated through
filter/project. One cache line, always present.

**What it enables:**
- Zone map skip: `WHERE price > 100` on max=50 → skip entire morsel
- Join strategy: low cardinality → hash join, sorted → merge join
- Null fast-path: `all_valid` → skip validity bitmap checks
- Encoding promotion: `distinct_count == 1` → auto-promote to Constant

**Precedent:** DuckDB zone maps, Parquet row group statistics, QuestDB
symbol capacity/cache hints.

---

### Decision 5: Branchless inner loops with micro-adaptive dispatch

**Problem:** Branch mispredictions cost 10-20 cycles. At 50% selectivity
(worst case for predictors), a branching filter on 16K rows wastes
~120K cycles. But at extreme selectivities (<20% or >80%), the predictor
is accurate and branching is actually faster because the CPU can speculate
past the branch.

**Decision:** Two kernel variants for each operation: branchless (predicated
execution via `count += (data[i] > scalar)`) and branching (traditional `if`).
The dispatcher estimates selectivity from ColumnStats zone map and chooses
the appropriate kernel. This decision happens once per morsel per column,
not per row.

**Precedent:** Pirk et al. "Database Cracking: Fancy Scan" (DaMoN 2014) for
predicated execution. Pearce, Mohr-Daurat, Pirk "White-Box Micro-Adaptive
Query Processing" (ICDE 2025) for runtime kernel selection.

---

### Decision 6: Lock-free SPSC channels for inter-operator transit

**Problem:** Chukonu's MorselQueue uses a Vyukov bounded MPMC queue which
requires CAS operations on both push and pop. For linear pipeline stages
(one operator feeding the next), this is unnecessary — there's only one
producer and one consumer.

**Decision:** SPSC (single-producer single-consumer) ring buffer for linear
stages. No CAS on either side — producer owns `wpos_`, consumer owns `rpos_`.
MPSC for fan-in. Cache-line padded to prevent false sharing.

**Measured:** SPSC 17.2ns/op vs mutex queue 439ns/op. 25.5x faster.

**Precedent:** LMAX Disruptor, Venus job system ring buffer, Chronicle Queue
sequence-based publishing.

---

### Decision 7: Zero external dependencies

**Problem:** Arrow C++ on Windows requires ~200GB of toolchain (vcpkg,
protobuf, gRPC, thrift, boost, zlib, brotli, snappy, lz4, zstd, utf8proc,
re2, etc). Build times are hours. The dependency graph is fragile.

**Decision:** Bolt uses only C++20 standard library headers: `<cstdlib>`,
`<cstring>`, `<atomic>`, `<array>`, `<cassert>`, `<cstdint>`, `<cstddef>`.
Arrow interop is optional (`BOLT_ENABLE_ARROW_INTEROP`). The Arrow C Data
Interface structs are defined inline (they're just C structs, no library
needed). FasterAPI (vendored) provides networking when needed.

**What we give up:** Direct use of Arrow compute kernels (replaced by Bolt
kernels), Arrow Flight (replaced by Bolt Wire Protocol over FasterAPI),
Arrow Parquet reader (thin wrapper or own implementation).

---

### Decision 8: QuestDB-style sidecar indexes

**Problem:** Arrow columns have no attached acceleration structures. DuckDB
builds zone maps at the storage layer but doesn't carry them through the
pipeline. If a dictionary column is used in a WHERE clause, there's no
bitmap index to accelerate the lookup.

**Decision:** Optional sidecar index attachment points on BoltColumn: bitmap
index (for dictionary filter), bloom filter (for semi-join reduction), hash
index (for join probe), sort permutation (for order-by). All arena-allocated,
all freed automatically at epoch boundary.

**Precedent:** QuestDB Symbol INDEX (bitmap index on dictionary columns,
stored separately from data, optional per-column). Venus BH-tree (spatial
sidecar index, pre-allocated pool, reset per frame).

---

### Decision 9: German-style string views (Umbra/Polars)

**Problem:** Arrow's original string type stores all data contiguously with
an offset buffer. Appending, filtering, or gathering strings requires
copying variable-length data. High cache miss rate for long strings.

**Decision:** 16-byte inline string views. Strings ≤12 bytes are fully
inline (4 prefix + 8 data, no pointer chase). Longer strings store a 4-byte
prefix + buffer reference. Comparison: check length, then 4-byte prefix
(resolves >99% of distinct-string comparisons), then full compare only
if prefix matches.

**What it enables:**
- Filter/gather on strings is always a 16-byte copy, regardless of string length
- Prefix comparison resolves most equality checks without indirection
- Dictionary encoding uses views internally, no string data duplication

**Precedent:** Polars polars-arrow string type, DuckDB string_t, Arrow
StringViewArray (added to spec after Polars demonstrated the benefit),
Umbra/Hyper DBMS.

---

### Decision 10: Predicated dual-output partition (for hash join build)

**Problem:** Hash join build requires partitioning probe keys by hash into
buckets. The classic branching partition mispredicts at ~50% per bucket
boundary. For 8-way radix partition, every element hits a branch.

**Decision:** Predicated dual-output partition from Pirk (2014). Write to
BOTH output buffers speculatively, advance only the correct cursor. The
speculative write is harmless (overwritten next iteration) and the branch
predictor is never involved.

Extended to indexed variant (tracks original row positions for join output)
and multi-way radix scatter (pre-computed histogram + scatter loop).

**Precedent:** Pirk et al. "Database Cracking: Fancy Scan" (DaMoN 2014),
verified by Haffner et al. "Analysis and Comparison of Database Cracking
Kernels" (DaMoN 2018) which confirmed predicated is selectivity-independent
while branching is up to 7x slower at 50%.

---

### Decision: word / phrase / regex-search column kernels (G2CHK-1198, 2026-11-16)

**Problem:** logs (and tick symbol search, LIKE pushdown) need token containment
over a Utf8 column; `LIKE '%gif%'` matches `gifs`, and `regex_search` is the
backtracker with no alternation.

**Decision:** `bolt_text_search.h`. One word rule, `[A-Za-z0-9_]` (bytes >= 0x80
separate words). A pattern is an exact byte string whose word-byte ends sit on
word boundaries (word = one-word phrase; separators must be the same bytes, as
VictoriaLogs). Case-sensitive: `bytes_find` candidates then the boundary check;
ASCII case-insensitive: first-byte (both cases) filter then a folded compare.
Regex: `re2_search` (the Thompson NFA with a thread seeded at every position,
first Match ends the scan; `re2_full_match` is the same loop, `search=false`),
behind a required-literal prefilter (`regex_required_literal`: none with a
top-level `|` or `(?`). All filters take and return selection vectors.
**Not done:** SIMD for the case-insensitive path; Unicode word characters.

### Decision: Int64 column % literal array kernel (G2CHK-1198, 2026-11-16)
`mod_lit_nz_i64(a, n, d, out)` in bolt_numeric.h: `x % d` with the sign of the dividend, false for d = 0 and d = -1 (the
caller's scalar rules). The ns-scale minute / hour / day widths join the unrolled `div_lit_i64` divisors. Why in Bolt: the
vectorized Compute lane has no Mod arm of its own, and time_bucket lowers to `ts - ts % W`. Not done: the columnar JSON-path
extraction kernel (item 2 of the lane). Stream pruning removed JSON from the declared-field queries, and a column kernel needs
the Compute lane to emit a validity bitmap for a vectorized root, which it does not yet (every vectorized root is null-free by
precondition); the scalar `json_path_lookup` still validates the whole document and then re-walks it (27% jp_skip_value in
G1's profile).

### Decision: columnar JSON path extraction with validity; one-pass one-key lookup (G2CHK-1198, 2026-11-16)

`bolt_json_column.h`: `json_column_extract_i64` / `_f64` (Utf8 column + compiled JsonPath -> typed column + validity bits and the NULL count) and `json_column_exists`, over rows [0,n) or a selection vector, on json_path_lookup's skip scanner (no tape, no DOM, no copies). A row is NULL for a malformed document, a missing path or a wrong type (strict integer).

Closes the "scalar lookup validates the whole document and then re-walks it" note above: for a one-key object path `json_path_lookup` is one pass (`jp_root_member`), the answer identical to `json_path_lookup_generic` (kept for multi-segment and index paths and as the test reference), including malformed tails and the depth limit at its edge. `jp_skip_value` gained `depth0` / `limit` parameters for that. String skipping is a memchr with a backslash check: 35 ns per 52-byte document against 48 for a byte loop and 52 before this change. Test: `test_bolt_json_column` (random, mutated and deep documents against the generic lookup).

### Decision: word-filter algorithm tags, and the cross-tag rule (G2CHK-1353, 2026-12-06)

**Problem:** the per-page word filter (`bolt_text_bloom.h`, G2CHK-1198) persists a hash that "never changes without a new
algorithm tag", but nothing named the tag or said how a second word rule (the Unicode tokenizer, G2CHK-1351) could sit next to
the first in one column.

**Decision:** `BloomWordAlgo` is a persisted registry. Tag 0 is "no filter"; tag 1 `kBloomWordsAsciiV1` ("bloom-words-ascii-v1",
word rule `ascii-word-v0` in CONTRACT.md §10) is the G2CHK-1198 rule and is fixed for good: `[A-Za-z0-9_]` words, ASCII-folded,
64-byte prefix, `hash_bytes_wyhash3_v1`, 0 stored as 1. Its hashes are pinned to literal values from b4fef1e in
`test_bolt_text_bloom` (`V1HashGoldenFromMain`). A registered rule never changes; a new rule, fold or hash is a new tag. Tags
are dense (1..`kBloomWordAlgoMax` are all registered), so a consumer can static_assert its own per-tag table over them. To add
one: a rule struct (`kTag`, `add_bytes`, `query_hash`), its enumerator and name, a case in each switch, `kBloomWordAlgoMax`
raised. Writers take the tag from configuration and the storage engine persists it with the filter; readers dispatch on the
stored tag, never on their own default; an unknown tag admits every page.

**Cross-tag rule:** a query is hashed under one rule, the column's declared tag (`BloomProbe::tag`), and tests only pages whose
stored tag answers for that rule (`bloom_tag_answers`). Today a tag answers only for itself, so a page of any other tag admits.
Two rules disagree on what a word is: a folding rule turns "Straße" into "strasse" while v1 stores "stra" and "e", and UAX #29
keeps "foo.bar" whole while v1 cuts it, so a word that one rule makes says nothing about a page filtered under another, even
when the word is pure ASCII. Probing every page under every tag that can hash the word (the first cut of this ticket) gives
false skips in both directions once a second rule exists (`CrossTagPageAdmits`). A pair may join the table only with a proof
that the page rule keeps every token the query rule makes, and then the probe must also carry the page rule's hashes. Cost: a
column re-declared to a new rule reads its older files unpruned until compaction rewrites them under the new tag.

**Not done:** the Unicode tag itself (phase 2, after G2CHK-1351). Done below.

### Decision: word-filter tag 2 is word rule 2 (G2CHK-1353, 2026-12-15)

**Problem:** the v1 filter keeps no non-ASCII word ("kradzież" is stored as "kradzie"), so a Polish search can never prune.
Word rule 2 (`uax29-16.0.0-nfkccf-v2`, G2CHK-1393) is the default search rule for new indexes; its pages need a filter whose
words are rule 2 tokens.

**Decision:** tag 2 `kBloomWordsUnicodeV2`, name `bloom-words-uax29-nfkccf-v2`, fixed for good. Its words are the tokens of
`tokenize_next` under exactly `kBloomV2TokenOptions` = {word_rule 2, fold kFull, norm kNone, strip_diacritics 0,
max_token_bytes 64 = `kBloomWordMaxBytes`} (the only tuple rule 2 accepts at 64): toNFKC_Casefold of the whole value (pinned
UCD 16.0.0), UAX #29 words under `kSearchWordTailoringV1`, a segment is a token iff it holds L*/Nd/Nl/No/Pc, cut to 64 bytes at
a code-point boundary (a longer word is a prefix test, a necessary condition as for v1). Each token's bytes go through
`hash_bytes_wyhash3_v1` unchanged, 0 stored as 1. A query word is answerable iff rule 2 cuts it, alone, into exactly one token
spanning all its bytes (`query_hash`); otherwise it is not hashed ("foo.bar", "½", a trailing comma), and the storage engine
refuses it by name. Pinned in `test_bolt_text_bloom` `V2HashGolden` (computed at this commit; seven of its ten row hashes are
the v1 values pinned from b4fef1e, since rule 2 equals rule 0 lowered on ASCII).

The writer keeps a `TokenCursor` and `kBloomV2Scratch` (778) bytes on the stack per row (static_assert against
`kTokenStackScratchBytes`); no heap, bounded by `nfkc_casefold_bound(n)` tokens per row.

**Cross-tag rule kept:** v1 and v2 hash identical values for ASCII words, yet they still answer only for themselves: a v1 page's
non-ASCII text is cut differently (v1 "Straße" -> "stra", "e"), so a v2 "strasse" probe of a v1 page would skip it falsely
(`V1V2PagesSideBySide`). A column re-declared to v2 (marbledb `alter_table_columns` allows the text_index move, test
`V1ColumnRedeclaredToV2`) reads its v1 files unpruned until compaction rewrites them.

**Cost (review measurement, Release -O2 -DNDEBUG, a 4,096-row page through `words_add_offsets_algo`, best of 20):** ASCII log
rows tag 1 371.7 ns/row, tag 2 391.9 ns/row (+5%, the tokenizer's ASCII fast path); Polish rows tag 1 331.8 ns/row
(0.51 GB/s), tag 2 1,854 ns/row (0.09 GB/s), 5.6x. Query word hash: tag 1 4-11 ns; tag 2 13-17 ns for an ASCII word,
70-74 ns for kradzież / KRADZIEŻ. Writers run on flush / compaction workers, not an ACK path; the cost is word rule 2's
NFKC_Casefold (mixed text 70-83 MB/s in the rule 2 bench), the architecture's price rather than a defect. The logsboard
has_word before/after timing (G2CHK-1353 acceptance) waits on chukonu sending rule 2 terms (G2CHK-1352).
Reproduce with `benchmarks/bench_text_bloom` (review: writer per tag on ASCII log and Polish rows over 4,096-row pages,
query hash per tag and word; best of 20). An independent -O3 review run gave the same shape: ASCII tag 1 447 MB/s vs tag 2
402 MB/s (-10%), Polish tag 1 443 MB/s vs tag 2 86 MB/s (5.1x).

**Not done (other tickets):** callers that cut query words under rule 2 (chukonu lower_mdb_pushdown / marbledb_scan_bapi,
G2CHK-1352); the cross-surface conformance row for tag 2 (Gestalt2 `selectors_for`, G2CHK-1357 follow-up).

### Decision: has_word / has_phrase under a named word rule (G2CHK-1352, 2026-12-15)

**Problem:** `bolt_text_search.h` (G2CHK-1198) defines a word as `[A-Za-z0-9_]` and folds ASCII only, so
`has_word_ci(text, 'kradzież')` cannot be asked and `has_word_ci(text, 'kradzie')` hits "Kradzież".

**Decision:** `bolt_text_word_search.h` compiles a `WordSearchPattern` under a word rule it records: rule 0
`ascii-word-v0` is the G2CHK-1198 search unchanged (`token_match_one`), rule 2 `uax29-16.0.0-nfkccf-v2` (the default of
`bolt_text_tokenize.h`) tokenizes the pattern once and every row it cannot decide on the ASCII path. Everything is compared
in the MAPPED value (toNFKC_Casefold, as the tokenizer maps it unit by unit; `token_mapped` gives each token's mapped range
and the unit to re-map from): a match is k consecutive row tokens whose folded bytes equal the pattern's k tokens, whose
mapped gaps equal the pattern's mapped separators, with the mapped row before the first ending with the pattern's leading
separator and after the last starting with its trailing one. Case-sensitive adds one condition per word: the row token's
source bytes equal the pattern word's (both narrowed to the code points the token's mapped bytes come from: the tokenizer's
source ranges are unit-grained, and a space before U+0345 or a Hangul medial jamo shares the token's unit) once the code
points rule 2 removes (`unicode::nfkc_cf_removes`, the
Default_Ignorable set) are skipped on both sides. So rule 2's identity, "compatibility variants match and default-ignorables
vanish", holds for phrases as for words (NBSP, U+3000 and U+FF0D separate as ' ', ' ' and '-'; Polish legal text puts NBSP
after one-letter words and in "art. 278", "§ 1"); a case-sensitive answer is always a case-insensitive one; and which unit a
removed code point is attributed to (before or after a space) never shows in an answer. A phrase with no word is a substring
search of the mapped pattern in the mapped row; a pattern that maps to nothing is refused (kEmpty). On ASCII text this is
exactly rule 0's answer, so an ASCII pattern on an ASCII row keeps rule 0's SIMD path (test `AsciiRowsAnswerAsRule0` drives
both paths); a case-sensitive search rejects a non-ASCII row that lacks its longest word's source bytes and holds no removed
code point without tokenizing it. The row matcher is a shift-and over at most `kWordSearchMaxTokens` (128) pattern tokens,
cursor and scratch on the stack (`kWordSearchStackBytes` within `kTokenStackScratchBytes`). Rule 1 is refused by name: its
identity includes an option tuple that belongs to an index declaration.

**Alternatives rejected:** comparing the raw row with the folded pattern bytes (not a filter: the row is neither folded nor
normalised, see the tokenizer header); phrases as token sequences with any separator (changes the G2CHK-1198 answers:
`has_phrase_ci('IMAGES HM')` must not hit "images/hm"); separators as raw source bytes (the first version of this branch,
rejected in review: `has_phrase_ci('kradzież w domu')` missed "Kradzież w<NBSP>domu", and "foo<SHY> bar" / "foo <SHY>bar"
answered differently because the soft hyphen is attributed to the unit before it; the worry that a mapped separator could
become a word cannot happen, since a gap is by construction a non-token stretch of the mapped text); case-sensitive as the
row token's raw source range (same attribution leak: "gif<ZWSP> x" lost `has_word(s,'gif')` while `has_word_ci` kept it);
refusing a pattern whose words share one unit ("½" -> 1, 2: the mapped ranges handle it).

**Cost (`bench_text_word_search`, Release, Apple M, 96 B rows, 2026-12-15):** ASCII rows, rule 2 against rule 0:
has_word 0.12 against 0.08 ns/B (the `utf8_is_ascii` scan, then `token_match_one`), has_word_ci 0.24 against 0.21,
has_phrase_ci 0.34 against 0.30. Polish rows that hold the word: 4.3-7.7 ns/B (tokenized). Polish rows that do not:
case-sensitive 0.53 ns/B (prefilter), case-insensitive 7.9 ns/B (tokenized): a case-insensitive row prefilter is
G2CHK-1402. Polish rows where the phrase occurs ("polish hit", the phrase hit path: separators re-mapped between tokens):
rule 2 has_phrase 6.5 ns/B, has_phrase_ci 6.3 ns/B (has_word 5.8). The ASCII-row overhead of rule 2 (the separate
`utf8_is_ascii` pass, has_word 0.114 against 0.073 ns/B on the second run) is tracked on G2CHK-1402 too. Page filters:
tag 2 (word rule 2, decision above) exists since G2CHK-1353, but its callers do not yet hand it the words of a rule-2 search
(chukonu G2CHK-1353 #5402); a rule-2 search over a tag-1 column is answered unpruned (owner ruling 2026-12-17, G2CHK-1356
#5404), and a rule-0 word is never probed against a tag-2 page (`bloom_tag_answers`).

**M is unit by unit:** the mapped value is the concatenation of the NFKC_CF units' mappings. It equals whole-value
toNFKC_Casefold except after a forced unit cut (a run of non-starters over `kTokenCfUnitBytes` source bytes, G2CHK-1393),
where the two can differ; the search follows the units, as the tokenizer and the index do (test `ForcedUnitCutIsUnitByUnit`).
The differential runs on short rows and on rows of 300+ bytes that cross tokenizer chunks, CF windows and unit cuts
(`UnicodeDifferentialLongRows`); `CaseSensitiveSelfMatch` checks that a row holding the pattern verbatim between separators
is always a case-sensitive hit.

### Decision: realtime threads and audio workgroups live in bolt::thread (MM-4, 2026-12-17)

**Problem:** `ThreadQos::Latency` is macOS USER_INTERACTIVE QoS (or Windows HIGHEST priority), not a realtime policy.
music-maxxing's audio thread needs a guaranteed computation slice every buffer period, and its parallel DSP workers
must be scheduled with the CoreAudio IO thread (audio workgroups). Its research (music-maxxing
`docs/research/2026-12-17-bolt-for-audio.md` §1.3, `2026-12-17-chukonu-audit.md` §4.3/§7C) put this in Bolt so every
consumer gets it.

**Decision:** a separate header `bolt/thread/bolt_thread_realtime.h` beside `bolt_thread_qos.h`, not a third
`ThreadQos` enum value: realtime needs parameters (period, computation, constraint), a leave call and a token, which
the enum-only `thread_qos_apply_current` cannot carry. macOS uses THREAD_TIME_CONSTRAINT_POLICY with exact readback;
Linux SCHED_FIFO (SCHED_DEADLINE maps the parameters better but needs a raw syscall and is refused in most
containers); Windows MMCSS "Pro Audio" via the system `avrt` library (no external dependency, Decision-7 holds).
Workgroups take an opaque `void*` so the public header carries no SDK types. The Scheduler gets generic cold
`on_worker_start` / `on_worker_stop` hooks rather than a dependency from the header-only core on `bolt::thread`.
Arena prefault/lock is a free function over new read-only `Arena::block_base/block_size` accessors; it does not
change allocation behaviour.

**Not done:** a wake-up jitter bench (MM-4 optional); `WorkerThreadPool` (api/core) has no worker hooks yet.
Contract: [THREAD_REALTIME.md](THREAD_REALTIME.md).

### Decision: Device::Metal is appended to bolt::Device; Metal is the Mac GPU path (MAXX-106, 2026-12-21)

**Problem:** the bolt::compute device layer (`include/bolt/compute/device.h`) needs a device id for Apple GPUs.
`bolt::Device` had CPU=0, Vulkan=1, CUDA=2, ROCm=3, and those values are stored in `Tensor::device` and tested
for their numbers (`test_bolt_tensor`). On a Mac, Vulkan works only through MoltenVK.

**Decision:** append `Metal = 4`; no existing value moves. Metal is the native Mac GPU path, written in
Objective-C++ against the system Metal framework (no metal-cpp, so Decision-7 holds), kernels compiled at open
with `MTLMathModeSafe`. MoltenVK is used only to run Bolt's Vulkan code and tests on a Mac; Vulkan's real targets
are Linux and Windows GPUs. This follows Venus decision 160 (Metal native, no MoltenVK features). The old
`bolt_compute.h` GEMV table gains no Metal slot: `table_for(Device::Metal)` reaches the hard-failing
`device_not_implemented` like any other unimplemented slot; Metal work goes through the device layer.

**Consequence:** any `switch` over `bolt::Device` outside Bolt needs a `Metal` case (none existed in Gestalt2,
marbledb, chukonu or boltapi at the time of this change). Research note:
`docs/research/2026-12-21-compute-device-layer.md`.

**Trade-off (the design-log record for the device layer):** `include/bolt/compute/device.h`, target `bolt::device` (music-maxxing D1, stems plan
`docs/research/2026-12-21-stems-pure-cpp.md`). Chosen: POD `DeviceCtx` with a `DeviceOps` function-pointer table
filled once at `device_open`, `Buf` handles, bounded `Stream`s of recorded ops submitted as one command buffer
(Metal) / one command buffer + fence (Vulkan) / in order on the Scheduler (CPU). Buffers bound whole on Metal;
on Vulkan each op binds the sub-range it touches (MAXX-112, so one weight blob may pass maxStorageBufferRange),
offsets in push constants. The CPU backend is the default and always present; Metal (`BOLT_BUILD_METAL`, Apple) and Vulkan
(`BOLT_BUILD_VULKAN`) are compile-time options and are probed at run time. Alternatives: a virtual `Backend`
interface (banned: no virtuals); per-op immediate dispatch like `bolt::vulkan::Context::matmul_dequant`
(one `vkQueueWaitIdle` per op, which is what a 200-op model forward cannot afford); MoltenVK as the Mac GPU path
(rejected, Venus decision 160: Metal is native, MoltenVK is for testing the Vulkan code on a Mac); metal-cpp
(an external dependency; Decision-7).

Why: the same stream records on every device, the result is the same bits per device and build at any worker
count, and absent hardware is a clean `Unavailable`, never a silent fallback. What would flip it: a workload that
needs concurrent streams on one device or GPU-side scheduling (Metal indirect command buffers); the table shape
would hold, the stream would grow a queue/event model. Notes in `docs/research/2026-12-21-compute-device-layer.md`.

**MAXX-112 (2026-12-21), review fixes to the device layer.** (1) Vulkan axpy is correctly rounded by an exact
fma emulation from adds and multiplies instead of GLSL `fma`, which the spec lets round twice; every backend is
now bit-equal for all four ops. Alternative rejected: a cross-device tolerance relative to |a*x|+|y| (it would
keep a device-dependent axpy for no speed gain: axpy is memory-bound). (2) A timed-out wait leaves the stream
Submitted; reset and destroy wait again; Vulkan staging tracks its copy in flight. (3) Vulkan binds sub-ranges
and caps one op's range at `caps.max_binding_bytes`, refused at record time. (4) The instance enables
`VK_KHR_get_physical_device_properties2` for the portability subset. (5) One thread at a time is now in
device.h and enforced by an atomic busy flag (overlapping calls get BadState) rather than a queue mutex and
per-stream staging: the layer stays lock-free and a caller that wants sharing serialises or opens a context per
thread. What would flip (5): a real workload with two producers on one GPU queue.

### Decision: the backtracking regex tries every repetition of a group (G2CHK-1487, 2026-12-27)

**Problem:** `regex_search` ran a repeated group's body as an isolated sub-match and kept its first way through, so
`([^ab ]+){2}$`, `((?:B?)+)a` and `^a(a{1,2}){2}` missed texts they match, and failed attempts left captures behind.

**Decision:** one matcher for all patterns (`kernels/detail/bolt_regex_match.inc`): a loop over the nodes with an explicit stack
of choice points in the frame, replacing the recursion. Trying everything makes nested repeats exponential, so failed (group,
repetition, position) states are remembered in frame memory, as RE2's BitState does. The loop is compiled three times
(`RegexWay`): no stack when no choice is ever taken back, a small stack without a repeated group, everything with one.
**Skipping ends that cannot match** (`bolt_regex_follow.inc`): the compiler works out which bytes can follow each atom, and the
matcher only stops at ends one of them follows. `(\w+)=` pushes nothing, `(.*?)$` runs to the end in one pass. This is what keeps
patterns without a repeated group no slower than the recursion was (0.05 to 1.0 of its time), and gives a repetition of
`((\w+)=(\w+)&?)+` 10 stack words instead of 24.
**Counts:** with (m..n) repetitions done, failing at a position with c of them means failing there with more, so `{m,n}` keeps the
fewest that failed per position (`kRegexSeenSlots`) and not a bit per count. The m that must match need one state each.
**Empty repetitions:** after one empty copy of a counted group, RE2's remaining copies are empty too, with the same captures, when
the body has no lazy quantifier and no anchor (`kEmptyLast`). The group ends there: walking them took max_rep steps and stack
entries, and in a group inside another counted group the two counts multiplied (`((a?){0,16}b?){0,17}b$` was exhausted on "a").
With a lazy quantifier or an anchor in the body the copies differ, so each is walked and keeps its own bit.
**Bounds**, all loud (`MatchResult::exhausted`): per start 65,536 + 64 steps per byte; per search another 128 x counts x length,
at most 2^26 (under a second on an M5); 4,096 stack words; 47 KB of frame, only for patterns with a repeated group. Still
exhausted: 50 or more mandatory repetitions of a body with several ways to split (`(\w{1,10}\s?){200}` on 1,200 bytes of
one word), and more than about 300 to 1,300 repetitions, by the choices in one.
**Captures of an empty repetition** follow the flavor: RE2 drops one after the mandatory copies (`(a*)+` on "aa" captures "aa"),
Java keeps it (""). RE2 also never repeats a lazy choice at one position (`kLazyOnce`). Oracles: Go regexp, `java.util.regex`,
Python `re` (`tests/gen_regex_backtrack_cases.py`).
**The compiled blob:** `regex_compile` sets every byte, padding ruled out by a `static_assert`, because chukonu's plan digest hashes it.
**Accepted costs:** compiling takes 34 ns against 19 for a one-character pattern and 216 against 63 for
`^((\w+)\s*=\s*([^;]*);?\s*)*$`; it runs once per plan, and per row only in `parse_url` with a key. `^` alone is up to 1 ns slower
per search (3.8 against 3.0 ns). `^$` was too, until patterns that begin with `$` stopped trying starts further than a line
terminator from the end: 1.4 ns against 3.3 on 5 to 13 bytes. On an empty text `^$` and `$` stay up to 0.9 ns
slower (4.4 against 3.6, 3.75 against 3.4).
**Not done:** alternation (G2CHK-1133; it has to revisit `kEmptyLast`, since `(|a)` matches "" before it takes text); Java's stale captures of a fixed-length repeated group inside another repeated group.
**What would flip it:** a captureless caller should prefer the linear `re2_search`; a capture-tracking NFA would replace this one.
