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
