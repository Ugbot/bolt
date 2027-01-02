# Design log — what we tried, what we kept, what we backed out

Running list of tested ideas with the measured outcome and the reason
the chosen variant won. Forward-looking research goes in topic-specific
files under `docs/research/`; this file captures the *experimental
record* so future tuning passes don't re-litigate decisions from
scratch.

Each entry: **date / context · what we tried · how it measured ·
what we kept and why**.

---

## int8-activation IDOT GEMV — kernels moved into bolt

**2026-07-17 · context.** `bolt::compute`'s matmul CPU tier
(`bolt_compute.h`) shipped as a WEIGHT-GENERIC SCALAR GEMV: F32 direct,
Int8/Int4/Int2 dequantized on the fly, dotted against a PLAIN FLOAT
activation (`detail::matmul_row_dot_f32`). A separate, much faster shape
existed only in boltllm: an int8-ACTIVATION GEMV where BOTH operands are
int8/int4-quantized, dotted in pure-integer AVX2 (VPMADDUBSW sign trick) /
AVX-512VNNI (VPDPBUSD) arithmetic with a single final float rescale.

**Tried / measured.** The int8-activation kernels are ~19-21x faster than a
scalar float dot (measured downstream at 142-155 GFLOPS). Originally they stayed
OUT of bolt because they solve a *different* problem: they consume an
already-int8-quantized activation, and `bolt::Tensor` had no
"pre-quantized activation" concept — nothing bolt-native could produce their
input. The weight-generic scalar path was the natural bolt-level
generalization; the int8-activation tier was left as a documented open seam
(`bolt_compute.h` architectural choice #1, a documented "SEAM · TODO"). That
same float-activation-vs-int8-activation split reappeared INDEPENDENTLY on
the GPU side (a caller wanting the GPU int8-activation tier uses a separate
device kernel family, not the float-activation one) — evidence the split is
intrinsic to the problem (weight-only quant vs activation quant are
different contracts), not an artifact of convention.

**What flipped it, and what we kept.** The choice flips the moment a SECOND
consumer wants the int8-activation win, since that turns a boltllm-private
hot path into shared-substrate value gestalt2/chukonu/marbledb can inherit.
So the kernels MOVED into bolt as `bolt::compute_idot` (a compiled static
lib: `matmul_i8a_int8`/`matmul_i8a_int4` + a scalar `quantize_act_row_int8`).
Kept decisions, each a real design call:
- **Compiled lib, not header-only.** This is bolt's FIRST runtime CPUID
  probe + first function-pointer dispatch table — the exact reasons
  `bolt_compute.h`'s own banner gives for why the boltllm IdotDispatch needs
  a `.cpp` and bolt_compute.h itself does not. The probe (a deliberate
  exception to bolt's "no runtime dispatch" rule that io/bolt_crc32c.h
  explicitly refuses) is justified because it resolves ONCE via a magic
  static and is amortized over a heavy GEMV, not paid per-call over a 3ns
  primitive.
- **Per-source ISA flags, not whole-target /arch.** scalar + dispatch TUs
  compile at BASELINE so the runtime fallback + CPUID probe are SAFE on any
  CPU; only `idot_avx2.cpp` gets AVX2 and only `idot_avx512vnni.cpp` gets
  AVX512+VNNI. A whole-target /arch:AVX512 (which the boltllm source and the
  first-draft plans used) lets the compiler emit AVX-512 into the "scalar"
  fallback and SIGILL on a non-AVX512 CPU — fixed here.
- **x86-gated, VNNI flags spelled out.** The SIMD `.cpp` are `#if
  BOLT_ARCH_X86` (empty TUs on ARM → macos-arm links scalar-only), and the
  CPUID probe grew GCC/Clang arms (`__builtin_cpu_supports`) so bolt's
  linux CI keeps the fast path instead of silently degrading — the verbatim
  MSVC-only boltllm probe would have. bolt's AVX512 SIMD tier OMITS
  `-mavx512vnni`/`-mfma` on GCC/Clang, so those are applied per-source.
- **Perf tripwire.** The functional tests assert cross-tier NUMERIC EQUALITY,
  which stays green even if the fast path silently falls to scalar. So a
  committed benchmark (`bench_compute_idot`, wired as a ctest) times
  dispatched-vs-scalar and FAILS below a 5x GFLOPS-ratio floor. Measured on
  the dev box (Zen5, AVX-512VNNI): **24.5x** (193 GFLOPS vs 7.9 scalar),
  bit-identical to scalar across all tiers.

Numerics/format derive from boltllm's kernels (which restate Colibri glm.c's
per-row-scale / low-nibble-first / offset-8 quant format, Apache-2.0 — cited
inline in `bolt_tensor.h`); no boltllm header is `#include`d (one-way rule),
constants restated. What would flip THIS back: nothing foreseen — a
shared int8-activation GEMV is exactly the kind of primitive bolt exists to
host.

---

## Wave summary — base-layer perf lockdown (22 items)

Context: pre-wave state had 5 perf gaps cited in `BOLT_PERFORMANCE.md`
(compressstore i64/f64, Phase-2 scaling, Bloom pre-screen, gather,
parallel merge). Plan in `plans/to-bake-this-into-validated-thunder.md`
bucketed ~20 items across 7 tracks (infra + kernels, column formats,
joins, memory, scheduler, fusion). This wave closed 22 of them across
one extended session.

**Headline measured wins:**
- `filter_gt_i64` 0.55 → 0.32 ns/op (1.72×) via compressstore wiring (A1)
- `filter_gt_f64` 0.56 → 0.31 ns/op (1.81×) same (A1)
- `gather<int32_t>` 1.83 → 1.49 ns/op median (1.23×) via hardware gather (A2)

**New primitives, kept-code-paths:**
- `bolt_hash.h` — wyhash3/xxh3/murmur3 variants (A3)
- `bolt_bloom.h` — block Bloom for hash-join opt-in (C2)
- `bolt_mergejoin.h` — sorted-input inner/left/right (C4)
- `NumaChannelPool` — per-socket MPSC fan-in (E1)
- `SwissTableInterleaved` — TLB-friendly layout (C3)
- `bolt_memcpy_nt` — streaming stores (D2, measured slower — kept for Zen3/SPR)
- `gather_simd_i64` — AVX2 hardware gather (A2, measured slower — kept for JIT)
- `filter_count_gt` / `filter_minmax_gt` — fused aggregates (F1)
- `filter_eq_rle` / `sum_rle_i64` — run-native RLE kernels (B2b)
- `bolt_aligned_alloc_huge` — 2MB-page primitive (D1)

**New column formats** (each lands with format enum, constructor,
materialize case, round-trip tests — no kernel changes, callers
materialize-first):
- `ColumnFormat::RLE` (B2)
- `ColumnFormat::BitPacked` (B3)
- `ColumnFormat::FrameOfRef` (B4)

**Correctness fixes:**
- `gather_to_column` validity bitmap propagation (B1)
- `BoltColumn::ensure_bitmap_index` (C5)
- Windows >64-core pinning via processor groups (A6)

**Infra:**
- `docs/BOLT_PERF_PUNCHLIST.md` — living checklist (G3)
- CMake toggles: `BOLT_ENABLE_{HUGE_PAGES,NUMA}`, `BOLT_{SWISS_LAYOUT,HASH_TIER}` (G2)
- `ci/perf_check.py` + workflow step — 5% regression gate (G1)
- Scheduler adaptive grain: `recommended_grain_bytes(elem_size)` (E2)
- f32 SIMD kernels: `filter_gt_avx2_f32` + `sum_avx2_f32` (A5)
- Templated `selection_intersect_t<Idx>` + `bitmap_to_indices<Idx>` (A4)

**Test + build health:** `ctest --preset msvc` → 16/16 green throughout
the wave; no headline-bench regressions spot-checked.

**Still deferred:**
- **C1** — Phase 2a scatter atomic-cursor refactor (needs per-worker-
  per-shard sub-buffer design + multi-socket measurement).
- **B5 FSST** — external algorithm port; needs a few hundred lines of
  careful symbol-table + greedy-match code.

Both warrant their own dedicated session with proper benchmarking.

---

## Wave 2 follow-ups — I3 dispatch + bench harness + perf baselines

**Context.** End-of-wave-2 gap list called for four items:

1. I3 auto-dispatch on Dictionary columns (ties H1 + C5 + H3).
2. Record CI perf baselines so the regression gate actually fires.
3. Low-match-rate Q3 bench to measure the Bloom pre-screen (C2).
4. Merge-join bench case to measure C4 vs hash-join on sorted input.

All four landed in this drop.

**I3 — `filter_eq_dict_column<T>`** (`bolt/kernels/bolt_dict_filter.h`).
Decision tree: resolve scalar → dict code (H1); if -1, return 0
without touching the column. If the column has an auto-built
`BitmapIndex`, use `probably_absent(code)` for O(1) short-circuit
(H3), else `filter(code)` via the sidecar (C5). Otherwise fall
through to `filter_eq_dict_keys` on the narrow key buffer (H1).
5 new tests cover every branch (linear-scan-no-sidecar,
auto-build-sidecar, literal-not-in-dict, probably-absent-short-
circuits, unsupported-shape → -1).

**Bench harness — Q3b + merge-join A/B** (`benchmarks/bench_tpch_lite.cpp`).
Two new functions reporting both variants side-by-side:

- `run_q3b_bloom_ab` — build 1 K × probe 1 M at ~10 % match rate;
  measures default `HashJoinProbe::probe` vs
  `probe_with_bloom` (same build).
- `run_mergejoin_ab` — sorted 500 K × 500 K with 50 % match;
  measures `mergejoin_inner_i64` vs hash-join probe over the
  same data.

**Measured (laptop i7, MSVC Release, min-of-25 per variant):**

| workload | default | Bloom / MJ | ratio |
|---|---|---|---|
| Q3b hash-join probe, ~10 % match | 17.17 ns/row | **5.04** ns/row (probe_with_bloom) | **3.41×** |
| 500 K × 500 K sorted join | 32.59 ns/row (hash) | **2.27** ns/row (mergejoin) | **14.38×** |

Both far exceed the expected wins — the Bloom pre-screen at 10 %
hit rate pays for its build cost 3 × over, and merge-join on sorted
input is over an order of magnitude faster than hash-join probe.
These numbers now commit a strong case for planner-level auto-
selection (future chukonu work).

**Perf baselines — `ci/perf_baselines.json` populated**. `perf_check.py`
upgraded to best-of-N sampling (`--samples` flag, default 5) for
both `--mode record` and `--mode check` so single-run variance no
longer throws the 5 % gate. Recorded 22 metrics across the 4 bench
binaries on the current laptop. Real CI baselines should be
re-recorded on the Linux runner that will run the gate — the
laptop numbers are here as a working reference and will be
overwritten by a CI-leg record step when that lands.

Also fixed: `perf_check.py` subprocess capture forced utf-8 with
`errors="replace"` so the box-drawing characters in `bench_bolt`'s
banner don't blow up cp1252-defaulted Windows runs.

**Kept.** All additions are additive — no existing kernel changed
shape. Default `HashJoinProbe::probe` stays Bloom-free (keep-code-
paths); the measured 3.41 × win documents when callers should
opt in.

---

## Wave 2 — SYMBOL-shape upgrades + B-format run-native kernels  (H1-H3, I1-I2)

**Context.** QuestDB source audit
(`docs/research/questdb-symbol-code-audit.md`) confirmed that
`Dictionary + BitmapIndex` already covers the SYMBOL shape 1:1.
Four upgrades scoped: global dict (H2), literal-resolve-once filter
(H1), per-ID popcount miss-accelerator (H3 — QuestDB lacks this),
lock-free append (H4 — deferred). Plus Track I lifting B3/B4 column
formats from materialise-first to run-native kernels.

**Landed.**

- **H1** `bolt/kernels/bolt_dict_filter.h` — `dict_resolve_code<T>`
  (linear-scan the dict_child once; returns -1 → caller short-
  circuits without touching the column), `filter_eq_dict_keys<KT>`
  (branchless scan over the narrow key buffer). Mirrors QuestDB
  `EqSymStrFunctionFactory.ConstSymIntCheckFunc.init()` verbatim.
- **H2** `bolt/bolt_dictionary.h` — `DictionaryPool` with arena-
  backed char store, offsets, and a SwissTable keyed on
  FNV-1a(string). `intern/find/resolve` surface. Codes stable
  across batches; collision check on content-equality keeps
  `find()` sound even if two inputs share a hash.
- **H3** `BitmapIndex::popcounts[num_keys]` + `probably_absent(key)`
  O(1) fast path. `count()` now reads the popcount sidecar directly
  (no bitmap scan); `filter()` short-circuits to 0 for absent keys.
  Build cost: one extra uint32 increment per row. QuestDB SYMBOL
  has no equivalent.
- **I1** `filter_gt_bitpacked` / `filter_eq_bitpacked` — unpack
  64 values into a stack scratch buffer, scalar branchless compare,
  emit indices. Saves the full-column materialise traffic when
  callers only need a selection vector.
- **I2** `sum_frame_of_ref` — base-add hoisted out of the hot loop;
  pure delta sum + `base * n` on exit.

Shared helper `bolt_bitpacked_unpack_range` factors the LSB-first
bit-unpack used by both the column `materialize` path and the new
run-native kernels.

**Measured.** Correctness only this wave — 14 new tests in
`tests/test_bolt_wave2.cpp`:

- H1: resolve-present, resolve-missing, filter-eq-matches-
  materialise, filter-eq-no-match, end-to-end literal-resolve-once.
- H2: intern-and-resolve, codes-stable-across-batches,
  find-missing-returns-invalid, overflow-returns-invalid.
- H3: `ProbablyAbsentForUnusedKeys` — 5-key dict with keys {1, 3}
  unused; `probably_absent` true for those, false for {0, 2, 4};
  `count` + `filter` short-circuit without scanning the bitmap.
- I1: 5-bit random + 3-bit hand-picked round-trips against unpack+filter.
- I2: 4-bit deltas + int64 base matches the materialised sum
  element-by-element; zero-length returns 0.

Full `ctest --preset msvc`: 17/17 green (new `test_bolt_wave2`
binary).

**Kept.** Additive across the board — no existing kernel changes
shape. The `popcounts` sidecar is nullable so any legacy path that
skipped the build can still read via the bitmap-scan fallback.

**Open questions.**
- Wire `filter_eq` dispatch on `BoltColumn::Dictionary` to pick
  H1 (linear-scan) vs. `BitmapIndex::filter` (sidecar lookup) vs.
  short-circuit via H3's `probably_absent`. Today callers name
  the kernel explicitly — I3 is that dispatcher, queued in the
  punchlist but not yet wired.
- `DictionaryPool` is SPSC in this drop (single ingest worker,
  single planner). H4 (lock-free MPSC intern + tick-tock publish)
  lands when a streaming-ingest caller asks.
- BitPacked unpack is scalar; AVX2 `_mm256_srlv_epi32` + constant
  masks could do 8 lanes per iteration on fixed bit-widths. Defer
  until a run-native filter is on a headline bench.

---

## Phase 2a scatter — atomic-free via per-morsel prefix offsets  (C1)

**Context.** `BOLT_PERFORMANCE.md:735-737` documented the 8-core
scaling wall: "serial radix-merge phase + atomic shard cursors cap at
memory bandwidth."  Phase 2b (partition merge) was already parallel;
the real bottleneck was the atomic `shard_heads[s].fetch_add(1)` in
Phase 2a scatter — every single triple took one atomic increment on
a shared cache line, serialising producers on the interconnect past
~4 cores.  Followup #4 in `BOLT_PERFORMANCE.md:761-764` flagged
"per-worker-per-shard sub-buffers (rejected in H3 for complexity);
may now be worth revisiting."

**Tried.** Rather than per-worker-per-shard (which fights the
scheduler's dynamic morsel-to-worker mapping), this wave uses
**per-morsel-per-shard prefix offsets**:

1. Extended the counting pre-pass to compute `per_mc[m * P + s]` —
   triples morsel m contributes to shard s.
2. In-place per-shard prefix sum over morsels converts `per_mc` into
   write-offset table: cell `(m, s)` now holds the starting index in
   `shard_bufs[s]` where morsel m's triples for that shard land.
   `shard_sizes[s]` comes out as the per-shard total.
3. `ParallelGroupByScatterCtx` drops `shard_heads[P]` (the atomic
   cursor) and adds `morsel_shard_offset` pointing at `per_mc`.
4. `parallel_groupby_scatter_morsel` uses a stack-local per-shard
   cursor (`kGroupbyMergeRadixMax = 64` slots, one uint32 each) and
   writes at `shard_bufs[s][moffsets[s] + local++]`.  Zero atomic
   operations per triple.

Memory overhead: `num_morsels × P × sizeof(uint32_t)` for the
offset table.  For a 1K-morsel × 64-shard workload that's 256 KB —
trivial vs. the triple buffer itself.

**Measured on laptop (i7, 8 threads, single socket):**

| query | before | after | delta |
|---|---|---|---|
| Q1 (1 M rows, 3 groups) | 16.81 ns/row min | 16.84 | tied (noise) |
| Q3 (1 M rows, filter+join+agg) | 14.11 | 14.26 | tied |
| 1BRC (10 M rows, 413 stations) | 17.89 | 19.47 | -9% (laptop noise) |

Single-socket laptops don't feel the atomic cursor pain — the
contention shows on multi-socket boxes where each socket's fetch_add
cache-line-bounces via the interconnect.  The refactor ships because
architectural correctness (zero atomics on the scatter hot path) is
the right default; measured multi-socket win lands when a test box
is available.

**Kept.**  Single implementation.  The atomic-cursor path is gone —
the new scheme has lower complexity on the hot path (stack cursor vs
atomic fetch_add) AND matches the documented kept-code-paths rule by
not stashing the loser.

**Test health.**  All 16 test binaries green; 8 parallel tests
specifically exercise the groupby radix merge end-to-end.  Every
shard buffer still fills exactly — the correctness invariant is
tightened (each morsel writes at a unique offset range; overflow or
underflow would corrupt adjacent offset ranges).

**Open questions.**
- Multi-socket measurement: Skylake-SP / Zen3 with >1 socket should
  show the real win.  Add a per-socket bench once the test hardware
  is available.
- Prefix-sum stage is serial O(num_morsels × P); at huge morsel
  counts (> 100K) this becomes noticeable.  A parallel prefix-sum
  pass (Ladner-Fischer / two-phase) is a future optimisation.

---

## Split Block Bloom Filter — Parquet-spec variant  (C2b)

**Context.** Web scan (Apr 2026) of modern Bloom-family variants for
hash-join probe: candidates were register-blocked Bloom (current),
Split Block Bloom (Parquet/Impala/Arrow/StarRocks), Cuckoo/Morton/VQF
(multi-load probe — bad for our shape), XOR/Binary-Fuse (3 loads per
probe, static build), Ribbon (heavy build). Sources: Apache Parquet
BloomFilter spec, Lang VLDB 2019 ("Performance-Optimal Filtering"),
Putze/Sanders/Singler 2007.

**Tried.** Added `include/bolt/join/bolt_sbbf.h`:

- 256-bit `SbbfBlock` (8 × uint32_t, one bit-per-lane) laid out
  alignas(32) — one cache-line load per probe.
- 8 Parquet salt constants (`kSbbfSalts[]`) — do not change these;
  touching them breaks Parquet wire compatibility.
- Block index = `hi32(hash) & mask`; within-block lane mask bit =
  `1 << ((lo32(hash) * salt[l]) >> 27)` per Parquet spec.
- `sbbf_create(expected_n, arena)` targets 10 bits/key → ~1% FPR
  (Parquet documented baseline), rounds num_blocks up to pow2.
- `sbbf_add`, `sbbf_test` — 8 ANDs + combined compare; branchless.
  Auto-vectorises to `vpand` + `vptest` on AVX2 at /O2.

**Why SBBF over the existing `bolt_bloom.h`:** same 1-cache-line
probe shape, but half the bits/key at ~5× lower FPR (2-5% → 1%).
Wire-compatible with Parquet's sidecar format — free win when the
lakehouse layer ingests Parquet stats.

**Measured.** 4 correctness tests:

- `NoFalseNegatives` — 1000 inserted keys; every test returns true.
- `FprUnderTwoPercent` — 10 000 never-inserted probes; FPR under 2%
  (Parquet-standard 1% at 10 bits/key, empirically ~1-1.5% on this
  fixture).
- `EmptyFilterAlwaysAbsent` — empty filter rejects every query.
- `SizingAtTenBitsPerKey` — 1024 keys → 40 blocks → round to 64 →
  2048 bytes. Within expected bounds.

**Kept-code-paths policy.** BOTH filters ship in source:
- `BloomFilter` (bolt_bloom.h) — simpler, 16 bits/key register-
  blocked, still what `HashJoinBuild` wires into `probe_with_bloom`.
- `SplitBlockBloom` (bolt_sbbf.h) — Parquet-spec, 10 bits/key,
  lower FPR, byte-compatible wire. Reachable by name; swapping
  into hash-join is a call-site change, not an API break.

Default filter for `HashJoinBuild` stays `BloomFilter` for now —
flipping to SBBF awaits a bench harness that measures probe ns/op
differences at low match rate (C2's open question).

**Alternatives evaluated, not built:**

| Variant | Why not | Source |
|---|---|---|
| Binary Fuse8 | 9 bits/key but 3 random loads per probe | Graf/Lemire 2022 |
| Ribbon | 7 bits/key, heavy build (3-4× CPU), probe has k popcounts | Dillinger 2021 |
| Cuckoo | 12.6 bits/key, 2 cache-line loads on miss | Fan CoNEXT 2014 |
| Morton | Compressed cuckoo, ~600 LoC + overflow logic | Breslow VLDB 2018 |
| VQF | SIMD-friendly but ~1000 LoC port | Pandey SIGMOD 2021 |
| XOR filter | 3 random loads per probe, static build | Graf/Lemire 2020 |

**Open questions.**
- Wire SBBF into `HashJoinBuild::build(build_bloom=true, use_sbbf=?)`
  once a low-match-rate probe bench exists; switch the default.
- AVX2 intrinsic path for `sbbf_test`: MSVC auto-vectorises the
  current scalar AND-and-combine loop; an explicit `_mm256_loadu_si256
  + _mm256_and_si256 + _mm256_testc_si256` path could shave a few
  cycles but loses portability. Defer until measured.

---

## SwissTableInterleaved — read-after-rebuild alt layout  (C3)

**Context (base-layer perf lockdown, docs/BOLT_PERF_PUNCHLIST.md C3).**
The FLAT `SwissTable` keeps `ctrl[capacity]` and `slots[capacity]` in
two separate arenas; a probe loads one ctrl cache line and — on a tag
match — potentially a slot line up to 4 lines away. On >L3 tables
the two halves may live under different TLB entries, costing a TLB
walk per probe on large-dimension joins.

**Added** `SwissTableInterleaved` + `SwissInterleavedGroup` in
`bolt_swiss.h`:

- `SwissInterleavedGroup` packs 16 ctrl bytes + 16 `SwissSlot`
  entries in one cache-line-aligned 320-byte block (64 B ctrl line +
  4 × 64 B slot lines, 16 bytes of pad to keep slots on a line
  boundary). The ctrl line lands next to the slot lines under the
  same TLB entry.
- `create(hint, arena)` — allocate + Empty-fill ctrl.
- `insert(key, value)` — group-aligned linear probe. Tag+key compare
  updates in place; first Empty lane in a non-matching group
  receives the new entry.
- `find(key)` — SIMD scan (`bmm_cmpeq_i8` on 16 ctrl bytes +
  `bmm_movemask_i8`), then per-match key compare. Mirrors FLAT's
  find shape but reads from the interleaved group layout.
- `build_from(flat, arena)` — one-shot rebuild: walks every
  occupied FLAT slot and reinserts into the interleaved table.
  Capacity matches source so reinsert never overflows.

**Why not copy FLAT byte-for-byte.** FLAT's linear probe advances
slot-by-slot; a 16-byte SIMD find loads ctrl starting at the hash's
arbitrary `base`, potentially spanning the end of one group into the
next. Cross-group ctrl loads don't fit the interleaved layout
cleanly (would need a splice across two `SwissInterleavedGroup`).
Instead INTERLEAVED uses group-aligned probes and reinserts on
build_from — key positions differ from FLAT, but interleaved is
self-consistent and `find` is correct.

**Kept-code-paths policy.** FLAT `SwissTable` remains the default
for `SwissJoinBuild` / `GroupByTable`.  The compile-time switch
`BOLT_SWISS_LAYOUT={FLAT|INTERLEAVED}` (G2) is in place but no
call-site consults it yet — `SwissTableInterleaved` is reachable by
name. Wiring a cardinality-based picker (use interleaved when
expected table size > L3) lives in chukonu's planner.

**Measured.** Correctness only — 2 new tests:

- `InterleavedMatchesFlatFind` — 200 random keys inserted into both
  FLAT and INTERLEAVED; every find returns the same value index;
  200 random non-inserted keys also agree (all -1).
- `InterleavedEmptyTable` — an empty table returns -1 for any query;
  size == 0.

All 16 test binaries stay green.

**Kept.** Alternative in source, default unchanged. Real
measurement (TLB-miss counters on a >L3 probe workload) deferred —
needs a box with perf counters accessible.

**Open questions.**
- Real perf win measurement: today this is theory + unit tests. A
  microbench that builds 1M-entry FLAT vs INTERLEAVED and probes
  both would settle the question.
- Insert/delete on live INTERLEAVED tables: supported via the
  group-aligned linear probe; untested under adversarial churn.
  Hash-join + groupby are build-once so this is fine for now.

---

## NUMA channel pool — per-socket MPSC fan-in  (E1)

**Context (base-layer perf lockdown, docs/BOLT_PERF_PUNCHLIST.md E1).**
A single shared `MPSCChannel` serialises every producer on the
`wseq_` atomic — on a multi-socket box every push cache-line-bounces
across the interconnect. `BOLT_PERFORMANCE.md:735-737` documents this
as the Phase-2 scaling cap; a pool of per-node MPSC channels keeps
each producer writing to a socket-local atomic.

**Added** `NumaChannelPool<T, Capacity, NumNodes>` in `bolt_channel.h`:

- One `MPSCChannel<T, Capacity>` per NUMA node (templated NumNodes, 1-16).
- `try_push(node, item)` — producer's home node is its own concern;
  the pool just dispatches to `channels_[node]`.
- `try_pop(out)` — round-robin across nodes; `rr_start_` advances after
  each successful pop so no node starves.
- `approx_size()` — sum across nodes, diagnostic.

**Kept-code-paths policy.** The default `Scheduler::submit_range` path
is unchanged — it still uses a single `TaskRing`. The pool is a
standalone primitive; callers who own the producer↔socket mapping
(parallel groupby / parallel hash-join scatter) opt in at dispatch
time. Template non-type params keep dispatch zero-cost.

**Measured.** Three correctness tests green:

- `PushThenRoundRobinPop` — 2 items × 4 nodes; round-robin pop recovers
  every value exactly once; next pop returns false.
- `MultiProducerConcurrent` — 4 threads × 500 items pushing to 4
  disjoint channels; single consumer sums and matches `n*(n+1)/2`.
- `SingleNodeDegenerate` — NumNodes=1 reduces to plain MPSC.

All 16 test binaries stay green.

**Kept.** Single implementation of the pool; reuses the existing
`MPSCChannel` as the per-node substrate, so any future MPSC tuning
(back-off policy, slot padding) propagates for free.

**Open questions.**
- Scheduler-native NUMA dispatch: today the pool is caller-owned; a
  future `Scheduler::submit_range_numa` that auto-routes based on
  `worker_numa[]` would let the parallel groupby/join scatter opt in
  without touching operator code. Deferred until a real multi-socket
  workload justifies the extra API surface.
- Cross-socket work stealing: pure round-robin lets a busy producer
  starve if its node's channel fills while others drain fast. A
  priority scheme (drain oldest-pending node first) would help on
  imbalanced workloads. Track with a real multi-socket bench first.

---

## ColumnFormat::BitPacked + FrameOfRef — bit-level compression  (B3/B4)

**Context (base-layer perf lockdown, docs/BOLT_PERF_PUNCHLIST.md B3/B4).**
DuckDB ships five physical vector types; Bolt had two compact
alternatives to Flat (Constant + Sequence) before this wave. Adding
BitPacked (arbitrary-width unsigned ints in ≤32 bits per value) and
Frame-of-Reference (base + bit-packed deltas) closes the main small-int
/ monotonic-timestamp compression gap.

**Added** two enum variants and two constructors:

- `ColumnFormat::BitPacked = 6` — `make_bitpacked(packed_words,
  bit_width, total_rows, type, arena)`. Values are LSB-first packed
  into `uint64` words, each using `bit_width` ∈ [1, 32] bits. Reuses
  the existing union: `data = packed words`, `seq_step = bit_width`,
  `seq_offset = 0`.
- `ColumnFormat::FrameOfRef = 7` — `make_frame_of_ref(packed_deltas,
  bit_width, base, total_rows, type, arena)`. Same layout, but
  `seq_offset = base` and materialised value = `base + delta[i]`.

Shared unpack loop in `materialize`:

```cpp
for i in 0..length:
    bit_off = i * bit_width
    word = words[bit_off >> 6] >> (bit_off & 63)
    if bit_in_word + bit_width > 64: word |= next_word << (64 - bit_in_word)
    out[i] = base + (word & mask)       // base = 0 for BitPacked
```

Output width is determined by the requested `BoltType` — tests cover
int32 (3-bit and 17-bit BitPacked) and int64 (FrameOfRef with
1_000_000 base + 6-bit deltas).

**Kept-code-paths policy.** Kernels do not read BitPacked or FOR
natively yet — they materialise first. Run-native kernels
(`filter_gt_bitpacked` with a bit-parallel compare, `sum_frame_of_ref`
summing base × n + Σ(deltas)) are the natural B3b/B4b follow-ups once
a caller's workload justifies the compile-time specialisation.

**Measured.** Three correctness tests:

- `BitPackedRoundTrip3Bit` — 12 × 3-bit values packed into one uint64;
  unpack matches element-by-element.
- `BitPacked17BitCrossesWordBoundary` — 5 × 17-bit values = 85 bits
  across two words; exercises the `bit_in_word + bit_width > 64`
  branch explicitly.
- `FrameOfReferenceRoundTrip` — 7 × 6-bit deltas + int64 base.

All 16 test binaries stay green.

**Kept.** Single implementation per format, no alternative stash.

**Open questions.**
- Signed-int BitPacked (two's-complement zig-zag) isn't explicitly
  supported — caller's `type` controls narrowing; negative-valued
  deltas for FOR would need zig-zag decode. Add when a caller asks.
- SIMD unpack on AVX2/AVX-512 is worth 4-16× for bit-widths that
  divide evenly into word sizes (8, 16, 24, 32 bits). Deferred to a
  follow-up that adds `bmm_unpack_*` helpers.

---

## ColumnFormat::RLE — minimal run-length format + materialize  (B2)

**Context (base-layer perf lockdown, docs/BOLT_PERF_PUNCHLIST.md B2).**
Only five column formats shipped before this wave (Flat / Constant /
Dictionary / Sequence / View). RLE is table-stakes for tick data with
repeating symbol columns (exchange codes, sides, order types) and for
post-partition shard output where successive rows often share keys.

**Added** `ColumnFormat::RLE = 5` and `BoltColumn::make_rle(values,
num_runs, run_ends, total_rows, type, arena)`. Storage layout reuses
the existing `data` / `dict_child` fields — no BoltColumn size grows:

- `data` = borrowed values buffer, size `num_runs * type_size_bytes`.
- `dict_child` = arena-allocated int32 Flat column wrapping
  caller-supplied `run_ends[num_runs]`, where run i covers logical
  rows `[run_ends[i-1], run_ends[i])` and `run_ends[-1]` is 0.
- `length` = logical row count (preserves the standard semantics for
  every caller that iterates `0..length`).

Added a `ColumnFormat::RLE` branch to `BoltColumn::materialize` that
expands runs back to a contiguous Flat column via one memcpy per row
inside a run (a future optimisation could use a typed store for the
fixed-width cases, but the generic memcpy is already auto-vectorised
by MSVC for 4 / 8-byte elements at -O2).

**Kept-code-paths policy.** No kernel consults RLE natively — every
caller materialises first. The format is useful as a storage shape and
for copy-on-write amortisation; specialised run-native kernels (filter,
sum, constant-fold over run spans) are the natural follow-up once a
caller's workload proves the payoff.

**Measured.** Correctness only — three tests:

- `RLEMaterializeRoundTrip` — 4 runs (5×A / 3×B / 2×A / 4×C = 14 rows)
  expand byte-equal to the expected flat layout.
- `RLEEmpty` — 0 runs, 0 rows, both construct and materialise cleanly.
- `RLESingleRun` — 1 run of 7 i64 expands to 7 copies of the value.

All 16 test binaries stay green.

**Kept.** Single implementation per hook. No alternatives to stash.

**Open questions.**
- Other format helpers that enumerate `ColumnFormat` cases
  (`byte_size`, `clone_into`) treat RLE as unknown and return
  conservative zero / empty. Callers that need byte-size or zero-copy
  clone of an RLE column should materialise first for now; extending
  the helpers is straightforward once a caller demands it.
- Run-native filter: `filter_eq_rle` can short-circuit equal keys
  across a whole run — potentially 4-50× speedup at typical run
  lengths. Deferred to a B2b follow-up.

---

## Adaptive morsel sizing — EWMA observation + opt-in dispatch  (E2)

**Context (base-layer perf lockdown, docs/BOLT_PERF_PUNCHLIST.md E2).**
`Scheduler::grain_bytes` was a profile-static knob (256 KB balanced,
64 KB latency, 1 MB throughput). A fixed grain is wrong in two
directions: wide-row workloads overshoot the target per-morsel budget,
narrow-row workloads pay per-morsel overhead for trivial work. The
plan called for a feedback loop that tunes the grain within-profile.

**Added** on `Scheduler`:

- `adaptive.ns_per_row_ewma` (atomic<double>) + `adaptive.samples`
  (atomic<uint64_t>) — zeroed by `init()`.
- `record_morsel_ns_per_row(observed)` — EWMA update with alpha=0.25
  (fast enough to track shape changes across ~4-8 morsels, slow enough
  not to chase single-morsel noise). Guards NaN / zero observations.
- `recommended_grain_bytes(elem_size)` — uses the EWMA and the current
  profile's static `grain_bytes` to pick a grain that targets a
  1-10 ms per-morsel execution window. Clamped to
  `[grain_bytes/4, grain_bytes*4]` so the suggestion never escapes
  the profile's bounded range.

**Kept-code-paths policy.** The default `submit_range` path does NOT
consult the recommendation — callers opt in by replacing
`sched->grain_bytes()` with `sched->recommended_grain_bytes(elem_size)`
at their dispatch point. Hot path unchanged; zero cost for callers
that don't want the feedback loop. A future planner integration can
wire it up per-operator.

**Measured.** Four unit tests green:

- Zero samples → recommendation == static grain (fast-path default
  preserved).
- 1000 ns/row → grain shrinks (morsel would overshoot 10 ms at
  32K rows × 8 B → 32 ms), clamped to ≥ grain_bytes/4.
- 0.1 ns/row → grain grows (morsel would be 3 µs — too small),
  clamped to ≤ grain_bytes*4.
- 0.0 ns/row observation → ignored; no EWMA corruption.

**Kept.** Single implementation; additive feedback on Scheduler.

**Open questions.**
- Per-operator vs per-scheduler observations: today a single EWMA is
  shared across all workloads on the scheduler. Per-operator stats
  would be sharper but require a key into a map — deferred until
  multiple concurrent morsel shapes are measured to mix badly.
- Auto-record inside `submit_range`: the scheduler could time each
  dispatch and call `record_morsel_ns_per_row` itself, but that adds
  a clock read to the hot path. Kept manual for now — callers that
  care call it once per logical phase.

---

## f32 SIMD kernels — filter_gt + sum  (A5)

**Context (base-layer perf lockdown, docs/BOLT_PERF_PUNCHLIST.md A5).**
f32 SIMD types (`bmm_vec_f32`, `bmm_lanes_f32`, load/store/cmp) already
shipped in `bolt_port.h` for AVX2/SSE/NEON/scalar. Missing: accumulator
primitives (`setzero`, `add`, `hadd`) and the f32 filter/sum kernels in
`bolt_branchless.h`. Without these the bolt_branchless.h layer had no
f32 specialisation — f32 workloads either fell through the
auto-vectorised scalar template or forced callers to widen to f64
(halving effective bandwidth).

**Added.**
1. `bmm_setzero_f32`, `bmm_add_f32`, `bmm_hadd_f32` for all four ISAs
   (AVX2: 8-lane hi+lo + 2-lane + 1-lane reduce; SSE: movehl + shuffle;
   NEON: `vaddvq_f32`; scalar: `v.v[0]+v.v[1]+v.v[2]+v.v[3]`).
2. `filter_gt_avx2_f32` — two-loads-per-step pattern mirroring f64.
   On AVX2 (Li=8) that's 16 rows/iter feeding two 8-lane
   `bmm_compressstore_i32` calls via `if constexpr (Lo<=8)`-gated
   dispatch; on SSE/NEON (Li=4) one iter fills a single 8-lane
   compressstore exactly.
3. `sum_avx2_f32` — `bmm_lanes_f32` lanes of FMAs-style accumulation,
   widened to double on reduction to match the rest of the codebase's
   f64-accumulator convention.

**Measured.** Correctness only — 4 new tests:

- `F32SIMD.FilterGtMatchesScalar` — 2048 random floats, SIMD output
  byte-equals the branchless scalar reference.
- `F32SIMD.FilterGtNaNNeverPasses` — IEEE ordered GT semantics; NaN
  rows never match.
- `F32SIMD.SumMatchesDoubleAccumulator` — 4096 floats; SIMD sum within
  1e-5 relative of scalar-order double sum (SIMD reorders adds so
  exact equality is not guaranteed for floats).
- `F32SIMD.SumEmpty` — degenerate n==0 returns 0.0.

All 26 branchless tests (up from 22) stay green.

**Kept.** Single implementation per primitive — no alternative. Bench
measurement (f32 vs f64 bandwidth) deferred — the plan's "2× bandwidth
check" fits in a followup to `bench_kernels.cpp` once a plain-f32
column pipeline lands.

**Open questions.**
- f32 compressstore (`bmm_compressstore_f32`) would simplify the
  `if constexpr (Lo<=8)` branch to a single 8-lane emit everywhere; not
  built because the two-lane-idx i32 compressstore already works.
- AVX-512 native 16-lane f32 filter would double throughput; uses the
  wider `bmm_compressstore_i32_x16`. Deferred until AVX-512 rig.

---

## BitmapIndex — lazy build + cache on sidecar slot  (C5)

**Context (base-layer perf lockdown, docs/BOLT_PERF_PUNCHLIST.md C5).**
`BitmapIndex::build / count / filter / filter_in` already shipped in
`bolt_column.h` and were tested (`BitmapIndex.BuildAndCount`). The
`SidecarSlots::bitmap_index` pointer on every `BoltColumn` was declared
but never populated — callers had to remember to call `build` and keep
the result alive separately.

**Added** `BoltColumn::ensure_bitmap_index(arena)`: lazy, idempotent
builder that populates `sidecars.bitmap_index` on first call and
returns the cached pointer on subsequent calls. Returns nullptr for
non-Dictionary columns (the only shape `BitmapIndex::build` currently
supports).

**What stays unchanged.** Default filter / join kernels do NOT consult
the index automatically. Callers opt in by name
(`col.ensure_bitmap_index(arena)->filter(key, out)`). Matches the
keep-code-paths policy: the primitive is in the binary, the explicit
name reaches it; a future planner can choose bitmap-vs-scan per
column based on cardinality + selectivity stats.

**Measured.** Correctness only — new test `BitmapIndex.EnsureIndexCaches`
verifies:
- First call builds and caches (`sidecars.bitmap_index` non-null).
- Second call returns the same pointer (no rebuild).
- Non-Dictionary columns return nullptr without mutating the sidecar.

**Kept.** Single implementation; no alternative. Additive surface.

**Open questions.**
- Auto-consult in filter dispatch: the planner call-site is not here
  yet; the decision rule (cardinality threshold, selectivity cost
  model) belongs in chukonu.
- Flat integer columns with low cardinality would also benefit —
  extending `BitmapIndex::build` to accept flat int columns adds a
  key-ranging pass but is a clean addition.

---

## Huge-page allocator primitive — opt-in, fallback-safe  (D1)

**Context (base-layer perf lockdown, docs/BOLT_PERF_PUNCHLIST.md D1).**
Large arenas (≥ 16 MB) span thousands of 4 KB TLB entries; switching
to 2 MB pages cuts that by ~512× and can measurably reduce tail-latency
on TLB-sensitive scans. Historically skipped because enabling huge
pages is OS-specific and privilege-gated.

**Added** `bolt_aligned_alloc_huge(size, &out_size)` +
`bolt_aligned_free_huge(p, size)` in `bolt_port.h`:

- **Windows:** `VirtualAlloc(..., MEM_LARGE_PAGES | MEM_RESERVE |
  MEM_COMMIT)`. Requires `SeLockMemoryPrivilege` on the process token;
  without it VirtualAlloc fails and we fall back to `bolt_aligned_alloc`.
  The paired `_free` uses `VirtualQuery` to detect whether the pointer
  came from VirtualAlloc and routes accordingly.
- **Linux:** `mmap(..., MAP_HUGETLB)` first; on failure falls back to
  a plain `mmap + madvise(MADV_HUGEPAGE)` (transparent huge pages);
  on that failure falls back to `bolt_aligned_alloc`. Free routes via
  `munmap` when size > 0, `bolt_aligned_free` otherwise.
- **macOS / other:** falls back to `bolt_aligned_alloc` (macOS has no
  general-purpose userspace huge-page knob).
- **`BOLT_ENABLE_HUGE_PAGES=0`** (the Windows default, per
  `BoltCompileOptions.cmake`): compile-time-falls-back to
  `bolt_aligned_alloc` — symbol remains callable so downstream code
  compiles identically across toggle states.

**Measured.** Smoke test (`BoltPort.HugePageAllocBasic`) allocates
8 MB, writes every 4 KB page, frees — green on the unprivileged i7
laptop (exercises the fallback path). Real huge-page performance
validation needs a privileged Linux box or admin-elevated Windows run
where the allocator actually returns 2 MB pages — deferred.

**Kept.** Standalone primitive callable by name; NOT wired into the
default Arena. Per keep-code-paths, the Arena still uses
`bolt_aligned_alloc` (cache-line aligned) as its default allocator;
callers who want huge-page-backed arenas can construct one with an
explicit allocator when that configurability lands. The primitive is
also useful independently (mmap-file buffers, spill regions).

**Open questions.**
- Arena-level integration: either a `use_huge_pages` config flag on
  `ArenaConfig`, or a parallel `HugeArena` type. Deferred until a
  measured workload wants it.
- Windows `SeLockMemoryPrivilege` bootstrap: a helper that adjusts the
  process token at startup could make the primitive actually land
  2 MB pages without manual admin setup. Also deferred.

---

## Fused filter+aggregate kernels — count + minmax added  (F1)

**Context (base-layer perf lockdown, docs/BOLT_PERF_PUNCHLIST.md F1).**
`filter_sum_gt<T>` and `sum_masked<T>` already shipped in
`bolt_numeric.h` (Wave F1a). The punchlist called for two more primitives
so a future chukonu planner can dispatch fused filter+agg on the three
most common aggregate shapes without a selection-vector materialisation
pass:

- `filter_count_gt<T>` — one compare + 0/1 add per element.
- `filter_minmax_gt<T>` — branchless cmov-pattern tracking both
  extremes; returns match-count so callers can gate on empty results.

**Added** both in `include/bolt/kernels/bolt_numeric.h` alongside the
existing fused kernels. Shape matches the existing `filter_sum_gt`:

- `noexcept`, `BOLT_RESTRICT` on data pointers.
- ≥2 asserts, ≤70 lines per function.
- No selection vector, no heap — O(1) state.
- Auto-vectorises under AVX2 / NEON (no explicit SIMD — the compiler
  emits `vpcmpgt` + blend + adds on /arch:AVX2).

**Measured.** Correctness only — three new tests:

- `FilterCountGtMatchesTwoPass`: random 4096-element input; fused count
  matches `filter_gt` cardinality.
- `FilterMinMaxGtMatchesManual`: random 4096 i64; fused min/max matches
  hand-computed min/max on the filtered subset.
- `FilterMinMaxGtNonePass`: sentinel semantics — count=0 leaves
  `numeric_limits::max / lowest` in the output; callers must gate.

All 42 `BoltKernels` tests stay green. No bench yet — the win vs
two-pass (filter then aggregate) shows up only at L3-plus sizes where
the intermediate selection vector would overflow cache; a future
`bench_tpch_lite` addition should measure this.

**Kept.** Single implementation — these are additive primitives, no
alternatives to stash. With `filter_sum_gt`, `filter_count_gt`,
`filter_minmax_gt`, and `sum_masked` all in place, the planner has
enough fused shapes for all four 1BRC aggregates.

**Open questions.**
- Need `filter_{lt,eq,ne,ge,le}_{sum,count,minmax}` too — 15 more
  combinations. X-macro expansion is the obvious shape; defer until a
  caller needs more than `>`.
- For floating-point `filter_minmax_gt`, NaN handling follows IEEE
  ordered `>`: NaNs never match, safe sentinel.

---

## Merge-join — sorted-input operator  (C4)

**Context (base-layer perf lockdown, docs/BOLT_PERF_PUNCHLIST.md C4).**
Bolt had no merge-join — every equi-join routed through `HashJoinBuild`
+ `HashJoinProbe`, paying build-side state + hash mixing even when the
inputs are already sorted (timestamp-keyed tick joins, pre-sorted
dimensions, range-partition outputs). Adding merge-join is a standard
OLAP operator and a prerequisite for the planner's sort-vs-hash choice.

**Added** `include/bolt/join/bolt_mergejoin.h` with three variants:

- `mergejoin_inner_i64` — emits every matching pair; handles duplicate
  keys on both sides via the equal-run cross-product.
- `mergejoin_left_outer_i64` — inner pairs plus unmatched probe rows
  tagged `build_idx = -1`.
- `mergejoin_right_outer_i64` — symmetric; unmatched build rows tagged
  `probe_idx = -1`.

Hot path: two cursors, no heap, no hash, no state.  O(n + m) time,
O(1) space.  Caller-bounded output capacity (`out_capacity`); early-exit
without corruption if the cap is hit.  Contract requires sorted int64 /
uint64 keys in Flat or View columns (same envelope as the hash-join
probe).  Returns -1 on unsupported input shape.

**Measured.** 9 new correctness tests green
(`BoltMergeJoin.*`) including the duplicate-key cross-product (2 × 3
equal-key pair emission), capacity clamping, and a cross-check against
hash-join results on 2K unique sorted keys. No perf bench yet — the
operator is a new surface; comparisons to hash-join belong in a
sorted-join bench case on `bench_tpch_lite` as a followup.

**Kept.** Single implementation per variant — no alternative; this is
an additive operator.  Parity with standard merge-join literature
(Graefe "Query Evaluation Techniques" ch. 4.9).

**Open questions.**
- Fully-outer variant (both sides) not included in this wave — adds
  complexity on the probe-ahead logic; defer until a real caller wants
  it.
- Non-equi (range) merge joins (time-series common) are a second
  wave — `i_end` / `j_end` advance rules change to span-overlap, not
  equal-run.
- Vectorised implementation (SIMD compare-swap on key runs) is open
  territory — DuckDB ships a scalar merge-join too.

---

## Windows >64-core pinning via processor groups  (A6)

**Context (live TODO, `bolt_port.h:190, 211`).** The Windows branch of
`bolt_pin_current_thread` hard-asserted `logical_cpu < 64` and returned
false otherwise. On >64-core / multi-group Windows boxes this silently
pinned nothing past CPU 63, capping scheduler reach on the machines
where parallelism matters most.

**Change.** Replaced the single-group `SetThreadAffinityMask` path with
group-aware dispatch:

- `group_idx = logical_cpu >> 6`, `cpu_in_group = logical_cpu & 63`.
- Group 0: unchanged fast path — `SetThreadAffinityMask(h, 1<<cpu_in_group)`.
- Group > 0: `SetThreadGroupAffinity(h, &GROUP_AFFINITY{mask, group, …})`.
- Upper bound retained at 4096 (matches the shared outer assert).

Backwards compatible: any caller that already works on single-group
Windows (CPU 0..63) stays on the fast path.

**Measured.** Local i7 laptop is single-group — this box can't exercise
group > 0 directly; the code compiles cleanly under MSVC 19.37 and all
9 scheduler + 5 topology tests stay green. Verification on >64-core
hardware (e.g. Threadripper / Xeon Scalable Windows box) is the
deferred step. The API shape is the standard Win7+ call, well-tested
by DAW / game-engine code.

**Kept.** Single implementation — the old path was a correctness gap,
not a tuning decision.

---

## COW / large-buffer copy — NT stores measured (mostly) slower  (D2)

**Context (base-layer perf lockdown, docs/BOLT_PERF_PUNCHLIST.md D2).**
Non-temporal (`_mm256_stream_si256`) stores bypass the cache; they
historically won on buffers > L3 when the destination won't be re-read
soon. The theory: save the L2/L3 eviction cost that plain memcpy pays.

**Tried.** Added `bolt_memcpy_nt(dst, src, bytes)` in `bolt_port.h`:
128-byte unrolled AVX2 loop using `_mm256_loadu_si256` + four
`_mm256_stream_si256` per iteration, scalar tail, final `_mm_sfence`.
Non-AVX2 paths fall back to plain memcpy. Added a size-sweep bench in
`bench_bolt.cpp::bench_nt_memcpy` covering 2 MB → 128 MB.

**Measured (i7 laptop, MSVC 19.37 Release, AVX2):**

| size     | memcpy ns | memcpy GB/s | nt ns   | nt GB/s | nt/memcpy ratio |
|----------|-----------|-------------|---------|---------|-----------------|
| 2 MB     | 82 559    | 25.40       | 79 906  | 26.25   | **1.03× (tie)** |
| 8 MB     | 349 088   | 24.03       | 406 487 | 20.64   | 0.86× slower    |
| 32 MB    | 2 936 636 | 11.43       | 2 955 866 | 11.35 | 0.99× (tie)     |
| 128 MB   | 18 278 662| 7.34        | 37 569 606| 3.57  | **0.49× slower**|

NT is a net loss at 128 MB (2× slower than memcpy) and at best a tie
at 2 MB. The UCRT's `memcpy` already uses ISA-appropriate streaming
paths at large sizes on this machine; adding an explicit NT loop on
top doesn't help, and the `_mm_sfence` adds latency.

**Kept.**
- `bolt_memcpy_nt` stays as a **standalone primitive** per the
  keep-code-paths-for-JIT-later policy. Reachable by name; compiled
  into every build.
- **NOT wired into the default COW / clone_into path** — plain
  memcpy stays the default because it's consistently equal or faster
  on measured hardware.
- Revisit on Linux (different libc memcpy), or when a workload emerges
  where the destination is demonstrably not re-read soon enough for
  cache residency to matter (e.g., buffered spill to disk).

**Open questions.**
- macOS and Linux `memcpy` may not stream as aggressively — re-measure
  there before writing off NT entirely.
- Non-Intel CPUs (AMD Zen, Apple M-series) may invert the ratio.

---

## Hash-join Bloom pre-screen — opt-in via templated probe  (C2)

**Context (base-layer perf lockdown, docs/BOLT_PERF_PUNCHLIST.md C2).**
Bloom pre-screen before SwissTable lookup was referenced in
`README.md:162`, `BOLT_COLUMN_FORMAT.md:341`, and
`BOLT_DECISION_LOG.md:148` but never built. Theory: at low match rate
Bloom saves ~5-10 cycles per miss (SwissTable probe chain); at high
match rate Bloom is pure overhead.

**Tried.** Two passes:

**Pass 1 — default-on wiring (rejected).** Wired `bloom_add` into
`HashJoinBuild::build` unconditionally and `bloom_test` into the probe
hot path. Measured Q3 on bench_tpch_lite (1M probes vs 1K build,
~100% match rate): median 14.01 → 15.36 ns/row, an **8% regression**.
At this match rate every probe passes the Bloom test, so the extra
load + AND + compare per row is pure overhead.

**Pass 2 — opt-in via templated probe (kept).** New standalone
`include/bolt/join/bolt_bloom.h` with a block-Bloom primitive
(16 bits/key, 4 hashes/key, single-word block, expected FPR ~0.4% at
load factor 1.0). `HashJoinBuild::build` now takes a defaulted
`build_bloom = false` parameter; the filter is only populated when
requested. `HashJoinProbe` splits into `probe()` (default, no Bloom)
and `probe_with_bloom()`, both routing to a templated
`probe_impl<bool UseBloom>` so each specialisation is branch-free.

Callers that know they have low match rate call `probe_with_bloom`;
everyone else gets the unchanged default path.

**Measured.**
- Q3 default (Bloom OFF) vs pre-C2 baseline: within noise
  (13.56 vs 12.99 min; 15.62 vs 14.01 median — laptop is noisy).
- Correctness: new test `BloomGatedProbeMatchesDefault` cross-checks
  Bloom-gated results against the default probe on a 100K-probe,
  10%-match workload. Exact pair match.

**Kept.** Both probe variants ship; caller picks. Bloom primitive is
standalone and reusable (future semi-join, dedup, filter
pre-screens). Future work: wire a match-rate-adaptive picker into the
higher-level join planner once bench_tpch_lite grows a low-match-rate
scenario to measure the actual win.

**Open questions.**
- Block-Bloom params (16 bits/key, k=4) are defaults — tune once a
  low-match-rate bench exists.
- On AVX2 we could vectorise `bloom_test` across L probes in the SIMD
  path (gather the 4-bit masks + block offsets, then AND-reduce).
  Skipped for now — adds complexity without a measured need.

---

## Selection vector composition — multi-index-type + bitmap→indices  (A4)

**Context (base-layer perf lockdown, docs/BOLT_PERF_PUNCHLIST.md A4).**
`selection_intersect_branchless` / `selection_union_branchless` were
hard-wired to `int32_t` index type. Downstream kernels that use wider
row indices (i64-indexed morsels, 32-bit dense IDs) had to materialise
through i32 before chaining filters. Additionally no helper existed to
turn an Arrow-style validity bitmap into a dense selection vector for
composition with an index-form selection.

**Change.** Introduced templated `selection_intersect_t<Idx>` and
`selection_union_t<Idx>` (any integral type up to 64 bits); the
existing `_branchless` names stay as inline i32 shims so current
call-sites keep working. Added `bitmap_to_indices<Idx>` using
`bolt_ctz64` — fully branchless per bit, handles partial tail words,
zero-allocation (caller-supplied buffer).

**Measured.** No perf path change on the i32 hot path (inline shim
forwards to the template instantiation). Correctness covered by 7 new
tests in `SelectionCompose.*` (intersect/union on i32 + i64, bitmap
conversion on dense/partial-word inputs).

**Kept.** Single implementation per operation; the template is the
one true source, the i32 wrapper is a back-compat adapter.

---

## gather_to_column — validity bitmap propagation  (B1)

**Context (correctness TODO, `bolt_column.h:1071`).** `gather_to_column<T>`
materialised a selection into a new Flat column but had a lit TODO
leaving validity unpropagated. Any null in the source would silently
disappear through the gather path — a correctness bug for join probes
feeding nullable downstream operators.

**Change.** If `src.validity != nullptr` AND `!src.stats.all_valid` AND
`sel_n > 0`, allocate a zeroed `(sel_n+7)/8`-byte bitmap from the arena
and pack bit `i` from `src.validity[src.validity_offset + sel[i]]`. Set
`out.stats.null_count` and flip `out.stats.all_valid` accordingly. If
the arena fails to allocate the bitmap, leave `out.validity = nullptr`
and `all_valid = true` (degraded — never corrupt — matching the
existing fast path for nullness-free sources).

**Measured.** No perf path change on the all_valid fast path (the
existing bench/test coverage is unchanged). Two new tests assert the
nullable path — one with a hand-computed bitmap (7 rows, mask 0x69),
one re-asserting the all_valid fast path preserves `validity = nullptr`.

**Kept.** Single implementation; no alternative needed — this is a
correctness gap closed, not a tuning decision.

---

## Hash mixer — xxh3 + murmur3 added as kept-in-source alternatives  (A3)

**Context (base-layer perf lockdown, docs/BOLT_PERF_PUNCHLIST.md A3).**
`swiss_mix` was a single inline wyhash-3-op definition in
`bolt_swiss.h` (previous work migrated it there from the original
Murmur3 finalizer — see "Hash mix — Murmur3 finalizer vs Fibonacci vs
wyhash 3-op" below). The punchlist called for xxh3 as an alternative
and a compile-time switch so alternatives stay reachable.

**Tried.** Extracted `swiss_mix` into a new header
`include/bolt/bolt_hash.h` with three always-compiled named variants:

- `swiss_mix_wyhash3` — current default (xor / mul / xor, 3 ops).
- `swiss_mix_xxh3` — XXH3-style finalizer (xor37 / mul PRIME_MX1 /
  xor32, 3 ops with a deeper xor-shift on the input half).
- `swiss_mix_murmur3` — Murmur3 64-bit finalizer (6 ops, two multiplies).

`swiss_mix` itself is an inline dispatcher that routes to one of the
three based on `BOLT_HASH_TIER_{WYHASH3|XXH3|MURMUR3}` — zero-cost,
compile-time, picked in `bolt_apply_feature_toggles`. Default tier is
WYHASH3; other two stay in the binary so a future JIT / per-CPU
dispatcher can call them by name.

**Measured (i7 laptop, MSVC 19.37 Release, AVX2, SwissTable find_simd —
16K table, 500K probes, ~50% hit rate, best-of-8 each reconfig+rebuild):**

| tier    | min  | median | mean  |
|---------|------|--------|-------|
| WYHASH3 | 5.22 | 5.60   | 5.53  |
| XXH3    | 4.90 | 5.57   | 5.50  |
| MURMUR3 | 6.27 | 6.81   | 6.70  |

WYHASH3 and XXH3 are statistically tied (XXH3 -6% min, -0.5% median,
-0.5% mean — inside measurement noise at this scale). MURMUR3 is
~20% slower on this workload as expected from the doubled op count.

**Kept.**
- **Default:** `BOLT_HASH_TIER=WYHASH3` — unchanged, no measured reason
  to flip; existing 1BRC-class benchmarks were tuned against this mix.
- **Alternatives always in source:** `swiss_mix_xxh3` and
  `swiss_mix_murmur3` compile in every build. Users can run the
  `all-features` preset or pass `-DBOLT_HASH_TIER=XXH3` to swap the
  default, or call the variants by name.
- The Murmur3 path is kept despite losing here because it ships the
  strongest avalanche — worth reaching for on adversarial key streams
  (e.g. user-controlled hash inputs) even at the ~20% cost.

**Open questions.**
- Workload-specific tests: high-cardinality groupby (100K+ distinct)
  may magnify the gap between 3-op and 6-op mixers via cache effects.
- XXH3's deeper xor-shift could win on densely-packed small-integer
  keys (dict codes, sequential timestamps) where WYHASH3's 32-bit
  shift doesn't fully mix the low bits. Re-measure on such data.

---

## gather_branchless — SIMD gather vs scalar + prefetch  (A2)

**Context (base-layer perf lockdown, docs/BOLT_PERF_PUNCHLIST.md A2).**
`gather_branchless<T>` was a single scalar template using a 16-slot
software prefetch pipeline. Hardware i32/i64 gather intrinsics
(`_mm256_i32gather_epi32`, `_mm256_i32gather_epi64`) were already wrapped
in `bolt_port.h` as `bmm_gather_i32` / `bmm_gather_i64` but nothing in
the branchless layer called them.

**Tried.** Two template specialisations under AVX2/AVX-512:

- `gather_branchless<int32_t>` → `bmm_gather_i32` on 8 lanes per step
  with prefetch seeded two SIMD batches ahead.
- `gather_branchless<int64_t>` → `bmm_gather_i64` on 4 lanes per step
  with equivalent prefetch lookahead.

**Measured (i7 laptop, MSVC 19.37 Release, AVX2, data/probes=1M random
indices, best-of-10):**

| kernel        | scalar + prefetch | SIMD gather | winner |
|---------------|-------------------|-------------|--------|
| i32, min      | 1.45 ns/op        | **1.28**    | SIMD, 1.13× |
| i32, median   | 1.83 ns/op        | **1.49**    | SIMD, 1.23× |
| i32, mean     | 1.79 ns/op        | **1.46**    | SIMD, 1.23× |
| i64, min      | **2.30 ns/op**    | 7.04        | scalar, 3.06× |
| i64, median   | **2.53 ns/op**    | 8.05        | scalar, 3.18× |
| i64, mean     | **2.69 ns/op**    | 8.17        | scalar, 3.04× |

The i64 regression reproduces consistently — `_mm256_i32gather_epi64`
on client Intel (Skylake-family) executes as serialised µops, one
8-byte load per cycle plus control overhead, beating the well-prefetched
scalar loop only on Zen3+ / Sapphire Rapids where gather latency is
competitive.

**Kept.**
- **Default for `gather_branchless<int32_t>`:** SIMD gather.
- **Default for `gather_branchless<int64_t>`:** generic scalar-prefetch
  template (unchanged).
- **Both SIMD paths stay in the source** as named functions
  `gather_simd_i32` and `gather_simd_i64`. `_i64` is currently slower
  and NOT the default — but per the multiple-impls-one-default rule
  and the keep-slower-paths-for-JIT-later policy, it stays compiled in
  so a future runtime dispatcher (per-CPU, per-shape) can reach for it
  without archaeology.

**Open questions.**
- AVX-512 native `_mm512_i32gather_epi64` on wider lanes may close the
  i64 gap — add a third variant when an AVX-512 test rig is available.
- Zen3+ / Sapphire Rapids measurements would flip the i64 default;
  re-measure when those are on the bench machine.

---

## filter_gt i64/f64 — compressstore vs scalar mask-bit emit  (A1)

**Context (base-layer perf lockdown, docs/BOLT_PERF_PUNCHLIST.md item A1).**
`filter_gt_avx2_i64` and `filter_gt_avx2_f64` were emitting compacted
indices via a 4- or 2-iteration scalar loop on the movemask result:

```cpp
for (int k = 0; k < L; ++k) {
    out[count] = static_cast<int32_t>(i) + k;
    count += ((mask >> k) & 1u);   // branchless but scalar per-lane
}
```

Meanwhile `bmm_compressstore_i64`/`_f64` and the portable
`bmm_compressstore_i32` had shipped in `bolt_port.h` (lines 788, 798,
968, 1072, 1182) but nothing in the i64/f64 filter path was wired into
them — only `filter_gt_avx2_i32` (line 479) used compressstore.

**Tried.** Process `2 * bmm_lanes_i64` rows per iteration (= 8 on AVX2,
4 on SSE/NEON) so the combined movemask is exactly `bmm_lanes_i32` bits
wide, and emit indices through a single `bmm_compressstore_i32`.

```cpp
for (; i + Lo <= n; i += Lo) {
    const bmm_vec_i64 v0 = bmm_loadu_i64(data + i);
    const bmm_vec_i64 v1 = bmm_loadu_i64(data + i + Li);
    const uint32_t    m  = bmm_movemask_i64(bmm_cmpgt_i64(v0, vscalar))
                         | (bmm_movemask_i64(bmm_cmpgt_i64(v1, vscalar)) << Li);
    alignas(32) int32_t idx_buf[16];
    for (int k = 0; k < Lo; ++k) idx_buf[k] = static_cast<int32_t>(i) + k;
    count += bmm_compressstore_i32(out + count, bmm_loadu_i32(idx_buf), m);
}
```

Invariant `bmm_lanes_i32 == 2 * bmm_lanes_i64` is enforced by
`static_assert`; holds for AVX2 / SSE42 / NEON, which are the only
ISAs this `_avx2_` family compiles under (the scalar fallback is
guarded out).

**Measured (i7 laptop, MSVC 19.37 Release, N=1M, ~50% selectivity,
best-of-10 per variant):**

| kernel               | before | after  | speedup |
|----------------------|--------|--------|---------|
| `filter_gt<int64_t>` | 0.55   | 0.32   | **1.72×** |
| `filter_gt<double>`  | 0.56   | 0.31   | **1.81×** |

Median is flatter (0.67→0.64 i64, 0.64→0.57 f64) because the laptop is
noisy, but every percentile is at parity or better, and best-case
scales cleanly toward the i32 kernel's 0.17 ns/op floor.

**Kept.** The compressstore path is the only i64/f64 filter_gt impl
now — no alternative behind a switch. The scalar mask-bit emit loop
is gone.

**Open questions.**
- A native AVX-512 widening to `bmm_compressstore_i64_x8` /
  `_mm512_mask_compressstoreu_epi32` could double throughput again on
  Skylake-X and newer. Deferred until we have an AVX-512 test rig.
- `idx_buf` is a stack write-then-load. Compiler may elide it; if
  profiles show a gap, replace with a hoisted base-pattern vector +
  `bmm_add_i32(base, set1(i))`. Would need `bmm_add_i32` added to
  `bolt_port.h`.

---

## MergeTriple layout — 40-byte natural vs 64-byte cache-line padded

**Context (Wave N, 1BRC perf push).** `parallel_groupby_agg_int64`
extended `MergeTriple` from 24 bytes (sum+count only) to carry min/max
for true 1BRC parity. Two layouts were tested for the radix scatter
buffer:

- **Padded**: `alignas(64)` struct with `pad[3]` so each triple = 64 B.
- **Compact**: 40 B naturally aligned, no padding.

**Measured (i9-9980HK, MSVC Release, 100M rows, 8 threads, best of 5):**

| Variant | ns/row 1T | ns/row 4T | ns/row 8T |
|---|---|---|---|
| 64-B padded | 17.5 | 7.0  | **5.9** |
| 40-B compact | 38.2 | 11.8 | 8.7 |

The compact form was **measurably slower**, opposite of the bandwidth
intuition that drove the experiment. Best guess: cache-line-aligned
triples interact better with the L1 hardware prefetcher in the merge
consumer (each shard merge walks triples sequentially; a 64-B stride
matches a cache-line stride exactly). At the 1BRC cardinality
(~3300 total triples) the extra 80KB of padding is irrelevant.

**Kept:** 64-B padded MergeTriple. Documented inline with a "tried
40-B; measured slower" comment so future readers don't repeat the
experiment.

**Open question:** Does this hold at high cardinality (100K+ groups)?
Worth re-measuring once we have a high-cardinality bench. If padded is
slower at scale we can switch on cardinality.

---

## Hash mix — Murmur3 finalizer vs Fibonacci vs wyhash 3-op

**Context (Wave N).** `swiss_mix` was the Murmur3 finalizer
(6 ops, ~5-7 cycle dep chain). 1BRC profile pointed at the mix as a
non-trivial hot-loop fraction. Three alternatives considered.

**Tested:** swap `swiss_mix` body to wyhash-style 3-op
(`x ^= x >> 32; x *= K; x ^= x >> 32; return x;`).
**Rejected without testing:** plain Fibonacci hash
(`x * 0x9E3779B97F4A7C15`) — see analysis in
`docs/research/hash-functions.md`.

**Result:** wyhash variant kept all 15 tests green and gave a small,
hard-to-isolate perf bump (within run-to-run noise on the
i9-9980HK at 1BRC scales). Importantly: SwissTable's tag/idx split
still works because the 3-op mix produces independent high/low halves.

**Kept:** wyhash mix. Documented in
`docs/research/hash-functions.md`; rejected alternatives recorded
there with rationale.

---

## Tight-sized SwissTable in groupby — `create_with(true)`

**Context (Wave L1 partial).** `GroupByTable::create` was using the
default 2× oversize from `SwissTable::create`. For 1BRC's known 413
cardinality this allocates a 1024-slot table when 512 would suffice.

**Tested:** swap the call to
`SwissTable::create_with(..., /*tight_sizing=*/true)`.

**Result:** **1.7×** speedup at 4T and 8T on bench_1brc 100M rows.
Single-line change. No correctness impact (existing tests pass).

**Kept.** Trade-off documented in `bolt_groupby.h`: caller must now
pass an upper-bound `capacity_hint`; exceeding it makes inserts
return false.

---

## Cardinality-adaptive Phase-2 merge

**Context (Wave L1 partial).** `parallel_groupby_*` always went through
the radix-partitioned merge in Phase 2. For 1BRC's low cardinality
(413 stations × 8 workers ≈ 3300 total triples), the radix scatter +
atomic-CAS shard-claim costs more than a single-thread walk over the
partials.

**Tested:** count total partial groups; below
`kGroupbySerialMergeThreshold` (default 4096, overridable via
`BOLT_GROUPBY_SERIAL_MERGE_THRESHOLD`), serial-walk merge into one
global table; above, existing radix path.

**Result:** clean win on 1BRC-shape inputs. High-cardinality joins
keep the radix path unchanged.

**Kept.** Documented in `bolt_parallel.h` and `bolt_config.h`.

---

## Branchless `bmin`/`bmax` in `GroupByTable::ingest`

**Context (Wave N).** Adding min/max updates per row with naive
`if (v < g.min) g.min = v;` regressed 1T from 19.6 → 28.8 ns/row at
100M rows — branch mispredict at the start of each new group's
sample stream.

**Tested:** swap to `bolt::branchless::bmin`/`bmax` (CMOV under
MSVC `/arch:AVX2` and gcc/clang `-O2`).

**Result:** recovers nearly all the regression. 1T 19.0 ns/row,
basically at parity with the sum-only baseline.

**Kept.** Min/max parity now ~free; full 4-aggregate output costs
the same as sum-only. The user's earlier intuition ("min/max stuff
seems good anyway") panned out empirically.

---

## Process notes

- Per-thread variance on this laptop is ±15-20% even with best-of-N.
  Decisions need ≥3 runs of N≥3 iters each before claiming a
  speedup/regression. One-shot numbers are anecdote, not evidence.
- The bench reports best-of-3 median + min. Use the **min** as the
  comparison point — median is sensitive to thermal/background load,
  min is the floor.
- Run-to-run drift between sessions is ~10%. Always benchmark the
  before-state in the same session as the after-state when possible.

## Two-pass hoisted-probe ingest — clean loss

**Context (Wave O).** Per
[`branchless-hashing.md`](branchless-hashing.md), the two-pass
hoisted-probe pattern was the highest-rated experiment for removing
the BR1+BR5 branches from `GroupByTable::ingest`. Built it as
`GroupByTable::ingest_two_pass`:

- **Pass A** — bulk probe: `existing[i] = ht.find(keys[i])`. Same
  internal branches as before, just relocated into a tighter loop.
- **Pass B** — branchless accumulate: `slot = (hit ? hit : kDummy)`
  selects between the real slot and a throwaway dummy slot via CMOV;
  every row writes unconditionally. Misses queued for Pass C.
- **Pass C** — insert misses (rare path after warmup since each new
  key is missed only once). Re-probes; corrects the dummy-slot
  noise.

**Measured (i9-9980HK, 50M rows, 8T, 1MB grain, best of 3):**

| Stations | Default ingest_unchecked | Two-pass | Δ |
|---|---|---|---|
| 413     | 8.64 ns/row | 11.35 | **−24%** |
| 10 000  | 16.74 | 19.67 | −15% |
| 100 000 | 93.47 | 95.26 | parity |

**Why it lost:**

1. At low cardinality (413), the hit/miss branch is ALREADY perfectly
   predicted after warmup (every key is a hit). The "branch removed"
   was already free. The added scratch-allocate + two-pass traversal
   + re-probe in Pass C is pure overhead.
2. At high cardinality (100K), the bottleneck is memory bandwidth on
   the probe itself, not branch mispredicts. Two-pass doesn't reduce
   probes.
3. Pass B's "always-write to dummy slot for misses" doubles writes for
   missed rows — and misses are precisely the rows we already had to
   handle in the slow path anyway.

**Kept as opt-in.** Per the "multiple impls, one default" rule:
`GroupByTable::ingest_two_pass` stays in the library. Default is
`ingest_unchecked` (single-pass, loop-peeled). Bench has
`--two-pass` flag for users who want to test it on their own
workload. Override is `parallel_groupby_two_pass_override()`.

**Open question:** does two-pass win when keys are *truly random*
(no repeat-probe locality, hit-rate near 0% per warmup)? The 100K
test still has each key appearing ~1000× on average. A 1B-row /
1B-distinct-key bench would be the right test — but that's a memory
size we can't run on this host.

**Real lesson:** branchless via late-materialization trades branches
for memory bandwidth. Good trade when the original was branch-bound
(misprediction-heavy); bad trade when it was already memory-bound.
Our groupby is the latter at every cardinality we measure.

## Branchless `ingest_unchecked` + loop-peeled prefetch

**Context (post-Wave-M1).** Looking at the morsel hot loop revealed
~3 branches per row that turned out removable:
- `if (i + pf < end)` — bound check on the prefetch lookahead.
- `if (!tbl.ingest(...)) { error_flag.store(); return; }` — capacity-
  overflow check, dead-on-arrival when caller pre-sized the table.
- One internal branch in `ingest()` for the post-insert capacity
  check (likewise dead).

**Tested:**
1. Added `GroupByTable::ingest_unchecked` — same body minus the
   capacity check; precondition `assert(num_groups < capacity)`.
2. Loop-peeled the morsel + serial loops: main body has no per-row
   bound check, tail loop (last `pf` rows) has no prefetch.

**Measured (i9-9980HK, 50M rows, 8 threads, throughput / 1 MB grain,
best of 3):**

| Stations | Before (ns/row) | Branchless (ns/row) | Δ |
|---|---|---|---|
| 413     | 9.24 | 8.51   | +9% |
| 10 000  | 16.2 | 15.7   | small win |
| 100 000 | 177  | **96** | **+85%** ← biggest single library-level win |

The 100K-station case is the clearest signal: with the table well out
of L1 (256K-slot SwissTable, hot set ~1.7 MB), every per-row branch
shows up because each row already does a memory-bound probe. Removing
the capacity-check branch and the bound-check branch pulls the
inner loop down from ~50 cycles per row to ~30.

**Kept.** `ingest_unchecked` is now the morsel-loop default. The
checked `ingest` stays for callers without pre-sized capacity hints.

---

## Morsel-size × cardinality × prefetch sweep

**Context.** With `--prefetch N` and `--grain-kb N` runtime knobs on
`bench_1brc`, swept the three-axis space at 50M rows, 8T:

| Stations | Grain | PF=0 | PF=16 | Best |
|---|---|---|---|---|
| 413   | 64 KB   | 14.96 | 14.27 | PF=16 |
| 413   | 256 KB  | 12.48 | 11.12 | PF=16 |
| 413   | 1024 KB | 10.61 | 10.37 | parity |
| 10K   | 64 KB   | 88.69 | 91.60 | PF=0  |
| 10K   | 256 KB  | 34.08 | 31.88 | PF=16 |
| 10K   | 1024 KB | 22.74 | 18.07 | **PF=16 (+25%)** |
| 100K  | 64 KB   | 140.5 | 144.3 | parity (compute-bound) |
| 100K  | 256 KB  | 143.5 | 140.7 | parity |
| 100K  | 1024 KB | 122.5 | 128.3 | PF=0 |

**Findings:**

- **Bigger morsels almost always win.** 1024 KB grain beats 64 KB
  grain by 2-3× across the board. The smaller the grain, the more
  morsels, the more partials, the more merge work. There's no
  countervailing locality benefit because each per-morsel partial
  table doesn't fit L1 anyway above ~1K cardinality.
- **Prefetch's break-even is ~10K distinct keys at 1024 KB grain.**
  Below that the hot set (cardinality × 17 bytes) fits L1 from
  repeat-probe locality. Above that prefetch starts to pay.
- **At 100K stations performance plateaus at ~95 ns/row regardless
  of grain or prefetch.** The probe is fully memory-bandwidth bound;
  no amount of prefetch lookahead hides DRAM latency at that scale.
  The fix is structural — fewer probes per row (perfect hashing,
  smaller sketch tables, Bloom-filter pre-screen).

**Kept.** Default scheduler profile unchanged (1024 KB grain,
prefetch off). Bench advertises both knobs for callers that know
their workload's cardinality. Per-table `prefetch_ahead` field is
runtime-tunable (`uint16_t`) with default 0.

---

## Wave M1 — lookahead prefetch in groupby ingest

**Context.** Wave M1 added `SwissTable::prefetch(key)` (warms the
control + slot cache lines for a future find/insert) and tried wiring
it into the groupby ingest hot loop with a 16-row lookahead, on the
intuition that DRAM-miss latency would otherwise stall the probe.

**Tested:**
1. Always-on prefetch in `parallel_groupby_morsel` and the serial
   `groupby_agg_int64` Phase 1 loop.
2. Cardinality-adaptive prefetch (skip when `tbl.ht.capacity ≤ 2048`).
3. Default-off, `if constexpr` opt-in via `BOLT_GROUPBY_PREFETCH_AHEAD`.

**Measured (i9-9980HK, 100M rows, 4 aggregates, throughput profile,
5 runs):**

| Variant | ns/row 1T | ns/row 4T | ns/row 8T (best) |
|---|---|---|---|
| Wave N baseline (no prefetch) | 17.5 | 7.0 | **5.9** |
| Always-on prefetch | 24.2 | 9.7 | 8.3 |
| Capacity-adaptive | 23.9 | 10.6 | 8.5 |

The capacity heuristic looked correct on paper — per-morsel partial
tables are sized to `grain` (128K+ slots, well above the 2048
threshold), so prefetch fired. But the hot probed cache lines
correspond to the actual distinct-key working set (~413 stations for
1BRC), which fits in L1 *because of repeat-probing locality*, not
because of allocated capacity. Capacity is a poor proxy for that
hot working set.

**Kept:** default-off opt-in via `BOLT_GROUPBY_PREFETCH_AHEAD` macro.
The `SwissTable::prefetch` primitive remains so future workloads with
high distinct-key spread (random IDs, large unique-key universe) can
flip the switch. `SwissTable::find_simd` (used by hash-join probe
where build-side cardinality varies widely) keeps its capacity-adaptive
prefetch — there the heuristic is correct because hash-join probes
each key once, no repeat-probe locality.

**Open question:** does the current default win for high-cardinality
groupby (100K+ distinct keys, no repeat locality)? Should be tested
with a dedicated bench before claiming the default works there too.
Likely the prefetch path will win at high cardinality and we'll want
runtime adaptive selection — but the right metric is hot-set size,
not capacity.

## Project rule — multiple implementations, one default

The library may carry **multiple implementations** of the same
primitive (compact-vs-padded `MergeTriple`, scalar vs SIMD hash
probe, Murmur3 vs wyhash mix, …) — but exactly **one is wired in by
default**: the one that wins on the broadest workload class.

- Alternatives ship behind compile-time switches in `bolt_config.h`
  (`#ifndef BOLT_*`) or as compile-time tag-dispatch variants
  (`SwissTable_PreHashed`-style types). **Never runtime branches** —
  keep dispatch zero-cost.
- Each alternative gets an inline trade-off comment at its definition
  AND an entry in this log. Future tuning passes start from the log
  so we don't re-litigate decisions.
- The default exists for the load-bearing case (1BRC-shape low
  cardinality, the bench workloads we have today). Alternatives exist
  for cases we *can* describe but *don't yet measure* (very high
  cardinality, embedded targets with strict footprint budgets, NUMA
  hosts with cross-socket scatter pressure, etc.).

## Welford online (count, mean, m2) — default variance choice for rolling fintech stats  (P2.2)

**Context:** Phase 2 of the fintech kernel port (docs/BOLT_FINTECH_PORT.md)
needed a single online-variance primitive to back RollingStd / RollingZScore
/ Sharpe / Sortino / RollingCorr / RollingSkew / RollingKurt. Three
candidates:

1. **Naive** `E[x²] − E[x]²` — one running `sum` plus one running
   `sum_sq`, then subtract. Fast, one MUL and one SUB at read-out, no
   per-sample division. **Rejected:** catastrophic cancellation when
   variance ≪ mean² (the exact regime for intraday price returns).
2. **Welford's online** `(count, mean, m2)` with
   `delta = x − mean; mean += delta/count; m2 += delta*(x − mean)`.
   One DIV per update, numerically stable down to machine epsilon.
3. **Neumaier/Kahan-corrected sum of squares.** Stabilises the naive
   form but still requires a large subtraction at read-out.

**Kept:** Welford. The per-update DIV is free next to the memory traffic
of a fintech morsel (one cache line per sample dominates), and it's the
textbook-standard primitive (Knuth TAOCP vol. 2 §4.2.2) — reviewers
recognise it instantly.

**Default surface:** both `variance_pop()` (÷ N) and `variance_sample()`
(÷ N−1) are exposed. Tier-2 kernel bodies pick the Bessel-corrected
`variance_sample()` as the default for vol / Sharpe / Sortino because
tick data is modelled as a sample drawn from an unknown underlying
process, which is the statistical convention for those measures. The
pop form stays available for Tier-2 kernels that work on a closed set
(e.g. a fixed-window population over a batch with no implied wider
distribution).

**Open question:** rolling-window Welford (drop oldest + add newest)
needs the Welford-decrement formula. We haven't picked between the
symmetric "West/Chan two-pass" approach and a separate streaming
variant — that decision lands with RollingStd (P5.W.2).

## RSI Wilder vs classical EMA alpha — which convention wins inside rsi.h  (P5.E.5)

**Context:** Phase 5.E.5 ports `CreateRSIProcessor` from chukonu. RSI
requires an exponentially-weighted average of the per-sample gains and
losses, but the EMA-alpha convention is *not* the same as classical EMA.

Two candidates:

1. **Classical EMA** `alpha = 2 / (period + 1)`. This is what
   `EmaState::init(period)` computes. For period=14 → alpha ≈ 0.1333.
   Matches what we already use for EMA (P3.1) and MACD (P5.E.4).
2. **Wilder's smoothing** `alpha = 1 / period`. For period=14 → alpha ≈
   0.0714. Defined by Welles Wilder in *New Concepts in Technical
   Trading Systems* (1978) specifically for RSI, ADX, ATR. Roughly half
   the responsiveness of classical EMA at the same period number.

**Kept:** Wilder `alpha = 1/period`, exclusively inside `rsi.h`. Two
reasons:

- **Chukonu source-of-truth.** `CreateRSIProcessor` at kernels.h:536
  computes `alpha = 1.0 / period` directly. Porting RSI without matching
  this would produce numerically different output for the same period
  argument — the port's round-trip test against the Arrow version would
  diverge.
- **Convention is domain-stable.** Every charting package (TradingView,
  MetaTrader, TA-Lib, pandas-ta) uses Wilder for RSI. A user asking for
  "RSI(14)" expects the Wilder result.

**Implementation shape:** `EmaState::init(period)` hard-codes the
`2/(p+1)` formula. Rather than add a second `init_wilder(period)` method
to `state.h` (which is read-only substrate shared by EMA + MACD), we
bypass `init()` inside `make_rsi_state()` and set `ema.alpha = 1.0 /
period` manually. This keeps `state.h` untouched and localises the
convention difference to `rsi.h`, where the comment makes it auditable.
EWMA (P5.E.2) uses the same "bypass init, set alpha directly" pattern
for a different reason: the caller supplies alpha verbatim (e.g. the
RiskMetrics 0.06 or user-specified decay), not a period.

**Rejected alternative:** adding `EmaState::init_wilder(period)` as a
second constructor. Would be one extra call and one extra source of
truth for "which alpha convention applies here?" — better to keep
`state.h` minimal and let each kernel header declare its convention in
its own `make_*_state()` constructor.

**Open question:** ATR (P5.R.4) currently uses a rolling arithmetic
mean. The canonical Wilder ATR uses the same `alpha = 1/period`
smoothing as RSI. When ATR gets its Wilder-form alternative kernel
(`atr_wilder.h`?), it should copy the bypass-init pattern from
`rsi.h::make_rsi_state`. Document that port choice in a new design-log
entry at that time.

## Rolling-window Welford — rescan vs decrement  (P5.W landing, closes P2.2 open question)

**Context:** Phase 5.W landed ten Welford-based fintech kernels
(WelfordMeanVar, RollingStd, RollingZScore, SharpeRatio, SortinoRatio,
RollingCorrelation, RollingSkew, RollingKurt, Autocorr, RiskMetricsVol).
Five of these are true sliding-window moment kernels (RollingStd,
RollingZScore, RollingCorrelation, RollingSkew, RollingKurt); the rest
are either streaming (no window) or scalar-broadcast (whole-batch).

The P2.2 entry flagged an open question for sliding-window Welford:
Welford's online formula is only stable for *append-only* streams. A
rolling window needs both an add and a drop — the "symmetric Welford"
variant (West 1979 / Chan et al. 1983) exists but reintroduces a
subtraction that can cancel when the dropped value is close to the
current mean.

**Candidates for the rolling variants:**

1. **Welford-decrement.** Maintain `(count, mean, m2)` online; apply
   the inverse Welford update on eviction. `O(1)` per row, but
   accumulates cancellation error over long streams — especially for
   higher moments (skew m3, kurt m4).
2. **Rescan from ring.** Recompute mean and central moments from the
   whole `RollingRing` each row. `O(w)` per row; every row produces a
   fresh accumulator with no history-dependent cancellation.

**Kept: rescan from ring.** Reasoning:

- **Chukonu-parity.** `CreateRollingStdProcessor`,
  `CreateRollingZScoreProcessor`, `CreateRollingCorrelationProcessor`,
  `CreateRollingSkewProcessor`, `CreateRollingKurtProcessor` in
  `chukonu/fintech/kernels.h` all rescan. Matching the numerical
  behaviour keeps the regression-parity plan in `BOLT_FINTECH_PORT.md`
  intact — Arrow-output vs Bolt-output must match bit-for-bit (or
  within 1e-12) for the port to be considered landed.
- **Windows are small.** Typical fintech rolling windows are ≤256
  (intraday SMA, vol lookbacks). A 256-double rescan is ~2 KiB of
  sequential L1 traffic per row — the ring is already cache-hot from
  the push, so the `O(w)` cost is dwarfed by the per-row output store
  and surrounding morsel plumbing.
- **Higher moments are where decrement hurts most.** Pébay/Bennett
  (Sandia National Laboratories, 2008) analyses of sliding higher-moment
  statistics show decrement errors on m3/m4 growing as O(sqrt(stream
  length / window)) in typical financial signals — enough to silently
  bias CornishFisherVaR (P5.S.9) or MAD outlier flags (P5.S.14).
- **Streaming kernels are unaffected.** WelfordMeanVar, SharpeRatio,
  SortinoRatio are append-only or whole-batch — they use the streaming
  `WelfordAccumulator` directly. Rescan only applies to the five
  rolling-moment kernels.

**Shared helper:** `welford_rescan_pop<kCap>(ring, &mean, &var)` in
`rolling_std.h` is reused by `RollingStd` and `RollingZScore`. The
correlation / skew / kurt / autocorr kernels inline their own rescan
because they need additional accumulators in the same pass (cov, m3,
m4, lagged means).

**Also matched from chukonu (numerical-convention notes, per-kernel):**

- `WelfordMeanVar` emits **population** variance (`m2/count`), not
  sample — streaming case, chukonu-parity.
- `SharpeRatio` uses **sample** variance (`m2/(n-1)`), annualised by
  `sqrt(annualization_periods)`, default `periods = 252`. Scalar
  broadcast across the batch. Chukonu divides by `n-1` here, unlike
  its rolling-moment kernels.
- `SortinoRatio` divides the downside sum-of-squares by `n`
  (total sample count), **not** by the number of downside
  observations — a chukonu idiosyncrasy we match for parity.
- `RollingKurt` emits **excess** kurtosis (`m4/m2² - 3`), the
  finance-industry default.
- `RollingSkew` emits **raw / biased** skewness (`m3 / stddev³`,
  population moments), not Fisher-Pearson g1.
- `RiskMetricsVol` emits **stddev** per row (not variance), seeded at
  `|r0|` on the first sample.
- Warmup convention across the rolling kernels: chukonu emits **0.0**
  (not NaN) for `w < min_required` — `w < 3` for skew, `w < 4` for
  kurt, `w < 2` for correlation, `w < w+lag` for autocorr. Matched
  verbatim.

**Open question:** for windows >1024 the rescan cost starts to eat
into the morsel budget. If a future workload demands that scale,
revisit the symmetric-Welford-decrement path with Kahan / Neumaier
compensation on the subtraction, gated behind a compile-time
`BOLT_WELFORD_DECREMENT` flag in `bolt_config.h` (default off).
Chukonu-parity tests would need a looser tolerance in that mode.

## Rolling quantile — SortedRing vs streaming approximations

**Context / date.** Phase 5.S fintech port, Apr 2026. HistoricalVaR,
HistoricalCVaR, MedRV, and OutlierFlagMAD need a rolling quantile /
rolling median primitive. Chukonu (the Arrow-based reference)
allocates a fresh `std::vector` per row, copies the window in,
sorts it, and throws it away. Every row: one malloc, one free, a
cache-cold sort of `w` doubles. For a 10-row-per-tick stream at 10k
ticks/s that's 100k mallocs/s of pure overhead.

**What we evaluated.**

1. **SortedRing<T, kCap>** (chosen, default).
   Fixed-capacity insertion-sort under eviction: two parallel arrays
   (`raw[]` in insertion order, `sorted[]` ascending). Push = one
   `std::lower_bound` + one `memmove` to close the evicted slot +
   one `lower_bound` + one `memmove` to open the insertion slot.
   No heap, no branch on data in the hot loop body.
   - Cost: **O(w) per push**, O(1) quantile / O(1) median / O(k)
     tail-sum for CVaR.
   - Memory: `2 * kCap * sizeof(T)` bytes, pinned in graph arena once.
2. **Tukey's two-heap median** (rejected).
   `std::priority_queue`-based two-heap (max-heap for the lower half,
   min-heap for the upper) gets O(log w) push but: (a) heap
   allocation under the std containers, (b) lazy-delete eviction
   leaves tombstones, (c) only solves the *median* cleanly —
   arbitrary quantile and tail-sum both need a sorted linearisation
   anyway. We'd need a second data structure for CVaR regardless.
3. **P² / GK / t-digest streaming approximations** (rejected, deferred).
   O(1) push, O(1) quantile. Approximate: can be 1–5% off on heavy
   tails, which is exactly where VaR / CVaR live. Accuracy bound is
   distribution-dependent; reproducing chukonu's numerics for the
   round-trip tests would need a loose tolerance. Revisit only if
   a workload forces us off SortedRing.

**Why SortedRing wins as the default.**
- **Exact.** Bit-for-bit agreement with chukonu's
  sort-then-index-the-vector reference, modulo the floor-on-fp
  boundary. Enables tight `EXPECT_NEAR(..., 1e-9)` test tolerances.
- **Zero allocation.** The kCap arrays are graph-lifetime-pinned.
  No per-row heap churn; deterministic tail latency.
- **Cache-friendly.** Both arrays are contiguous; the memmove tails
  stream through a single L1 line for typical w ≤ 64.
- **Acceptable asymptotic.** Tier-2 fintech windows are small:
  ATR 14, Bollinger 20, RSI 14, HistoricalVaR typically 250, MedRV
  is batch-wide. O(w) per push is fine at w ≤ 512; the SortedRing
  hard cap at `kCap` is a template parameter the caller picks.

**Alternatives kept compile-accessible.** The header comments in
`sorted_ring.h` spell out where P²/GK/t-digest would slot in if a
future workload changes the trade-off. Per Bolt's "multiple impls,
one default" rule, we don't ship the alternatives today — they live
in the log as an open question so future tuning starts from
measured-not-remembered.

**Open question.** For `w > 1024` the O(w) memmove dominates and a
piecewise-linear skiplist (or GK summary with 1% ε) would overtake.
If a user ships VaR with a 10-year rolling window of minute bars
(~5M samples), revisit and add a second impl behind
`BOLT_SORTED_RING_APPROX` in `bolt_config.h`.

## How to add an entry

1. Run the change. Capture before/after numbers (≥3 runs each).
2. Append a new `## Topic — alt A vs alt B` section to this file.
3. State context, what was tested, the numbers, what you kept, why.
4. If the rejected alternative might come back later (different
   workload, new hardware), say so explicitly in an "open question"
   line — that's how `MergeTriple` got its high-cardinality followup.

---

## 2026-05-01 / soft-delete substrate — atomic-bitmap primitives lifted from MarbleDB BM25

Context: MarbleDB BM25's Wave-9.2 rebuild (llm-station plan
`this-was-a-freach-hashed-crab.md`) needed a lock-free tombstone bitmap
for `bm25_remove_doc`. The first cut inlined `std::atomic<uint64_t>*` +
`fetch_or` + bit-tests directly inside `src/ext/bm25.cpp`. That pattern
will repeat for every future "soft delete" surface (PDX cluster
live-mask, HNSW evicted-entry mask, episodic retire bitmap), so the
primitive moved to Bolt.

What landed: `include/bolt/kernels/bolt_atomic_bitmap.h` —
- `atomic_bitmap_words_for(n_bits)` constexpr sizing.
- `atomic_bitmap_set(words, bit) → bool` — `fetch_or(acq_rel)`; returns
  true iff this call performed the 0→1 transition.
- `atomic_bitmap_clear(words, bit) → bool` — `fetch_and(~m, acq_rel)`.
- `atomic_bitmap_test(words, bit) → bool` — relaxed load + bit test.
- `atomic_bitmap_popcount(words, n_words)` — relaxed loads + Bolt's
  existing `bolt_popcount64`.
- `atomic_bitmap_clear_all(words, n_words)` — release stores.

Also extended in this pass:
- `bolt_binsearch.h` gained `contains_{i64,u64,f64,f32}` — `lower_bound`
  + branchless tail compare. Removes the per-consumer
  `sorted_contains` inlining MarbleDB and future filter-pushdown
  consumers were going to redo.
- New header `include/bolt/kernels/bolt_smallsort.h` —
  `sort_small_{u64,i64,u32}_asc` insertion sort with `kSmallSortCap=1024`.
  Used by MarbleDB's BM25 boolean-query drain (`bm25_query_and` /
  `bm25_query_or`).

Tests landed: `tests/test_bolt_atomic_bitmap.cpp` (6 assertions
including 8-thread concurrent-set race), `tests/test_bolt_smallsort.cpp`
(7 assertions, randomised cross-checks against `std::sort`). Both green
under MSVC RelWithDebInfo.

What we kept: scalar insertion sort for `sort_small_*`. Open question:
SIMD bitonic merge for `n ≥ 32` would beat insertion sort for the
high end of the cap range; left as a future dispatch path because
MarbleDB BM25's actual `n` is ≤ ~50 in profile. When a consumer profile
shows the n ∈ [32, 1024] range is hot, write a topic file under
`docs/research/smallsort-simd.md` and add an opt-in
`#ifdef BOLT_SORT_SMALL_SIMD` switch.

Open question: `atomic_bitmap_clear_all` uses release stores
non-atomically with respect to concurrent writers. A correct
"reset-while-others-write" path needs a per-word CAS loop — defer
until a consumer actually needs concurrent-reset semantics (none today).

---

## bolt::parse::json fionn-parity wave — SAX + NDJSON + SIMD plain-run

Decision: ONE scanner, two sinks via compile-time template dispatch
(`TapeSink` for the structural-index tape, `SaxSink` for event
callbacks). The alternative — a separate hand-written SAX scanner —
would duplicate string/number/keyword scanning and drift; the template
keeps zero runtime dispatch on the hot path (Bolt's one-default rule:
the tape stays the default consumer surface, SAX is the streaming
opt-in for constant-memory pipelines).

Landed:
- `sax_parse` (events, no tape, no arena, O(depth) memory; abort via
  callback-false, distinguished from malformed input so NDJSON
  ignore_errors never swallows a consumer abort).
- `ndjson_for_each` / `ndjson_for_each_sax` (SWAR newline framing,
  CRLF trim, scratch-arena reset per record, ignore_errors + stats).
- `string_plain_run` (AVX2 behind BOLT_SIMD_AVX2 + SWAR fallback) and
  `digit_run` (SWAR) accelerating string bodies and number bodies.
- `parser_init` replacing the whole-Parser memset: the 17 KB
  path_stack zeroing per parse was a 100x write amplification on
  ~170-byte NDJSON records (NDJSON throughput +48% from this alone).

Measured (bench_json, MSVC Release AVX2): full tokenization
0.62–0.84 GB/s; NDJSON tape-per-record ~0.56 GB/s. fionn's 4–8 GiB/s
headline is selective skip-scanning, not full tokenization — the next
lever is a simdjson-style stage-1 structural bitmap with folded UTF-8
validation, slotting in behind the same sink seam. Deferred until a
consumer profile demands it; tracked in
docs/research/json-skip-architecture.md.

Tests: test_bolt_parse_json 20/20 (SAX event-sequence vs tape, abort,
null-callback skip, plain-run boundary stress at 40 offsets, NDJSON
clean/dirty/strict/abort). Bench: benchmarks/bench_json.cpp.

## 2026-06-11 / K-AGG-C — two-pass typed GROUP BY ingest (windowed gid materialisation + columnar accumulate)

Context: chukonu TPC-H Q1 @ SF1 spent 1034 ms (175 ns/row) in
`groupby_agg_multi_key_typed_ingest` — one per-row loop doing a Utf8
content hash, a SwissTable probe, and a runtime (AggKind × BoltType)
dispatch per aggregate per row.

What we tried (bench_groupby `q1_shape_xmorsel` 6M rows / 4 groups /
2 short-Utf8 keys / 3×d128 SUM + COUNT(*) + AVG(d128), and
`i64key_10k_xmorsel` 6M rows / 10k int64 groups / d128 SUM + COUNT(*)):

- **Two-pass restructure** (pass 1 materialises `gid[]` per ≤65536-row
  window with per-window shape classify; pass 2 one dispatch per
  (kind,type) per window): 77.0 → 39.8 ns/row Q1, 30.6 → 19.5 10k. KEPT.
- **Pre-hash phase + SwissTable prefetch at distance 8** (separate
  phase-A loop into a 64KB hash scratch): no measurable win over fused —
  BACKED OUT in favour of a software-pipelined ring (below).
- **Fused pack+hash ring (kGbPfDist=8)** — pack each row once, prefetch
  8 ahead from a stack ring: pass-1 20.3 → 16.2 ns/row Q1. KEPT.
- **Counts only for Avg**: `counts` has exactly one reader (finalize's
  Avg divisor); skipping the per-row `cnt[g] += valid` chain for
  Sum/Min/Max/Count/CountStar. KEPT (combined with the next two ~28.3).
- **Scalar-lane d128 accumulate (`gb_d128_acc`)**: MSVC routes by-value
  16-byte `Decimal128` through stack temps even under `__forceinline`,
  turning `a[g] = d128_add(a[g], p[r])` into a store-forwarding chain —
  ~5.0 ns/row for ONE sum loop. Writing the lo/hi lanes in place:
  ~2.4 ns/row. Biggest single win; KEPT (loop-local helper; the
  general-purpose `d128_add` API is unchanged).
- **Bank-split accumulators** (4 banks × ≤1024 groups, rows cycle banks,
  merge per window; eligibility `count >= 64*entry_count`): breaks
  same-group RMW serialisation for low-cardinality GROUP BYs. Neutral
  before the scalar-lane fix (the spills dominated), additive after.
  KEPT.
- **Branchless 4-entry MRU pass-1** (entry_count ≤ 64 at window start):
  packed-key compare mask + ctz, round-robin replace, sentinel init —
  resolves rows with NO hash and NO table touch. An early-exit
  move-to-front variant mispredicted on every random key change and was
  ~1 ns SLOWER than the ring — BACKED OUT for the branchless mask. KEPT.

Final: **Q1 shape 77.0 → ~24 ns/row (3.2×, gate ≤25), 10k-int 30.6 →
~16 ns/row (1.9×, gate ≤18)**. The 10k gate is a no-regression
watermark, not an aspiration: SwissTable find floor ~5.4 + hash ~1.7 +
pack/memo/gid ~3.5 + pass-2 into L2-resident accums ~5.0.

Correctness invariants (test_bolt_groupby_twopass, 15 tests): the
specialised hash is a byte-exact replica of `gb_detail::hash_keys`
(fuzzed 20k cases incl. garbage StringView padding) because a window
may run two-pass while the next runs the fallback against the SAME
SwissTable; inline-Utf8 cells are canonicalised (padding zeroed) at
insert in BOTH paths so raw-u128 equality == content equality.
`apply(Sum, Float64)` integer-adds the double's bit pattern — a
PRE-EXISTING bug preserved bit-for-bit via gb_p2_generic (filed, not
fixed silently). Opt-out: `BOLT_GROUPBY_TWOPASS_DISABLE`.

Window-size sweep (BOLT_GROUPBY_INGEST_WINDOW now a config knob): Q1
shape measured 23.6 / 24.1 / 24.1 / 24.1 ns/row at 32k / 64k / 128k /
256k windows — flat within run noise, so the 65536 default stands (the
per-window costs — classify scan, bank zeroing, dispatch — already
amortise fully at 32k; the gid scratch is the only footprint that
scales, 4B/row).

## 2026-06-11 / W-DEC inc 2 — Decimal64 flows through the typed groupby + dec64 kernels

Context: chukonu now LOADS p<=18 decimal columns as `Decimal64` (int64
mantissa). The typed groupby must aggregate them exactly with NO
plan-time overflow proof available yet (the proof/lane stamp is the next
increment).

Decision: Decimal64 cells WIDEN to d128 at `read_cell16` (sign-extend),
so every existing Decimal128 accumulate/compare path applies verbatim;
`out_type` widens SUM(Decimal64) -> Decimal128 and keeps MIN/MAX at
Decimal64 (they cannot grow); AVG reuses the d128 rescale(+4)/div
finalize bit-for-bit. The two-pass pass-2 gains `gb_p2_sum_dec64` — a
columnar loop reading 8-byte mantissas and accumulating into the FULL
d128 cell lanes in place (the gb_d128_acc lesson applied) — so unproven
Decimal64 sums keep K-AGG-C's columnar perf instead of falling to the
per-row apply() dispatch. Banked variant deliberately omitted: once the
lane stamp lands, PROVEN sums route to gb_p2_sum_int<int64_t> (+banks)
and the dec64 loop remains only for unprovable cases.

New `bolt/kernels/bolt_decimal64.h`: `widen_to_d128` (<=0.6 ns/row
target), `rescale_up` (exact x10^pow, caller-proved, debug re-check),
`widen_one`, `k_dec64_pow10`. Test: Decimal64PayloadSumOverflowsIntoD128
(per-group sum = 2^64 — exactness REQUIRES the d128 accumulator; Sum
widens, Avg divides exactly, Min/Max stay Decimal64). Suite 16/16; the
chukonu SF1 golden gate is 22/22 data-level with Decimal64-loaded money
columns at unchanged query times (memory traffic on those columns
halved).

## 2026-06-12 / W-DEC inc 4 — AggSpec.lane: proof-carrying int64 sum accumulation

`AggSpec.lane` (u8; 1 = caller proved row_bound x max|value| <= INT64_MAX
at plan time). Lane-1 Decimal64 sums run `gb_p2_sum_dec64_lane_bank`:
pure-int64 bank accumulation per window, merge widens each per-group
window subtotal into the persistent cell via gb_d128_acc — the cell
stays a TRUE Decimal128 always, so lane-1/lane-0/fallback windows
compose with one accumulator representation (no finalize
reconciliation). Window subtotals fit int64 under the contract because
every partial sum is bounded by sum|values| <= row_bound x max_abs.
Finalize debug-asserts the contract (total == sign-extension of lo).
Measured: q1_shape 24.43 ns/row (gate <= 25 holds); dec64 lane0 21.28 vs
lane1 20.97 — parity-to-slight-win at 4 groups (the carry chain is not
the bottleneck there; the lane loop's value is proof-routed safety at
zero cost, and wins grow with group count). Tests 20/20 incl. bit-exact
lane on/off parity at near-INT64_MAX totals and forced-fallback mixing.
New dec64 kernels: sum_to_d128(_selected) — streaming global-sum folds,
bit-identical to the per-row d128 fold by associativity.

## 2026-07-15 / G2FEAT-13 — radix route-hash kernels: one source of truth for bucket routing

Radix-partitioned aggregation (chukonu follow-up) routes each input row to
a bucket sub-table, aggregates buckets independently, and concatenates —
sound ONLY if a row and its stored group always land in the same bucket.
The entire design therefore rests on one invariant:

    gb_route_hash_rows(row r) == gb_merge_hash_stored(state, gid_of(r))

Decision: the bucket selector is the LOW bits of the stored-hash replica —
`route_hash & (P - 1)` — never a re-mix and never high bits. Rationale:
chukonu's existing W-J5 class merge buckets by
`gb_merge_hash_stored(state, gid) % n_classes` (hash_agg_typed_op.cpp),
which for a power-of-two class count IS the low-bit mask; using the same
selector means the already-tested merge/adopt machinery works on radix
buckets unchanged. `radix_partition_hashes` (bolt_radixpart.h) is the
histogram+scatter over caller-supplied FINAL hashes (sel-composing, stable,
O(n), no alloc); `radix_partition_hash_i64` keeps its own SplitMix64 mix
for raw-key callers — the two are different tools, documented at both.

Why one source of truth: `gb_route_hash_rows` (bolt_groupby.h) is a
column-major, type-branch-hoisted replica of `gb_detail::hash_keys` — the
exact hash every ingest path uses (per-row fallback directly; the two-pass
path via its byte-exact register replicas gb_hash_packed/gb_hash_inline_sv)
and the exact hash `gb_merge_hash_stored` reproduces from stored cells
(stored cells ARE read_cell16 results; Utf8 hashes content bytes, so
spilled deep-copies and canonicalised inline padding cannot diverge). Any
drift here silently splits one logical group across buckets → duplicate
output groups; the invariant property test
(tests/test_bolt_groupby_radix_hash.cpp) asserts route == stored hash for
EVERY row across key-type mixes {Int64} {Int32} {Date32} {Int64,Int64}
{Int64,Utf8-inline} {Utf8-spilled} {Int64,Int32,Utf8-mixed} × seeds,
through the REAL begin/ingest paths (incl. gb_grow rehash and sparse sel).

Also landed: `GbSharedScratch` + `groupby_agg_multi_key_typed_begin_shared`
— P bucket sub-tables on one worker share ONE gid scratch (256 KiB) instead
of P private copies, banks disabled (banks pay off for one big table, not P
small ones); ingest across sharing states must be serial (documented
contract). The historical `_begin` forwards with `shared = nullptr` and is
behaviour-identical.

## 2026-08-04 / G2FEAT-89 (tracker "B2") — salt-in-entry SwissTable probe: measured GO, `SwissTableSalted` landed as a named alternative

**Question.** chukonu's own aggregation-engine profiling (`extern/chukonu/docs/
research/53-aggregation-engine-synthesis.md`) attributes ~94% of ClickBench
Q16/Q10 wall time to the int64 GROUP BY ingest probe, and it is measured
*parallelism-negative* (62 ns/row/worker @8t vs 32 ns/row @1t — 8 independent
per-worker tables contend for DRAM bandwidth). Does co-locating a salt (upper
hash bits) with the key+accumulator in one cache-line entry — instead of FLAT
`SwissTable`'s ctrl-byte array plus a separate key/accumulator array — actually
fix that, or does it only look good single-threaded and evaporate under DRAM
contention (the fate of every other lever tried so far — see "Measured dead
ends" in `docs/intent/single-box-engine-strategy.md`)?

**Method — measure before touching the primitive.** New
`benchmarks/bench_salt_probe.cpp`, four approaches over the IDENTICAL key
stream (correctness cross-checked: all four must agree on (distinct groups,
total count) before any timing is trusted):

- **A** — the REAL, unmodified `bolt::SwissTable` (ctrl-byte array, SIMD group
  scan) mapping key -> slot, plus a separate `accum[]` array (the shape every
  real caller, chukonu's hash-agg op included, already uses).
- **D** — `bolt::SwissTableInterleaved` (the existing "per-group co-location"
  alternative, already in this file, already known ~6%-ish) + separate
  `accum[]` — included as a same-harness control: if this bench doesn't
  roughly reproduce "small, not a fix" here too, the harness is suspect.
- **B** — salt-in-entry, scalar: one open-addressed array of {salt, key,
  accum} entries (see `SwissTableSalted` below for the exact 32-byte layout
  and why it isn't 16).
- **C** — B + windowed software prefetch (32-row window; ClickHouse/StarRocks-
  style: precompute a window of hashes, prefetch each target entry line, probe
  after the whole window is in flight).

Swept table sizes crossing L1 -> L2 -> L3-boundary -> DRAM -> the exact
production shape (17M distinct / 100M rows, the Q16 shape), each size run at
**both 1 and 8 threads, each thread owning its own full-size table** — the
per-worker-independent-table shape that makes A parallelism-negative in
production. A layout only fast at 1t would not have been a green light.

**Result (AMD Ryzen AI MAX+ 395, MSVC RelWithDebInfo, NATIVE SIMD tier;
full numbers: `bench_salt_probe` stdout, this commit).** Ratio is A's ns/row
divided by the candidate's (>1 = candidate faster):

| distinct | ~table size | 1t: B / C | 8t: B / C |
|---|---|---|---|
| 2K | L1 | 0.66x / 0.68x | 0.78x / 0.86x |
| 50K | L2 | 1.09x / 1.05x | 1.28x / 1.94x |
| 1M | L3-boundary | 2.37x / 3.66x | 2.63x / 3.62x |
| 4M | DRAM | 2.94x / 3.79x | 1.62x / 2.27x |
| **17M (Q16 shape)** | **DRAM, prod-matched** | **3.16x / 4.16x** | **2.04x / 2.34x** |

D (interleaved control) never won in this harness (0.6x-1.3x across every
size) — consistent with "small or negative, not a fix," which is what made A
a trustworthy control for this bench's methodology rather than a fluke.

**Reading it.** Below ~L2 residency there is no win (sometimes a real
regression) — A is already near-optimal when the table is cache-resident, and
B/C pay for a bigger entry (32B vs A's ~17B/slot) and a branchier probe for
nothing in return. That's fine: it isn't the target regime. From the L3
boundary up, B and C win clearly and — the load-bearing result — **the win
survives at 8 independent per-thread tables under real DRAM contention**: at
the exact production shape, C is 4.16x faster at 1t and *still* 2.34x faster
at 8t. That is the one number every prior lever in this file failed to
produce (see "Measured dead ends" — vectorized batched probe, per-group
co-location, cache-residency cap-tuning all either didn't move the needle or
made 8t worse). Windowed prefetch (C) consistently beats plain salt-in-entry
(B) once the table exceeds cache — expected, since it overlaps DRAM miss
latency across the window instead of stalling one row at a time; the
interesting finding is C also nudges ahead at L2 (1.94x @8t on the 50K-distinct
point) where B alone is only marginal, so the prefetch pattern itself carries
real weight even before the entry saves a cache line.

**Decision: GO. `SwissTableSalted` (this file) lands as a NAMED ALTERNATIVE,
not a default swap.** Same kept-code-paths policy as `SwissTableInterleaved`
above (C3): FLAT `SwissTable` remains the default for `SwissJoinBuild` /
`GroupByTable` and every other existing call site — nothing currently wired
to `SwissTable` changed. `SwissTableSalted` is reachable by name:
`create(hint, arena)`, `find_or_insert(key, initial) -> int64_t*` (in-place
accumulate, no second array), `find(key) -> int64_t*`, and
`find_or_insert_batch(...)` (the measured-strongest windowed-prefetch
variant, "C" above, as a reusable primitive rather than every caller
hand-rolling its own window loop). 5 new tests in `tests/test_bolt_join.cpp`
(`BoltSwissSalted.*`): round-trip, in-place-accumulate-matches-ground-truth,
bounded-fail-never-loops-forever on a deliberately undersized table, batched
windowed-prefetch byte-identical to the scalar loop, and a direct
cross-check against FLAT `SwissTable` + separate `accum[]` over the same
random stream (same (distinct, total), not just "doesn't crash"). Full suite
unaffected: 122/122 before and after (the new cases live inside the existing
`test_bolt_join` ctest entry, so the ctest-level count doesn't move; gtest
case count inside it goes 9 -> 14, all green).

**What would flip the choice** (i.e., when to reach for `SwissTableSalted`
instead of `SwissTable`): the aggregate/join-build table is expected to
exceed L2-L3 residency (roughly >1M int64-keyed groups on commodity server
L3 sizes) AND the payload is a single inline int64 (sum/count/min/max-
shaped) — not a composite or wide record, which still wants FLAT's
key->index-into-a-wider-record shape. Below that size, or under memory
pressure where the ~1.9x larger footprint (32B/entry vs FLAT's ~17B/slot)
can't be afforded, FLAT stays the right choice — reflected honestly in the
"no win below ~L2" row of the table above, not asserted as a universal win.

**Scope note.** This lands the bolt PRIMITIVE only, measured and tested in
isolation. Wiring a cardinality-based picker into chukonu's real hash-agg
operator (the G2FEAT-362 productionization) is explicitly out of scope here
— chukonu's own `bench_agg_salt_micro.cpp` prototype already found that a
naive parallel-path wrapper around an early version of this idea (20 salt
tables x memset/run + a disk funnel) was 5.8x WORSE than doing nothing, i.e.
the wrapper cost swamped the probe win. That integration risk is real and
belongs to a dedicated chukonu-side session with its own measure-first gate
(`extern/chukonu/docs/research/53-aggregation-engine-synthesis.md`, "Inc 1"),
not bundled into this primitive-level change.

## SwissTableGrowable — growable/erasable sibling of SwissTable (G2CHK-85, 2026-09-16)

**Decision:** grow the SwissTable family by one member rather than adopting a
different growable-hash-table design. `bolt::SwissTableGrowable`
(`include/bolt/join/bolt_swiss_growable.h`) keeps `SwissTable`'s exact layout
(ctrl bytes, 7-bit `swiss_tag`, 16-slot SIMD group scan, mirrored tail group,
{u64 key → u32 value-as-index} slots) and adds the two capabilities the fixed
table deliberately lacks: real erase (Abseil-style tombstones, 0xFE, with the
was-never-full revert-to-Empty early-out so low-load churn accumulates zero
tombstones) and a real bounded grow/rehash path (7/8 occupancy trigger; ×2 when
live-dominated, same-size tombstone purge when churn-dominated; hard
`max_capacity` ceiling past which insert fails cleanly; new arrays from the
same captured Arena, superseded ones become arena garbage). Alternatives
weighed and rejected — folly F14 (chunk overflow counters: different layout
family), Robin Hood backward-shift (O(cluster) erase + breaks the group-scan
early-exit), hopscotch (displacement cascades): full rationale in
`docs/research/growable-swiss-table.md`.

**Why it exists:** the 2026-09 audit found the epoll/kqueue/IOCP event loops'
fd→handler registries — probed on every dispatched I/O event, mutated on every
socket open/close — sitting on `std::unordered_map`. Those two POSIX loops now
ride `FdRegistry<Data>` (`src/api/net/fd_registry.h`: SwissTableGrowable +
stable segmented slot pool for the non-trivially-copyable `std::function`
payload), which also fixes the latent rehash-under-the-dispatcher iterator
hazard the map had. Measured (M4, min-of-7): churn (erase+insert at steady
size) 27–28 ns/op vs unordered_map's 71–96; find-miss ~4× faster; small
fully-cached registry mix is parity (~4.2 vs ~4.1) — the win there is bounded
memory + zero per-insert heap allocation, reported honestly.

**Default:** `SwissTable` (fixed) remains the default for build-once workloads
— its pre-sized insert is ~2.6× faster than growable's grow-as-you-go insert
and its struct is smaller. Reach for `SwissTableGrowable` only when the
lifetime includes erase or unknown growth. What would flip the choice back:
none foreseen — the two contracts are disjoint by workload shape.

**Follow-up:** Windows IOCP (`event_loop_iocp.cpp`, `async_io_iocp.cpp`
`associated` map) takes the same registry when a Windows build box is in the
loop; `async_io_epoll.cpp`'s dead `<unordered_map>` include was removed.


## Persisted byte hashes — fixed v1 alongside configurable in-memory hashes

**2026-10-08.** A downstream Bloom-reader review exposed that persisted hash kind1 did not encode `BOLT_HASH_TIER`. Kept configurable generic hash behavior unchanged and added explicit fixed WYHASH3-v1 byte/SV/batch helpers. Pinning only the reader would lose keys from files written under another tier; the consumer instead conservatively ORs the three supported historical finalizers for legacy files and writes a new explicit stable tag. Nine tests pass under each tier; no isolated kernel speedup is claimed. See [contract and verification](persisted-byte-hash-v1-2026-10-08.md).

## 2026-07-18 / perf-pass — f32/f16 float-activation SIMD GEMV (compute_gemv.h)

LLM decode is memory-bandwidth-bound: every weight is read once per token.
The dense-family hot path (attention Q/K/V/O, dense FFN, lm_head) was a plain
scalar f32 dot (`bolt::compute::matmul`'s F32 tier + the consumer's
`linear_forward`), measured at a flat ~5 GF/s (~10 GB/s) — it cannot even
saturate DRAM. An AVX-512 FMA GEMV hits the CPU's real memory wall (~19-25
GF/s, ~40-50 GB/s), a measured ~4x on real model shapes (67 MB attn / 235 MB
FFN) and ~12x L2-resident.

Decision: add an f32/f16 float-activation SIMD GEMV as a NEW default tier,
living in bolt (the shared substrate) as `bolt::compute::matmul_f32` /
`matmul_f16` (compute_gemv.h), NOT in the consumer. It rides in the existing
per-source-ISA `bolt::compute_idot` library and reuses that module's exact
shape: intrinsic kernels in dedicated TUs compiled at `/arch:AVX2` (+F16C) and
`/arch:AVX512`, a baseline-ISA CPUID probe, and a C++11 magic-static
function-pointer table resolved ONCE (AVX-512F > AVX2+FMA+F16C > scalar), hot
path = one indirect call. This is the same justified exception to bolt's
"no runtime dispatch" rule that idot_dispatch.cpp documents (probe amortized
over a heavy GEMV, not paid per element).

Algorithm (ggml's ggml_vec_dot_f32 as the reference, written bolt-native — no
vendored source, so bolt stays zero-dependency): 4 independent f32 accumulators
over a STEP-unrolled body (32-wide AVX2 / 64-wide AVX-512) to hide FMA latency,
tree-reduce, then a final f64 horizontal sum + f64 scalar tail. f16 weights
upcast on the fly (_mm256_cvtph_ps / _mm512_cvtph_ps) so the GEMV reads 2 bytes
per weight instead of 4.

Why the default wins / what flips it: SIMD reorders the f32 reduction, so
matmul_f32 is NOT bit-exact vs the scalar f64 reference (unlike the integer
IDOT kernels) — it agrees to ~1e-6 relative, inside every consumer oracle's
1e-3 tolerance and preserving greedy token-exactness. The scalar tier stays
reachable (and is what non-AVX2 hardware runs + what test_bolt_gemv compares
against). Gate: bench_compute_gemv asserts a 2.5x GFLOPS floor over scalar on
model shapes when a SIMD tier is present, catching a silent /arch-flag or
CPUID-probe regression to scalar (which the equality test cannot). The choice
flips only if a consumer needs bit-exact reproducibility across ISA tiers — it
would then pin the scalar tier.

## 2026-07-18 / perf-pass 2 — threaded + quantized dense decode: near llama.cpp parity

Follow-up to the f32/f16 SIMD GEMV entry. Established the llama.cpp baseline on
the target box (Ryzen AI Max+ 395, 16 cores, ~256 GB/s UMA) with a real model
(Qwen2.5-0.5B-Q8_0): llama.cpp tg128 = 116 t/s; boltllm f32-resident = 27 t/s
(23%). Decode is memory-bandwidth-bound and the gap mapped almost exactly to
bytes/weight (f32 4B vs Q8_0 ~1B).

Closed the gap on the CPU with three stacked, measured levers, all preserving
coherence:
1. Threaded per-layer GEMV: fan attention/FFN GEMVs across the shared pool by
   output-row blocks (one core hits ~46 GB/s of the ~256 aggregate). Measured
   2.0-2.6x over single-core SIMD. Zero numeric change (row-block independent).
2. Quantized-resident dense weights (opt-in BOLTLLM_DENSE_QUANT=int8|int4):
   requantize at load, route attention/lm_head through a threaded int8-activation
   IDOT and the dense FFN through the existing ExpertFfn IDOT dispatch. Int8: 60
   t/s coherent (52% of llama.cpp); Int4: 90 t/s (77%) but per-row-scale int4 is
   too coarse for a 0.5B model (degraded output -> Q4_K block-quant is the fix).
   f32 forward-oracles stay green (opt-in). Int8 is the fast-and-coherent default.
3. Branch-free online-softmax attention (flash-attention-style): one streaming
   pass over KV per head (running max + f64 denom + rescaled context), no scores
   buffer, no separate softmax pass. Token-exact (oracle green).

GPU verdict (measured, not assumed): lm_head on the iGPU (26 t/s) LOSES to the
threaded CPU (27) on UMA -- shared memory + per-dispatch overhead. With the CPU
now at 60-90 t/s, GPU offload is not viable on this box (same reasoning that
cancelled the per-token expert-cache). HFT tail: p99/p50 = 1.12x (f32) / 1.18x
(int8) -- the tight tail corroborates zero-hot-path allocation.

Net: boltllm 23% -> 52% of llama.cpp at full coherence (Int8), decode tail
HFT-tight, all wins behind perf tripwires. Remaining for full parity: Q4_K
block-quant (quality-preserving 4-bit) + rolling the quantized path to the other
dense families (Qwen2 is the proven reference).

## 2026-07-18 / perf-pass 2b — block-scale Q4 (quality-preserving 4-bit) + alignment discipline

Per-row Int4 (perf-pass 2) hit near-parity SPEED (90 t/s) but degraded coherence
on small models -- one scale per row is too coarse. Added block-scale Q4
(BOLTLLM_DENSE_QUANT=q4b): 32-element blocks each with its own f32 scale (the
Q4_0 essence), boltllm/quant/BlockQ4.h -- format + quantizer + threaded
dequant-in-dot GEMV, wired into Qwen2 attention/lm_head + a manual block-Q4
SwiGLU FFN. Result: coherent 4-bit restored ("...capital of France is Paris...")
at ~0.625 B/weight, f32 oracles green (opt-in). The GEMV is scalar for now
(compute-bound ~23 t/s) -- a SIMD block-dequant kernel (BLLM-173) turns the
bandwidth into speed.

Standing perf discipline for all kernels (user directive): maintain page +
stride alignment and every perf trick. 64-byte-aligned buffers (bolt_aligned_alloc,
not std::vector's 16), row byte-strides padded to a 64-byte multiple (no
split-line SIMD loads, no page bisecting a hot vector), aligned loads once
guaranteed, 4-accumulator STEP-unroll, BOLT_RESTRICT, prefetch, branch-free,
zero hot-path alloc, elevated-/arch TU. Required from the start on BLLM-173.

## 2026-07-18 / ROCm backend — native AMD on-device forward (BLLM-181, 184-188)

Vulkan was the portable fallback; ROCm/HIP is AMD's native compute and the fast
path on the target Radeon 8060S (RDNA 3.5, gfx1151). ROCm 7.1 is now installed
on this box, so bolt::rocm is testable here for the first time. Built the full
on-device op set as HIP kernels mirroring the Vulkan shaders 1:1, each verified
GPU-vs-CPU on the real device:

- matmul_dequant (F32/Int8/Int4/Int2) + int8-activation — pre-existing (BLLM-78/91).
- rmsnorm (BLLM-184): shared-mem tree reduction + rsqrtf.
- rope (BLLM-185): rotate_half in place, matches rope_half_split.
- elementwise (BLLM-186): op0=add, op1=SwiGLU (silu*b), op2=GeGLU (gelu*b).
- attention (BLLM-187): flash-style online softmax, one block per query head,
  GQA-aware, blockDim power-of-two >= head_dim so the tree-reduced QK dot stays
  valid with inactive threads contributing 0. Mirrors qwen2_attention_ exactly.

Coherence gate (BLLM-188): a FULL pre-norm transformer layer (Qwen2/Llama-style,
GQA, no biases, SwiGLU) computed ENTIRELY on-device — rmsnorm -> Q/K/V matmul ->
RoPE -> attention -> O matmul -> residual -> rmsnorm -> gate/up -> SwiGLU ->
down -> residual — with activations staying RESIDENT across the whole layer (only
the input hidden uploaded once, final hidden read back once; the current token's
K/V matmul writes directly into its KV-cache slot on-device, no round-trip).
Matches a CPU reference within 1e-3 on the real gfx1151. This is the technical
crux of the resident-graph win on UMA: keep the graph on-device, pay upload/
readback once per token instead of per-op. Build: clang++ HIP direct .obj->.lib
(BLLM-99), host stays MSVC, -DBOLT_BUILD_ROCM=ON; 13/13 test_bolt_rocm PASSED.

Still open (BLLM-188 tail): wiring this chain into boltllm's Engine (GpuContext
is Vulkan-only today) + an end-to-end tok/s measurement vs Vulkan and the 60-90
t/s CPU on a real GGUF. The kernels + coherence are proven; the engine-level
backend selection and measurement are the remaining integration.

## 2026-07-18 / measured: ROCm vs Vulkan vs CPU (BLLM-188/148)

bench_gpu_backends.cpp: matmul_dequant F32 GEMV (the dominant decode op) at real
model shapes, effective GB/s (decode is bandwidth-bound; ~256 GB/s UMA wall).
GPU = resident weight + per-op {act-in, dispatch, wait, out}; CPU = bolt SIMD
GEMV, single-thread + persistent warm pool (32 threads spawned once).

Typical GB/s (median of 3, ~±15% run variance):
  shape                cpu-1t  cpu-Nt  vulkan  rocm
  0.9K^2 (3 MiB,L2)    ~150    ~64     ~45     ~28
  4K^2   (64 MiB)      ~49     ~82     ~140    ~149
  11K4K  (172 MiB)     ~40     ~70     ~145    ~188

Verdict (the per-op measure-gated call BLLM-148 wanted): on real-sized weights
(64-172 MiB) the GPU wins ~1.8-2.5x over the threaded CPU (ROCm ~188 GB/s = 74%
of the UMA wall on the biggest GEMV; Vulkan close). On tiny L2-resident weights
(3 MiB) the CPU wins big (~150 GB/s, never touches DRAM) -- GPU dispatch/transfer
overhead dominates. ROCm ~= Vulkan at the kernel level, ROCm modestly ahead on
the largest shape. => move big attention/FFN GEMVs to GPU, keep small/norm ops
on CPU. The per-op transfer+WaitIdle overhead measured here is exactly what the
engine-wired resident graph (BLLM-174 resident activations + BLLM-175 batched
single-submit) removes -- that's the next lever, now with a measured ceiling.

## 2026-07-18 / ROCm resident-graph decode measured + launch-overhead finding (BLLM-188/189)

Added bolt::rocm batch mode (begin_batch/end_batch): between them the compute ops
skip their per-op hipDeviceSynchronize (kernels serialize on the default stream),
so a whole token costs ONE sync. bench_gpu_backends.cpp runs a full resident-graph
decode step at Qwen2.5-0.5B shape (24 layers + lm_head), weights resident, only
logits read back.

Measured (Radeon 8060S, stable):
  F32  weights: ~13.3 ms/token -> ~75 t/s  (65% of llama.cpp's 116)
  Int8 weights: ~10.3 ms/token -> ~97 t/s  (84%) -- MEASURED, beats boltllm CPU
                                                    (Int8 60 / Int4 90 t/s)

KEY FINDING: Int8 is only 1.3x faster than F32, NOT the 4x its byte savings imply.
F32 GEMVs are bandwidth-bound (~146 GB/s, launches hidden behind long kernels);
Int8 GEMVs are 4x faster so the ~362 kernel LAUNCHES/token (~20us each ~= 7ms)
become the exposed floor. Int8's bandwidth ceiling is ~3.4ms (~290 t/s) -- launch
overhead caps it at ~10ms. => the bottleneck flipped from bandwidth to launch
overhead. Next lever to pass llama.cpp: hipGraph capture (replay the token's
kernel sequence, no per-launch cost) + op fusion (norm+matmul, gate+up+SwiGLU),
targeting Int8's ~290 t/s ceiling = ~2.5x llama.cpp. New ticket BLLM-189.

## 2026-07-18 / hipGraph measured -> NOT the lever; op fusion is (BLLM-189)

Hypothesis from the prior entry: Int8's shortfall is CPU kernel-LAUNCH overhead;
fix with hipGraph capture (record token once, replay). Built it (bolt::rocm
Context: non-default stream + begin/end_graph_capture + graph_launch). RESULT:
zero improvement -- Int8 96 t/s batch vs 96 hipGraph (0.5B), 13.3 vs 13.3 (8B).
Hypothesis WRONG. hipGraph only removes CPU launch cost; since it didn't move,
the bottleneck is GPU-side serial execution of ~361 data-dependent kernels/token
(each reads the prior op's output -> no overlap; fixed ~28us dispatch/drain each
~= 10ms, matching Int8's floor).

Corroboration: F32 8B hits 208 GB/s = ~UMA wall (GEMV kernels efficient, not the
problem). Int8-vs-F32 speedup grows with model size (0.5B 1.34x -> 8B 1.93x) as
bigger GEMVs stay bandwidth-bound long enough to amortize per-kernel latency, but
never 4x while kernel COUNT stays ~361.

=> Real lever to pass llama.cpp is OP FUSION (fewer/bigger kernels): norm+matmul,
fused QKV (one GEMV off shared normed input), fused gate+up+SwiGLU, fused
attention -- ~15 kernels/layer -> ~5. hipGraph kept as a shipped primitive (right
tool when CPU launch IS the bound: many tiny independent kernels) but not the
decode lever. Measure-don't-assume win: the disproven hypothesis localized the
real cause. BLLM-189 redirected to fusion.

## 2026-07-18 / op fusion landing -- 97 -> 110 t/s Int8 0.5B (BLLM-189)

The lever from the prior entry, executed. Each fusion TigerStyle + branch-free +
coherence-gated (resident-layer test now runs the FUSED path, still matches CPU
1e-3) + unit-tested.

  step                                     kern/layer  0.5B Int8
  unfused                                     15         97 t/s   (84% of llama.cpp)
  + fused gate+up+SwiGLU (3->1)               13        108 t/s   (93%)
  + residual-add folded into O/down matmul    11        110 t/s   (95%)

- fused_swiglu (f32/int8): one block per FFN row does both gate & up dots in one
  pass (two shared-mem reductions) + silu(gate)*up. Removes 2 big GEMV launches +
  gate/up/act intermediate buffers. Biggest single jump (+11 t/s).
- matmul_dequant_f32/int8_kernel templated on <bool Accumulate> (compile-time
  dispatch, branch vanishes); matmul_dequant_residual launches <true> so
  out[r]+=dot folds the skip-add into the projection. Small gain (+2, the elt-add
  was cheap) but removes 2 launches/layer.

Still latency-bound (9.08ms Int8 = 54 GB/s effective vs 3.3ms bandwidth ceiling;
266 kernels x ~22us). Next: fused QKV (3->1), merge 2 rope launches -> cross 116.
Open caveat: 116 is llama.cpp CPU-only; fair GPU-vs-GPU needs llama.cpp's Vulkan
backend on this iGPU.

## 2026-07-18 / fused QKV perf-neutral -> the bound is TRAFFIC, not kernel count (BLLM-189)

Added fused_qkv (f32/int8): one launch produces q/k/v from the shared normed
input (canonical llama.cpp fusion), coherence-verified via the resident-layer
test. Perf: NEUTRAL (110 -> 110 t/s Int8 0.5B). Contrast fused_swiglu (+11).
Difference: swiglu removed the gate/up/act INTERMEDIATE BUFFERS (real traffic);
QKV only removed launches (q/k/v still written). => at this size decode is
memory-traffic-bound (weights + intermediates), NOT launch-count-bound -- same
reason hipGraph did nothing. Corroboration: F32 0.5B = 155 GB/s (bandwidth-bound,
near GEMV ceiling); Int8 = 54 GB/s (too few weight bytes to saturate -> floored by
fixed per-op work). fused_qkv kept (correct, standard, cuts launches for
batched/other-hw regimes) but perf-neutral for single-token 0.5B.

Status: 110 t/s Int8 = 95% of llama.cpp CPU baseline; 8B GPU (15.6 t/s) laps
llama.cpp CPU decode. Next: (1) rocprof to find the real ~9ms sink before more
fusion; (2) fair GPU-vs-GPU number (llama.cpp Vulkan on this iGPU -- 116 is
CPU-only, and llama.cpp's GPU path may itself sit below 116 on a tiny 0.5B model).

## 2026-07-19 / Int4 fused kernels + per-op profile -> attention is the sink (BLLM-189)

Int4 weight tier added to the fused kernels (fused_swiglu_int4 nibble-unpack;
matmul_dequant_int4 templated <Accumulate> for residual O/down; qkv unfused in
Int4 since fused_qkv is perf-neutral). Coherence-gated (FusedSwigluInt4 test).

Resident-graph decode: 0.5B Int4 = 115 t/s (Int8 111, F32 77) = 99% of llama.cpp
CPU baseline (116). 8B Int4 = 17.2. Int4's gain modest (+4 on 0.5B) -- weight
GEMVs latency-bound at this size.

Per-op profile (profile_rocm_ops, rocprof-absent substitute -- each op K x in one
batch, one sync amortized, x per-token count):
  attention (S=128)      79 us x24 = 1.91 ms   <-- #1 sink
  lm_head (151936x896) 1869 us x1  = 1.87 ms
  fused_swiglu           48 us x24 = 1.16
  down-resid             25 us x24 = 0.59
  qkv/O/rmsnorm/rope                = 0.79
  SUM                               ~6.3 ms

Two sinks: attention + lm_head. lm_head = one unavoidable huge GEMV (Int4 halves).
ATTENTION is a weak kernel: 1 block/head (14 blocks -> poor occupancy), 64/256
threads used, serial 128-step loop w/ per-step block reduction. Next lever: proper
flash-decode attention (parallelize timesteps, one end-reduction) -> cut several-
fold, push past 116.

## 2026-07-19 / two-pass flash-decode attention -- the #1 sink, 10x'd (BLLM-189)

The online attention kernel did a block reduction PER timestep (~seq_len *
log2(blockDim) __syncthreads) -- the profile's #1 decode sink (79us/call, 1.91
ms/token). Replaced with a two-pass kernel (attention_twopass_kernel): pass 1
materializes scores[t] in shared (256 threads stride timesteps, full QK dot each,
no per-step sync); TWO block reductions total (max, then sum of exp); pass 2
strides head dims summing weight[t]*V[t][d]. ~20 syncs vs ~768. Same numerics
(coherence tests green). Kept the online kernel as the >4096-context fallback.

attention: 79 -> 8 us/call (10x). SUM 6.34 -> 4.60 ms.
Synthetic 0.5B: Int8 111 -> 156 t/s, Int4 115 -> 165. 8B: Int8 15.4 -> 16.5.
REAL qwen2.5-0.5b-q8_0: Int8 116.9 -> 123.6 t/s, coherent -> PASSES llama.cpp's 116.

Now the sinks are lm_head (1.87 ms, one huge GEMV) + fused_swiglu (1.14). FTZ +
attention together took the real model from 115 to 123.6 t/s.

## 2026-07-19 / warp-per-row GEMV -- llama.cpp mul_mat_vec shape (BLLM-190)

Fair GPU-vs-GPU: llama.cpp Vulkan on the 8060S hits 304 t/s on qwen2.5-0.5b-q8_0
(our 123.6 only beat their CPU 116). The gap was our naive GEMV: one block/row
with an 8-round shared-mem block reduction for ~3.5 bytes/thread of work
(lm_head ran at 73 GB/s). Rewrote matmul_dequant f32/int8/int4 (+residual) and
fused_swiglu to ONE WAVEFRONT PER ROW with a shuffle reduction (warp_reduce_sum,
__shfl_down, width-agnostic via warpSize) -- no shared mem, no __syncthreads,
blockDim/warpSize rows per block for high occupancy. Coherence tests green (16/16).

lm_head: 1867 -> 1024 us (73 -> 133 GB/s). fused_swiglu 47->21. SUM 4.60->3.08 ms.
Synthetic 0.5B: Int8 156 -> 206, Int4 165 -> 247.
REAL qwen2.5-0.5b-q8_0 Int8: 123.6 -> 163 t/s, coherent (52 CPU this morning -> 163).
=> 54% of llama.cpp's GPU 304, closing.

Note: warp-per-row favors TALL matrices (lm_head 151936 rows). WIDE ones (8B FFN
down/gate, 14336 cols) regress slightly (fewer lanes per long row) -- 8B Int8
16.5 -> 13.7. An adaptive multi-warp-per-row for wide cols is the follow-up.
Next levers to chase 304: vectorized loads (int8x4/float4), Int4 lm_head, faster
attention occupancy (split-K).

## 2026-07-19 / vectorized int8 GEMV loads -- lm_head at the bandwidth wall (BLLM-190)

Each warp lane now loads 4 int8 weights as one uint32 + 4 activations as one
float4 (4 MACs/iter, 4x fewer loads, more ILP). Requires cols%4==0 (all Qwen2.5
dims qualify); scalar warp loop handles odd cols. Coherence green (16/16).

lm_head: 1024 -> 617 us = 220 GB/s (AT the wall). down-resid 27->9 (the wide-
matrix warp regression is GONE -- vectorization fixed it), O 5.3->3.5. SUM
3.08 -> 2.19 ms. Synthetic 0.5B Int8 206 -> 264.6 (now BEATS Int4 248 -- int8 is
vectorized, int4 not yet). 8B Int8 recovered 13.7 -> 16.2.
REAL qwen2.5-0.5b-q8_0 Int8: 163 -> 217.8 t/s, coherent+fluent.

Session arc: 52 (CPU this morning) -> 217.8 t/s = 4.2x, now 72% of llama.cpp's
GPU 304. Remaining sinks: lm_head 0.62 (bandwidth-bound now), fused_swiglu 0.50
(not yet vectorized), qkv 0.27. Next: vectorize fused_swiglu + fused_qkv + int4.

## 2026-07-19 / vectorized fused_swiglu + fused_qkv (BLLM-190)

Rolled the 4-int8-as-uint32 + float4 vectorization into fused_swiglu_int8 and
fused_qkv_int8 (also converted fused_qkv f32/int8 from block-per-row to warp-
per-row). 16/16 coherence green.

fused_qkv 11.2->3.8 us, fused_swiglu 20.8->10.9 us. SUM 2.19->1.78 ms.
Synthetic 0.5B Int8 264.6 -> 280.3 t/s. REAL qwen2.5-0.5b-q8_0 Int8: 217.8 ->
244 t/s, coherent.

Session arc: 52 (CPU) -> 244 t/s = 4.7x, now 80% of llama.cpp's GPU 304.
Sinks now: lm_head 0.64 (bandwidth-bound), fused_swiglu 0.26, down 0.22,
attention 0.19, rmsnorm 0.18. Next: Int4 lm_head (mixed, halves the top sink),
vectorize the Int4 kernels (Int4 240 < Int8 280 because not vectorized).

## 2026-11-23 / WorkerThreadPool parks on an EventCount (G2PERF-99)

Before: workers slept 200 us, blocking workers 1 ms, in a loop. Idle gestaltd (8 + 64 threads):
51% of a core at load ~20, 102% at load ~60, ~75k context switches/s, 0.49 of the 0.51 in these loops.

Kept: `bolt::EventCount` (announce, seq_cst fence, re-check, wait; notify is a fence and a load when
nobody sleeps). The word is the one libc++/libstdc++ wait on natively; a uint64_t on macOS goes through
a shared hash bucket where notify_one wakes every waiter (Sequence and the Scheduler still do that:
G2CHK-448). A worker that got an item and sees more wakes another: an MPMC ring can spend a wake on a
thread that finds the head slot claimed but unpublished. Without that rule the model and the stress test both strand
a task; without the fence the ping-pong hangs on the M5.

Submit-to-run, old -> new, interleaved, median of 5, box at load 37-56 (M5 Max, 18 cores):
from idle p50 156 -> 19 us at 1 worker and 31 -> 17 us at 8; steady 100k/s p50 141 -> 8 us at 1 and
9 -> 1.3 us at 8. Worse: p99 up to 2x on wide blocking pools (187 -> 305 us from idle at 8, 100 -> 208
us steady 10k/s at 64), because dozens of pollers were a hedge against one slow wake; submit costs
2-5 us when it has to wake someone (was 0.1-0.3); a single-producer flood of empty tasks runs at 0.4-0.7x,
because old workers batched behind their sleeps. boltapi loopback through the blocking pool: 1.3-2.9x the
requests/s, p99 0.25-0.8x.

Not tried: skipping the wake while another worker is searching (Go, tokio). It should win the empty-task
flood, at the risk of the tail when the searcher is preempted. Worth it if a profile shows submit-side
wakes in a real workload.

Drills on a full gestaltd (g2 362717018): 22/22 sections in one run, 21/22 in another at load ~100. The
failure, stale_primary's "the deposed node deleted nothing", was also seen on a binary with the old pool
(gate-par-measure e2e-3-20261123-142431): same failure on both pools, 1 of 7 runs each at different loads,
relative rate unknown. Forcing the suspected order on the old pool did not reproduce it in 3 runs (G2ICE-502).

## 2026-12-17 / DSP FFT: own Stockham radix-4 is the default, vDSP is opt-in (MAXX-5)

`include/bolt/kernels/dsp/` (music-maxxing D3/D4). Default: Bolt's own FFT, Stockham autosort, radix-4
passes plus one radix-2 pass for odd log2(N), split complex, twiddles from fdlibm in double rounded to
float (bit-identical tables on every platform). ISA chosen at compile time: `IsaNeon` on AArch64,
`IsaScalar` elsewhere; `IsaAvx2` is a reserved tag with no kernels yet. Alternative: Apple vDSP behind
`-DBOLT_DSP_WITH_VDSP=ON` (target `bolt::dsp_vdsp`, links Accelerate), same API by overload.

Why own is the default: Decision-7 (zero external deps), it runs on every Bolt platform (MSVC, x86,
Linux), and its output is deterministic per ISA for the bit-identical offline/live render rule. Why vDSP
stays available: on the M5 Max it is 1.3-3.2x faster on complex transforms of 256-8192 points
(`docs/research/2026-12-17-dsp-kernels-fft.md`). What would flip it: a build that only ships on Apple
and needs the extra ~1-3 us per 4096-point transform. Not tried yet: radix-8 / split-radix passes,
fusing the last two passes, an AVX2 stage set; each is a `FftStageOps<Isa>` change, not an API change.

## 2026-12-18 / Time-stretch: own phase vocoder with lock frames, no output delay (MAXX-39)

`include/bolt/kernels/dsp/stretch.h` (music-maxxing D1/D3). Chosen: STFT phase vocoder at a fixed
synthesis hop N/4, integer analysis hops tracking an ideal fractional position, identity phase locking,
one phase rotation per bin shared by both channels, a time-domain onset detector on absolute 64-sample
blocks that switches to ratio-1 "lock" frames placed so the hit lands on the ideal time map, and a
windowed-sinc resampler for pitch. Output n is input n / time_ratio with no output delay; the cost is
~2.25 N of input lookahead. Alternatives: time-domain WSOLA (SoundTouch style; cheaper, grainier on
dense music, no independent pitch without a resampler anyway); taking Signalsmith Stretch (MIT) or
Bungee (MPL-2.0) as code (D1 says own first; both read as reference only); Rubber Band (GPL, excluded).

Why: deterministic per binary and independent of call sizes (offline == live, music-maxxing D6), stereo
image kept exactly, clicks within a sample of the time map, ~780x realtime stereo key-lock on an M5 Max
core. Worse: pre-echo reaches -24 dB at strong PV compression (time * pitch ~0.4, e.g. -12 st with a
speed-up); formants move with pitch shifts. What would flip it: a listening test where dense mixes at
DJ ratios sound phasey next to a reference engine; next steps then are adaptive frame size and a
per-bin transient/tonal split. Numbers in `docs/research/2026-12-18-time-stretch.md`.

## 2026-12-21 / bolt::nn CPU kernels: packed 8x12 GEMM, slot-striped determinism (MAXX-104, MAXX-105)

`include/bolt/nn/` (music-maxxing D1/D3; stems plan `docs/research/2026-12-21-stems-pure-cpp.md` there).
Chosen: one GEMM that packs A into 8-row and B into 12-column k-major panels (f16 widened to f32 while
packing, transposes resolved while packing) and runs an 8x12 micro-kernel over MC 128 x NC 192 tiles in
KC 256 slices; NEON on AArch64, the same loop in scalar C++ elsewhere. Conv is im2col/col2im around it;
attention scores 64 query rows per task against packed K^T and multiplies by packed V. Work is a
shape-only task list striped over slots, each output written by one task: bit-identical results for any
worker count, no atomics. Alternatives: a no-pack direct kernel (one kernel per transpose/dtype, worse
cache use for large k); dynamic work claiming (better balance on mixed P/E cores; kept out so every
kernel, including the reductions, has one fixed owner per output); Accelerate/BLAS (an external
dependency, Decision-7); a vendored ggml (another library's conventions on our hot path).

Why: ~100 GFLOP/s per P-core (~70% of NEON peak) and 0.6-0.9 TFLOP/s on the M5 Max, deterministic per
build, MSVC/x86 portable. What would flip it: a workload where slot striping leaves E-cores as the tail
(measure per-core-class weights before adding claims), or an SME path on M4+ proving worth a separate
opt-in. Numbers in `docs/research/2026-12-21-nn-cpu-kernels.md`.

## 2026-12-23 / Vocal kernels: pYIN, TD-PSOLA, true envelope, LR4 (MAXX-63)

`include/bolt/kernels/dsp/{pyin,psola,cepstral_envelope,crossover}.h`, one default per family. Numbers in
`docs/research/2026-12-23-dsp-blocks-and-vocal-kernels.md`.

- Pitch: pYIN with a full Viterbi over the signal. Alternatives: plain YIN (one threshold, octave errors on
  weak fundamentals), a fixed-lag Viterbi. The users are offline derivations, so the exact decode wins; a
  live tracker would flip it to a fixed lag (`pyin_frame` is already realtime-safe). The price is about
  2 bytes per 10-cent bin per frame of back pointers.
- Pitch shifting one voice: TD-PSOLA, which keeps formants without estimating them. The phase vocoder
  (`stretch.h`) stays the default for mixes and chords, where there is no single period. Beyond about 7
  semitones, or for unpitched voices, phase vocoder plus `cepstral_envelope` is the one to try.
- Envelope: the iterated true envelope, not one cepstral smoothing (which runs through the middle of the
  harmonics) and not LPC (pulled onto single harmonics at high f0).
- Crossover: LR4 from two SVF sections per side, not biquads, so the cutoff can move while it runs. It costs
  an allpass on every band that skips a split. A linear-phase FIR would avoid that at the price of latency.

## 2026-12-23 / Fingerprint kernels: peaks2d, pair_hash, quad_hash (MAXX-81)

`include/bolt/kernels/dsp/{peaks2d,pair_hash,quad_hash}.h`; numbers in
`docs/research/2026-12-23-dsp-blocks-and-vocal-kernels.md`.

- Max filter: frequency by window doubling (log2 passes, vectorises), time by a direct max over the 2T + 1
  kept rows. A two-stack or van Herk filter would be O(1) in T; worth it only past T of about 16.
- Threshold: band mean plus a margin steered to a target peak rate. A fixed margin gives a density that
  follows the material; keeping the N strongest per second needs a buffer and adds latency.
- `quad_hash` defaults to the scalar path even on AArch64, the first kernel here to do so: a box test runs
  over a handful of candidates, and the hand-written NEON was 5-20% slower. A much larger candidate cap
  (`kQuadMaxCandidates`, 64) could flip it.
- The quad hash is four floats for a range search, not a quantised key: a quantised key loses the quads that
  sit on a cell edge unless every query probes the neighbouring cells.

## 2026-12-23 / Per-sample DSP blocks moved from music-maxxing (MAXX-35)

`include/bolt/kernels/dsp/{delay_line,lfo,envelope,hilbert,oversample,pitch_shifter,fdn8}.h`; numbers in
`docs/research/2026-12-23-dsp-blocks-and-vocal-kernels.md`.

- Kept as small structs with inline methods, not plans plus free functions: they are ticked per sample inside
  someone else's loop, and the source expressions had to stay as they were for the output bits to match.
- Scalar only. The feedback in the Hilbert, FDN and allpass loops leaves little to vectorise in one channel;
  the oversampler FIR could use NEON, but summing in another order changes the bits, so it needs a second,
  opt-in path.
- `Fdn8` takes caller memory (`floats()` / `init()`), like `DelayLine::attach`, so no arena is needed.

## 2026-12-23 / Weight files: own canonical .boltw, checkpoint parser kept out of the runtime (MAXX-102)

`include/bolt/io/bolt_weights.h`, `bolt_torch_zip.h`. Chosen: a fixed-record binary file with sorted tables and one
legal encoding per model, 16 KiB-aligned data for no-copy Metal wrapping, a mandatory licence tag and the source
sha256; a separate offline library reads PyTorch checkpoints with an allowlisted, non-executing pickle reader.
Alternatives: safetensors (a JSON header on the load path, 8-byte alignment, no licence or provenance field, many
encodings per model); a one-off Python/torch conversion (runs the checkpoint's code; owner rule: no PyTorch); parsing
the checkpoint at run time (puts a hostile-input parser in the engine process).

Why: the reader checks equality instead of plausibility, opening touches only metadata pages, and the runtime never
links the pickle code. What would flip it: needing to exchange weights with other tools, which would add a
safetensors importer beside `bolt_torch_zip`, not a second runtime format.

## 2026-12-23 / NN ops record a POD shape; scratch is the caller's buffer (MAXX-106)

`include/bolt/compute/nn_ops.h`, `src/compute/device/{nn_ops,cpu_nn_ops}.cpp`. Chosen: one op kind per layer type, its
shape struct copied into `OpRecord::i`, all bounds and alias checks at record time, scratch passed as a buffer.
Alternatives: scratch owned by the context (hidden allocation, and a size that depends on what was recorded before);
finer ops such as im2col + gemm (fixes the CPU's strategy for the GPUs too); a graph IR with shape inference (nothing
needs it: the model code knows its shapes).

Why: a stream still allocates nothing, and a GPU backend can pick its own conv algorithm. What would flip it: op fusion
or automatic buffer reuse across a graph, which need an IR.

## 2026-12-23 / HTDemucs: hand-written graph function, arena sized by a dry run (MAXX-107)

`src/models/separation/htdemucs.cpp`. Chosen: one C++ function per layer type that records ops, run once without a
stream to size the arena. Alternatives: a serialised graph (ONNX-like) and interpreter (an importer and an op-set to
maintain for one model); a fixed offset table (has to be kept in step with the graph by hand). What would flip it: a
third or fourth model that shares little with this one.

## 2026-12-24 / HTDemucs on the CPU: whole chunks side by side, one model per lane (MAXX-107)

`src/models/separation/separate.cpp` (`separate_lanes`), `include/bolt/nn/gemm_kernel.h`. Chosen: each lane runs whole
chunks on one thread with a model of its own, and chunks are added in track order. Alternatives: only splitting each op
over the threads (`separate`, still there: 289 MiB per lane less memory, but threads meet in every op and a loaded
machine stalls each meeting); lanes sharing one model (its arena is the working memory of a chunk).

The SME2 kernel is picked at run time and must give NEON's bits. A faster order of operations was not taken, because
stems would then depend on the machine. What would flip the lanes: a GPU backend that meets the target on one stream.

## 2026-12-24 / Metal NN kernels: 16x32 SIMD-group tiles, not 32x32 and not matmul2d (MAXX-108)

`src/compute/metal/nn_ops.metal`, `src/compute/device/gpu_nn_plan.cpp`. A 2688x2048x512 F32 gemm on an M5 Max, best of
12 to 60 runs while other processes used the GPU:

- 32x32 tile, 16 matrix accumulators: 5.9 ms. The same loop with a 16x32 tile (8 accumulators): 0.53 ms; 16x16: 0.44 ms.
  The larger tile appears to spill registers. Kept 16x32.
- `matmul2d` from Metal Performance Primitives (the M5's neural accelerators): 0.37 ms at 64x64 on 4 SIMD-groups. About
  the speed of our kernel in F32, and it needs Metal 4 and a second code path for older GPUs. Not used. What would flip
  it: F16 activations, where the accelerators should gain more.
- `simdgroup_load`'s transpose flag at run time instead of as a template argument: 0.60 against 0.39 ms.
- F16 weights gathered 8 rows at a time: 1.3 ms; widened 32x32 at a time in threadgroup memory: 0.55 ms. MSL has no
  half to float SIMD-group matrix conversion.
- Attention with 64 keys per softmax block instead of 32: no faster. Queries kept in threadgroup memory and keys loaded
  untransposed: 3.2 against 3.6 ms per 2688x2688 layer. Not kept: a second path for heads wider than 64.

HTDemucs keeps two chunks in flight on a GPU (`HtdemucsLoadOptions::lanes`), each with its own activations in the one
arena, because the host's STFTs otherwise leave the GPU idle. Alternatives: two models on two threads (a `DeviceCtx`
serves one thread at a time); STFT kernels on the GPU (a new op kind, and more work than the overlap needs).

## 2026-12-24 / Vulkan NN kernels: guaranteed limits only, tiles through shared memory (MAXX-109)

`shaders/nn/`. Chosen: SPIR-V 1.0 with no extension, 128 invocations and at most 16 KiB of shared memory, one plan
(`gpu_nn_plan`) for both GPU backends. Alternatives: `VK_KHR_cooperative_matrix` and subgroup arithmetic (optional, and
subgroup sizes differ between drivers, which would tie the summation order to the driver); 16-bit storage for F16
weights (optional; `unpackHalf2x16` does it); GLSL generated from the MSL (the two languages' matrix code has nothing
in common). What would flip it: measurements on a native driver that show the tiles are too slow, which would add a
cooperative-matrix variant beside them.

## 2026-12-25 / Convolver: uniform partitions with the products done a block ahead (MAXX-65)

`include/bolt/kernels/dsp/convolver.h`. Chosen: one partition size, the first block of taps summed directly, every product
that does not need the newest block spread over the block before. Alternatives: non-uniform partitions (fewer products for
long responses, but the large FFTs have to be cut up or moved to another thread to keep the work even); all products at the
boundary (the usual form, one spike per block that grows with the response); a block of added latency instead of the
direct head. What would flip it: many responses of several seconds at once. At 48000 taps the products are nearly all of the
197 ns per sample.

## 2027-01-01 / HTDemucs on a GPU: three chunks in flight, not two (MAXX-108)

With two lanes the GPU waits whenever the host is late with a chunk's transforms, which on a loaded machine is often. Three lanes: median
3.68 s for a 4-minute track against 3.81, and no run of 40 over 4 s against two (`2026-12-24-nn-ops-gpu.md`). It costs 184 MiB more.
Alternatives: four lanes (no faster); buffers without hazard tracking, for lanes that overlap on the GPU (they do not); STFT kernels on the
GPU (the GPU is already busy from end to end, so they would add to its work). What would flip it: a device short of memory, where a
caller sets `HtdemucsLoadOptions::lanes`.
