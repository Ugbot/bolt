// bolt_groupby.h — Two-phase group-by aggregate (Tiger Style).
//
// K-AGG-A typed multi-key surface lives at the bottom of this header — see
// `groupby_agg_multi_key_typed` and the `AggKind` / `AggSpec` / `GbCell16`
// types. The legacy `groupby_agg_int64` int64-only path is untouched.
//
// Phase 1: thread-local partial aggregates keyed by group key via a SwissTable.
//          Aggregate payload = {sum, count, min, max}.
// Phase 2: merge partials into a global SwissTable. With a single caller thread
//          the merge step is trivial; the API is still shaped for N-way merge.
//
// Constant-column fast path: if `keys.format == ColumnFormat::Constant` we
// skip hashing entirely and produce a single output row.

#pragma once

#include "bolt/kernels/bolt_u128.h"   // gb_fold: portable 128-bit decimal cells
#include "bolt/bolt_arena.h"
#include "bolt/bolt_branchless.h"
#include "bolt/bolt_column.h"
#include "bolt/bolt_decimal_scale.h"
#include "bolt/bolt_config.h"
#include "bolt/bolt_port.h"
#include "bolt/bolt_types.h"
#include "bolt/join/bolt_groupby_distinct.h"
#include "bolt/join/bolt_swiss.h"
#include "bolt/kernels/bolt_decimal.h"
#include "bolt/kernels/bolt_decimal_div.h"
#include "bolt/kernels/bolt_utf8.h"
#include "bolt/kernels/group_stats.h"   // SumComp: the Neumaier add
#include "bolt/kernels/numeric_key.h"

#include <bit>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <climits>

namespace bolt {

struct GroupAggregate {
    int64_t sum;
    int64_t count;
    int64_t min;
    int64_t max;
};

// ---------------------------------------------------------------------------
// A parallel payload table indexed by SwissSlot.value (slot id inside the
// table). We grow it alongside SwissTable.size — one GroupAggregate per live
// group. Arena-allocated, fixed capacity = SwissTable capacity.
// ---------------------------------------------------------------------------
struct GroupByTable {
    SwissTable       ht;             // key -> group_id (slot index into payload)
    GroupAggregate*  payload;        // capacity entries, indexed by group_id
    uint64_t*        group_keys;     // parallel: group_id -> original key
    uint32_t         num_groups;
    uint32_t         capacity;
    // Runtime lookahead-prefetch distance. 0 (default) disables prefetch
    // — best when the active distinct-key working set fits L1 (1BRC's
    // 413-stations case). Set to ~16 when the hot set spills L1
    // (cardinality ≥ ~10K). Caller sets this on the table after create
    // when expected cardinality is known. Compile-time default comes
    // from `BOLT_GROUPBY_PREFETCH_AHEAD`.
    uint16_t         prefetch_ahead;
    uint16_t         _pad;

    // capacity_hint is the MAX expected distinct keys. Tight-sizing means
    // capacity rounds up to the smallest power-of-two ≥ capacity_hint
    // (no 2× oversize). Better cache density for known-cardinality
    // workloads (e.g. 1BRC: 413 stations → 512 slots vs 1024 default).
    // If real cardinality exceeds the hint, inserts return false — Tiger
    // Style: no growth on the hot path; caller must size the hint right.
    static bool create(GroupByTable* out, uint64_t capacity_hint, Arena* arena) noexcept {
        assert(out != nullptr);
        assert(arena != nullptr);
        if (!SwissTable::create_with(&out->ht, capacity_hint, arena,
                                     /*tight_sizing=*/true)) return false;
        uint32_t cap = out->ht.capacity;
        // payload is sized to cap+1 so ingest_two_pass can use slot
        // [cap] as a throwaway dummy sink for missed-key writes.
        // Cost: one extra GroupAggregate (40 B) per partial table.
        out->payload    = arena->allocate_array<GroupAggregate>(cap + 1);
        out->group_keys = arena->allocate_array<uint64_t>(cap);
        if (!out->payload || !out->group_keys) return false;
        memset(out->payload,    0, (cap + 1) * sizeof(GroupAggregate));
        memset(out->group_keys, 0, cap * sizeof(uint64_t));
        // Initialize the dummy sink at index cap with min=MAX, max=MIN
        // so its values can never affect a real group's aggregates if
        // accidentally promoted.
        out->payload[cap] = {0, 0, INT64_MAX, INT64_MIN};
        out->num_groups     = 0;
        out->capacity       = cap;
        out->prefetch_ahead =
            static_cast<uint16_t>(config::kGroupbyPrefetchAhead);
        out->_pad           = 0;
        return true;
    }

    // Unchecked ingest variant: assumes capacity is sufficient (caller
    // pre-sized the table with hint >= max distinct keys). Drops the
    // per-row capacity check — one fewer branch in the hot morsel loop.
    // The hit-vs-insert branch is still here (inherent to a hash table
    // — different work per side) but it's one of the most-predictable
    // branches in the codebase: after the first sample of each key the
    // path is always "hit". Min/max use branchless `bmin`/`bmax`.
    //
    // G2CHK-92 audit: `assert(num_groups < capacity)` below IS absent from
    // any -DNDEBUG build, same class of gap G2GRAPH-27 fixed in the join
    // kernels — but here it is verified SAFE BY CONSTRUCTION for both real
    // callers in this tree, not merely by convention:
    //   - `groupby_agg_int64` (this file) creates its table with
    //     `hint = n` (the exact row count) under `tight_sizing=true`, which
    //     rounds `capacity` up to the smallest power-of-two >= n. Every row
    //     ingested is at most one NEW group, so `num_groups` can never
    //     exceed `n <= capacity`.
    //   - `parallel_groupby_morsel` (bolt_parallel.h) creates one table per
    //     morsel with `hint = grain`, and every morsel's row slice is
    //     `<= grain` by how `submit_range` partitions `n`. Same argument.
    // A caller that cannot make this guarantee has the checked twin
    // `ingest()` below (already the Tiger Style "compile-time switch"
    // alternative Tiger Style asks for) — returns `false` on overflow
    // instead of writing past `payload`. Do not add a per-row branch to
    // THIS function without measuring; it would tax the exact hot loop the
    // unchecked contract exists for.
    void ingest_unchecked(uint64_t key, int64_t value) noexcept {
        assert(payload != nullptr);
        assert(group_keys != nullptr);
        assert(num_groups < capacity);   // caller's contract
        int32_t existing = ht.find(key);
        if (existing >= 0) {
            GroupAggregate& g = payload[existing];
            g.sum   += value;
            g.count += 1;
            g.min = bolt::branchless::bmin(g.min, value);
            g.max = bolt::branchless::bmax(g.max, value);
            return;
        }
        uint32_t gid = num_groups++;
        ht.insert(key, gid);             // pre-sized; cannot fail
        GroupAggregate& g = payload[gid];
        g.sum = value; g.count = 1; g.min = value; g.max = value;
        group_keys[gid] = key;
    }

    // Two-pass batched ingest — separates probe (Pass A) from
    // accumulate (Pass B), with misses queued for a third small loop
    // (Pass C). The point is to remove the per-row hit-vs-insert
    // branch (BR5) from the hot path: Pass B uses a CMOV-style
    // "select between hit-slot and dummy-slot" so every row writes
    // unconditionally. Misses are corrected in Pass C (rare path
    // after warmup since each new key is only missed once).
    //
    // `existing_scratch` and `miss_idx_scratch` must be ≥ n entries.
    // Caller owns them; typically allocated from the morsel arena.
    //
    // G2CHK-92: `assert(num_groups + n <= capacity)` used to be the only
    // guard here — absent from any -DNDEBUG build, same gap class as
    // G2GRAPH-27. Unlike `ingest_unchecked` this check is PER-CALL, not
    // per-row (n rows amortise one comparison), so there is no measured-
    // perf reason to keep it assert-only: it is now a real runtime check.
    // Returns false (and writes nothing — the check runs before Pass A)
    // when `n` would overflow `capacity`; the caller must test the return
    // value and fail rather than assume success, mirroring the explicit
    // overflow signal G2GRAPH-27 added to the join probe kernels.
    //
    // See docs/research/branchless-hashing.md (two-pass hoisted probe).
    bool ingest_two_pass(const uint64_t* BOLT_RESTRICT keys,
                        const int64_t*  BOLT_RESTRICT values,
                        int64_t         n,
                        int32_t* BOLT_RESTRICT existing_scratch,
                        uint32_t* BOLT_RESTRICT miss_idx_scratch) noexcept {
        assert(payload != nullptr);
        assert(group_keys != nullptr);
        assert(n >= 0);
        // Worst case every row is a brand-new distinct key. Checked for
        // real (not just asserted) — nothing is written before this test.
        if (n < 0 || static_cast<uint64_t>(num_groups) +
                     static_cast<uint64_t>(n) > static_cast<uint64_t>(capacity)) {
            return false;
        }

        // Pass A — probe all keys; write existing[i] = slot or -1.
        for (int64_t i = 0; i < n; ++i) {
            existing_scratch[i] = ht.find(keys[i]);
        }

        // Pass B — branchless accumulate into the hit slot OR a
        // throwaway dummy slot at index = capacity (we never insert
        // there). Misses get queued.
        // The dummy slot at payload[capacity] requires payload to be
        // allocated with `capacity + 1` entries — we patch this in
        // create() too.
        uint32_t miss_n = 0;
        const int32_t kDummy = static_cast<int32_t>(capacity);
        for (int64_t i = 0; i < n; ++i) {
            const int32_t hit  = existing_scratch[i];
            const int32_t slot = (hit >= 0) ? hit : kDummy;
            const int64_t v    = values[i];
            GroupAggregate& g  = payload[slot];
            g.sum   += v;
            g.count += 1;
            g.min = bolt::branchless::bmin(g.min, v);
            g.max = bolt::branchless::bmax(g.max, v);
            // Queue miss index (branchless conditional store).
            miss_idx_scratch[miss_n] = static_cast<uint32_t>(i);
            miss_n += (hit < 0) ? 1u : 0u;
        }

        // Pass C — handle the misses: insert and re-apply update.
        // Also undo the dummy-slot accumulation for these (we
        // intentionally double-counted them in Pass B; subtract here).
        // For the FIRST miss of a given key only, do the insert; for
        // duplicate misses of the same new key (multiple new rows
        // before any insert), the second one will find it after we
        // process the first — we re-probe per miss.
        for (uint32_t mi = 0; mi < miss_n; ++mi) {
            const uint32_t i = miss_idx_scratch[mi];
            const uint64_t k = keys[i];
            const int64_t  v = values[i];
            int32_t existing = ht.find(k);
            uint32_t gid;
            if (existing >= 0) {
                gid = static_cast<uint32_t>(existing);
            } else {
                gid = num_groups++;
                ht.insert(k, gid);
                payload[gid] = {0, 0, INT64_MAX, INT64_MIN};
                group_keys[gid] = k;
            }
            GroupAggregate& g = payload[gid];
            g.sum   += v;
            g.count += 1;
            g.min = bolt::branchless::bmin(g.min, v);
            g.max = bolt::branchless::bmax(g.max, v);
        }

        // Reset the dummy slot — it was used as a write sink in Pass B
        // and its accumulated values are noise we discard.
        payload[kDummy] = {0, 0, INT64_MAX, INT64_MIN};
        return true;
    }

    // Checked ingest — kept for callers that don't pre-size or want a
    // hard cap. Returns false on capacity overflow.
    // Branchless min/max via bolt::branchless::bmin/bmax — both compile
    // to CMOV under MSVC /arch:AVX2 and gcc/clang -O2, eliminating the
    // ~50% branch-mispredict tax on the first sample per group.
    bool ingest(uint64_t key, int64_t value) noexcept {
        assert(payload != nullptr);
        assert(group_keys != nullptr);
        int32_t existing = ht.find(key);
        if (existing >= 0) {
            GroupAggregate& g = payload[existing];
            g.sum   += value;
            g.count += 1;
            g.min = bolt::branchless::bmin(g.min, value);
            g.max = bolt::branchless::bmax(g.max, value);
            return true;
        }
        if (num_groups >= capacity) return false;
        uint32_t gid = num_groups++;
        if (!ht.insert(key, gid)) { --num_groups; return false; }
        GroupAggregate& g = payload[gid];
        g.sum = value; g.count = 1; g.min = value; g.max = value;
        group_keys[gid] = key;
        return true;
    }
};

// ---------------------------------------------------------------------------
// Helper: allocate a Flat int64 column in the arena with `length` rows.
// ---------------------------------------------------------------------------
inline bool gb_alloc_flat_i64(BoltColumn* out, int64_t length, Arena* arena) noexcept {
    assert(out != nullptr);
    assert(arena != nullptr);
    *out = BoltColumn::make_flat_alloc(length, BoltType::Int64, arena);
    return out->data != nullptr || length == 0;
}

// ---------------------------------------------------------------------------
// Public entry point — full {sum, count, min, max} aggregate. Returns false
// on OOM or bad shape. Output columns:
//   out_keys:   Flat int64 column with one row per distinct group.
//   out_sums:   Flat int64 column, sum per group.
//   out_counts: nullable. Flat int64 column, row count per group.
//   out_mins:   nullable. Flat int64 column, min value per group.
//   out_maxes:  nullable. Flat int64 column, max value per group.
//
// Pass nullptr for any of the trailing three to skip emitting it. The thin
// shim `groupby_sum_int64` below preserves the v0.1 API by passing nullptrs
// for count/min/max.
// ---------------------------------------------------------------------------
inline bool groupby_agg_int64(const BoltColumn& keys,
                              const BoltColumn& values,
                              Arena* arena,
                              BoltColumn* out_keys,
                              BoltColumn* out_sums,
                              BoltColumn* out_counts,
                              BoltColumn* out_mins,
                              BoltColumn* out_maxes) noexcept {
    assert(arena   != nullptr);
    assert(out_keys != nullptr);
    assert(out_sums != nullptr);
    if (keys.length != values.length) return false;
    if (values.type != BoltType::Int64) return false;

    const int64_t n = keys.length;
    const int64_t* vals = static_cast<const int64_t*>(values.data);

    // ---- Constant-column fast path ------------------------------------
    if (keys.format == ColumnFormat::Constant) {
        if (!gb_alloc_flat_i64(out_keys, 1, arena)) return false;
        if (!gb_alloc_flat_i64(out_sums, 1, arena)) return false;
        if (out_counts && !gb_alloc_flat_i64(out_counts, 1, arena)) return false;
        if (out_mins   && !gb_alloc_flat_i64(out_mins,   1, arena)) return false;
        if (out_maxes  && !gb_alloc_flat_i64(out_maxes,  1, arena)) return false;
        int64_t k = keys.get_constant<int64_t>();
        int64_t total = 0;
        int64_t mn = INT64_MAX, mx = INT64_MIN;
        assert(n >= 0 && n < (1LL << 40));
        if (values.format == ColumnFormat::Constant) {
            int64_t v = values.get_constant<int64_t>();
            total = v * n;
            mn = (n > 0) ? v : 0;
            mx = (n > 0) ? v : 0;
        } else {
            assert(vals != nullptr || n == 0);
            for (int64_t i = 0; i < n; ++i) {
                int64_t v = vals[i];
                total += v;
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            if (n == 0) { mn = 0; mx = 0; }
        }
        static_cast<int64_t*>(out_keys->data)[0] = k;
        static_cast<int64_t*>(out_sums->data)[0] = total;
        if (out_counts) static_cast<int64_t*>(out_counts->data)[0] = n;
        if (out_mins)   static_cast<int64_t*>(out_mins->data)[0]   = mn;
        if (out_maxes)  static_cast<int64_t*>(out_maxes->data)[0]  = mx;
        return true;
    }

    if (keys.format != ColumnFormat::Flat && keys.format != ColumnFormat::View) {
        return false;
    }
    if (keys.type != BoltType::Int64 && keys.type != BoltType::UInt64) return false;
    if (values.format != ColumnFormat::Flat && values.format != ColumnFormat::View) {
        return false;
    }

    const uint64_t* ks = static_cast<const uint64_t*>(keys.data);

    // ---- Phase 1: single thread-local partial -------------------------
    GroupByTable partial;
    uint64_t hint = n > 0 ? static_cast<uint64_t>(n) : 1;
    if (!GroupByTable::create(&partial, hint, arena)) return false;
    // Runtime-tunable lookahead prefetch via partial.prefetch_ahead.
    // Loop-peeled: the main body has NO per-row bound check on the
    // prefetch lookahead, NO per-row capacity check on ingest. The
    // tail loop (last `pf` rows) skips prefetch only.
    //
    // Default prefetch_ahead = 0 (off) wins on low-cardinality
    // workloads (1BRC-shape: 413 keys, hot set in L1 across repeat
    // probes — prefetch instr is pure overhead). Set to ~16 on the
    // table when cardinality is high enough (~10K+) that the hot set
    // spills L1. See docs/research/design-log.md (Wave M1).
    const int64_t pf = partial.prefetch_ahead;
    if (pf > 0 && n > pf) {
        const int64_t main_n = n - pf;
        for (int64_t i = 0; i < main_n; ++i) {
            partial.ht.prefetch(ks[i + pf]);
            partial.ingest_unchecked(ks[i], vals[i]);
        }
        for (int64_t i = main_n; i < n; ++i) {
            partial.ingest_unchecked(ks[i], vals[i]);
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            partial.ingest_unchecked(ks[i], vals[i]);
        }
    }

    // ---- Phase 2: merge. With one partial, emit directly -------------
    // Shape retained for future N-partial merge.
    GroupByTable global;
    if (!GroupByTable::create(&global, partial.num_groups + 1, arena)) return false;
    for (uint32_t g = 0; g < partial.num_groups; ++g) {
        uint64_t k = partial.group_keys[g];
        int32_t existing = global.ht.find(k);
        if (existing >= 0) {
            GroupAggregate& dst = global.payload[existing];
            const GroupAggregate& src = partial.payload[g];
            dst.sum   += src.sum;
            dst.count += src.count;
            if (src.min < dst.min) dst.min = src.min;
            if (src.max > dst.max) dst.max = src.max;
        } else {
            if (global.num_groups >= global.capacity) return false;
            uint32_t gid = global.num_groups++;
            if (!global.ht.insert(k, gid)) { --global.num_groups; return false; }
            global.payload[gid]    = partial.payload[g];
            global.group_keys[gid] = k;
        }
    }

    // ---- Emit output columns ------------------------------------------
    int64_t out_n = static_cast<int64_t>(global.num_groups);
    if (!gb_alloc_flat_i64(out_keys, out_n, arena)) return false;
    if (!gb_alloc_flat_i64(out_sums, out_n, arena)) return false;
    if (out_counts && !gb_alloc_flat_i64(out_counts, out_n, arena)) return false;
    if (out_mins   && !gb_alloc_flat_i64(out_mins,   out_n, arena)) return false;
    if (out_maxes  && !gb_alloc_flat_i64(out_maxes,  out_n, arena)) return false;
    int64_t* ok = static_cast<int64_t*>(out_keys->data);
    int64_t* os = static_cast<int64_t*>(out_sums->data);
    int64_t* oc = out_counts ? static_cast<int64_t*>(out_counts->data) : nullptr;
    int64_t* on = out_mins   ? static_cast<int64_t*>(out_mins->data)   : nullptr;
    int64_t* ox = out_maxes  ? static_cast<int64_t*>(out_maxes->data)  : nullptr;
    for (int64_t i = 0; i < out_n; ++i) {
        ok[i] = static_cast<int64_t>(global.group_keys[i]);
        const GroupAggregate& g = global.payload[i];
        os[i] = g.sum;
        if (oc) oc[i] = g.count;
        if (on) on[i] = g.min;
        if (ox) ox[i] = g.max;
    }
    return true;
}

// ---------------------------------------------------------------------------
// v0.1 sum-only entry point — thin shim over groupby_agg_int64.
// ---------------------------------------------------------------------------
inline bool groupby_sum_int64(const BoltColumn& keys,
                              const BoltColumn& values,
                              Arena* arena,
                              BoltColumn* out_keys,
                              BoltColumn* out_sums) noexcept {
    return groupby_agg_int64(keys, values, arena, out_keys, out_sums,
                             nullptr, nullptr, nullptr);
}

// ---------------------------------------------------------------------------
// groupby_sum_int32 — int32 keys, int64 values.
//
// Implementation: widen keys into an arena-allocated uint64 buffer, delegate
// to groupby_sum_int64 (which already handles SwissTable hashing, Constant
// fast path, and emit). Then narrow the int64 output keys into a Flat int32
// column. This keeps the body tiny and shares all the non-trivial logic.
// ---------------------------------------------------------------------------
inline bool groupby_sum_int32(const BoltColumn& keys_i32,
                              const BoltColumn& values_i64,
                              Arena* arena,
                              BoltColumn* out_keys,
                              BoltColumn* out_sums) noexcept {
    assert(arena   != nullptr);
    assert(out_keys != nullptr);
    assert(out_sums != nullptr);
    if (keys_i32.type != BoltType::Int32) return false;
    if (keys_i32.length != values_i64.length) return false;

    // Constant-key fast path: forward as an Int64 Constant column.
    if (keys_i32.format == ColumnFormat::Constant) {
        int32_t k32 = keys_i32.get_constant<int32_t>();
        BoltColumn kc64 = BoltColumn::make_constant<int64_t>(
            static_cast<int64_t>(k32), keys_i32.length, BoltType::Int64);
        BoltColumn tmp_keys{}, tmp_sums{};
        if (!groupby_sum_int64(kc64, values_i64, arena, &tmp_keys, &tmp_sums)) return false;
        // Narrow output keys to int32.
        *out_keys = BoltColumn::make_flat_alloc(tmp_keys.length, BoltType::Int32, arena);
        if (tmp_keys.length > 0 && out_keys->data == nullptr) return false;
        const int64_t* src = static_cast<const int64_t*>(tmp_keys.data);
        int32_t* dst = static_cast<int32_t*>(out_keys->data);
        for (int64_t i = 0; i < tmp_keys.length; ++i) dst[i] = static_cast<int32_t>(src[i]);
        *out_sums = tmp_sums;
        return true;
    }

    if (keys_i32.format != ColumnFormat::Flat && keys_i32.format != ColumnFormat::View) {
        return false;
    }

    // Widen keys in place in the arena.
    const int64_t n = keys_i32.length;
    uint64_t* widened = arena->allocate_array<uint64_t>(n > 0 ? n : 1);
    if (!widened && n > 0) return false;
    const int32_t* ks32 = static_cast<const int32_t*>(keys_i32.data);
    assert(ks32 != nullptr || n == 0);
    for (int64_t i = 0; i < n; ++i) {
        widened[i] = static_cast<uint64_t>(static_cast<int64_t>(ks32[i]));
    }
    BoltColumn wide_keys = BoltColumn::make_flat(widened, nullptr, n, BoltType::Int64);

    BoltColumn tmp_keys{}, tmp_sums{};
    if (!groupby_sum_int64(wide_keys, values_i64, arena, &tmp_keys, &tmp_sums)) return false;

    // Narrow output keys int64 -> int32.
    *out_keys = BoltColumn::make_flat_alloc(tmp_keys.length, BoltType::Int32, arena);
    if (tmp_keys.length > 0 && out_keys->data == nullptr) return false;
    const int64_t* src = static_cast<const int64_t*>(tmp_keys.data);
    int32_t* dst = static_cast<int32_t*>(out_keys->data);
    for (int64_t i = 0; i < tmp_keys.length; ++i) {
        dst[i] = static_cast<int32_t>(src[i]);
    }
    *out_sums = tmp_sums;
    return true;
}

// ---------------------------------------------------------------------------
// Utf8 byte-lex MIN / MAX helpers for typed GROUP BY aggregates.
//
// Semantics: SQL MIN/MAX over Utf8 columns are byte-lexicographic — short
// strings do NOT automatically beat long strings. The German-style 16-byte
// StringView layout (length + 4B prefix + 8B inline OR 8B spilled-ref) gives
// us a cheap screen: the 4-byte prefix decides >99% of comparisons in TPC-H
// without a pointer chase. Only when the prefix-decided sign is 0 (i.e.
// both views agree on min(length, 4) prefix bytes) do we fall back to a full
// byte compare via `sv_compare`.
//
// Branch-free inner loop: both helpers use a predicated select on a bool —
// MSVC /O2 and clang -O2 compile this to a CMOV chain. No `if` in the hot
// path body; the prefix-screen branch sits behind the `cmp_prefix == 0`
// tie-break which is rare on real workloads (the typed agg's hot path stays
// inside the prefix-decided fast path).
//
// ns/row floor (single-thread, RelWithDebInfo, AVX2 tier, inline keys only):
//   ≤ 2.0 ns/row at cardinality 1024 (prefix-decided)
//   ≤ 6.0 ns/row at cardinality 1024 when 100% of pairs tie on prefix
//     (forces fall-back compare; pathological — real strings disagree fast).
//
// Tiger Style: noexcept, ≤70 lines per fn, ≥2 asserts, no allocations, no
// std::string, no smart pointers, raw pointers + POD.
// ---------------------------------------------------------------------------
BOLT_FORCE_INLINE int sv_bytelex_compare(
        const StringView& a, const char* a_base,
        const StringView& b, const char* b_base) noexcept {
    // First: cheap prefix-only screen (length + min(length,4) prefix bytes).
    // Decides without touching the spilled tail in the common case.
    const int pc = StringView::cmp_prefix(a, b);
    if (pc != 0) return pc;
    // Tail-disambiguation: full byte-lex compare. `sv_compare` handles
    // inline vs spilled internally via sv_bytes(). Tiger Style: ≥ 2 asserts.
    assert(a.length <= 12u || a_base != nullptr);
    assert(b.length <= 12u || b_base != nullptr);
    return kernels::utf8::sv_compare(a, a_base, b, b_base);
}

// Column compare of two StringView columns → int64 {0,1} (the engine's boolean
// column), for the column-at-a-time expression evaluator's Utf8 predicates
// (e.g. p_brand = 'Brand#12'). `op`: 0=eq 1=ne 2=lt 3=le 4=gt 5=ge. Spilled
// (>12-byte) views resolve via the per-column base; inline views ignore it.
// Each element runs the same length+prefix-screened sv_bytelex_compare the
// per-row path uses, so ordering is identical. Caller owns `out`.
BOLT_FORCE_INLINE void sv_cmp_col(
        const StringView* BOLT_RESTRICT a, const char* a_base,
        const StringView* BOLT_RESTRICT b, const char* b_base,
        int64_t n, int op, int64_t* BOLT_RESTRICT out) noexcept {
    assert((a != nullptr && b != nullptr && out != nullptr) || n == 0);
    assert(n >= 0 && op >= 0 && op <= 5);
    // BRANCH-FREE final map: `op` is loop-invariant so only one predicate term
    // survives constant-folding (the byte compare itself screens length+prefix).
    for (int64_t i = 0; i < n; ++i) {
        const int c = sv_bytelex_compare(a[i], a_base, b[i], b_base);
        out[i] = static_cast<int64_t>(
            ((op == 0) & (c == 0)) | ((op == 1) & (c != 0)) |
            ((op == 2) & (c <  0)) | ((op == 3) & (c <= 0)) |
            ((op == 4) & (c >  0)) | ((op == 5) & (c >= 0)));
    }
}

// Does `cand` replace `cur` in a MIN (`want_min`) or MAX fold? Decided from
// the content compare. A spilled view is only meaningful with its base: two
// views into different buffers can be bit-identical (same length, prefix and
// offset) while holding different bytes, so a caller must never infer the
// winner by comparing the returned view against `cur` (G2CHK-800).
BOLT_FORCE_INLINE bool sv_bytelex_replaces(
        bool want_min,
        const StringView& cur, const char* cur_base,
        const StringView& cand, const char* cand_base) noexcept {
    assert(cur.length  <= 12u || cur_base  != nullptr);
    assert(cand.length <= 12u || cand_base != nullptr);
    const int c = sv_bytelex_compare(cand, cand_base, cur, cur_base);
    return want_min ? (c < 0) : (c > 0);
}

// Byte-lex MIN / MAX of two StringViews. The result is a view: resolve it
// against the winner's base, which only sv_bytelex_replaces reports.
BOLT_FORCE_INLINE StringView sv_bytelex_min(
        const StringView& cur, const char* cur_base,
        const StringView& cand, const char* cand_base) noexcept {
    return sv_bytelex_replaces(true, cur, cur_base, cand, cand_base) ? cand : cur;
}

BOLT_FORCE_INLINE StringView sv_bytelex_max(
        const StringView& cur, const char* cur_base,
        const StringView& cand, const char* cand_base) noexcept {
    return sv_bytelex_replaces(false, cur, cur_base, cand, cand_base) ? cand : cur;
}

// ===========================================================================
// K-AGG-A — typed multi-key GROUP BY + aggregate matrix kernel.
//
// Surface (header-only, noexcept, Tiger Style):
//
//   bool groupby_agg_multi_key_typed(
//       const BoltColumn* keys,     size_t n_keys,
//       const BoltColumn* payload,  size_t n_payload,
//       const AggSpec*    aggs,     size_t n_aggs,
//       int64_t           n_rows,
//       BoltColumn*       out_keys,    // n_keys columns (Flat per key type)
//       BoltColumn*       out_aggs,    // n_aggs columns (Flat per agg out)
//       uint32_t*         ngroups_out,
//       Arena*            arena);
//
// Single-thread, branch-free apply (CMOV-style bmin/bmax for integer MIN/MAX),
// composite-key fixed cap = kGbMaxKeys, agg-matrix fixed cap = kGbMaxAggs,
// per-group cell width = 16 bytes (GbCell16 holds Int64 / Decimal128 / Date32
// / Utf8 inline-StringView identities). All scratch lives in the caller-
// supplied Arena — no hot-path heap.
//
// K-AGG-B status: Utf8 spilled (>12-byte) GROUP BY keys ARE handled — the
// stateful _ingest/fallback + merge path deep-copies them into its own arena
// (Card S: key_str_buf), and the one-shot groupby_agg_multi_key_typed
// re-anchors + owns them into `arena` at emit so they never dangle. Still
// deferred to a later K-AGG-B increment (NOT in this kernel): COUNT(DISTINCT),
// the partitioned-parallel variant.
// ===========================================================================

// Per-cell payload — 16 bytes covers Int64 (.a only), Decimal128 ({lo,hi}),
// Date32 (.a low 32 bits sign-extended), Utf8 inline StringView (16 bytes).
struct GbCell16 {
    int64_t a;
    int64_t b;
};
static_assert(sizeof(GbCell16) == 16, "GbCell16 must be 16 bytes");

enum class AggKind : uint8_t {
    Sum       = 0,
    Count     = 1,   // counts non-null input values
    CountStar = 2,   // counts every row (in_col ignored)
    Min       = 3,
    Max       = 4,
    Avg       = 5,
    // Spark first / last / max_by / min_by (bolt_groupby_pick.inc). counts[]
    // holds the cell's set state; MaxBy / MinBy keep their ordering value in a
    // ByOrd companion slot (AggSpec::aux), which only they write.
    First     = 6,
    Last      = 7,
    MaxBy     = 8,
    MinBy     = 9,
    ByOrd     = 10,
    // Spark product / try_sum / try_avg (bolt_groupby_fold.inc). counts[] holds
    // the folded value count, or kGbFoldOverflow once the sum left its range.
    Product   = 11,
    TrySum    = 12,
    TryAvg    = 13,
    // Neumaier-compensated float64 sum (bolt_groupby_fold.inc): the cell holds the running sum in .a and its
    // compensation in .b (both double bits), counts[] the folded value count. A partial merges as a row does.
    SumComp   = 14,
    // The same cell, its answer divided by the folded count (PromQL avg over a compensated sum).
    AvgComp   = 15,
    // Bitwise folds of an integer column (bolt_groupby_fold.inc).
    BitAnd    = 16,
    BitOr     = 17,
    BitXor    = 18,
};

struct AggSpec {
    AggKind  kind;
    uint8_t  in_col;     // index into the `payload` array; ignored for CountStar
    uint8_t  distinct;   // K-AGG-A.2 item 2: 1 = fold duplicates per (agg, group)
    // W-DEC inc 4: accumulator-lane stamp for Decimal64 Sum/Avg.
    //   0 = auto/unproven (default) — overflow-safe widened-d128 sum loops.
    //   1 = CALLER CONTRACT: the planner PROVED at plan time that
    //       row_bound × max|value| ≤ INT64_MAX, hence EVERY partial sum of
    //       this aggregate (any subset, any sign mix) fits an int64. The
    //       kernel never verifies this in release (debug-asserts at
    //       finalize); it only selects faster pure-int64 window loops.
    // Representation invariant: lane NEVER changes what the accumulator
    // cell stores — it stays a true Decimal128 — so lane-1 windows, lane-0
    // windows, and per-row fallback windows compose freely.
    uint8_t  lane;
    uint8_t  flags;      // pick: kGbPickIgnoreNulls (First/Last); kGbPickDuckBy (MaxBy/MinBy)
    uint8_t  aux;        // MaxBy / MinBy: the ByOrd companion's agg index
    uint8_t  _pad[2];    // explicit padding; POD, layout-stable
};
static_assert(sizeof(AggSpec) == 8, "AggSpec must be 8 bytes");

inline constexpr uint32_t kGbMaxKeys  = 16;   // = chukonu k_max_group_keys_op (G2CHK-1529: a 9th typed key aborted)
inline constexpr uint32_t kGbMaxAggs  = 128;  // G2CHK-971: = chukonu k_max_aggs_per_node (was 16: a 17th typed aggregate aborted)
inline constexpr uint32_t kGbEntryCap = 1u << 24;   // 16M groups hard cap
// K-AGG-C: ingest processes rows in windows of this size; the gid
// scratch (one int32 per window row) is allocated once in _begin.
#ifndef BOLT_GROUPBY_INGEST_WINDOW
#define BOLT_GROUPBY_INGEST_WINDOW 65536u
#endif
inline constexpr uint32_t kGbIngestWindow = BOLT_GROUPBY_INGEST_WINDOW;
// K-AGG-C: bank-split accumulation. 4 banks of up to 1024 groups; a window
// is bank-eligible when entry_count <= kGbBankGroups and the window is big
// enough that zeroing the bank slices amortises (see gb_pass2_one).
inline constexpr uint64_t kGbDecBoundLimit     = uint64_t{1} << 62;   // 2^125 in 2^63 units
inline constexpr uint64_t kGbDecBoundSaturated = ~uint64_t{0};
inline constexpr uint64_t gb_dec_bound_add(uint64_t a, uint64_t b) noexcept {
    return (a >= kGbDecBoundLimit || b >= kGbDecBoundLimit || b >= kGbDecBoundLimit - a)
        ? kGbDecBoundSaturated : a + b;
}
inline constexpr uint32_t kGbBankCount  = 4u;
inline constexpr uint32_t kGbBankGroups = 1024u;

namespace gb_detail {

// Byte-valued keys and aggregates: Utf8 and Binary share the StringView
// layout and compare / hash by bytes (G2CHK-944). A LIST / STRUCT / MAP key is
// a StringView over its bolt_nested_row encoding: one type tree, so equal
// values have equal bytes.
// Tested for every key of every row, so it is one range check: the five are all the types from 25 to 32, and naming them
// one by one cost TPC-H Q10 2% more instructions (G2PERF-102).
BOLT_FORCE_INLINE constexpr bool gb_bytes(BoltType t) noexcept {
    return static_cast<uint8_t>(static_cast<uint8_t>(t) - static_cast<uint8_t>(BoltType::Utf8)) <=
           static_cast<uint8_t>(BoltType::Map) - static_cast<uint8_t>(BoltType::Utf8);
}
static_assert(static_cast<int>(BoltType::Utf8) == 25 && static_cast<int>(BoltType::Binary) == 26 &&
              static_cast<int>(BoltType::List) == 30 && static_cast<int>(BoltType::Struct) == 31 &&
              static_cast<int>(BoltType::Map) == 32, "27, 28 and 29 are no types");

BOLT_FORCE_INLINE constexpr bool gb_nested(BoltType t) noexcept {
    return t == BoltType::List || t == BoltType::Struct || t == BoltType::Map;
}
// Whether the kernels read `c` as it is stored: an offsets-and-children column
// (ColumnFormat::Nested) shares the encoded values' type tags and must be encoded first.
BOLT_FORCE_INLINE bool gb_layout_ok(const BoltColumn& c) noexcept {
    return !gb_nested(c.type) || !c.is_nested();
}
// Whether a kernel folds `k` over `t`: encoded nested bytes have no order.
BOLT_FORCE_INLINE constexpr bool gb_fold_ok(AggKind k, BoltType t) noexcept {
    return !gb_nested(t) || (k != AggKind::Min && k != AggKind::Max);
}

// An output column of `n` cells: a nested key is a view column, as Binary is.
inline BoltColumn gb_out_column(int64_t n, BoltType t, Arena* arena) noexcept {
    assert(arena != nullptr && n >= 0);
    BoltColumn c = BoltColumn::make_flat_alloc(n, gb_bytes(t) ? BoltType::Binary : t, arena);
    c.type = t;
    return c;
}

// True for the IEEE-754 floating column types. Float aggregation accumulates
// in `double` (the cell's `.a` lane holds the running double's bit pattern),
// so identity / apply / out_type / finalize all key off this predicate.
// Float32 is promoted to double at read time (read_cell16) so the whole
// aggregate path is type-uniform — no separate f32 accumulator.
BOLT_FORCE_INLINE bool is_float_type(BoltType t) noexcept {
    return t == BoltType::Float64 || t == BoltType::Float32;
}

// Types whose aggregate cell is a d128. A UInt64 cell is {bits, 0}: the exact
// non-negative d128, so its top half never reads as a sign.
BOLT_FORCE_INLINE bool gb_agg_cell_is_d128(BoltType t) noexcept {
    return t == BoltType::Decimal128 || t == BoltType::Decimal64 || t == BoltType::UInt64;
}

// Read one row of a column into a 16-byte cell. Branch-free per cell type.
BOLT_FORCE_INLINE GbCell16 read_cell16(const BoltColumn& c, int64_t r) noexcept {
    assert(c.data != nullptr);
    assert(r >= 0);
    GbCell16 out{0, 0};
    switch (c.type) {
        // Store UInt64 as opaque bits, never a narrowing signed conversion.
        case BoltType::UInt64:
            std::memcpy(&out.a, &static_cast<const uint64_t*>(c.data)[r], 8); break;
        case BoltType::Bool: out.a = static_cast<const uint8_t*>(c.data)[r] != 0; break;
        case BoltType::Decimal128: {
            const auto* p = static_cast<const kernels::decimal::Decimal128*>(c.data);
            std::memcpy(&out, &p[r], 16);
            break;
        }
        case BoltType::Int64:    out.a = static_cast<const int64_t*>(c.data)[r]; break;
        case BoltType::Int32:    out.a = static_cast<const int32_t*>(c.data)[r]; break;
        case BoltType::Int16:    out.a = static_cast<const int16_t*>(c.data)[r]; break;
        case BoltType::Int8:     out.a = static_cast<const int8_t*>(c.data)[r]; break;
        case BoltType::UInt32:   out.a = static_cast<const uint32_t*>(c.data)[r]; break;
        case BoltType::UInt16:   out.a = static_cast<const uint16_t*>(c.data)[r]; break;
        case BoltType::UInt8:    out.a = static_cast<const uint8_t*>(c.data)[r]; break;
        case BoltType::Date32:   out.a = static_cast<const int32_t*>(c.data)[r]; break;
        case BoltType::Decimal64: {
            // W-DEC: widen the int64 mantissa to a full d128 cell (sign-
            // extended) so the Decimal128 accumulate/compare paths apply
            // verbatim — sums can grow past int64 with zero proof needed.
            const int64_t m = static_cast<const int64_t*>(c.data)[r];
            out.a = m;
            out.b = (m < 0) ? -1 : 0;
            break;
        }
        case BoltType::Float64:  std::memcpy(&out.a, &static_cast<const double*>(c.data)[r], 8); break;
        case BoltType::Float32: {
            // Promote f32 → double so the accumulate path is type-uniform.
            const double d = static_cast<double>(static_cast<const float*>(c.data)[r]);
            std::memcpy(&out.a, &d, 8);
            break;
        }
        case BoltType::List: case BoltType::Struct: case BoltType::Map:   // gb_bytes
        case BoltType::Utf8:
        case BoltType::Binary:   std::memcpy(&out, &static_cast<const StringView*>(c.data)[r], 16); break;
        default:                 out.a = static_cast<const int64_t*>(c.data)[r]; break;
    }
    return out;
}

// Card S: hash a Utf8 key's CONTENT bytes (length + bytes) so spilled and
// inline views with equal content hash equal regardless of where the bytes
// physically live. `base` resolves spilled (>12) views; ignored for inline.
// The stored length of a NULL Utf8 group key (see W31-L5z below).
inline constexpr uint32_t kGbNullUtf8Len = 0xFFFFFFFFu;

BOLT_FORCE_INLINE uint64_t hash_utf8_content(const StringView& sv,
                                             const char* base) noexcept {
    if (sv.length == kGbNullUtf8Len) {
        return swiss_mix_wyhash3(0x9E3779B97F4A7C15ULL ^ 0x4E554C4C4B45593FULL);
    }
    const char* p = kernels::utf8::sv_bytes(sv, base);
    uint64_t h = swiss_mix_wyhash3(0x9E3779B97F4A7C15ULL ^
                                   static_cast<uint64_t>(sv.length));
    uint32_t i = 0;
    for (; i + 8u <= sv.length; i += 8u) {
        uint64_t chunk;
        std::memcpy(&chunk, p + i, 8);
        h = swiss_mix_wyhash3(h ^ chunk);
    }
    if (i < sv.length) {
        uint64_t tail = 0;
        std::memcpy(&tail, p + i, static_cast<size_t>(sv.length - i));
        h = swiss_mix_wyhash3(h ^ tail);
    }
    return h;
}

// Composite-key hash. Utf8 keys hash by content bytes (Card S) so spilled
// (>12-char) keys group by value; other types hash the 16-byte cell halves.
// Order-sensitive mix over key columns.

// Defined below (with the Arrow validity convention written out); declared
// here because the KEY readers above it need it.
BOLT_FORCE_INLINE bool cell_valid(const BoltColumn& c, int64_t r) noexcept;

// ---------------------------------------------------------------------------
// W31-L5z — A NULL GROUP KEY.
//
// SQL and SPARQL agree: all rows whose key is NULL form ONE group. This kernel
// refused them outright, because `read_cell16` cannot see validity and a null
// slot's payload bytes are UNDEFINED -- two NULL rows with different garbage
// split, and one whose garbage matches a real key merges into it.
//
// The fix is NOT a sentinel VALUE. The old refusal's own comment gives the
// reason and it still stands: any value chosen as "the NULL group" is a value
// the column may legitimately hold. What is used instead is a slot the CELL
// has but the VALUE does not: `read_cell16` leaves `cell.b == 0` for every
// type below, so a reserved `b` tag is a key identity no real key of those
// types can produce. That is exact rather than probable.
//
// G2CHK-311: Decimal64's `b` is a sign extension (0 or -1) and a Decimal128 of
// precision <= 38 never reaches |x| >= 10^38, so {0, tag} (about 1.04e38) is
// outside both. Utf8 has no free cell bit, so its null is a StringView whose
// LENGTH is 0xFFFFFFFF: no real view can carry it (offsets are 32-bit), and
// every Utf8 key reader tests it before touching bytes (`hash_utf8_content`,
// the length-first equality compares, the >12 deep-copy guards).
//
// WHY THIS IS NOT IN `read_cell16` ITSELF, which is the obvious place: that
// function is SHARED with AGGREGATE INPUT reads (`payload[spec.in_col]`), and
// tagging there would silently change what SUM/MIN/MAX see for a NULL input --
// a different question, and a wrong answer rather than a refusal. Only the KEY
// path may tag.
//
// EVERY KEY READER MUST USE THIS ONE. The composite-hash formula has four
// byte-for-byte replicas here (`hash_keys`, `gb_merge_hash_stored`,
// `gb_route_fold_cells`, and the two-pass `gb_pack_row`), and a tag applied to
// some but not all SPLITS one null group across paths with err=Ok.
// `gb_merge_hash_stored` needs no change because it hashes the STORED a/b and
// the tag is already in them; `gb_pack_row` is removed from the problem
// entirely by `gb_classify` routing any nullable key to the Fallback shape.
inline constexpr int64_t kGbNullKeyTag = static_cast<int64_t>(0x4E554C4C4B45593FULL);

// Can a null key of type `t` be given an exact stored identity? The types
// `read_cell16` reads with a defined width; the rest stay refused.
BOLT_FORCE_INLINE bool gb_key_type_can_tag_null(BoltType t) noexcept {
    switch (t) {
        case BoltType::Bool:
        case BoltType::UInt64:    case BoltType::UInt32:
        case BoltType::UInt16:    case BoltType::UInt8:
        case BoltType::Int64:     case BoltType::Int32:
        case BoltType::Int16:     case BoltType::Int8:
        case BoltType::Date32:    case BoltType::Date64:
        case BoltType::Timestamp: case BoltType::Duration:
        case BoltType::TimestampNtz:
        case BoltType::Float64:   case BoltType::Float32:
        case BoltType::Decimal64: case BoltType::Decimal128:
        case BoltType::Utf8:      case BoltType::Binary:
        case BoltType::List:      case BoltType::Struct:   case BoltType::Map:
            return true;
        default:
            return false;
    }
}

BOLT_FORCE_INLINE bool gb_sv_is_null_key(const StringView& sv) noexcept {
    return sv.length == kGbNullUtf8Len;
}

// A stored Utf8 key whose bytes live out of line (not inline, not null).
BOLT_FORCE_INLINE bool gb_sv_key_spilled(const StringView& sv) noexcept {
    return sv.length > 12u && sv.length != kGbNullUtf8Len;
}

BOLT_FORCE_INLINE GbCell16 gb_null_key_cell(BoltType t) noexcept {
    GbCell16 out{0, kGbNullKeyTag};
    if (::bolt::gb_detail::gb_bytes(t)) {
        StringView sv;
        std::memset(&sv, 0, sizeof(sv));
        sv.length = kGbNullUtf8Len;
        std::memcpy(&out, &sv, 16);
    }
    return out;
}

// Read one KEY cell, mapping a NULL slot onto the reserved identity. The
// stored bytes are DEFINED -- a consumer that reads the cell without
// consulting validity gets a fixed value rather than arena residue (the
// G2FEAT-350 shape).
// A key cell by VALUE (bolt/kernels/numeric_key.h): a float key (Float32 is
// already promoted to double) folds -0.0 into 0.0 and every NaN into one.
BOLT_FORCE_INLINE GbCell16 canon_key_cell(GbCell16 cell, BoltType t) noexcept {
    if (is_float_type(t)) cell.a = kernels::numeric_key::canon_f64_bits(cell.a);
    return cell;
}

BOLT_FORCE_INLINE GbCell16 read_key_cell16(const BoltColumn& c,
                                           int64_t r) noexcept {
    if (c.validity != nullptr && !cell_valid(c, r)) {
        return gb_null_key_cell(c.type);
    }
    return canon_key_cell(read_cell16(c, r), c.type);
}

// One group key into its output column, at the key's own width.
BOLT_FORCE_INLINE void gb_store_key(void* buf, int64_t r, BoltType t, GbCell16 kc) noexcept {
    switch (t) {
        case BoltType::Bool:
            static_cast<uint8_t*>(buf)[r] = static_cast<uint8_t>(kc.a != 0); break;
        case BoltType::UInt64:
            std::memcpy(&static_cast<uint64_t*>(buf)[r], &kc.a, 8); break;
        case BoltType::Int64:
            static_cast<int64_t*>(buf)[r] = kc.a; break;
        case BoltType::Int32:
        case BoltType::Date32:
            static_cast<int32_t*>(buf)[r] = static_cast<int32_t>(kc.a); break;
        case BoltType::Int16:
            static_cast<int16_t*>(buf)[r] = static_cast<int16_t>(kc.a); break;
        case BoltType::Int8:
            static_cast<int8_t*>(buf)[r] = static_cast<int8_t>(kc.a); break;
        case BoltType::UInt32:
            static_cast<uint32_t*>(buf)[r] = static_cast<uint32_t>(kc.a); break;
        case BoltType::UInt16:
            static_cast<uint16_t*>(buf)[r] = static_cast<uint16_t>(kc.a); break;
        case BoltType::UInt8:
            static_cast<uint8_t*>(buf)[r] = static_cast<uint8_t>(kc.a); break;
        case BoltType::Decimal128:
            std::memcpy(&static_cast<kernels::decimal::Decimal128*>(buf)[r], &kc, 16); break;
        case BoltType::List: case BoltType::Struct: case BoltType::Map:
        case BoltType::Utf8:
        case BoltType::Binary:
            std::memcpy(&static_cast<StringView*>(buf)[r], &kc, 16); break;
        case BoltType::Float32: {   // read_cell16 promoted it to double bits
            double d = 0.0;
            std::memcpy(&d, &kc.a, 8);
            static_cast<float*>(buf)[r] = static_cast<float>(d);
            break;
        }
        default:   // Decimal64 (cell.a IS the mantissa) and the 8-byte lanes.
            static_cast<int64_t*>(buf)[r] = kc.a; break;
    }
}

// DISTINCT dedup keys wider than 8 bytes: Utf8 by content, Decimal128 by
// its full 16 bytes (the 8-byte cell would keep only the low word).
BOLT_FORCE_INLINE bool distinct_is_16(BoltType t) noexcept {
    return ::bolt::gb_detail::gb_bytes(t) || t == BoltType::Decimal128;
}

BOLT_FORCE_INLINE int distinct16_insert(DistinctCell16* cell,
                                        const BoltColumn& c, GbCell16 v,
                                        Arena* arena) noexcept {
    assert(cell != nullptr && arena != nullptr);
    assert(distinct_is_16(c.type));
    if (::bolt::gb_detail::gb_bytes(c.type)) {
        StringView sv;
        std::memcpy(&sv, &v, sizeof(sv));
        return cell->insert_sv(
            sv, static_cast<const char*>(c.str_overflow_base), arena);
    }
    std::uint8_t raw[16];
    std::memcpy(raw, &v, 16);
    return cell->insert_raw16(raw, arena);
}

// Is the stored group cell for a key column of type `t` the NULL group?
BOLT_FORCE_INLINE bool gb_cell_is_null_key(const GbCell16& c,
                                           BoltType t) noexcept {
    if (::bolt::gb_detail::gb_bytes(t)) {
        StringView sv;
        std::memcpy(&sv, &c, 16);
        return gb_sv_is_null_key(sv);
    }
    return gb_key_type_can_tag_null(t) && c.a == 0 && c.b == kGbNullKeyTag;
}

// The value a finalize writes into a key column's data slot: the NULL group
// gets zero bytes (an empty view for Utf8), never the tag.
BOLT_FORCE_INLINE GbCell16 gb_key_out_cell(const GbCell16& c,
                                           BoltType t) noexcept {
    if (gb_cell_is_null_key(c, t)) return GbCell16{0, 0};
    return c;
}

BOLT_FORCE_INLINE uint64_t hash_keys(const BoltColumn* keys, uint32_t n_keys,
                                      int64_t r) noexcept {
    assert(keys != nullptr || n_keys == 0);
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (uint32_t k = 0; k < n_keys; ++k) {
        if (::bolt::gb_detail::gb_bytes(keys[k].type)) {
            const GbCell16 kc = read_key_cell16(keys[k], r);
            StringView sv;
            std::memcpy(&sv, &kc, 16);
            h = swiss_mix_wyhash3(h ^ hash_utf8_content(
                sv, static_cast<const char*>(keys[k].str_overflow_base)));
            continue;
        }
        const GbCell16 c = read_key_cell16(keys[k], r);
        h ^= swiss_mix_wyhash3(static_cast<uint64_t>(c.a));
        h  = swiss_mix_wyhash3(h ^ static_cast<uint64_t>(c.b));
    }
    return h;
}

// True if row `r`'s composite key matches the group stored at `gid`. Utf8 keys
// compare by CONTENT bytes (Card S): the input row resolves via its column's
// str_overflow_base, the stored representative via `stored_bases[k]` (the
// groupby's per-key deep-copy buffer). Other types compare the cell halves.
BOLT_FORCE_INLINE bool keys_equal(const BoltColumn* keys, uint32_t n_keys,
                                   int64_t r, const GbCell16* keys_flat,
                                   uint32_t gid,
                                   char* const* stored_bases) noexcept {
    assert(keys != nullptr || n_keys == 0);
    assert(keys_flat != nullptr);
    const GbCell16* row = keys_flat + static_cast<size_t>(gid) * n_keys;
    for (uint32_t k = 0; k < n_keys; ++k) {
        if (::bolt::gb_detail::gb_bytes(keys[k].type)) {
            const GbCell16 kc = read_key_cell16(keys[k], r);
            StringView in_sv;
            std::memcpy(&in_sv, &kc, 16);
            StringView st_sv;
            std::memcpy(&st_sv, &row[k], 16);
            if (in_sv.length != st_sv.length) return false;
            if (in_sv.length == 0 || gb_sv_is_null_key(in_sv)) continue;
            const char* ib = kernels::utf8::sv_bytes(
                in_sv, static_cast<const char*>(keys[k].str_overflow_base));
            const char* sb = kernels::utf8::sv_bytes(st_sv, stored_bases[k]);
            if (std::memcmp(ib, sb, in_sv.length) != 0) return false;
            continue;
        }
        const GbCell16 c = read_key_cell16(keys[k], r);
        if (c.a != row[k].a || c.b != row[k].b) return false;
    }
    return true;
}

// Aggregate identity for a (kind, in-type) pair.
//
// Utf8 MIN/MAX identities (K-AGG-A.4-PREREQ):
//   The cell aliases a 16-byte inline StringView {length, prefix[4], inline_data[8]}.
//   `apply()` asserts `cur.length <= 12u` on every step (inline-only invariant),
//   so identities MUST encode as valid inline StringViews.
//   * MIN identity: a 12-byte all-0xFF string — byte-lex maximum of any real
//     ASCII/UTF-8 value (real values are < 0xFF in every byte). Encoded as
//     length=12, prefix=0xFF×4 ⇒ a = (0xFFFFFFFF<<32) | 12; inline_data=0xFF×8
//     ⇒ b = 0xFFFFFFFFFFFFFFFF.
//   * MAX identity: the empty string (length=0, all zeros) — byte-lex minimum.
//     {0, 0} is already correct; share it with the Sum/Count path.
BOLT_FORCE_INLINE GbCell16 agg_identity(AggKind k, BoltType t) noexcept {
    // W-DEC: Decimal64 cells are widened d128 (read_cell16), so their
    // Min/Max identities are the d128 extremes too.
    const bool d = gb_agg_cell_is_d128(t);
    const bool s = (::bolt::gb_detail::gb_bytes(t));
    const bool f = is_float_type(t);
    // Float Min/Max identities are NaN / -infinity stored as double bits in
    // the `.a` lane (the cell holds a double for float aggregation). Sum/Avg
    // identity 0.0 == bits {0,0}, shared with the int path below.
    constexpr int64_t kNegInfBits = static_cast<int64_t>(0xFFF0000000000000ULL);
    switch (k) {
        case AggKind::Sum:
        case AggKind::Avg:
        case AggKind::Count:
        case AggKind::CountStar: return GbCell16{0, 0};
        case AggKind::Min:
            // NaN is the top of the total order, so an all-NaN group ends NaN.
            if (f) return GbCell16{static_cast<int64_t>(
                                       kernels::numeric_key::kCanonQNaN), 0};
            if (s) return GbCell16{static_cast<int64_t>(0xFFFFFFFF0000000CULL),
                                   static_cast<int64_t>(0xFFFFFFFFFFFFFFFFULL)};
            return d ? GbCell16{static_cast<int64_t>(0xFFFFFFFFFFFFFFFFULL), INT64_MAX}
                     : GbCell16{INT64_MAX, 0};
        case AggKind::Max:
            if (f) return GbCell16{kNegInfBits, 0};
            if (s) return GbCell16{0, 0};   // empty string — byte-lex min
            return d ? GbCell16{0, INT64_MIN} : GbCell16{INT64_MIN, 0};
        case AggKind::First: case AggKind::Last:
        case AggKind::MaxBy: case AggKind::MinBy:
        case AggKind::ByOrd: return GbCell16{0, 0};   // unset: counts[] == 0
        case AggKind::Product: case AggKind::TrySum:
        case AggKind::SumComp: case AggKind::AvgComp:
        case AggKind::BitAnd: case AggKind::BitOr: case AggKind::BitXor:
        case AggKind::TryAvg: return GbCell16{0, 0};  // nothing folded: counts[] == 0
    }
    return GbCell16{0, 0};
}

// Apply one value to one accumulator slot. Branch-free for the int64/date32
// fast path; Decimal128 falls through to the typed `d128_*` kernels; Utf8
// MIN/MAX go through `sv_bytelex_{min,max}` (K-AGG-A.2 item 3).
//
// `valid` (K-AGG-A.2 item 1) is the input value's non-NULL status:
//   - CountStar : ignores `valid` (always +1 — counts every row).
//   - Count     : +1 iff valid; +0 otherwise.
//   - Sum/Avg   : skip the value when !valid (no slot mutation).
//   - Min/Max   : skip the value when !valid (identity preserved).
// With `valid = true` always, behaviour is identical to the pre-K-AGG-A.2
// surface (no asserts fire, no extra branches in the hot path because
// the per-call `valid` is hoisted into a constant by the wrapper for
// columns lacking a validity bitmap).
// `wrapped` turns true when a decimal Sum/Avg partial leaves the signed
// 128-bit word (past 38 digits, so the aggregate has overflowed).
BOLT_FORCE_INLINE void apply(AggKind k, BoltType t,
                             GbCell16* slot, GbCell16 v, bool valid,
                             bool* wrapped) noexcept {
    assert(slot != nullptr && wrapped != nullptr);
    if (k == AggKind::CountStar) { slot->a += 1; return; }
    if (k == AggKind::Count)     { slot->a += valid ? 1 : 0; return; }
    assert(static_cast<uint8_t>(k) <= static_cast<uint8_t>(AggKind::Avg) &&
           "pick kinds fold through bolt_groupby_pick.inc");
    if (!valid) return;   // Sum/Min/Max/Avg ignore NULLs (SQL semantics)
    // W-DEC: Decimal64 cells arrive WIDENED to d128 (read_cell16), so the
    // Decimal128 arm is exact for them — sums grow past int64 safely.
    if (gb_agg_cell_is_d128(t)) {
        namespace dec = kernels::decimal;
        dec::Decimal128 s, x;
        std::memcpy(&s, slot, 16);
        std::memcpy(&x, &v,   16);
        if (k == AggKind::Sum || k == AggKind::Avg) {
            dec::Decimal128 r;
            *wrapped |= dec::d128_add_wrapped(s, x, &r);
            std::memcpy(slot, &r, 16);
            return;
        }
        const int c = dec::d128_cmp(x, s);
        const bool take = (k == AggKind::Min) ? (c < 0) : (c > 0);
        if (take) std::memcpy(slot, &v, 16);
        return;
    }
    if (::bolt::gb_detail::gb_bytes(t) && (k == AggKind::Min || k == AggKind::Max)) {
        // Inline-only invariant: the typed kernel does not yet resolve
        // spilled keys (>12 byte content), so the cell carries the full
        // 16-byte StringView for inline strings. Asserts in
        // `sv_bytelex_{min,max}` guard the inline-only precondition.
        StringView cur, cand;
        std::memcpy(&cur,  slot, sizeof(cur));
        std::memcpy(&cand, &v,   sizeof(cand));
        assert(cur.length  <= 12u);
        assert(cand.length <= 12u);
        const StringView out = (k == AggKind::Min)
            ? sv_bytelex_min(cur, nullptr, cand, nullptr)
            : sv_bytelex_max(cur, nullptr, cand, nullptr);
        std::memcpy(slot, &out, sizeof(out));
        return;
    }
    if (is_float_type(t)) {
        // The cell holds a double (read_cell16 promoted f32 → double). Do the
        // arithmetic in IEEE-754, never on the int64 bit pattern.
        double s, x;
        std::memcpy(&s, &slot->a, 8);
        std::memcpy(&x, &v.a,    8);
        switch (k) {
            case AggKind::Sum:
            case AggKind::Avg: s += x;                  break;
            // Total order with NaN largest (DuckDB/Postgres/Spark).
            case AggKind::Min:
                s = kernels::numeric_key::f64_total_less(x, s) ? x : s; break;
            case AggKind::Max:
                s = kernels::numeric_key::f64_total_less(s, x) ? x : s; break;
            default: break;
        }
        std::memcpy(&slot->a, &s, 8);
        return;
    }
    // G2FEAT-131 — INTEGER SUM/AVG ACCUMULATE IN 128 BITS, NOT 64.
    //
    // `slot->a += v.a` wrapped silently. A GbCell16 is 16 bytes and an integer
    // aggregate used only the low 8, so the high limb was dead weight: widening
    // costs no memory, no extra cache line, and one add-with-carry. This is the
    // same treatment Decimal128/Decimal64 sums already get in the arm above
    // (`d128_add`) — integers were simply never given it.
    //
    // The two kinds then differ only at FINALIZE: AVG divides the exact 128-bit
    // sum into a double (its result type is Float64 either way), while SUM's
    // result type is the argument's Int64, so finalize verifies the total
    // actually fits and fails the query if it does not — never a wrapped value.
    // See gb_int_sum_fits_i64 / gb_int_avg_to_double below.
    switch (k) {
        case AggKind::Sum:
        case AggKind::Avg: {
            const uint64_t lo = static_cast<uint64_t>(slot->a);
            const uint64_t x  = static_cast<uint64_t>(v.a);
            const uint64_t sm = lo + x;
            slot->b += ((sm < lo) ? 1 : 0) + (v.a >> 63);
            slot->a  = static_cast<int64_t>(sm);
            break;
        }
        case AggKind::Min: slot->a = branchless::bmin(slot->a, v.a); break;
        case AggKind::Max: slot->a = branchless::bmax(slot->a, v.a); break;
        default: break;
    }
}

// G2FEAT-131: true when a widened integer SUM cell still fits its declared
// Int64 result type, i.e. the high limb is exactly the low limb's sign
// extension. Exact — no false positives, unlike a per-add check, because the
// accumulator never lost information in the first place.
BOLT_FORCE_INLINE bool gb_int_sum_fits_i64(GbCell16 acc) noexcept {
    return acc.b == (acc.a >> 63);
}

// True when a Sum/Avg cell over `t` is the widened integer sum above, not a
// decimal or a double.
BOLT_FORCE_INLINE bool gb_int_sum_cell(BoltType t) noexcept {
    return !gb_agg_cell_is_d128(t) && !is_float_type(t);
}

// Adds a PARTIAL widened sum: both halves of `v` count (G2CHK-1528).
BOLT_FORCE_INLINE void gb_int_sum_add(GbCell16* slot, GbCell16 v) noexcept {
    assert(slot != nullptr);
    const uint64_t lo = static_cast<uint64_t>(slot->a);
    const uint64_t sm = lo + static_cast<uint64_t>(v.a);
    slot->b = static_cast<int64_t>(static_cast<uint64_t>(slot->b) + static_cast<uint64_t>(v.b) + (sm < lo ? 1u : 0u));
    slot->a = static_cast<int64_t>(sm);
}

// Arrow-convention validity: validity==nullptr means all-valid; otherwise the
// bit at (validity_offset + r) is set when the value is non-NULL.
BOLT_FORCE_INLINE bool cell_valid(const BoltColumn& c, int64_t r) noexcept {
    assert(r >= 0);
    if (c.validity == nullptr) return true;
    const int64_t bit = c.validity_offset + r;
    return ((c.validity[bit >> 3] >> (bit & 7)) & 1) != 0;
}

// G2COV-30: does any row of the window [start, start+count) carry a NULL in
// ANY group-key column?
//
// The key cells are read by `read_cell16` and compared by `hash_keys` /
// `keys_equal`, none of which can see validity — and a null slot's payload
// bytes are UNDEFINED (bolt's own parquet decode says so), so folding one
// groups by garbage: two NULL rows with different garbage split into different
// groups, one whose garbage matches a real key merges into it, and for a Utf8
// key the garbage is reinterpreted as a StringView length+offset. The kernel
// therefore refuses the window rather than answering from it.
//
// Cost: a column with no validity bitmap is skipped entirely (that is every
// column bolt's parquet reader decodes with null_count == 0, i.e. all of TPC-H
// and ClickBench), and a dense window over a column that HAS one is scanned 64
// rows per word.
inline bool window_has_null_key(const BoltColumn* keys, uint32_t n_keys,
                                const uint32_t* sel,
                                int64_t start, int64_t count) noexcept {
    assert(keys != nullptr);
    assert(count >= 0);
    for (uint32_t k = 0; k < n_keys; ++k) {
        const BoltColumn& c = keys[k];
        if (c.validity == nullptr) continue;
        // W31-L5z: a NULL is no longer refused for the types whose cell.b is
        // free -- `read_key_cell16` gives them an exact identity. Only the
        // types with no free slot remain refused here (Decimal128 and Utf8 use
        // both halves; Decimal64's b is its sign extension), which is why this
        // scan now asks the TYPE first.
        if (gb_key_type_can_tag_null(c.type)) continue;
        if (sel != nullptr) {
            for (int64_t i = 0; i < count; ++i) {
                if (!cell_valid(c, static_cast<int64_t>(sel[start + i])))
                    return true;
            }
            continue;
        }
        // Dense: walk the bitmap a byte at a time, masking the partial ends.
        const int64_t first = c.validity_offset + start;
        const int64_t last  = first + count;              // exclusive
        for (int64_t b = first >> 3; b <= ((last - 1) >> 3) && count > 0; ++b) {
            const int64_t lo = (b << 3) > first ? (b << 3) : first;
            const int64_t hi = ((b + 1) << 3) < last ? ((b + 1) << 3) : last;
            if (hi <= lo) continue;
            const uint32_t want =
                (0xFFu >> (8 - (hi - lo))) << (lo - (b << 3));
            if ((static_cast<uint32_t>(c.validity[b]) & want) != want)
                return true;
        }
    }
    return false;
}

// Decide output BoltType for one agg given its input type.
BOLT_FORCE_INLINE BoltType out_type(AggKind k, BoltType in) noexcept {
    if (k == AggKind::CountStar || k == AggKind::Count) return BoltType::Int64;
    if (k == AggKind::Product || k == AggKind::SumComp || k == AggKind::AvgComp) return BoltType::Float64;
    if (k == AggKind::BitAnd || k == AggKind::BitOr || k == AggKind::BitXor) return BoltType::Int64;
    if (k == AggKind::TrySum || k == AggKind::TryAvg)
        return (k == AggKind::TryAvg || gb_agg_cell_is_d128(in)) ? BoltType::Decimal128 : BoltType::Int64;
    if (k == AggKind::Avg) {
        // W-DEC: Avg(Decimal64) accumulates in the widened d128 cell and
        // finalizes through the SAME d128 rescale(+4)/div path, so the
        // result is Decimal128 — bit-identical to the pre-Decimal64 output.
        return (in == BoltType::Decimal128 || in == BoltType::Decimal64)
                   ? BoltType::Decimal128 : BoltType::Float64;
    }
    // Float SUM/MIN/MAX stay double (f32 is promoted to double — SUM(real)
    // and AVG(real) widen to double, matching DuckDB/Polars semantics).
    if (is_float_type(in)) return BoltType::Float64;
    // SUM(UInt64) leaves the 64-bit range on two rows; MIN/MAX never do.
    if (in == BoltType::UInt64) {
        return (k == AggKind::Sum) ? BoltType::Decimal128 : BoltType::UInt64;
    }
    // W-DEC: SUM(Decimal64) can exceed the int64 mantissa with no plan-time
    // proof at this layer — the accumulator is the widened d128 cell and
    // the output WIDENS to Decimal128 (exact, no overflow ever). MIN/MAX
    // never grow: they keep Decimal64.
    if (in == BoltType::Decimal64) {
        return (k == AggKind::Sum) ? BoltType::Decimal128 : BoltType::Decimal64;
    }
    // SUM / MIN / MAX: preserve input type for Decimal128/Utf8/Date32; SUM/MIN/MAX
    // of narrow ints emit Int64.
    if (in == BoltType::Decimal128 || ::bolt::gb_detail::gb_bytes(in) || in == BoltType::Date32) {
        return in;
    }
    return BoltType::Int64;
}

}  // namespace gb_detail

// ---------------------------------------------------------------------------
// K-AGG-A.3 - cross-morsel partial-merge API.
//
// Caller arena-allocates a `GroupbyTypedState`, calls `_begin` once, then
// `_ingest` per input morsel (honoring `sel` / `sel_len`), then `_finalize`
// once to emit. The legacy one-shot `groupby_agg_multi_key_typed` is kept
// intact below for backwards compat; both surfaces share the gb_detail::
// helpers above so any kernel fix propagates to both.
//
// State POD invariants:
//   - Trivially-copyable. All pointers borrow from a caller-supplied Arena.
//   - `begin` is the only function that allocates scratch; `ingest` is
//     hot-path allocation-free; `finalize` allocates output columns.
//   - `key_types` / `agg_in_types` are captured at begin() time from
//     caller-supplied descriptors so per-morsel `_ingest` calls work
//     against stable types (no first-morsel type capture inside ingest).
//   - Hard cap = SwissTable capacity. Inserts past cap cause _ingest to
//     flag `state->oom = true`; caller checks after _ingest.
// ---------------------------------------------------------------------------
struct GroupbyTypedState {
    // MaxBy / MinBy with kGbPickFirstOfTies: the position of ingested row 0 in the caller's input order. A tie keeps
    // the smaller position, so the answer does not depend on which partial holds a row or the order they merge in.
    uint64_t        pick_pos_base;
    SwissTable*     table;
    GbCell16*       keys_flat;          // [cap * n_keys]
    GbCell16*       accums;             // [n_aggs * cap]
    int64_t*        counts;             // [n_aggs * cap] - AVG denominators
    int32_t*        gid_scratch;        // K-AGG-C: [kGbIngestWindow] pass-1 gids
    // Set by a caller that folds more per group than the kernel has cells for: the next _ingest writes the group of its
    // i-th row to row_gids[i]. A gid is stable for the life of the state. nullptr = not wanted.
    int32_t*        row_gids;
    // K-AGG-C: bank-split accumulator scratch for low-cardinality windows
    // (entry_count <= kGbBankGroups). Rows cycle 4 banks so consecutive
    // same-group rows never serialize on the same accumulator; banks merge
    // into accums/counts once per window. Optional: null => plain loops.
    GbCell16*       bank_acc;           // [kGbBankCount * kGbBankGroups]
    int64_t*        bank_cnt;           // [(kGbBankCount + 1) * kGbBankGroups];
                                        // the last slice is the window's
                                        // per-group row count
    // K-AGG-C: direct-mapped (hash -> gid) cache. Low-cardinality GROUP
    // BYs (TPC-H Q1's 4-6 groups) hit ~100% after warm-up and skip the
    // SwissTable probe; verification against keys_flat keeps it exact.
    uint64_t        gid_cache_h[64];
    int32_t         gid_cache_g[64];
    DistinctCell*   distinct_cells;     // optional [n_distinct * cap]
    DistinctCell16* distinct_cells16;   // optional [n_distinct16 * cap]
    uint16_t        distinct_idx[kGbMaxAggs];     // 0xFFFF = "not 8B-distinct"
    uint16_t        distinct16_idx[kGbMaxAggs];   // 0xFFFF = "not Utf8-distinct"

    AggSpec         specs[kGbMaxAggs];
    BoltType        key_types[kGbMaxKeys];
    uint8_t         key_scales[kGbMaxKeys];
    BoltType        agg_in_types[kGbMaxAggs];
    uint8_t         agg_in_scales[kGbMaxAggs];

    // Card S: per-Utf8-key spilled-byte buffer. A spilled (>12-char) group key
    // lives in the input column's overflow buffer, which is freed after the
    // morsel; the stored representative key must own its bytes. On new-group
    // insert we deep-copy spilled key bytes here and re-point the stored cell's
    // offset; hash/equal resolve spilled keys by these bytes; finalize hands
    // this base to the output column. nullptr for inline-only / non-Utf8 keys.
    char*           key_str_buf[kGbMaxKeys];
    size_t          key_str_used[kGbMaxKeys];
    size_t          key_str_cap[kGbMaxKeys];

    // G2FEAT-283: per-agg spilled-byte buffer for Utf8 MIN/MAX AGGREGATE
    // VALUES (distinct from key_str_buf above, which is only for GROUP BY
    // keys). A spilled (>12-char) MIN/MAX winner's tail bytes live in the
    // PRODUCING morsel's overflow buffer, which is freed once the morsel is
    // released — retaining a StringView that points there past this ingest
    // call is a dangling-pointer bug (the crash this buffer fixes: a
    // formerly-nullptr spilled base dereferenced as `nullptr + ref.offset`).
    // On a new win we deep-copy the candidate's spilled tail here (Card S,
    // mirrors key_str_buf) and re-point the accumulator cell's offset;
    // finalize hands this base to the output column. nullptr for non-Utf8
    // aggs / aggs whose winner has always been inline (<=12 bytes).
    char*           agg_str_buf[kGbMaxAggs];
    size_t          agg_str_used[kGbMaxAggs];
    size_t          agg_str_cap[kGbMaxAggs];

    Arena*          arena;
    uint32_t        cap;                // SwissTable capacity (== keys_flat / accums stride)
    uint32_t        entry_count;
    uint32_t        n_rows_in;          // cumulative across all _ingest calls
    // W-P geometric growth bound: max capacity gb_grow may reach (0 or
    // <= cap disables growth — exact legacy fail-fast-at-cap behavior;
    // chukonu's partition-driver worker clamps rely on that). When
    // enabled, a full table quadruples + rehashes at ingest-window /
    // merge-insert boundaries, so a junk cardinality estimate is only a
    // bad STARTING size, never an oom or a 4M-entry init for 7 groups.
    uint32_t        grow_cap;
    // W-P dense gid index (perfect-hash fast path): for a SINGLE int-like
    // group key with caller-certified [min, min+range) bounds,
    // dense_gid[key - dense_min] maps key -> gid, replacing the gid-cache
    // + SwissTable probe + key compare with ONE array load (the 200k-group
    // TPC-H Q17 aggregate is cache-miss bound in exactly that probe).
    // nullptr = disabled. CONSISTENCY: a dense MISS falls through to the
    // full hash find-or-insert and PUBLISHES the resulting gid, so paths
    // that insert without publishing (per-row fallback windows) can never
    // create duplicate groups — under-coverage only costs first-touch
    // misses. The SwissTable stays authoritative (inserts always go there
    // too: merge rehash + growth depend on it).
    int32_t*        dense_gid;          // [dense_range], -1 = empty
    int64_t         dense_min;
    uint32_t        dense_range;
    uint16_t        n_distinct;
    uint16_t        n_distinct16;
    uint8_t         n_keys;
    uint8_t         n_aggs;
    bool            oom;                // set true if any _ingest hit cap
    // A decimal Sum/Avg partial left the signed 128-bit word: some group's
    // total is past 38 digits, though no row can say which. Merges carry it.
    bool            dec_sum_wrapped;
    // Bound on any decimal Sum/Avg accumulator's magnitude, in units of 2^63
    // (gb_d128_window_units); kGbDecBoundSaturated once it may reach 2^125.
    uint64_t        dec_bound_units;
    bool            any_distinct;
    // W-P / G2FEAT-362: set true iff a group MAY have been inserted while
    // dense is enabled WITHOUT publishing its slot into dense_gid — an
    // out-of-range key (corrupt stats) or a Fallback-shape window (nullable
    // key). When false, dense_gid[key - dense_min] resolves EVERY group, so
    // the range-sliced dense merge is sound; when true, that merge would drop
    // the unpublished group and callers must use the hash/serial fold.
    bool            dense_overflow;
    // G2COV-30: set true if any ingested row carried a NULL in a GROUP BY key.
    // Key cells are read through gb_detail::read_cell16 / hash_keys /
    // keys_equal, none of which can see validity, and a null slot's payload
    // bytes are UNDEFINED — so folding one would group by garbage. The kernel
    // stops ingesting and refuses to finalize; the caller decides what to
    // report. See `gb_window_has_null_key`.
    bool            null_key;
};

// G2FEAT-13: caller-owned scratch shared across MANY GroupbyTypedStates
// (radix bucket sub-tables). Per-state _begin allocates a private
// kGbIngestWindow gid scratch (256 KiB) plus bank accumulators; with P=64
// bucket sub-tables that is ~24 MiB of duplicated scratch — sub-tables on
// ONE worker are ingested strictly serially, so one scratch suffices.
// CONTRACT: two states sharing a GbSharedScratch must never be in _ingest
// concurrently (the gid scratch is a per-window temp; nothing persists
// across ingest calls). Bank accumulators are DISABLED for shared-scratch
// states (banks pay off for one big table, not P small ones); the plain
// gid-driven pass-2 loops remain correct.
struct GbSharedScratch {
    int32_t* gid_scratch;   // [kGbIngestWindow], caller-allocated
};

// Initialise state and allocate all scratch tables in `arena`. `key_descs`
// and `payload_descs` are *type-only* descriptors - only `.type` and
// `.decimal_scale` are consulted (`.data` may be nullptr).
//
// `expected_groups_hint`: 0 -> kernel uses a 1024-default cap; >0 ->
// tight-size SwissTable to the smallest power-of-two >= hint. Hard cap
// is kGbEntryCap (16M).
//
// `shared`: nullptr -> private gid scratch + banks (the historical
// behaviour, what groupby_agg_multi_key_typed_begin forwards); non-null ->
// gid scratch borrowed from `shared`, banks disabled (see GbSharedScratch).
inline bool gb_begin_with_scratch(
        GroupbyTypedState*     state,
        Arena*                 arena,
        const BoltColumn*      key_descs,
        uint8_t                n_keys,
        const BoltColumn*      payload_descs,
        uint8_t                n_payload,
        const AggSpec*         specs,
        uint8_t                n_aggs,
        uint64_t               expected_groups_hint,
        uint64_t               grow_cap,
        const GbSharedScratch* shared) noexcept {
    assert(state != nullptr);
    assert(arena != nullptr);
    assert(n_keys >= 1 && n_keys <= kGbMaxKeys);
    assert(n_aggs >= 1 && n_aggs <= kGbMaxAggs);
    if (n_keys == 0 || n_keys > kGbMaxKeys) return false;
    if (n_aggs == 0 || n_aggs > kGbMaxAggs) return false;

    std::memset(state, 0, sizeof(*state));
    for (uint16_t i = 0; i < kGbMaxAggs; ++i) {
        state->distinct_idx[i]   = 0xFFFFu;
        state->distinct16_idx[i] = 0xFFFFu;
    }
    for (uint8_t k = 0; k < n_keys; ++k) {
        if (!gb_detail::gb_layout_ok(key_descs[k])) return false;
        state->key_types[k]  = key_descs[k].type;
        state->key_scales[k] = key_descs[k].decimal_scale;
    }
    for (uint8_t j = 0; j < n_aggs; ++j) {
        state->specs[j] = specs[j];
        if (specs[j].kind == AggKind::CountStar) {
            state->agg_in_types[j]  = BoltType::Int64;
            state->agg_in_scales[j] = 0;
            continue;
        }
        if (specs[j].in_col >= n_payload || payload_descs == nullptr) return false;
        const BoltColumn& in = payload_descs[specs[j].in_col];
        if (!gb_detail::gb_layout_ok(in) || !gb_detail::gb_fold_ok(specs[j].kind, in.type)) return false;
        state->agg_in_types[j]  = payload_descs[specs[j].in_col].type;
        state->agg_in_scales[j] = payload_descs[specs[j].in_col].decimal_scale;
    }
    uint16_t n_distinct = 0;
    uint16_t n_distinct16 = 0;
    for (uint8_t j = 0; j < n_aggs; ++j) {
        if (specs[j].distinct == 0) continue;
        state->any_distinct = true;
        if (gb_detail::distinct_is_16(state->agg_in_types[j]))
            state->distinct16_idx[j] = n_distinct16++;
        else
            state->distinct_idx[j] = n_distinct++;
    }
    state->n_distinct   = n_distinct;
    state->n_distinct16 = n_distinct16;

    const bool tight = (expected_groups_hint > 0);
    const uint64_t raw = tight ? expected_groups_hint : 1024ULL;
    auto* ht = static_cast<SwissTable*>(
        arena->allocate(sizeof(SwissTable), alignof(SwissTable)));
    if (ht == nullptr) return false;
    if (!SwissTable::create_with(ht, raw, arena, tight)) return false;
    const uint32_t cap = ht->capacity;
    assert(cap <= kGbEntryCap);

    GbCell16* keys_flat = arena->allocate_array<GbCell16>(
        static_cast<size_t>(cap) * n_keys);
    GbCell16* accums    = arena->allocate_array<GbCell16>(
        static_cast<size_t>(cap) * n_aggs);
    int64_t*  counts    = arena->allocate_array<int64_t>(
        static_cast<size_t>(cap) * n_aggs);
    // K-AGG-C: per-window gid scratch — the ONLY required two-pass
    // allocation, done once here so _ingest stays allocation-free.
    // G2FEAT-13: a shared scratch (radix bucket sub-tables) borrows the
    // caller's buffer instead — same size, same per-window-temp semantics.
    int32_t*  gid_scratch  = (shared != nullptr)
        ? shared->gid_scratch
        : arena->allocate_array<int32_t>(kGbIngestWindow);
    if (keys_flat == nullptr || accums == nullptr || counts == nullptr ||
        gid_scratch == nullptr) return false;
    // Bank scratch is optional: null banks just disable the banked pass-2
    // loops (plain gid-driven loops remain correct). Shared-scratch states
    // skip banks entirely (G2FEAT-13; see GbSharedScratch).
    GbCell16* bank_acc = nullptr;
    int64_t*  bank_cnt = nullptr;
    if (shared == nullptr) {
        bank_acc = arena->allocate_array<GbCell16>(
            static_cast<size_t>(kGbBankCount) * kGbBankGroups);
        bank_cnt = arena->allocate_array<int64_t>(
            static_cast<size_t>(kGbBankCount + 1u) * kGbBankGroups);
        if (bank_acc == nullptr || bank_cnt == nullptr) {
            bank_acc = nullptr;
            bank_cnt = nullptr;
        }
    }
    std::memset(counts, 0, sizeof(int64_t) * static_cast<size_t>(cap) * n_aggs);

    DistinctCell*   distinct_cells   = nullptr;
    DistinctCell16* distinct_cells16 = nullptr;
    if (n_distinct > 0) {
        distinct_cells = arena->allocate_array<DistinctCell>(
            static_cast<size_t>(n_distinct) * cap);
        if (distinct_cells == nullptr) return false;
        std::memset(distinct_cells, 0,
                    sizeof(DistinctCell) * static_cast<size_t>(n_distinct) * cap);
    }
    if (n_distinct16 > 0) {
        distinct_cells16 = arena->allocate_array<DistinctCell16>(
            static_cast<size_t>(n_distinct16) * cap);
        if (distinct_cells16 == nullptr) return false;
        std::memset(distinct_cells16, 0,
                    sizeof(DistinctCell16) * static_cast<size_t>(n_distinct16) * cap);
    }

    state->arena            = arena;
    state->table            = ht;
    state->keys_flat        = keys_flat;
    state->accums           = accums;
    state->counts           = counts;
    state->gid_scratch      = gid_scratch;
    state->bank_acc         = bank_acc;
    state->bank_cnt         = bank_cnt;
    state->distinct_cells   = distinct_cells;
    state->distinct_cells16 = distinct_cells16;
    state->cap              = cap;
    state->n_keys           = n_keys;
    state->n_aggs           = n_aggs;
    state->entry_count      = 0;
    state->n_rows_in        = 0;
    state->grow_cap         = (grow_cap > kGbEntryCap)
        ? kGbEntryCap : static_cast<uint32_t>(grow_cap);
    state->oom              = false;
    state->dec_sum_wrapped  = false;
    state->dec_bound_units  = 0;
    state->null_key         = false;              // G2COV-30
    for (uint8_t k = 0; k < n_keys; ++k) {        // Card S: spilled-key buffers
        state->key_str_buf[k]  = nullptr;
        state->key_str_used[k] = 0;
        state->key_str_cap[k]  = 0;
    }
    for (uint8_t j = 0; j < n_aggs; ++j) {   // G2FEAT-283: spilled-agg-value bufs
        state->agg_str_buf[j]  = nullptr;
        state->agg_str_used[j] = 0;
        state->agg_str_cap[j]  = 0;
    }
    return true;
}

// The historical entry point: private gid scratch + banks. Behaviour is
// byte-for-byte the pre-G2FEAT-13 _begin (the shared-scratch branch is
// dead when `shared == nullptr`).
inline bool groupby_agg_multi_key_typed_begin(
        GroupbyTypedState* state,
        Arena*             arena,
        const BoltColumn*  key_descs,
        uint8_t            n_keys,
        const BoltColumn*  payload_descs,
        uint8_t            n_payload,
        const AggSpec*     specs,
        uint8_t            n_aggs,
        uint64_t           expected_groups_hint,
        uint64_t           grow_cap = 0) noexcept {
    assert(state != nullptr);
    assert(arena != nullptr);
    return gb_begin_with_scratch(state, arena, key_descs, n_keys,
                                 payload_descs, n_payload, specs, n_aggs,
                                 expected_groups_hint, grow_cap,
                                 /*shared=*/nullptr);
}

// G2FEAT-13: shared-scratch variant for radix bucket sub-tables — gid
// scratch borrowed from `shared`, banks disabled. See GbSharedScratch for
// the serial-ingest contract.
inline bool groupby_agg_multi_key_typed_begin_shared(
        GroupbyTypedState*     state,
        Arena*                 arena,
        const BoltColumn*      key_descs,
        uint8_t                n_keys,
        const BoltColumn*      payload_descs,
        uint8_t                n_payload,
        const AggSpec*         specs,
        uint8_t                n_aggs,
        uint64_t               expected_groups_hint,
        uint64_t               grow_cap,
        const GbSharedScratch* shared) noexcept {
    assert(shared != nullptr);
    assert(shared->gid_scratch != nullptr);
    if (shared == nullptr || shared->gid_scratch == nullptr) return false;
    return gb_begin_with_scratch(state, arena, key_descs, n_keys,
                                 payload_descs, n_payload, specs, n_aggs,
                                 expected_groups_hint, grow_cap, shared);
}

// W-P: enable the dense gid index AFTER begin and BEFORE the first
// ingest (see the state-field note). Single int-like key only; `range`
// = key_max - key_min + 1, certified by the caller from load-time
// column stats. Index cost = 4 bytes/slot; the ceiling bounds it at
// 64 MiB. Returns false (dense stays off, hash path unchanged) on any
// ineligible shape.
inline bool groupby_typed_enable_dense(GroupbyTypedState* state,
                                       int64_t key_min,
                                       uint64_t range) noexcept {
    assert(state != nullptr);
    assert(state->entry_count == 0 && "enable dense before the first ingest");
    if (state == nullptr || state->arena == nullptr) return false;
    if (state->n_keys != 1 || range == 0) return false;
    if (range > (1ull << 24)) return false;        // 64 MiB index ceiling
    const BoltType kt = state->key_types[0];
    if (kt != BoltType::Int64 && kt != BoltType::Int32 &&
        kt != BoltType::Date32) return false;
    auto* idx =
        state->arena->allocate_array<int32_t>(static_cast<size_t>(range));
    if (idx == nullptr) return false;
    std::memset(idx, 0xFF, sizeof(int32_t) * static_cast<size_t>(range));
    state->dense_gid      = idx;
    state->dense_min      = key_min;
    state->dense_range    = static_cast<uint32_t>(range);
    state->dense_overflow = false;   // no un-published group inserted yet
    return true;
}

// Card S: append `len` spilled key bytes to key column k's deep-copy buffer,
// growing geometrically in the arena (one realloc-and-copy per doubling; the
// arena reclaims the old buffer at reset). Writes the byte offset to *out_off.
// Returns false on OOM / 32-bit-offset overflow. Tiger Style: bounded, asserts.
BOLT_FORCE_INLINE bool gb_key_str_append(GroupbyTypedState* state, uint32_t k,
                                         const char* bytes, uint32_t len,
                                         uint32_t* out_off) noexcept {
    assert(state != nullptr && out_off != nullptr);
    assert(bytes != nullptr || len == 0);
    if (state->key_str_used[k] + len > state->key_str_cap[k]) {
        size_t newcap = (state->key_str_cap[k] != 0) ? state->key_str_cap[k] * 2u
                                                      : size_t{4096};
        while (newcap < state->key_str_used[k] + len) newcap *= 2u;
        char* nb = static_cast<char*>(state->arena->allocate(newcap, 16));
        if (nb == nullptr) return false;
        if (state->key_str_used[k] > 0) {
            std::memcpy(nb, state->key_str_buf[k], state->key_str_used[k]);
        }
        state->key_str_buf[k] = nb;
        state->key_str_cap[k] = newcap;
    }
    if (state->key_str_used[k] > 0xFFFFFFFFull) return false;
    *out_off = static_cast<uint32_t>(state->key_str_used[k]);
    std::memcpy(state->key_str_buf[k] + state->key_str_used[k], bytes, len);
    state->key_str_used[k] += len;
    return true;
}

// G2FEAT-283: append `len` spilled AGGREGATE-VALUE bytes to agg column j's
// deep-copy buffer, growing geometrically in the arena. Byte-for-byte the
// same shape as gb_key_str_append above (Card S), just keyed by agg index
// instead of key index — MIN/MAX(Utf8) needs the identical own-your-bytes
// treatment a GROUP BY key already gets. Tiger Style: bounded, asserts.
BOLT_FORCE_INLINE bool gb_agg_str_append(GroupbyTypedState* state, uint32_t j,
                                         const char* bytes, uint32_t len,
                                         uint32_t* out_off) noexcept {
    assert(state != nullptr && out_off != nullptr);
    assert(bytes != nullptr || len == 0);
    if (state->agg_str_used[j] + len > state->agg_str_cap[j]) {
        size_t newcap = (state->agg_str_cap[j] != 0) ? state->agg_str_cap[j] * 2u
                                                      : size_t{4096};
        while (newcap < state->agg_str_used[j] + len) newcap *= 2u;
        char* nb = static_cast<char*>(state->arena->allocate(newcap, 16));
        if (nb == nullptr) return false;
        if (state->agg_str_used[j] > 0) {
            std::memcpy(nb, state->agg_str_buf[j], state->agg_str_used[j]);
        }
        state->agg_str_buf[j] = nb;
        state->agg_str_cap[j] = newcap;
    }
    if (state->agg_str_used[j] > 0xFFFFFFFFull) return false;
    *out_off = static_cast<uint32_t>(state->agg_str_used[j]);
    std::memcpy(state->agg_str_buf[j] + state->agg_str_used[j], bytes, len);
    state->agg_str_used[j] += len;
    return true;
}

// G2FEAT-283: MIN/MAX over ONE Utf8 accumulator cell, resolving both operands'
// spilled (>12-byte) tails through their OWN base — never nullptr. `slot` is
// this state's own accumulator cell; its spilled tail (if any) already lives
// in `state->agg_str_buf[j]` from a prior win, so it never dangles. `v` is the
// candidate row's raw StringView bytes; `cand_base` resolves ITS spilled tail
// (the producing morsel's / source partial's overflow buffer — valid only for
// this call). If the candidate wins AND is spilled, its tail is deep-copied
// into `state->agg_str_buf[j]` before being retained (Card S — mirrors the
// GROUP BY key treatment in gb_ingest_fallback/gb_merge_insert_group), so the
// retained winner survives past the source's lifetime. Returns false (and
// sets `state->oom`) only on arena exhaustion; a no-op / cur-retained compare
// always succeeds.
//
// G2CHK-944: `first` = the group has no value yet, so the candidate is taken
// outright. The MIN identity (12 x 0xFF) is not a byte maximum -- a longer
// 0xFF run, any Binary value, sorts above it -- so it must never be compared.
inline bool gb_agg_utf8_minmax(GroupbyTypedState* state, uint32_t j,
                               AggKind k, GbCell16* slot, GbCell16 v,
                               bool valid, const char* cand_base,
                               bool first) noexcept {
    assert(state != nullptr && slot != nullptr);
    assert(k == AggKind::Min || k == AggKind::Max);
    if (!valid) return true;   // Min/Max ignore NULLs, same as gb_detail::apply
    StringView cur, cand;
    std::memcpy(&cur,  slot, sizeof(cur));
    std::memcpy(&cand, &v,   sizeof(cand));
    const char* cur_base = (!first && cur.length > 12u) ? state->agg_str_buf[j] : nullptr;
    assert(first || cur.length <= 12u || cur_base != nullptr);
    if (!first &&
        !sv_bytelex_replaces(k == AggKind::Min, cur, cur_base, cand, cand_base)) return true;
    if (cand.length <= 12u) {
        std::memcpy(slot, &cand, sizeof(cand));
        return true;
    }
    const char* bytes = kernels::utf8::sv_bytes(cand, cand_base);
    uint32_t off = 0;
    if (!gb_agg_str_append(state, j, bytes, cand.length, &off)) {
        state->oom = true;
        return false;
    }
    StringView owned = cand;
    owned.ref.buf_idx = 0;
    owned.ref.offset  = off;
    std::memcpy(slot, &owned, sizeof(owned));
    return true;
}

// K-AGG-C: the two-pass specialised ingest (pass-1 gid materialisation +
// pass-2 columnar accumulate). Kept in an .inc so this header stays
// navigable; included only here.
// Spark first / last / max_by / min_by cells, folded per row in input order.
#include "bolt/join/bolt_groupby_pick.inc"
// Spark product / try_sum / try_avg cells (overflow-to-NULL sums).
#include "bolt/join/bolt_groupby_fold.inc"

#include "bolt/join/bolt_groupby_twopass.inc"

// K-AGG-C fallback: the original per-row ingest loop, VERBATIM in
// behaviour, operating on the window [start, start+count) of the
// iteration space (dense rows when sel == nullptr, else sel positions).
// This stays the path for spilled Utf8 keys, DISTINCT aggregates,
// >2 keys, and exotic key types/formats. The one addition is
// canonicalise-at-insert for inline Utf8 stored cells (padding bytes
// zeroed) so the specialised path's raw-u128 equality agrees with this
// path's content equality across windows.
inline void gb_ingest_fallback(
        GroupbyTypedState* state,
        const BoltColumn*  keys,
        const BoltColumn*  payload,
        const uint32_t*    sel,
        int64_t            start,
        int64_t            count) noexcept {
    assert(state != nullptr);
    assert(count >= 0);
    const uint32_t n_keys = state->n_keys;
    const uint32_t n_aggs = state->n_aggs;
    const uint32_t cap    = state->cap;
    for (int64_t i = 0; i < count; ++i) {
        const int64_t r = (sel != nullptr)
            ? static_cast<int64_t>(sel[start + i]) : (start + i);
        uint64_t h = gb_detail::hash_keys(keys, n_keys, r);
        const int32_t found = gb_table_find(state->table, h,
            [&](uint32_t g) {
                return gb_detail::keys_equal(keys, n_keys, r, state->keys_flat,
                                             g, state->key_str_buf);
            }, &h);
        if (found == -2) { state->oom = true; return; }
        uint32_t slot;
        if (found >= 0) {
            slot = static_cast<uint32_t>(found);
        } else {
            if (state->entry_count >= cap) { state->oom = true; return; }
            slot = state->entry_count++;
            if (!state->table->insert(h, slot)) { state->oom = true; return; }
            GbCell16* krow = state->keys_flat + static_cast<size_t>(slot) * n_keys;
            for (uint32_t k = 0; k < n_keys; ++k) {
                krow[k] = gb_detail::read_key_cell16(keys[k], r);
                // Card S: deep-copy a spilled (>12-char) Utf8 key so the stored
                // group representative owns its bytes — the input overflow
                // buffer is freed after this morsel. hash/equal + finalize then
                // resolve via the groupby's own per-key buffer.
                if (::bolt::gb_detail::gb_bytes(keys[k].type)) {
                    StringView* sv = reinterpret_cast<StringView*>(&krow[k]);
                    if (gb_detail::gb_sv_is_null_key(*sv)) {
                        // stored as the fixed null identity; nothing to own
                    } else if (sv->length > 12u) {
                        const char* sb = kernels::utf8::sv_bytes(*sv,
                            static_cast<const char*>(keys[k].str_overflow_base));
                        uint32_t off = 0;
                        if (!gb_key_str_append(state, k, sb, sv->length, &off)) {
                            state->oom = true;
                            return;
                        }
                        sv->ref.buf_idx = 0;
                        sv->ref.offset  = off;
                    } else {
                        // K-AGG-C: canonicalise inline padding (see above).
                        gb_twopass::gb_sv_canon_inline(&krow[k]);
                    }
                }
            }
            for (uint32_t j = 0; j < n_aggs; ++j) {
                const size_t off = static_cast<size_t>(j) * cap + slot;
                state->accums[off] =
                    gb_detail::agg_identity(state->specs[j].kind,
                                            state->agg_in_types[j]);
                state->counts[off] = 0;
            }
        }
        if (state->row_gids != nullptr) state->row_gids[start + i] = static_cast<int32_t>(slot);
        for (uint32_t j = 0; j < n_aggs; ++j) {
            const AggKind kj = state->specs[j].kind;
            if (kj == AggKind::ByOrd) continue;   // written by its MaxBy / MinBy
            if (gb_kind_is_pick(kj)) {
                if (!gb_pick_row(state, j, slot, payload, r)) return;
                continue;
            }
            if (gb_kind_is_fold(kj)) {
                gb_fold_row(state, j, slot, payload, r);
                continue;
            }
            GbCell16 v{0, 0};
            bool valid = true;
            const BoltColumn* pc_ptr = nullptr;
            if (state->specs[j].kind != AggKind::CountStar) {
                pc_ptr = &payload[state->specs[j].in_col];
                v     = gb_detail::read_cell16(*pc_ptr, r);
                valid = gb_detail::cell_valid(*pc_ptr, r);
            }
            if (valid && state->specs[j].distinct != 0) {
                const uint16_t i16 = state->distinct16_idx[j];
                if (i16 != 0xFFFFu) {
                    const size_t doff = static_cast<size_t>(i16) * cap + slot;
                    const int ins = gb_detail::distinct16_insert(
                        &state->distinct_cells16[doff], *pc_ptr, v,
                        state->arena);
                    if (ins < 0) { state->oom = true; return; }
                    if (ins == 0) continue;
                } else {
                    const uint16_t i8 = state->distinct_idx[j];
                    assert(i8 != 0xFFFFu);
                    const size_t doff = static_cast<size_t>(i8) * cap + slot;
                    const int ins = state->distinct_cells[doff].insert_exact(
                        gb_detail::canon_key_cell(v, pc_ptr->type).a,
                        state->arena);
                    if (ins < 0) { state->oom = true; return; }
                    if (ins == 0) continue;
                }
            }
            const size_t off = static_cast<size_t>(j) * cap + slot;
            // G2FEAT-283: MIN/MAX(Utf8) cannot go through the generic
            // gb_detail::apply — it hard-codes nullptr spilled-string bases,
            // which segfaults the moment a real (>12-byte) string is compared.
            // Resolve + deep-copy-on-win via the dedicated helper instead.
            if (::bolt::gb_detail::gb_bytes(state->agg_in_types[j]) &&
                (state->specs[j].kind == AggKind::Min ||
                 state->specs[j].kind == AggKind::Max)) {
                const char* cand_base = (pc_ptr != nullptr)
                    ? static_cast<const char*>(pc_ptr->str_overflow_base)
                    : nullptr;
                if (!gb_agg_utf8_minmax(state, j, state->specs[j].kind,
                                        &state->accums[off], v, valid,
                                        cand_base, state->counts[off] == 0)) {
                    return;   // state->oom already set
                }
            } else {
                gb_detail::apply(state->specs[j].kind, state->agg_in_types[j],
                                 &state->accums[off], v, valid,
                                 &state->dec_sum_wrapped);
            }
            state->counts[off] += (valid ? 1 : 0);
        }
    }
}

// Ingest one morsel. `keys` / `payload` are the live column pointers for
// THIS morsel - types must match descriptors passed to `_begin`. When
// `sel != nullptr` the morsel is sparse and the kernel iterates over
// `sel[0..sel_len]` — even when sel_len == 0 (a filter that matched
// nothing in THIS morsel; the old `&& sel_len > 0` misread that as dense
// and aggregated unfiltered rows — fuzz_vs_duckdb --tpch seed 3).
//
// K-AGG-C: rows are processed in <=kGbIngestWindow windows; each window
// classifies its key shape ONCE and runs the two-pass specialised path
// (gid materialisation + per-(kind,type) columnar accumulate) or the
// verbatim per-row fallback. Hot-path allocation-free. Sets
// `state->oom = true` if the SwissTable hits cap; caller checks.
// Hash one STORED key row of `s` — byte-exact with gb_detail::hash_keys over
// the same content (stored cells ARE read_cell16 results; inline Utf8 cells
// are canonicalised at insert, and content hashing reads only length bytes).
// Used by gb_grow's rehash and the partial-merge section below.
inline uint64_t gb_merge_hash_stored(const GroupbyTypedState* s,
                                     uint32_t gid) noexcept {
    assert(s != nullptr);
    assert(gid < s->entry_count);
    const uint32_t n_keys = s->n_keys;
    const GbCell16* row = s->keys_flat + static_cast<size_t>(gid) * n_keys;
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (uint32_t k = 0; k < n_keys; ++k) {
        if (::bolt::gb_detail::gb_bytes(s->key_types[k])) {
            StringView sv;
            std::memcpy(&sv, &row[k], 16);
            h = swiss_mix_wyhash3(
                h ^ gb_detail::hash_utf8_content(sv, s->key_str_buf[k]));
            continue;
        }
        h ^= swiss_mix_wyhash3(static_cast<uint64_t>(row[k].a));
        h  = swiss_mix_wyhash3(h ^ static_cast<uint64_t>(row[k].b));
    }
    return h;
}

// ---------------------------------------------------------------------------
// G2FEAT-13: per-row ROUTE hash — the single source of truth for radix-
// partitioned aggregation. For every row r, gb_route_hash_rows produces
// exactly the hash gb_merge_hash_stored yields for r's group once ingested:
//
//     gb_route_hash_rows(row r) == gb_merge_hash_stored(state, gid_of(r))
//
// This holds because BOTH replicate gb_detail::hash_keys byte-for-byte:
//   * non-Utf8 keys hash the read_cell16 cell halves — and the STORED cell
//     IS read_cell16's result (int widening, Date32, Decimal64 sign-extend,
//     Float32→double promotion all happen inside read_cell16, identically
//     for the live row and the stored representative);
//   * Utf8 keys hash CONTENT bytes (length + bytes) via hash_utf8_content —
//     spilled stored copies (key_str_buf) and inline canonicalised cells
//     (padding zeroed; the hash reads only `length` bytes) hash identically
//     to the source-column view they were packed from.
// A radix bucket selector of `route_hash & (P-1)` therefore agrees with the
// class-merge convention (`gb_merge_hash_stored % n_classes`, pow-2 P), so a
// row always routes to the bucket that owns its group — no duplicate groups
// across buckets. Property-tested in tests/test_bolt_groupby_radix_hash.cpp.
// ---------------------------------------------------------------------------

namespace gb_detail {

// Fold one Utf8 key column into the running route hashes (column-major so
// the type branch is hoisted out of the row loop). Mix chain is byte-exact
// with hash_keys' Utf8 arm: h = mix(h ^ content_hash).
inline void gb_route_fold_utf8(const BoltColumn& key, const uint32_t* sel,
                               int64_t start, int64_t count,
                               uint64_t* out) noexcept {
    assert(key.data != nullptr || count == 0);
    assert(out != nullptr || count == 0);
    const auto* svs  = static_cast<const StringView*>(key.data);
    const char* base = static_cast<const char*>(key.str_overflow_base);
    for (int64_t i = 0; i < count; ++i) {
        const int64_t r = (sel != nullptr)
            ? static_cast<int64_t>(sel[start + i]) : (start + i);
        StringView sv;
        if (key.validity != nullptr && !cell_valid(key, r)) {
            const GbCell16 nc = gb_null_key_cell(BoltType::Utf8);
            std::memcpy(&sv, &nc, 16);
        } else {
            std::memcpy(&sv, &svs[r], 16);
        }
        out[i] = swiss_mix_wyhash3(out[i] ^ hash_utf8_content(sv, base));
    }
}

// Fold one non-Utf8 key column into the running route hashes. Mix chain is
// byte-exact with hash_keys' cell arm: h ^= mix(a); h = mix(h ^ b). The
// read_cell16 switch stays in the loop but is perfectly predicted (the
// column's type is constant across the window).
inline void gb_route_fold_cells(const BoltColumn& key, const uint32_t* sel,
                                int64_t start, int64_t count,
                                uint64_t* out) noexcept {
    assert(key.data != nullptr || count == 0);
    assert(out != nullptr || count == 0);
    for (int64_t i = 0; i < count; ++i) {
        const int64_t r = (sel != nullptr)
            ? static_cast<int64_t>(sel[start + i]) : (start + i);
        const GbCell16 c = read_key_cell16(key, r);
        uint64_t h = out[i];
        h ^= swiss_mix_wyhash3(static_cast<uint64_t>(c.a));
        h  = swiss_mix_wyhash3(h ^ static_cast<uint64_t>(c.b));
        out[i] = h;
    }
}

}  // namespace gb_detail

// Compute the route hash for rows [start, start + count) of the iteration
// space (dense rows when sel == nullptr, else sel positions — the same
// window convention as _ingest). `keys` are the live morsel columns; their
// types MUST match the descriptors passed to _begin (asserted). out[i]
// receives the hash of iterated row i. No allocation; O(count · n_keys).
inline void gb_route_hash_rows(const GroupbyTypedState* st,
                               const BoltColumn*        keys,
                               const uint32_t*          sel,
                               int64_t                  start,
                               int64_t                  count,
                               uint64_t*                out) noexcept {
    assert(st != nullptr);
    assert(keys != nullptr);
    assert(out != nullptr || count == 0);
    assert(count >= 0 && start >= 0);
    const uint32_t n_keys = st->n_keys;
    assert(n_keys >= 1 && n_keys <= kGbMaxKeys);
    for (int64_t i = 0; i < count; ++i) out[i] = 0x9E3779B97F4A7C15ULL;
    for (uint32_t k = 0; k < n_keys; ++k) {
        assert(st->key_types[k] == keys[k].type &&
               "route hash requires the _begin descriptor types");
        if (::bolt::gb_detail::gb_bytes(keys[k].type)) {
            gb_detail::gb_route_fold_utf8(keys[k], sel, start, count, out);
        } else {
            gb_detail::gb_route_fold_cells(keys[k], sel, start, count, out);
        }
    }
}

// W-P geometric growth: quadruple the group table + cap-strided arrays and
// rehash. Opt-in via state->grow_cap (legacy fail-fast-at-cap when 0 / <=
// cap — partition-driver worker clamps depend on it). Gids are PRESERVED
// (entries copy slot-for-slot; only the SwissTable h->gid mapping
// rebuilds), so the direct-mapped gid cache and every outstanding gid stay
// valid. Spilled Utf8 key bytes live in key_str_buf (offset-stable) and
// are NOT touched. Runs only at ingest-window / merge-insert boundaries —
// never mid-window (the two-pass path caches array pointers per window).
inline bool gb_grow(GroupbyTypedState* st) noexcept {
    assert(st != nullptr);
    if (st->grow_cap <= st->cap || st->oom) return false;
    Arena* arena = st->arena;
    if (arena == nullptr) return false;
    uint64_t want = static_cast<uint64_t>(st->cap) * 4u;
    if (want > st->grow_cap) want = st->grow_cap;
    if (want > kGbEntryCap)  want = kGbEntryCap;
    if (want <= st->cap) return false;
    auto* nt = static_cast<SwissTable*>(
        arena->allocate(sizeof(SwissTable), alignof(SwissTable)));
    if (nt == nullptr) return false;
    if (!SwissTable::create_with(nt, want, arena, /*tight=*/true)) return false;
    const uint32_t ncap = nt->capacity;
    assert(ncap > st->cap && ncap <= kGbEntryCap);
    const uint32_t n_keys = st->n_keys;
    const uint32_t n_aggs = st->n_aggs;
    GbCell16* nkeys = arena->allocate_array<GbCell16>(
        static_cast<size_t>(ncap) * n_keys);
    GbCell16* nacc  = arena->allocate_array<GbCell16>(
        static_cast<size_t>(ncap) * n_aggs);
    int64_t*  ncnt  = arena->allocate_array<int64_t>(
        static_cast<size_t>(ncap) * n_aggs);
    if (nkeys == nullptr || nacc == nullptr || ncnt == nullptr) return false;
    std::memset(ncnt, 0, sizeof(int64_t) * static_cast<size_t>(ncap) * n_aggs);
    DistinctCell*   ndc   = nullptr;
    DistinctCell16* ndc16 = nullptr;
    if (st->n_distinct > 0) {
        ndc = arena->allocate_array<DistinctCell>(
            static_cast<size_t>(st->n_distinct) * ncap);
        if (ndc == nullptr) return false;
        std::memset(ndc, 0,
                    sizeof(DistinctCell) * static_cast<size_t>(st->n_distinct) * ncap);
    }
    if (st->n_distinct16 > 0) {
        ndc16 = arena->allocate_array<DistinctCell16>(
            static_cast<size_t>(st->n_distinct16) * ncap);
        if (ndc16 == nullptr) return false;
        std::memset(ndc16, 0,
                    sizeof(DistinctCell16) *
                        static_cast<size_t>(st->n_distinct16) * ncap);
    }
    // Re-stride: keys_flat is gid-major (verbatim block); accums/counts/
    // distinct cells are agg-major with a CAP stride (per-lane copy).
    const uint32_t n = st->entry_count;
    std::memcpy(nkeys, st->keys_flat,
                static_cast<size_t>(n) * n_keys * sizeof(GbCell16));
    for (uint32_t j = 0; j < n_aggs; ++j) {
        std::memcpy(nacc + static_cast<size_t>(j) * ncap,
                    st->accums + static_cast<size_t>(j) * st->cap,
                    static_cast<size_t>(n) * sizeof(GbCell16));
        std::memcpy(ncnt + static_cast<size_t>(j) * ncap,
                    st->counts + static_cast<size_t>(j) * st->cap,
                    static_cast<size_t>(n) * sizeof(int64_t));
    }
    for (uint16_t d = 0; d < st->n_distinct; ++d) {
        std::memcpy(ndc + static_cast<size_t>(d) * ncap,
                    st->distinct_cells + static_cast<size_t>(d) * st->cap,
                    static_cast<size_t>(n) * sizeof(DistinctCell));
    }
    for (uint16_t d = 0; d < st->n_distinct16; ++d) {
        std::memcpy(ndc16 + static_cast<size_t>(d) * ncap,
                    st->distinct_cells16 + static_cast<size_t>(d) * st->cap,
                    static_cast<size_t>(n) * sizeof(DistinctCell16));
    }
    st->table     = nt;
    st->keys_flat = nkeys;
    st->accums    = nacc;
    st->counts    = ncnt;
    if (ndc   != nullptr) st->distinct_cells   = ndc;
    if (ndc16 != nullptr) st->distinct_cells16 = ndc16;
    st->cap       = ncap;
    for (uint32_t g = 0; g < n; ++g) {
        const bool ok = gb_table_insert(nt, gb_merge_hash_stored(st, g), g);
        assert(ok && "grow rehash cannot overflow a strictly larger table");
        if (!ok) { st->oom = true; return false; }
    }
    return true;
}

inline void groupby_agg_multi_key_typed_ingest(
        GroupbyTypedState* state,
        const BoltColumn*  keys,
        const BoltColumn*  payload,
        const uint32_t*    sel,
        uint32_t           sel_len,
        int64_t            n_rows) noexcept {
    assert(state != nullptr);
    assert(state->table != nullptr);
    if (state->oom || state->null_key) return;
    assert(state->n_keys >= 1 && state->n_keys <= kGbMaxKeys);
    assert(state->n_aggs >= 1 && state->n_aggs <= kGbMaxAggs);

    const bool sparse = (sel != nullptr);
    const int64_t total = sparse ? static_cast<int64_t>(sel_len) : n_rows;
    for (int64_t start = 0; start < total;
         start += static_cast<int64_t>(kGbIngestWindow)) {
        int64_t count = total - start;
        if (count > static_cast<int64_t>(kGbIngestWindow)) {
            count = static_cast<int64_t>(kGbIngestWindow);
        }
        // W-P growth: guarantee this window cannot hit cap mid-flight
        // (worst case every row is a new group; the two-pass path caches
        // gid/array pointers per window, so growth must happen HERE, at
        // the boundary). Trigger at 3/4 LOAD, not at cap: Swiss probe
        // chains degrade sharply past ~75-85% occupancy (measured: the
        // at-cap trigger ran Q18's 1.5M-group agg at ~97% load between
        // growths, +40% wall). Legacy tight tables carry 1.5x headroom
        // (~66% max load) — 3/4 keeps growth-mode probe costs comparable.
        // G2COV-30: refuse the window if any group key is NULL in it. Checked
        // BEFORE growth/dispatch so neither sub-path (two-pass gid
        // materialisation or the per-row fallback) can hash a garbage key.
        if (gb_detail::window_has_null_key(keys, state->n_keys,
                                           sparse ? sel : nullptr,
                                           start, count)) {
            state->null_key = true;
            return;
        }
        // grow failure falls through to legacy oom-at-cap in the window.
        while (state->grow_cap > state->cap &&
               static_cast<int64_t>(state->entry_count) + count >
                   static_cast<int64_t>(state->cap / 4u * 3u)) {
            if (!gb_grow(state)) break;
        }
#ifndef BOLT_GROUPBY_TWOPASS_DISABLE
        if (!gb_twopass::gb_try_twopass(state, keys, payload,
                                        sparse ? sel : nullptr,
                                        start, count)) {
            // G2FEAT-362: the per-row fallback inserts via the SwissTable and
            // does not publish to dense_gid — any group it creates while dense
            // is enabled is dense-unreachable, so mark the state ineligible for
            // the range-sliced dense merge.
            if (state->dense_gid != nullptr) state->dense_overflow = true;
            gb_ingest_fallback(state, keys, payload,
                               sparse ? sel : nullptr, start, count);
        }
#else
        if (state->dense_gid != nullptr) state->dense_overflow = true;
        gb_ingest_fallback(state, keys, payload,
                           sparse ? sel : nullptr, start, count);
#endif
        if (state->oom) return;
    }
    state->n_rows_in += static_cast<uint32_t>(total);
}

// Emit accumulated groups into typed output columns, allocated from
// `out_arena` (null: `state->arena`). A caller on another thread than the one
// that owns `state->arena` must pass its own: a pool worker's arena is bumped
// by whatever that worker runs next (G2CHK-1506). After `_finalize` the state
// is consumed; string columns still point into it.
inline bool groupby_agg_multi_key_typed_finalize(
        GroupbyTypedState* state,
        BoltColumn*        out_keys,
        BoltColumn*        out_aggs,
        uint32_t*          ngroups_out,
        Arena*             out_arena = nullptr) noexcept {
    assert(state != nullptr);
    assert(ngroups_out != nullptr);
    // G2COV-30: a state that met a NULL group key holds a PARTIAL fold (ingest
    // stopped at that window), so emitting it would be a silently short answer.
    if (state->oom || state->null_key) return false;
    const uint8_t  n_keys = state->n_keys;
    const uint8_t  n_aggs = state->n_aggs;
    const uint32_t cap    = state->cap;
    const int64_t  out_n  = static_cast<int64_t>(state->entry_count);
    Arena* arena = out_arena != nullptr ? out_arena : state->arena;
    assert(arena != nullptr);
    assert(n_keys >= 1 && n_aggs >= 1);

    for (uint8_t k = 0; k < n_keys; ++k) {
        out_keys[k] = gb_detail::gb_out_column(out_n, state->key_types[k], arena);
        out_keys[k].decimal_scale = state->key_scales[k];
        // Card S: spilled Utf8 group keys point into our deep-copy buffer; hand
        // the base to the output column so the sink/sort resolves them (nullptr
        // for non-Utf8 / inline-only keys, which need no base).
        out_keys[k].str_overflow_base = state->key_str_buf[k];
        if (out_n > 0 && out_keys[k].data == nullptr) return false;
    }
    for (uint8_t j = 0; j < n_aggs; ++j) {
        const BoltType ot = gb_detail::out_type(state->specs[j].kind,
                                                state->agg_in_types[j]);
        out_aggs[j] = gb_detail::gb_out_column(out_n, ot, arena);
        if (ot == BoltType::Decimal128 || ot == BoltType::Decimal64) {
            out_aggs[j].decimal_scale = (state->specs[j].kind == AggKind::Avg ||
                                         state->specs[j].kind == AggKind::TryAvg)
                ? decimal_avg_scale(state->agg_in_scales[j])
                : state->agg_in_scales[j];
        }
        // G2FEAT-283: spilled Utf8 MIN/MAX winners point into our own per-agg
        // deep-copy buffer (agg_str_buf); hand the base to the output column
        // so the sink/sort/next-op resolves them, exactly like out_keys above.
        if (::bolt::gb_detail::gb_bytes(ot)) {
            out_aggs[j].str_overflow_base = state->agg_str_buf[j];
        }
        if (out_n > 0 && out_aggs[j].data == nullptr) return false;
    }
    // W31-L5z — PUBLISH THE NULL GROUP.
    //
    // A group whose stored key cell carries the reserved tag IS the NULL
    // group, and the only way to say so on a BoltColumn is a validity bitmap.
    // Allocated per key column and only when that column actually has one, so
    // a null-free aggregate emits byte-identical output to before (and its
    // consumers keep the `validity == nullptr` fast path they had).
    //
    // The DATA slot is still written below with the cell's `a`, which
    // `read_key_cell16` forced to 0 for a null -- a consumer that ignores
    // validity therefore reads a defined value rather than arena residue.
    for (uint8_t k = 0; k < n_keys; ++k) {
        bool any_null = false;
        for (int64_t r = 0; r < out_n && !any_null; ++r) {
            const GbCell16* krow =
                state->keys_flat + static_cast<size_t>(r) * n_keys;
            any_null = gb_detail::gb_cell_is_null_key(krow[k], state->key_types[k]);
        }
        if (!any_null) continue;
        const int64_t nbytes = (out_n + 7) / 8;
        auto* vb = static_cast<uint8_t*>(arena->allocate(
            static_cast<size_t>(nbytes)));
        if (vb == nullptr) return false;
        for (int64_t b = 0; b < nbytes; ++b) vb[b] = 0xFFu;   // valid by default
        for (int64_t r = 0; r < out_n; ++r) {
            const GbCell16* krow =
                state->keys_flat + static_cast<size_t>(r) * n_keys;
            if (gb_detail::gb_cell_is_null_key(krow[k], state->key_types[k]))
                vb[r >> 3] &= static_cast<uint8_t>(~(1u << (r & 7)));
        }
        out_keys[k].validity = vb;
        out_keys[k].validity_offset = 0;
        out_keys[k].stats.all_valid = false;
    }
    for (int64_t r = 0; r < out_n; ++r) {
        const GbCell16* krow = state->keys_flat + static_cast<size_t>(r) * n_keys;
        for (uint8_t k = 0; k < n_keys; ++k) {
            void* buf = out_keys[k].data;
            const GbCell16 kc =
                gb_detail::gb_key_out_cell(krow[k], state->key_types[k]);
            gb_detail::gb_store_key(buf, r, state->key_types[k], kc);
        }
    }
    for (uint8_t j = 0; j < n_aggs; ++j) {
        const BoltType ot = gb_detail::out_type(state->specs[j].kind,
                                                state->agg_in_types[j]);
        void* buf = out_aggs[j].data;
        for (int64_t r = 0; r < out_n; ++r) {
            const size_t off = static_cast<size_t>(j) * cap + static_cast<uint32_t>(r);
            const GbCell16 acc = state->accums[off];
            const int64_t  cnt = state->counts[off];
            // W-DEC inc 4: lane=1 caller contract (planner-proved int64
            // fit). Debug-only: the d128 total must be a pure
            // sign-extension of its low limb. Release never verifies.
            assert(state->specs[j].lane != 1 ||
                   state->agg_in_types[j] != BoltType::Decimal64 ||
                   (state->specs[j].kind != AggKind::Sum &&
                    state->specs[j].kind != AggKind::Avg) ||
                   acc.b == (acc.a >> 63));
            if (state->specs[j].kind == AggKind::CountStar ||
                state->specs[j].kind == AggKind::Count) {
                static_cast<int64_t*>(buf)[r] = acc.a;
                continue;
            }
            if (gb_kind_is_fold(state->specs[j].kind)) {
                gb_fold_emit(state->specs[j].kind, ot, state->agg_in_scales[j], out_aggs[j].decimal_scale, acc,
                             &state->counts[off], buf, r);
                continue;
            }
            if (state->specs[j].kind == AggKind::Avg) {
                namespace dec = kernels::decimal;
                if (ot == BoltType::Decimal128) {
                    dec::Decimal128 s; std::memcpy(&s, &acc, 16);
                    const uint8_t in_s  = state->agg_in_scales[j];
                    const uint8_t out_s = out_aggs[j].decimal_scale;
                    // Past 38 digits the cell holds 0; the caller reads the
                    // row as overflowed through groupby_typed_dec_overflow.
                    dec::Decimal128 q{0, 0};
                    if (cnt > 0) (void)dec::d128_avg(s, in_s, cnt, out_s, &q);
                    std::memcpy(&static_cast<dec::Decimal128*>(buf)[r], &q, 16);
                } else {
                    // Float AVG: the accumulator holds a double bit pattern;
                    // int AVG: an EXACT 128-BIT sum, rounded once.
                    double d = 0.0;
                    if (!gb_detail::is_float_type(state->agg_in_types[j])) {
                        if (cnt > 0) d = kernels::u128::mean_signed(acc.a, acc.b, cnt);
                    } else if (cnt > 0) {
                        std::memcpy(&d, &acc.a, 8);
                        d /= static_cast<double>(cnt);
                    }
                    static_cast<double*>(buf)[r] = d;
                }
                continue;
            }
            if (ot == BoltType::Decimal128) {
                std::memcpy(&static_cast<kernels::decimal::Decimal128*>(buf)[r], &acc, 16);
            } else if (::bolt::gb_detail::gb_bytes(ot)) {
                std::memcpy(&static_cast<StringView*>(buf)[r], &acc, 16);
            } else if (ot == BoltType::Date32) {
                static_cast<int32_t*>(buf)[r] = static_cast<int32_t>(acc.a);
            } else if (ot == BoltType::Float64) {
                // acc.a holds the double's bit pattern — copy 8 bytes verbatim.
                std::memcpy(&static_cast<double*>(buf)[r], &acc.a, 8);
            } else {
                // G2FEAT-131: an integer SUM's declared result type is Int64.
                // The accumulator is exact 128-bit, so a total outside int64
                // range is DETECTED here and fails the query, instead of being
                // truncated back to a wrapped 64-bit value.
                if (state->specs[j].kind == AggKind::Sum &&
                    !gb_detail::is_float_type(state->agg_in_types[j]) &&
                    !gb_detail::gb_int_sum_fits_i64(acc))
                    return false;
                static_cast<int64_t*>(buf)[r] = acc.a;
            }
        }
    }
    *ngroups_out = state->entry_count;
    return true;
}

// After finalize: true when output row r of aggregate j, a decimal Sum or
// Avg, has no value within 38 digits (its sum, or its average at the output
// scale). The output cell holds 0 for such a row; the caller chooses NULL or
// a failed query. A wrap (dec_sum_wrapped) is reported by no row.
inline bool groupby_typed_dec_overflow(const GroupbyTypedState* state, uint32_t j,
                                       uint32_t r) noexcept {
    namespace dec = kernels::decimal;
    assert(state != nullptr && j < state->n_aggs && r < state->cap);
    const AggKind k = state->specs[j].kind;
    if (k != AggKind::Sum && k != AggKind::Avg) return false;
    if (gb_detail::out_type(k, state->agg_in_types[j]) != BoltType::Decimal128) return false;
    const size_t off = static_cast<size_t>(j) * state->cap + r;
    dec::Decimal128 s; std::memcpy(&s, &state->accums[off], 16);
    if (!dec::d128_within_38_digits(s)) return true;
    const int64_t cnt = state->counts[off];
    if (k == AggKind::Sum || cnt <= 0) return false;
    const uint8_t in_s = state->agg_in_scales[j];
    const uint8_t out_s = decimal_avg_scale(in_s);
    const dec::Decimal128 m = s.hi < 0 ? dec::d128_neg(s) : s;
    if (dec::d128_cmp(m, dec::d128_pow10(38 - (out_s - in_s))) < 0) return false;
    dec::Decimal128 q{};
    return dec::d128_avg(s, in_s, cnt, out_s, &q) != dec::DivStatus::Ok;
}

// Partial-state merge kernels (W4 serial fold + W-J5 class/list merges) —
// split out for file size. Single inclusion point, inside namespace bolt.
#include "bolt_groupby_merge.inc"


inline bool groupby_agg_multi_key_typed(
        const BoltColumn* keys,    size_t n_keys,
        const BoltColumn* payload, size_t n_payload,
        const AggSpec*    aggs,    size_t n_aggs,
        int64_t           n_rows,
        BoltColumn*       out_keys,
        BoltColumn*       out_aggs,
        uint32_t*         ngroups_out,
        Arena*            arena,
        uint64_t          expected_groups_hint = 0) noexcept {
    assert(arena != nullptr);
    assert(ngroups_out != nullptr);
    assert(out_keys != nullptr || n_keys == 0);
    assert(out_aggs != nullptr || n_aggs == 0);
    if (n_keys == 0 || n_keys > kGbMaxKeys) return false;
    if (n_aggs == 0 || n_aggs > kGbMaxAggs) return false;
    if (n_rows < 0) return false;
    bool wrapped = false;   // a decimal Sum/Avg partial left 128 bits
    assert(keys != nullptr);
    assert(aggs != nullptr);
    (void)n_payload;
    *ngroups_out = 0;

    // Capture per-key input types (used to size each output_keys column).
    BoltType key_types[kGbMaxKeys];
    uint8_t  key_scales[kGbMaxKeys];
    for (uint32_t k = 0; k < n_keys; ++k) {
        key_types[k]  = keys[k].type;
        key_scales[k] = keys[k].decimal_scale;
        if (keys[k].length != n_rows || !gb_detail::gb_layout_ok(keys[k])) return false;
    }
    // Capture per-agg input types from payload (ignored for CountStar).
    BoltType agg_in_types[kGbMaxAggs];
    uint8_t  agg_in_scales[kGbMaxAggs];
    for (uint32_t j = 0; j < n_aggs; ++j) {
        if (aggs[j].kind == AggKind::CountStar) {
            agg_in_types[j]  = BoltType::Int64;
            agg_in_scales[j] = 0;
            continue;
        }
        if (aggs[j].in_col >= n_payload || payload == nullptr) return false;
        const BoltColumn& c = payload[aggs[j].in_col];
        if (c.length != n_rows || !gb_detail::gb_layout_ok(c) || !gb_detail::gb_fold_ok(aggs[j].kind, c.type)) return false;
        agg_in_types[j]  = c.type;
        agg_in_scales[j] = c.decimal_scale;
    }

    // ---- Allocate scratch state in the arena ----
    // expected_groups_hint = 0  ⇒ size by n_rows (worst case all-distinct).
    // expected_groups_hint > 0  ⇒ tight-size to power-of-two ≥ hint; the
    //                              kernel asserts if real groups exceed cap.
    const bool   tight = (expected_groups_hint > 0);
    const uint64_t raw = tight ? expected_groups_hint
                               : (n_rows > 0 ? static_cast<uint64_t>(n_rows) : 1ULL);
    SwissTable* ht = static_cast<SwissTable*>(
        arena->allocate(sizeof(SwissTable), alignof(SwissTable)));
    if (ht == nullptr) return false;
    if (!SwissTable::create_with(ht, raw, arena, tight)) return false;
    const uint32_t cap = ht->capacity;
    assert(cap <= kGbEntryCap);   // safety net; bump kGbEntryCap if it fires

    GbCell16* keys_flat = arena->allocate_array<GbCell16>(
        static_cast<size_t>(cap) * n_keys);
    GbCell16* accums    = arena->allocate_array<GbCell16>(
        static_cast<size_t>(cap) * n_aggs);
    int64_t*  counts    = arena->allocate_array<int64_t>(
        static_cast<size_t>(cap) * n_aggs);
    if (keys_flat == nullptr || accums == nullptr || counts == nullptr) return false;

    // K-AGG-A.2 item 2: per-(distinct agg, group) DISTINCT folding cells.
    // Two parallel arrays — 8B cells for non-Utf8 distinct aggs, 16B cells
    // for Utf8 distinct aggs (full StringView dedup). Indexed by a compact
    // remap `distinct_idx[j]` / `distinct16_idx[j]` so total memory is
    // proportional to the count of distinct-flagged aggs, not n_aggs.
    uint16_t distinct_idx[kGbMaxAggs];     // 0xFFFF = "not 8B-distinct"
    uint16_t distinct16_idx[kGbMaxAggs];   // 0xFFFF = "not Utf8-distinct"
    uint16_t n_distinct   = 0;
    uint16_t n_distinct16 = 0;
    bool any_distinct = false;
    for (uint32_t j = 0; j < n_aggs; ++j) {
        distinct_idx[j]   = 0xFFFFu;
        distinct16_idx[j] = 0xFFFFu;
        if (aggs[j].distinct == 0) continue;
        any_distinct = true;
        if (gb_detail::distinct_is_16(agg_in_types[j])) distinct16_idx[j] = n_distinct16++;
        else                                   distinct_idx[j]   = n_distinct++;
    }
    DistinctCell*   distinct_cells   = nullptr;
    DistinctCell16* distinct_cells16 = nullptr;
    if (n_distinct > 0) {
        distinct_cells = arena->allocate_array<DistinctCell>(
            static_cast<size_t>(n_distinct) * cap);
        if (distinct_cells == nullptr) return false;
        std::memset(distinct_cells, 0,
                    sizeof(DistinctCell) * static_cast<size_t>(n_distinct) * cap);
    }
    if (n_distinct16 > 0) {
        distinct_cells16 = arena->allocate_array<DistinctCell16>(
            static_cast<size_t>(n_distinct16) * cap);
        if (distinct_cells16 == nullptr) return false;
        std::memset(distinct_cells16, 0,
                    sizeof(DistinctCell16) * static_cast<size_t>(n_distinct16) * cap);
    }
    (void)any_distinct;   // future: zero-overhead skip when no distinct aggs

    // ---- Single-pass probe + accumulate ----
    // K-AGG-A v1: switch-per-cell read; ~20 ns/row at cardinality 1024.
    // The 0.5 ns/row floor requires per-type specialization (Bolt's
    // groupby_agg_int64 hits 0.13 ns/row that way). Specialization is
    // deferred to K-AGG-A.1 — see docs/research/design-log.md.
    uint32_t entry_count = 0;
    // Card S: this one-shot path keeps stored keys pointing into the input
    // columns (alive for the whole call), so a stored key's spilled-byte base
    // IS the input column's base. (Multi-morsel stateful grouping deep-copies
    // instead; see groupby_agg_multi_key_typed_ingest.)
    char* in_bases[kGbMaxKeys];
    for (uint8_t k = 0; k < n_keys; ++k)
        in_bases[k] = static_cast<char*>(keys[k].str_overflow_base);
    // G2COV-30: refuse up front if any group key is NULL anywhere in the input.
    // Same contract as the stateful `_ingest` path — a null key's bytes are
    // undefined, so hashing them groups by garbage. Costs nothing for a key
    // column with no validity bitmap.
    if (gb_detail::window_has_null_key(keys, static_cast<uint32_t>(n_keys),
                                       nullptr, 0, n_rows)) {
        return false;
    }
    for (int64_t r = 0; r < n_rows; ++r) {
        uint64_t h = gb_detail::hash_keys(keys, static_cast<uint32_t>(n_keys), r);
        const int32_t found = gb_table_find(ht, h,
            [&](uint32_t g) {
                return gb_detail::keys_equal(keys, static_cast<uint32_t>(n_keys),
                                             r, keys_flat, g, in_bases);
            }, &h);
        if (found == -2) return false;
        uint32_t slot;
        if (found >= 0) {
            slot = static_cast<uint32_t>(found);
        } else {
            if (entry_count >= cap) return false;   // hint underestimated
            slot = entry_count++;
            if (!ht->insert(h, slot)) return false;
            GbCell16* krow = keys_flat + static_cast<size_t>(slot) * n_keys;
            for (uint32_t k = 0; k < n_keys; ++k)
                krow[k] = gb_detail::read_key_cell16(keys[k], r);
            for (uint32_t j = 0; j < n_aggs; ++j) {
                const size_t off = static_cast<size_t>(j) * cap + slot;
                accums[off] = gb_detail::agg_identity(aggs[j].kind, agg_in_types[j]);
                counts[off] = 0;
            }
        }
        for (uint32_t j = 0; j < n_aggs; ++j) {
            GbCell16 v{0, 0};
            bool valid = true;
            if (aggs[j].kind != AggKind::CountStar) {
                const BoltColumn& pc = payload[aggs[j].in_col];
                v     = gb_detail::read_cell16(pc, r);
                valid = gb_detail::cell_valid(pc, r);
            }
            // K-AGG-A.2 item 2: DISTINCT — drop duplicates per (agg, group)
            // before the accumulator sees them. NULLs never enter the
            // dedup set; they short-circuit through the !valid branch in
            // `apply`. Cells spill into arena-backed exact sets past cap.
            if (valid && aggs[j].distinct != 0) {
                const uint16_t i16 = distinct16_idx[j];
                if (i16 != 0xFFFFu) {
                    const size_t doff =
                        static_cast<size_t>(i16) * cap + slot;
                    const int ins = gb_detail::distinct16_insert(
                        &distinct_cells16[doff], payload[aggs[j].in_col], v,
                        arena);
                    if (ins < 0) return false;
                    if (ins == 0) continue;
                } else {
                    const uint16_t i8 = distinct_idx[j];
                    assert(i8 != 0xFFFFu);
                    const size_t doff =
                        static_cast<size_t>(i8) * cap + slot;
                    const int ins = distinct_cells[doff].insert_exact(
                        gb_detail::canon_key_cell(
                            v, payload[aggs[j].in_col].type).a,
                        arena);
                    if (ins < 0) return false;
                    if (ins == 0) continue;
                }
            }
            const size_t off = static_cast<size_t>(j) * cap + slot;
            gb_detail::apply(aggs[j].kind, agg_in_types[j], &accums[off], v, valid,
                             &wrapped);
            // Avg's row-per-group counter must also skip NULLs (denominator
            // is "rows with non-NULL value", not raw arrival count).
            counts[off] += (valid ? 1 : 0);
        }
    }

    if (wrapped) return false;   // a decimal SUM/AVG past 38 digits

    // ---- Emit output columns ----
    const int64_t out_n = static_cast<int64_t>(entry_count);
    for (uint32_t k = 0; k < n_keys; ++k) {
        out_keys[k] = gb_detail::gb_out_column(out_n, key_types[k], arena);
        out_keys[k].decimal_scale = key_scales[k];
        if (out_n > 0 && out_keys[k].data == nullptr) return false;
    }
    for (uint32_t j = 0; j < n_aggs; ++j) {
        const BoltType ot = gb_detail::out_type(aggs[j].kind, agg_in_types[j]);
        out_aggs[j] = gb_detail::gb_out_column(out_n, ot, arena);
        if (ot == BoltType::Decimal128 || ot == BoltType::Decimal64) {
            // AVG retains up to four extra fractional digits, capped at scale 38;
            // SUM/MIN/MAX preserve input scale.
            out_aggs[j].decimal_scale = (aggs[j].kind == AggKind::Avg)
                ? decimal_avg_scale(agg_in_scales[j])
                : agg_in_scales[j];
        }
        if (out_n > 0 && out_aggs[j].data == nullptr) return false;
    }

    // ---- Publish the NULL group (W31-L5z) ----
    //
    // The SECOND of this file's two finalize paths. The first cut of W31-L5z
    // taught the key READERS the null tag and gave only the streaming finalize
    // a validity bitmap, so a one-shot aggregate emitted the NULL group as a
    // real key 0 with NO validity — a silent wrong answer, and exactly the
    // "four byte-for-byte replicas" hazard that change's own comment warns
    // about, landing on its author. Caught by NullGroupKeyFoldsAsOneGroup,
    // which asserts the BIT and not just the group count.
    for (uint32_t k = 0; k < n_keys; ++k) {
        bool any_null = false;
        for (int64_t r = 0; r < out_n && !any_null; ++r) {
            const GbCell16* krow = keys_flat + static_cast<size_t>(r) * n_keys;
            any_null = gb_detail::gb_cell_is_null_key(krow[k], key_types[k]);
        }
        if (!any_null) continue;
        const int64_t nbytes = (out_n + 7) / 8;
        auto* vb = static_cast<uint8_t*>(arena->allocate(
            static_cast<size_t>(nbytes)));
        if (vb == nullptr) return false;
        for (int64_t b = 0; b < nbytes; ++b) vb[b] = 0xFFu;
        for (int64_t r = 0; r < out_n; ++r) {
            const GbCell16* krow = keys_flat + static_cast<size_t>(r) * n_keys;
            if (gb_detail::gb_cell_is_null_key(krow[k], key_types[k]))
                vb[r >> 3] &= static_cast<uint8_t>(~(1u << (r & 7)));
        }
        out_keys[k].validity = vb;
        out_keys[k].validity_offset = 0;
        out_keys[k].stats.all_valid = false;
    }

    // ---- Scatter keys ----
    for (int64_t r = 0; r < out_n; ++r) {
        const GbCell16* krow = keys_flat + static_cast<size_t>(r) * n_keys;
        for (uint32_t k = 0; k < n_keys; ++k) {
            void* buf = out_keys[k].data;
            const GbCell16 kc =
                gb_detail::gb_key_out_cell(krow[k], key_types[k]);
            gb_detail::gb_store_key(buf, r, key_types[k], kc);
        }
    }

    // ---- K-AGG-B: own the spilled Utf8 group-key bytes -------------------
    // The scatter above copied each stored key cell verbatim; a spilled
    // (>12-byte) key's StringView.ref.offset is relative to the INPUT
    // column's overflow base (in_bases[k]), which the caller may free after
    // this call — and the output column's own str_overflow_base is still
    // null, so a consumer resolving `base + offset` would hit nullptr (the
    // base-anchor crash class: G2FEAT-283/295/307). Deep-copy the spilled
    // bytes into `arena` (which owns the output), re-anchor each output
    // view's offset, and publish the column base — so spilled output keys
    // are self-contained and never dangle (mirrors the stateful finalize's
    // Card S treatment and the spilled MIN/MAX-winner deep-copy).
    for (uint32_t k = 0; k < n_keys; ++k) {
        if (!::bolt::gb_detail::gb_bytes(key_types[k])) continue;
        StringView* osv = static_cast<StringView*>(out_keys[k].data);
        size_t total = 0;
        for (int64_t r = 0; r < out_n; ++r) {
            if (osv[r].length > 12u) total += osv[r].length;
        }
        if (total == 0) continue;          // all inline — no base needed
        if (total > 0xFFFFFFFFull) return false;   // 32-bit offset ceiling
        char* kbuf = static_cast<char*>(arena->allocate(total, 16));
        if (kbuf == nullptr) return false;
        size_t used = 0;
        for (int64_t r = 0; r < out_n; ++r) {
            if (osv[r].length <= 12u) continue;
            const char* src = kernels::utf8::sv_bytes(osv[r], in_bases[k]);
            std::memcpy(kbuf + used, src, osv[r].length);
            osv[r].ref.buf_idx = 0;
            osv[r].ref.offset  = static_cast<uint32_t>(used);
            used += osv[r].length;
        }
        out_keys[k].str_overflow_base = kbuf;
    }

    // ---- Scatter aggs (finalize Avg per cell) ----
    for (uint32_t j = 0; j < n_aggs; ++j) {
        const BoltType ot = gb_detail::out_type(aggs[j].kind, agg_in_types[j]);
        void* buf = out_aggs[j].data;
        for (int64_t r = 0; r < out_n; ++r) {
            const size_t off = static_cast<size_t>(j) * cap + static_cast<uint32_t>(r);
            const GbCell16 acc = accums[off];
            const int64_t  cnt = counts[off];
            if (aggs[j].kind == AggKind::CountStar || aggs[j].kind == AggKind::Count) {
                static_cast<int64_t*>(buf)[r] = acc.a;
                continue;
            }
            if (aggs[j].kind == AggKind::Avg) {
                namespace dec = kernels::decimal;
                if (ot == BoltType::Decimal128) {
                    dec::Decimal128 s; std::memcpy(&s, &acc, 16);
                    const uint8_t in_s  = agg_in_scales[j];
                    const uint8_t out_s = out_aggs[j].decimal_scale;
                    dec::Decimal128 q{0, 0};
                    if (cnt > 0 && dec::d128_avg(s, in_s, cnt, out_s, &q) != dec::DivStatus::Ok)
                        return false;   // past 38 digits: no value to emit
                    std::memcpy(&static_cast<dec::Decimal128*>(buf)[r], &q, 16);
                } else {
                    // Float AVG: accumulator holds a double bit pattern;
                    // int AVG: an EXACT 128-BIT sum, rounded once.
                    double d = 0.0;
                    if (!gb_detail::is_float_type(agg_in_types[j])) {
                        if (cnt > 0) d = kernels::u128::mean_signed(acc.a, acc.b, cnt);
                    } else if (cnt > 0) {
                        std::memcpy(&d, &acc.a, 8);
                        d /= static_cast<double>(cnt);
                    }
                    static_cast<double*>(buf)[r] = d;
                }
                continue;
            }
            // SUM / MIN / MAX — write 16-byte cell or 8-byte int.
            if (ot == BoltType::Decimal128) {
                kernels::decimal::Decimal128 v; std::memcpy(&v, &acc, 16);
                if (aggs[j].kind == AggKind::Sum &&
                    !kernels::decimal::d128_within_38_digits(v))
                    return false;   // a decimal SUM past 38 digits
                std::memcpy(&static_cast<kernels::decimal::Decimal128*>(buf)[r], &acc, 16);
            } else if (::bolt::gb_detail::gb_bytes(ot)) {
                std::memcpy(&static_cast<StringView*>(buf)[r], &acc, 16);
            } else if (ot == BoltType::Date32) {
                static_cast<int32_t*>(buf)[r] = static_cast<int32_t>(acc.a);
            } else if (ot == BoltType::Float64) {
                std::memcpy(&static_cast<double*>(buf)[r], &acc.a, 8);
            } else {
                // G2FEAT-131: see the stateful finalize — an integer SUM that
                // left int64 range fails the query rather than wrapping.
                if (aggs[j].kind == AggKind::Sum &&
                    !gb_detail::is_float_type(agg_in_types[j]) &&
                    !gb_detail::gb_int_sum_fits_i64(acc))
                    return false;
                static_cast<int64_t*>(buf)[r] = acc.a;
            }
        }
    }

    *ngroups_out = entry_count;
    return true;
}

}  // namespace bolt
