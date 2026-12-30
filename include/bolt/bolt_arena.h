// bolt_arena.h — Per-thread bump allocator with epoch-based lifetime
//
// RULES: No exceptions. No RTTI. No smart pointers. No std::vector in hot path.
// Pre-allocated block table. Returns nullptr on OOM (caller checks).
// Effectively C17 with namespaces, templates, and constexpr.
//
// Measured: ~3ns/alloc vs ~25,000ns for malloc+free (9,600x faster)
// Measured: reset() ~5ns

#pragma once

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "bolt/bolt_mem_owner.h"
#include "bolt/bolt_port.h"
#include "bolt/bolt_query_ctx.h"

namespace bolt {

/// First block of a default-configured arena (initial_block_size == 0). It is
/// allocated on the first allocate(), never in the constructor, so an arena
/// that is built and never used holds no memory, and a small owner holds a
/// small block. Every default arena used to malloc 4 MiB up front: hundreds of
/// per-table and per-worker arenas, most of each block never touched.
inline constexpr size_t kArenaLazyFirstBlockBytes = 64 * 1024;

/// The first block a default arena had before the lazy first block: what a
/// default arena guarantees when it is frozen (set_growth_enabled(false)), so
/// freezing keeps the capacity callers sized against.
inline constexpr size_t kArenaLegacyFirstBlockBytes = 4 * 1024 * 1024;

struct ArenaConfig {
    // 0 = default: a lazy kArenaLazyFirstBlockBytes first block, doubling from
    // there. Nonzero = an explicitly sized first block, allocated in the
    // constructor exactly as before (callers that size an arena for its job
    // check total_reserved() right after construction).
    size_t initial_block_size = 0;
    size_t max_block_size     = 64 * 1024 * 1024;  // 64MB
    size_t alignment          = 64;                 // Cache-line
    bool   poison_on_reset    = false;              // Debug: 0xDE fill
    // Charged for every backing block this arena holds (in addition to the
    // process-wide g_arena_total_owner). Must outlive the arena.
    MemOwner* owner           = nullptr;
    // An explicitly sized first block, allocated on first use instead of in
    // the constructor (an owner that creates many arenas, most never used,
    // e.g. one per memtable zone generation). Freezing still materialises it.
    bool      lazy_first_block = false;
};

/// Arena blocks at least this large are mapped straight from the OS on POSIX
/// (see Arena::os_block). Smaller blocks stay on malloc so short-lived
/// default arenas (4 MB first block) keep reusing warm pages. Page alignment
/// covers any alignment up to 4 KiB.
inline constexpr size_t kArenaOsBlockMinBytes = 32 * 1024 * 1024;
inline constexpr size_t kArenaOsBlockMaxAlign = 4096;

/// Maximum number of backing blocks an arena can hold.
/// NOTE: doubling is CAPPED at config.max_block_size, so total capacity is
/// roughly kArenaMaxBlocks x max_block_size (default 64 MB => ~14.6 GB), NOT
/// an uncapped doubling's much larger implied ceiling. Long-lived arenas that
/// back operator state (the scheduler's worker arenas) pass a larger
/// max_block_size to raise that further.
///
/// G2PQ-36: this was 32 until a real wide-schema file (ClickBench
/// hits.parquet, 105 columns) proved 32 is exhausted by BLOCK COUNT, not by
/// bytes -- raising max_block_size alone cannot fix it. bolt::ingest::
/// parquet::parquet_read_file decodes an entire file's worth of columns
/// into ONE caller-supplied arena, and several of that file's wide Utf8
/// columns each need a single allocation (the string-overflow buffer, sized
/// from the column's total uncompressed byte-array bytes across every row
/// group) bigger than any reasonable max_block_size -- each such request
/// takes the oversize lane (bolt_arena.h's allocate_slow), which mints a
/// bespoke block and consumes ONE block-table slot regardless of how large
/// max_block_size is configured. With 128 (ClickBench-width) columns
/// to decode into one arena, 32 slots is simply too few table entries,
/// independent of row count or block size -- confirmed by injection: raising
/// max_block_size from 1 GB to 4 GB only moved the wall to a higher peak
/// (num_blocks_ pinned at exactly 32 either way). 256 gives roughly 2 oversize
/// slots per column at that width, plus headroom for the normal-lane
/// growing blocks and the reader's small fixed-size metadata allocations.
static constexpr uint32_t kArenaMaxBlocks = 256;
/// The first blocks' addresses and sizes live in the arena; the rest go to a table allocated with block number
/// kArenaNearBlocks. Most arenas hold one or two blocks, and the whole table in each of them was 4 KiB of every
/// thread's static storage and of every stack frame with an arena in it (G2CHK-1464).
static constexpr uint32_t kArenaNearBlocks = 8;

/// Number of 64-bit words backing the oversize-lane usage bitmap below.
static constexpr uint32_t kArenaOversizeWords = (kArenaMaxBlocks + 63u) / 64u;

#if BOLT_ARENA_OWNER_CHECK
/// Its address names the calling thread (BOLT_ARENA_OWNER_CHECK).
inline thread_local char tl_arena_thread_tag = 0;
#endif

/// Arena: Bump allocator. One per thread. Reset per morsel epoch.
///
/// No exceptions — returns nullptr on OOM.
/// No std::vector — fixed-size block table.
/// No smart pointers — raw malloc/free in ctor/dtor only.
class Arena {
public:
    explicit Arena(ArenaConfig config = {}) noexcept
        : config_(config)
        , num_blocks_(0)
        , current_idx_(0)
        // An arena with no block has cursor_ > end_, so the fast path's
        // bounds test fails and the first allocate() takes the slow path,
        // which grows the first block. No extra branch on the fast path.
        , cursor_(1)
        , end_(0)
        , total_allocated_(0)
        , peak_usage_(0) {
        if (config_.owner != nullptr) {
            config_.owner->arenas.fetch_add(1u, std::memory_order_relaxed);
        }
        // Explicitly sized arenas keep their eager first block; default ones
        // allocate theirs on first use (see kArenaLazyFirstBlockBytes).
        if (config_.initial_block_size != 0 && !config_.lazy_first_block) {
            grow(config_.initial_block_size);
        }
    }

    ~Arena() noexcept {
        for (uint32_t i = 0; i < num_blocks_; ++i) {
            aligned_free(block_at(i).p, block_at(i).bytes);
        }
        std::free(far_);
        if (config_.owner != nullptr) {
            config_.owner->arenas.fetch_sub(1u, std::memory_order_relaxed);
        }
    }

    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    Arena(Arena&&) = delete;
    Arena& operator=(Arena&&) = delete;

    /// Opt-in shared-across-threads mode. An Arena is single-thread by design
    /// ("Arena per Slot"); the bump cursor is a plain uintptr_t. When more than
    /// one thread legitimately shares ONE arena — e.g. chukonu's parallel
    /// driver, which runs several operators concurrently but hands them all the
    /// same fragment arena — concurrent allocate() calls race the cursor and
    /// return torn / overlapping blocks (a wild BoltColumn pointer, then an
    /// EXC_BAD_ACCESS in a downstream memcpy). Enabling this serializes the
    /// allocate() body with a spinlock. OFF by default, so every per-slot arena
    /// keeps the lock-free ~3ns fast path (one predictable-false branch). The
    /// caller MUST guarantee no allocate() is in flight when it flips the flag.
    void set_concurrent(bool on) noexcept { concurrent_ = on; }
    bool concurrent() const noexcept { return concurrent_; }

    /// Only the calling thread may allocate until restore_owner_thread() with
    /// the binding this returns (null: any thread). Checked under
    /// BOLT_ARENA_OWNER_CHECK, nothing otherwise. Readers and a quiescent
    /// reset()/reset_keep() from another thread stay legal.
    const char* bind_owner_thread() noexcept {
#if BOLT_ARENA_OWNER_CHECK
        return owner_thread_.exchange(&tl_arena_thread_tag, std::memory_order_relaxed);
#else
        return nullptr;
#endif
    }
    void restore_owner_thread(const char* prev) noexcept {
#if BOLT_ARENA_OWNER_CHECK
        owner_thread_.store(prev, std::memory_order_relaxed);
#else
        (void)prev;
#endif
    }

    /// Freeze backing after startup preallocation/warming. Existing blocks,
    /// including oversized blocks, remain reusable after reset; exhaustion
    /// returns nullptr instead of allocating another block. Default is true.
    /// Change policy only while allocation/reset/trim callers are quiescent.
    /// Freezing a default arena first makes sure it holds a block of at least
    /// kArenaLegacyFirstBlockBytes, the capacity a frozen default arena always
    /// had; an explicitly sized arena already allocated its first block.
    void set_growth_enabled(bool enabled) noexcept {
        assert(num_blocks_ <= kArenaMaxBlocks);
        if (!enabled && growth_enabled_ && num_blocks_ == 0 && config_.initial_block_size != 0) {
            (void)grow(config_.initial_block_size);   // a lazy explicit first block
        }
        if (!enabled && growth_enabled_ && config_.initial_block_size == 0 &&
            largest_block() < kArenaLegacyFirstBlockBytes) {
            const uint32_t cur = current_idx_;
            const uintptr_t cursor = cursor_, end = end_;
            const uint32_t had = num_blocks_;
            if (grow(kArenaLegacyFirstBlockBytes) && had > 0) {
                // Keep bumping the current block; the new one is reached by
                // the forward scan once the current block is full.
                current_idx_ = cur; cursor_ = cursor; end_ = end;
            }
        }
        growth_enabled_ = enabled;
        assert(growth_enabled_ == enabled);
    }
    bool growth_enabled() const noexcept { return growth_enabled_; }

    /// Read-only alias admission over ALL retained backing, including unused,
    /// reset and oversized blocks. Does not dereference the proposed range.
    /// Caller MUST exclusively own/quiesce allocation, reset, trim and growth;
    /// this is not concurrent-growth-safe arena introspection.
    bool overlaps_backing(const void* address, size_t size) const noexcept {
        assert(num_blocks_ <= kArenaMaxBlocks);
        assert(num_blocks_ <= kArenaNearBlocks || far_ != nullptr);
        if (address == nullptr || size == 0) return false;
        const auto begin = reinterpret_cast<uintptr_t>(address);
        for (uint32_t i = 0; i < num_blocks_; ++i) {
            const auto block = reinterpret_cast<uintptr_t>(block_at(i).p);
            if (block_at(i).p == nullptr || block_at(i).bytes == 0) continue;
            if (begin <= block ? block - begin < size : begin - block < block_at(i).bytes) return true;
        }
        return false;
    }

    /// Pairwise backing admission for two valid, quiescent Arena objects.
    /// Includes every retained block, even unused/reset/oversized backing.
    /// This does not validate raw bytes as an Arena; callers admit object spans
    /// before invoking methods. No allocation, reset or pointer dereference.
    bool overlaps_backing(const Arena& other) const noexcept {
        assert(num_blocks_ <= kArenaMaxBlocks);
        assert(other.num_blocks_ <= kArenaMaxBlocks);
        for (uint32_t i = 0; i < other.num_blocks_; ++i) {
            if (overlaps_backing(other.block_at(i).p, other.block_at(i).bytes)) return true;
        }
        return false;
    }

    /// True only when the entire nonempty range fits one retained block.
    /// Same quiescence requirement as overlaps_backing(); no pointer dereference.
    bool contains_backing(const void* address, size_t size) const noexcept {
        assert(num_blocks_ <= kArenaMaxBlocks);
        assert(num_blocks_ <= kArenaNearBlocks || far_ != nullptr);
        if (address == nullptr || size == 0) return false;
        const auto begin = reinterpret_cast<uintptr_t>(address);
        for (uint32_t i = 0; i < num_blocks_; ++i) {
            const auto block = reinterpret_cast<uintptr_t>(block_at(i).p);
            if (block_at(i).p == nullptr || begin < block) continue;
            const auto offset = begin - block;
            if (offset < block_at(i).bytes && size <= block_at(i).bytes - offset) return true;
        }
        return false;
    }

    /// Bump-allocate. Returns nullptr if OOM or block table full.
    /// Cost: ~3ns fast path (pointer arithmetic + branch).
    void* allocate(size_t size, size_t alignment = 0) noexcept {
        if (!concurrent_) {
            check_owner_thread(size);
            return allocate_unlocked(size, alignment);
        }
        // Serialize concurrent sharers of ONE arena (see set_concurrent).
        // Short critical section (a bump, occasionally a grow), so a bare
        // test-and-set spin is the right primitive — no OS wait, no fairness
        // needed; contention is per-buffer, not per-row.
        while (alloc_lock_.test_and_set(std::memory_order_acquire)) {
            BOLT_PAUSE();
        }
        void* p = allocate_unlocked(size, alignment);
        alloc_lock_.clear(std::memory_order_release);
        return p;
    }

    /// Typed allocation. Returns nullptr on failure.
    template <typename T>
    T* allocate_array(size_t count) noexcept {
        if (count > SIZE_MAX / sizeof(T)) return nullptr;
        return static_cast<T*>(allocate(count * sizeof(T), alignof(T)));
    }

    /// Allocate and zero-fill.
    void* allocate_zeroed(size_t size, size_t alignment = 0) noexcept {
        void* p = allocate(size, alignment);
        if (p) memset(p, 0, size);
        return p;
    }

    /// Reset all allocations. Blocks stay allocated for reuse.
    /// Cost: ~5ns (pointer reset + atomic-free counter zero).
    void reset() noexcept {
        if (config_.poison_on_reset) {
            for (uint32_t i = 0; i < num_blocks_; ++i) {
                const uintptr_t base = reinterpret_cast<uintptr_t>(block_at(i).p);
                size_t used = (i < current_idx_) ? block_at(i).bytes
                    : (i == current_idx_ && cursor_ >= base && cursor_ - base <= block_at(i).bytes)
                        ? (cursor_ - base)
                    : 0;
                if (used > 0) memset(block_at(i).p, 0xDE, used);
            }
        }
        if (num_blocks_ > 0) {
            current_idx_ = 0;
            cursor_ = reinterpret_cast<uintptr_t>(block_at(0).p);
            end_ = cursor_ + block_at(0).bytes;
        }
        // New epoch: blocks the oversize lane consumed become plain empty
        // blocks again, visible to the normal lane's forward scan.
        oversize_clear_all();
        total_allocated_ = 0;
    }

    /// Release all blocks except the first.
    void compact() noexcept {
        for (uint32_t i = 1; i < num_blocks_; ++i) {
            aligned_free(block_at(i).p, block_at(i).bytes);
            block_at(i) = Block{};
        }
        if (num_blocks_ > 1) num_blocks_ = 1;
        if (num_blocks_ > 0) {
            current_idx_ = 0;
            cursor_ = reinterpret_cast<uintptr_t>(block_at(0).p);
            end_ = cursor_ + block_at(0).bytes;
        }
        oversize_clear_all();
        total_allocated_ = 0;
    }

    /// reset() plus block-table trimming: free tail blocks until at most
    /// `keep_bytes` stays reserved (block 0 always survives). The warm pool's
    /// worker arenas live for the PROCESS, and their block table only
    /// ever grew — a heterogeneous query mix ratchets it to the cap within a
    /// few heavy queries, after which allocations fail (surfacing as bogus
    /// downstream errors) and, before that, throughput quietly degrades as
    /// most of the reserved bytes sit in stranded blocks. Trimming at the
    /// between-queries reset point keeps a bounded warm working set AND
    /// returns table slots. Same no-tasks-in-flight contract as reset().
    void reset_keep(size_t keep_bytes) noexcept {
        size_t reserved = total_reserved();
        while (num_blocks_ > 1 && reserved > keep_bytes) {
            num_blocks_--;
            reserved -= block_at(num_blocks_).bytes;
            aligned_free(block_at(num_blocks_).p, block_at(num_blocks_).bytes);
            block_at(num_blocks_) = Block{};
        }
        assert(num_blocks_ <= 1 || reserved <= keep_bytes);
        reset();
    }

    /// Copy data into arena.
    void* copy_into(const void* src, size_t size, size_t alignment = 0) noexcept {
        void* dst = allocate(size, alignment);
        if (dst && src) memcpy(dst, src, size);
        return dst;
    }

    size_t total_allocated() const noexcept { return total_allocated_; }
    size_t peak_usage()      const noexcept { return peak_usage_; }
    size_t default_alignment() const noexcept { return config_.alignment; }
    uint32_t num_blocks()    const noexcept { return num_blocks_; }
    /// Base and size of retained block i (i < num_blocks()). Read-only views
    /// for page prefault/lock (bolt/thread/bolt_thread_realtime.h).
    void* block_base(uint32_t i) const noexcept {
        assert(i < num_blocks_);
        return i < num_blocks_ ? block_at(i).p : nullptr;
    }
    size_t block_size(uint32_t i) const noexcept {
        assert(i < num_blocks_);
        return i < num_blocks_ ? block_at(i).bytes : 0;
    }

    size_t total_reserved() const noexcept {
        size_t t = 0;
        for (uint32_t i = 0; i < num_blocks_; ++i) t += block_at(i).bytes;
        return t;
    }

    size_t largest_block() const noexcept {
        size_t m = 0;
        for (uint32_t i = 0; i < num_blocks_; ++i) {
            if (block_at(i).bytes > m) m = block_at(i).bytes;
        }
        return m;
    }

private:
    void check_owner_thread(size_t size) const noexcept {
#if BOLT_ARENA_OWNER_CHECK
        const char* owner = owner_thread_.load(std::memory_order_relaxed);
        if (owner == nullptr || owner == &tl_arena_thread_tag) return;
        std::fprintf(stderr, "bolt::Arena %p: %zu bytes allocated by a thread that does not own it\n",
                     static_cast<const void*>(this), size);
        std::abort();
#else
        (void)size;
#endif
    }

    // Large blocks come straight from the OS on POSIX, so freeing one returns
    // its pages at once. Through malloc, macOS's large cache (and glibc's
    // grown mmap threshold) keep freed blocks dirty, and a long-lived process
    // ratchets toward the sum of every query's peak (G2LAUNCH-35). Windows
    // already releases large blocks on free (HeapFree -> VirtualFree).
    bool os_block(size_t size) const noexcept {
#if defined(__linux__) || defined(__APPLE__)
        return size >= kArenaOsBlockMinBytes &&
               config_.alignment <= kArenaOsBlockMaxAlign;
#else
        (void)size;
        return false;
#endif
    }

    void* aligned_alloc_impl(size_t alignment, size_t size) noexcept {
        query_charge(size);
        void* p = aligned_alloc_raw(alignment, size);
        if (p != nullptr) {
            g_arena_total_owner.charge(size);
            if (config_.owner != nullptr) config_.owner->charge(size);
        } else {
            query_credit(size);
        }
        return p;
    }

    // Charges the query running on this thread; the arena remembers which one,
    // so a later free credits it only while that query still runs.
    void query_charge(size_t size) noexcept {
        QueryCtx* q = current_query_ctx();
        if (q == nullptr) return;
        const uint32_t gen = q->generation.load(std::memory_order_relaxed);
        if (q != query_ || gen != query_gen_) {
            query_ = q;
            query_gen_ = gen;
            query_charged_ = 0;
        }
        q->charge(size);
        query_charged_ += size;
    }

    void query_credit(size_t size) noexcept {
        if (query_ == nullptr) return;
        if (query_->generation.load(std::memory_order_relaxed) != query_gen_) {
            query_ = nullptr;
            query_charged_ = 0;
            return;
        }
        const uint64_t n = size < query_charged_ ? size : query_charged_;
        query_->credit(n);
        query_charged_ -= n;
    }

    void* aligned_alloc_raw(size_t alignment, size_t size) noexcept {
        assert(alignment == config_.alignment);
        assert(size > 0);
#if defined(__linux__) || defined(__APPLE__)
        if (os_block(size)) {
            void* p = ::mmap(nullptr, size, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            return (p == MAP_FAILED) ? nullptr : p;
        }
#endif
        return bolt_aligned_alloc(alignment, size);
    }

    // `size` must be the block's recorded size: it picks the same path the
    // allocation took.
    void aligned_free(void* p, size_t size) noexcept {
        assert(p != nullptr);
        assert(size > 0);
        g_arena_total_owner.release(size);
        if (config_.owner != nullptr) config_.owner->release(size);
        query_credit(size);
#if defined(__linux__) || defined(__APPLE__)
        if (os_block(size)) {
            const int rc = ::munmap(p, size);
            assert(rc == 0);
            (void)rc;
            return;
        }
#endif
        bolt_aligned_free(p);
    }

    struct Block { void* p = nullptr; size_t bytes = 0; };

    Block& block_at(uint32_t i) noexcept {
        assert(i < kArenaNearBlocks || (i < kArenaMaxBlocks && far_ != nullptr));
        return i < kArenaNearBlocks ? near_[i] : far_[i - kArenaNearBlocks];
    }
    const Block& block_at(uint32_t i) const noexcept {
        assert(i < kArenaNearBlocks || (i < kArenaMaxBlocks && far_ != nullptr));
        return i < kArenaNearBlocks ? near_[i] : far_[i - kArenaNearBlocks];
    }

    // Is there a place to record one more block?
    bool block_slot_ready() noexcept {
        assert(num_blocks_ <= kArenaMaxBlocks);
        if (num_blocks_ < kArenaNearBlocks || (far_ != nullptr && num_blocks_ < kArenaMaxBlocks)) return true;
        if (num_blocks_ >= kArenaMaxBlocks) return false;
        far_ = static_cast<Block*>(std::calloc(kArenaMaxBlocks - kArenaNearBlocks, sizeof(Block)));
        return far_ != nullptr;
    }

    bool grow(size_t min_size) noexcept {
        if (!growth_enabled_ || !block_slot_ready()) return false;

        size_t sz = config_.initial_block_size;
        if (sz == 0) {
            sz = kArenaLazyFirstBlockBytes < config_.max_block_size
                ? kArenaLazyFirstBlockBytes : config_.max_block_size;
        }
        if (num_blocks_ > 0) {
            sz = block_at(num_blocks_ - 1).bytes * 2;
            if (sz > config_.max_block_size) sz = config_.max_block_size;
        }
        if (sz < min_size) sz = min_size;

        void* block = aligned_alloc_impl(config_.alignment, sz);
        if (!block) return false;

        block_at(num_blocks_) = Block{block, sz};
        current_idx_ = num_blocks_;
        num_blocks_++;
        cursor_ = reinterpret_cast<uintptr_t>(block);
        end_ = cursor_ + sz;
        return true;
    }

    // The original lock-free bump body. Called directly on the fast path
    // (concurrent_ == false) and under alloc_lock_ when shared.
    void* allocate_unlocked(size_t size, size_t alignment) noexcept {
        if (alignment == 0) alignment = config_.alignment;
        if (alignment == 0 || (alignment & (alignment - 1u)) != 0u) return nullptr;
        if (size > SIZE_MAX - alignment) return nullptr;
        if (cursor_ > UINTPTR_MAX - (alignment - 1u)) return nullptr;

        uintptr_t aligned = (cursor_ + alignment - 1) & ~(alignment - 1);

        if (aligned <= end_ && size <= end_ - aligned) {
            cursor_ = aligned + size;
            total_allocated_ += size;
            if (total_allocated_ > peak_usage_) peak_usage_ = total_allocated_;
            return reinterpret_cast<void*>(aligned);
        }
        return allocate_slow(size, alignment);
    }

    void* allocate_slow(size_t size, size_t alignment) noexcept {
        assert(alignment > 0 && (alignment & (alignment - 1)) == 0);
        assert(size > 0 || num_blocks_ == 0);   // size 0 reaches here only on the lazy first block
        // Oversize lane. A request bigger than the steady-state block size gets
        // a bespoke block WITHOUT moving the bump cursor. The old code fell
        // through to grow(), which jumps current_idx_ to the tail — a single
        // 128 MB request at block 11 of 30 permanently stranded blocks 12..29
        // for the rest of the epoch (measured on a warm-pool worker arena:
        // 2.69 GB reserved, ~600 MB reachable, then a 208 KB allocation FAILED
        // at the block table cap). The bespoke block is consumed whole by
        // this request, so there is nothing in it for the cursor to use anyway.
        if (size + alignment > config_.max_block_size) {
            // Reuse first: a bespoke block minted by an earlier epoch is a
            // plain empty block after reset(), and re-malloc'ing 16-128 MB per
            // epoch is both slow and exactly the table ratchet this lane
            // exists to prevent. Any not-yet-used block past the cursor that
            // fits is taken whole.
            for (uint32_t i = current_idx_ + 1; i < num_blocks_; ++i) {
                if (oversize_test(i)) continue;
                const uintptr_t base = reinterpret_cast<uintptr_t>(block_at(i).p);
                const uintptr_t aligned = (base + alignment - 1) & ~(alignment - 1);
                const uintptr_t block_end = base + block_at(i).bytes;
                if (aligned <= block_end && size <= block_end - aligned) {
                    oversize_set(i);
                    total_allocated_ += size;
                    if (total_allocated_ > peak_usage_) peak_usage_ = total_allocated_;
                    return reinterpret_cast<void*>(aligned);
                }
            }
            if (!growth_enabled_ || !block_slot_ready()) return nullptr;
            const size_t sz = size + alignment;
            void* block = aligned_alloc_impl(config_.alignment, sz);
            if (block == nullptr) return nullptr;
            block_at(num_blocks_) = Block{block, sz};
            // The bespoke block sits PAST the cursor while fully in use, so it
            // must be excluded from the forward scan below for the rest of
            // this epoch — otherwise its memory would be handed out twice.
            oversize_set(num_blocks_);
            num_blocks_++;
            const uintptr_t base = reinterpret_cast<uintptr_t>(block);
            const uintptr_t aligned = (base + alignment - 1) & ~(alignment - 1);
            assert(aligned + size <= base + sz);
            total_allocated_ += size;
            if (total_allocated_ > peak_usage_) peak_usage_ = total_allocated_;
            return reinterpret_cast<void*>(aligned);
        }
        // Normal lane: scan FORWARD for the first pre-existing block that fits.
        // Every block past current_idx_ is untouched this epoch, so skipping to
        // the first fit reuses capacity the old probe-exactly-one code (and its
        // grow() fallback) abandoned. Blocks skipped over are smaller than this
        // request — bounded early-progression blocks, not the big tail ones.
        for (uint32_t i = current_idx_ + 1; i < num_blocks_; ++i) {
            if (oversize_test(i)) continue;   // in use this epoch
            const uintptr_t base = reinterpret_cast<uintptr_t>(block_at(i).p);
            const uintptr_t aligned = (base + alignment - 1) & ~(alignment - 1);
            const uintptr_t block_end = base + block_at(i).bytes;
            if (aligned <= block_end && size <= block_end - aligned) {
                current_idx_ = i;
                end_ = base + block_at(i).bytes;
                cursor_ = aligned + size;
                total_allocated_ += size;
                if (total_allocated_ > peak_usage_) peak_usage_ = total_allocated_;
                return reinterpret_cast<void*>(aligned);
            }
        }
        // Grow
        if (!grow(size + alignment)) return nullptr;
        uintptr_t aligned = (cursor_ + alignment - 1) & ~(alignment - 1);
        if (aligned > end_ || size > end_ - aligned) return nullptr;
        cursor_ = aligned + size;
        total_allocated_ += size;
        if (total_allocated_ > peak_usage_) peak_usage_ = total_allocated_;
        return reinterpret_cast<void*>(aligned);
    }

    // Bit-array helpers over oversize_used_ (see the member comment below).
    // Cold-path bookkeeping only (allocate_slow's oversize lane), so plain
    // word-indexed bit ops are fine -- no need for std::bitset here.
    bool oversize_test(uint32_t i) const noexcept {
        assert(i < kArenaMaxBlocks);
        return (oversize_used_[i >> 6] & (uint64_t{1} << (i & 63u))) != 0u;
    }
    void oversize_set(uint32_t i) noexcept {
        assert(i < kArenaMaxBlocks);
        oversize_used_[i >> 6] |= (uint64_t{1} << (i & 63u));
    }
    void oversize_clear_all() noexcept {
        for (uint32_t w = 0; w < kArenaOversizeWords; ++w) oversize_used_[w] = 0;
    }

    ArenaConfig config_;
    Block    near_[kArenaNearBlocks];
    Block*   far_ = nullptr;   // blocks kArenaNearBlocks..kArenaMaxBlocks-1; kept until the arena dies
    uint32_t num_blocks_;
    uint32_t current_idx_;
    uintptr_t cursor_;
    uintptr_t end_;
    size_t   total_allocated_;
    size_t   peak_usage_;
    QueryCtx* query_ = nullptr;      // last query charged for a block
    uint32_t  query_gen_ = 0;
    uint64_t  query_charged_ = 0;
    // Bit array over the blocks (one bit per block index, kArenaOversizeWords
    // 64-bit words): blocks consumed whole by the oversize lane THIS epoch,
    // so the normal lane's forward scan must not reuse them until the next
    // reset(). G2PQ-36: was a single uint32_t (32 blocks max) -- widened
    // alongside kArenaMaxBlocks.
    uint64_t oversize_used_[kArenaOversizeWords] = {};

    // Opt-in shared-arena support (see set_concurrent / allocate). concurrent_
    // is set once before any sharing thread runs and cleared after they join,
    // so it needs no atomicity itself; alloc_lock_ serializes the bump.
    bool concurrent_ = false;
    bool growth_enabled_ = true;
    std::atomic_flag alloc_lock_{};   // C++20: value-init is the clear state
    // Present whatever BOLT_ARENA_OWNER_CHECK is: a target built with a
    // sanitizer links libraries built without one, and both must agree on the
    // layout.
    std::atomic<const char*> owner_thread_{nullptr};
};

// Thread-local arena pointer. Set by slot, reset at morsel boundary.
inline thread_local Arena* tl_arena = nullptr;

inline Arena& current_arena() noexcept {
    assert(tl_arena != nullptr);
    return *tl_arena;
}

/// RAII guard. No heap. No exceptions.
///
/// Contract: swaps `tl_arena` to the supplied arena for the guard's lifetime
/// and restores the previous value on destruction. The pointer-accepting
/// overload treats `nullptr` as "no-op": `tl_arena` is left untouched, and
/// the dtor still restores `prev_` (which equals the entry value of
/// `tl_arena`). This lets call sites pass an optional arena without branching.
class ArenaGuard {
public:
    explicit ArenaGuard(Arena& arena) noexcept : prev_(tl_arena) { tl_arena = &arena; }

    // Pointer overload — tolerates nullptr (leaves tl_arena unchanged).
    // Not delegated to the reference ctor because *nullptr is UB.
    explicit ArenaGuard(Arena* arena) noexcept : prev_(tl_arena) {
        assert(prev_ == tl_arena);       // Precondition: captured entry value.
        if (arena != nullptr) tl_arena = arena;
        assert(arena == nullptr || tl_arena == arena);  // Postcondition.
    }

    ~ArenaGuard() noexcept { tl_arena = prev_; }
    ArenaGuard(const ArenaGuard&) = delete;
    ArenaGuard& operator=(const ArenaGuard&) = delete;
private:
    Arena* prev_;
};

}  // namespace bolt
