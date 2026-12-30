#include <gtest/gtest.h>
#include "bolt/bolt_arena.h"
#include <cstdint>
#include <cstring>
#include <limits>

namespace {
const void* address(std::uintptr_t p) { return reinterpret_cast<const void*>(p); }
TEST(BoltArenaRanges, NullZeroInteriorEdgesAndPartialBothDirections) {
    bolt::Arena arena({4096,4096});
    EXPECT_FALSE(arena.overlaps_backing(nullptr,0)); EXPECT_FALSE(arena.overlaps_backing(nullptr,1));
    auto* bytes = arena.allocate_array<std::uint8_t>(4096); ASSERT_NE(bytes,nullptr);
    const auto start = reinterpret_cast<std::uintptr_t>(bytes);
    EXPECT_FALSE(arena.overlaps_backing(bytes,0));
    EXPECT_TRUE(arena.overlaps_backing(bytes,1)); EXPECT_TRUE(arena.overlaps_backing(bytes+4095,1));
    EXPECT_TRUE(arena.overlaps_backing(bytes+31,10));
    EXPECT_FALSE(arena.overlaps_backing(address(start-1),1));
    EXPECT_TRUE(arena.overlaps_backing(address(start-1),2));
    EXPECT_FALSE(arena.overlaps_backing(bytes+4096,1));
    EXPECT_TRUE(arena.overlaps_backing(bytes+4095,2));
    EXPECT_TRUE(arena.overlaps_backing(address(start-10),4116));
}
TEST(BoltArenaRanges, RetainsUnusedResetAndOversizeBackingWithoutAllocation) {
    bolt::Arena arena({4096,8192});
    auto* first = arena.allocate_array<std::uint8_t>(16); ASSERT_NE(first,nullptr);
    // Unused bytes in the first retained block count too.
    EXPECT_TRUE(arena.overlaps_backing(first+2048,1));
    auto* second = arena.allocate_array<std::uint8_t>(8192); ASSERT_NE(second,nullptr);
    auto* oversize = arena.allocate_array<std::uint8_t>(32768); ASSERT_NE(oversize,nullptr);
    ASSERT_GE(arena.num_blocks(),3u);
    const auto reserved = arena.total_reserved(); const auto used = arena.total_allocated();
    EXPECT_TRUE(arena.overlaps_backing(first,16)); EXPECT_TRUE(arena.overlaps_backing(second,8192));
    EXPECT_TRUE(arena.overlaps_backing(oversize+32767,1));
    EXPECT_EQ(arena.total_reserved(),reserved); EXPECT_EQ(arena.total_allocated(),used);
    arena.reset();
    EXPECT_TRUE(arena.overlaps_backing(first,16)); EXPECT_TRUE(arena.overlaps_backing(second,8192));
    EXPECT_TRUE(arena.overlaps_backing(oversize,32768)); EXPECT_EQ(arena.total_allocated(),0u);
}
TEST(BoltArenaRanges, PairwiseBackingIncludesResetAndOversizeBlocks) {
    bolt::Arena first({4096,8192}), second({4096,8192});
    ASSERT_NE(first.allocate(32768),nullptr);
    const auto reserved=first.total_reserved();
    const auto used=first.total_allocated();
    EXPECT_TRUE(first.overlaps_backing(first));
    EXPECT_FALSE(first.overlaps_backing(second));
    EXPECT_FALSE(second.overlaps_backing(first));
    EXPECT_EQ(first.total_reserved(),reserved);
    EXPECT_EQ(first.total_allocated(),used);
    first.reset(); first.set_growth_enabled(false); second.set_growth_enabled(false);
    EXPECT_TRUE(first.overlaps_backing(first));
    EXPECT_FALSE(first.overlaps_backing(second));
    EXPECT_EQ(first.total_reserved(),reserved);
    EXPECT_EQ(first.total_allocated(),0u);
}
TEST(BoltArenaRanges, ExtremeAddressAndLengthUseDifferencesWithoutWrapping) {
    bolt::Arena arena({4096,4096});
    auto* p = arena.allocate_array<std::uint8_t>(1); ASSERT_NE(p,nullptr);
    const auto start = reinterpret_cast<std::uintptr_t>(p);
    EXPECT_FALSE(arena.overlaps_backing(address(UINTPTR_MAX),1));
    EXPECT_FALSE(arena.overlaps_backing(address(UINTPTR_MAX-1),SIZE_MAX));
    EXPECT_TRUE(arena.overlaps_backing(address(1),SIZE_MAX));
    EXPECT_TRUE(arena.overlaps_backing(p,SIZE_MAX));
    EXPECT_FALSE(arena.overlaps_backing(address(1),start-1));
    EXPECT_TRUE(arena.overlaps_backing(address(1),start));
}
} // namespace

TEST(BoltArenaRanges, ContainsRequiresWholeRangeInOneBlockWithoutWraparound) {
    bolt::Arena arena({4096,4096});
    auto* bytes = arena.allocate_array<std::uint8_t>(4096); ASSERT_NE(bytes, nullptr);
    EXPECT_TRUE(arena.contains_backing(bytes,4096));
    EXPECT_TRUE(arena.contains_backing(bytes+4095,1));
    EXPECT_FALSE(arena.contains_backing(bytes+4095,2));
    EXPECT_FALSE(arena.contains_backing(bytes+4096,1));
    EXPECT_FALSE(arena.contains_backing(nullptr,1));
    EXPECT_FALSE(arena.contains_backing(bytes,0));
    EXPECT_FALSE(arena.contains_backing(bytes,SIZE_MAX));
    EXPECT_FALSE(arena.contains_backing(reinterpret_cast<void*>(UINTPTR_MAX),2));
    const auto start = reinterpret_cast<std::uintptr_t>(bytes);
    EXPECT_FALSE(arena.contains_backing(reinterpret_cast<void*>(start-1),2));
    arena.reset();
    EXPECT_TRUE(arena.contains_backing(bytes,4096));
}

// Blocks past kArenaNearBlocks are recorded outside the arena: every block must stay reachable, reusable and freed.
TEST(BoltArenaRanges, EveryBlockIsKeptPastTheInlineTable) {
    static_assert(sizeof(bolt::Arena) <= 512, "an arena must stay small: threads and stack frames hold many");
    constexpr std::uint32_t n = bolt::kArenaMaxBlocks;
    bolt::Arena arena({64, 64});
    std::uint8_t* at[n];   // the first fills the eager block, every later one is a block of its own
    for (std::uint32_t i = 0; i < n; ++i) {
        at[i] = static_cast<std::uint8_t*>(arena.allocate(64, 64));
        ASSERT_NE(at[i], nullptr) << i;
        ASSERT_EQ(arena.num_blocks(), i + 1u);
        std::memset(at[i], static_cast<int>(i & 0xFFu), 64);
    }
    EXPECT_EQ(arena.allocate(64, 64), nullptr);   // the table is full
    std::size_t sum = 0;
    for (std::uint32_t i = 0; i < n; ++i) {
        EXPECT_EQ(at[i][0], i & 0xFFu);
        EXPECT_EQ(at[i][63], i & 0xFFu);
        EXPECT_TRUE(arena.contains_backing(at[i], 64)) << i;
    }
    for (std::uint32_t i = 0; i < arena.num_blocks(); ++i) sum += arena.block_size(i);
    const std::size_t reserved = arena.total_reserved();
    EXPECT_EQ(sum, reserved);
    arena.reset();
    for (std::uint32_t i = 0; i < n; ++i) ASSERT_NE(arena.allocate(64, 64), nullptr) << i;
    EXPECT_EQ(arena.total_reserved(), reserved);   // the same blocks again
    arena.reset_keep(20u * 128u);
    EXPECT_LE(arena.num_blocks(), 21u);
    for (std::uint32_t i = 0; i < 60; ++i) ASSERT_NE(arena.allocate(64, 64), nullptr) << i;
    arena.compact();
    EXPECT_EQ(arena.num_blocks(), 1u);
    for (std::uint32_t i = 0; i < 40; ++i) ASSERT_NE(arena.allocate(64, 64), nullptr) << i;   // past the inline table again
    EXPECT_EQ(arena.num_blocks(), 40u);
}
