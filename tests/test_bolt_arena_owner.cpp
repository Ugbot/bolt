// BOLT_ARENA_OWNER_CHECK (G2CHK-1506): a thread that bumps another thread's
// arena aborts, every time; the owner, readers and a shared arena do not.

#include <gtest/gtest.h>

#include <cstring>
#include <thread>

#include "bolt/bolt_arena.h"

static_assert(BOLT_ARENA_OWNER_CHECK == 1, "this binary tests the switch");

namespace {

using bolt::Arena;

void allocate_on_other_thread(Arena* a) {
    std::thread([a] { (void)a->allocate(64); }).join();
}

TEST(BoltArenaOwner, OwnerAllocatesAndOthersRead) {
    Arena a;
    a.bind_owner_thread();
    auto* p = static_cast<char*>(a.allocate(64));
    ASSERT_NE(p, nullptr);
    std::memset(p, 7, 64);
    int sum = 0;
    std::thread([&] { for (int i = 0; i < 64; ++i) sum += p[i]; a.reset_keep(0); }).join();
    EXPECT_EQ(sum, 7 * 64);
    EXPECT_NE(a.allocate(64), nullptr);
}

TEST(BoltArenaOwnerDeathTest, AnotherThreadAborts) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    Arena a;
    a.bind_owner_thread();
    EXPECT_DEATH(allocate_on_other_thread(&a), "does not own it");
}

TEST(BoltArenaOwner, UnboundReleasedAndSharedArenasTakeAnyThread) {
    Arena a;
    allocate_on_other_thread(&a);
    a.bind_owner_thread();
    a.set_concurrent(true);
    allocate_on_other_thread(&a);
    a.set_concurrent(false);
    a.restore_owner_thread(nullptr);
    allocate_on_other_thread(&a);
    EXPECT_EQ(a.total_allocated(), 3u * 64u);
}

TEST(BoltArenaOwnerDeathTest, NestedBindGivesBackTheOuterOwner) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    Arena a;
    const char* none = a.bind_owner_thread();
    EXPECT_EQ(none, nullptr);
    const char* outer = a.bind_owner_thread();
    a.restore_owner_thread(outer);
    EXPECT_DEATH(allocate_on_other_thread(&a), "does not own it");
    a.restore_owner_thread(none);
    allocate_on_other_thread(&a);
}

}  // namespace
