// test_bolt_park_gate.cpp — park::Gate leases (G2CHK-1294): exact-target
// wakes, deadlines, capacity refusal, handoff, the lease registry and the
// stuck-waiter report.
//
// Load-proof: a waiter that the test ends by an advance waits with no
// deadline (park_only(0)), so a slow box cannot turn it into kDeadline; and
// nothing assumes an order between a waiter's steps and the main thread
// beyond what the gate publishes (waiters() counts a lease before its
// registry entry is readable, and a waiter may see the value before the
// waker pops its lease).

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

#include "bolt/bolt_park_gate.h"

namespace {

namespace park = bolt::park;

park::WaitPolicy park_only(uint32_t deadline_ms = 0) {
    park::WaitPolicy p;
    p.mode = park::WaitMode::kPark;
    p.deadline_ms = deadline_ms;
    return p;
}

TEST(ParkGate, ReadyWithoutWaitingWhenReached) {
    park::Gate g;
    g.advance(10);
    EXPECT_EQ(g.wait(5, 0, park_only()), park::GateWait::kReady);
    EXPECT_EQ(g.waiters(), 0u);
}

// An advance wakes only the waiters whose target it reached.
TEST(ParkGate, AdvanceWakesOnlySatisfiedWaiters) {
    park::Gate g;
    std::atomic<int> done[4] = {};
    std::vector<std::thread> ts;
    for (int i = 0; i < 4; ++i) {
        ts.emplace_back([&, i] {
            const auto r = g.wait(static_cast<uint64_t>(10 * (i + 1)), 0, park_only());
            done[i].store(r == park::GateWait::kReady ? 1 : 2);
        });
    }
    while (g.waiters() < 4) std::this_thread::yield();
    g.advance(20);
    for (int i = 0; i < 2; ++i) while (done[i].load() == 0) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_EQ(done[2].load(), 0);
    EXPECT_EQ(done[3].load(), 0);
    EXPECT_EQ(g.waiters(), 2u);
    // woken counts leases an advance popped; a waiter that saw the value
    // first removed its own lease, so it is at most the number released.
    EXPECT_LE(g.woken, 2u);
    g.advance(40);
    for (auto& t : ts) t.join();
    for (int i = 0; i < 4; ++i) EXPECT_EQ(done[i].load(), 1) << i;
    EXPECT_LE(g.woken, 4u);
    EXPECT_EQ(g.waiters(), 0u);
}

TEST(ParkGate, DeadlineRemovesTheLease) {
    park::Gate g;
    const uint64_t start = park::now_ns();
    EXPECT_EQ(g.wait(1, start + 30u * 1000u * 1000u, park_only()), park::GateWait::kDeadline);
    EXPECT_GE(park::now_ns() - start, 29u * 1000u * 1000u);
    EXPECT_EQ(g.waiters(), 0u);
}

TEST(ParkGate, FullGateRefusesByName) {
    park::GateT<2> g;
    std::vector<std::thread> ts;
    for (int i = 0; i < 2; ++i) ts.emplace_back([&] { (void)g.wait(100, 0, park_only()); });
    while (g.waiters() < 2) std::this_thread::yield();
    EXPECT_EQ(g.wait(100, park::now_ns() + 1000000u, park_only()), park::GateWait::kExhausted);
    g.advance(100);
    for (auto& t : ts) t.join();
}

// The deposit reaches the lease the advance popped. A waiter that sees the
// value before the waker takes the latch removes its own lease and gets no
// deposit (woken stays 0); that race is legal, so the test repeats until an
// advance has popped a lease and checks the deposit on every round.
TEST(ParkGate, HandoffReachesTheWokenWaiter) {
    int popped = 0;
    for (int round = 0; round < 200 && popped < 3; ++round) {
        park::Gate g;
        uint64_t got = 0;
        std::thread t([&] { (void)g.wait(7, 0, park_only(), 3, &got); });
        while (g.waiters() < 1) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));  // let it park: makes a pop likely, not required
        g.advance(7, 0xabcdu);
        t.join();
        if (g.woken == 1) {
            ++popped;
            EXPECT_EQ(got, 0xabcdu) << round;
        } else {
            EXPECT_EQ(g.woken, 0u) << round;
            EXPECT_EQ(got, 0u) << round;
        }
    }
    EXPECT_GT(popped, 0);
}

// Registry: a parked waiter is listed with its target and site; the stuck
// report names it once.
TEST(ParkGate, RegistryListsAndReportsStuckWaiters) {
    park::Gate g;
    std::thread t([&] { (void)g.wait(55, 0, park_only(), 42); });
    // waiters() counts the lease under the latch, before enlist publishes it
    // to the registry (lease_seq even); for_each_lease skips a lease being
    // written, so poll until the registry shows it (bounded: 10 s).
    int listed = 0;
    const uint64_t give_up = park::now_ns() + 10ull * 1000000000ull;
    while (listed == 0 && park::now_ns() < give_up) {
        park::for_each_lease([&](const park::Lease& l, uint32_t) {
            if (l.gate == &g) { ++listed; EXPECT_EQ(l.target, 55u); EXPECT_EQ(l.site, 42u); }
        });
        if (listed == 0) std::this_thread::yield();
    }
    EXPECT_EQ(listed, 1);
    const uint64_t far = park::now_ns() + 3600ull * 1000000000ull;
    int reported = 0;
    EXPECT_EQ(park::report_stuck(far, [&](const park::Lease&, uint32_t) { ++reported; }), 1u);
    EXPECT_EQ(park::report_stuck(far, [&](const park::Lease&, uint32_t) { ++reported; }), 0u);
    EXPECT_EQ(reported, 1);
    g.advance(55);
    t.join();
}

// Lost-wake stress through a gate: one waiter per target, the writer advances
// at random gaps; nobody may wait out the deadline. A lost wake does not show
// in the result (the deadline wake re-checks and returns kReady), only in
// the time: a wait that lasted its whole deadline counts as late.
TEST(ParkGate, NoLostWakeUnderStress) {
    park::Gate g;
    std::atomic<uint64_t> late{0};
    std::thread w([&] {
        park::WaitPolicy p;
        p.mode = park::WaitMode::kSpinThenPark;
        p.spin_ns = 2000;
        p.deadline_ms = 2000;
        const uint64_t whole = uint64_t{p.deadline_ms} * 1000000u;
        for (uint64_t t = 1; t <= 20000; ++t) {
            const uint64_t start = park::now_ns();
            const auto r = g.wait(t, 0, p);
            if (r != park::GateWait::kReady || park::now_ns() - start >= whole) late.fetch_add(1);
        }
    });
    for (uint64_t v = 1; v <= 20000; ++v) {
        const uint32_t gap = static_cast<uint32_t>((v * 2654435761u) % 40u);
        if (gap > 30) std::this_thread::sleep_for(std::chrono::microseconds(gap));
        g.advance(v);
    }
    w.join();
    EXPECT_EQ(late.load(), 0u);
}

}  // namespace
