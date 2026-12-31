// Reassembly of replication frames from datagrams: what a lost datagram leaves behind.
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "bolt/net/wal_frag.h"

namespace {
using namespace bolt::net;
using Datagram = std::vector<uint8_t>;

// A whole frame of `payload` bytes at `lsn`, as the datagrams wal_frag_send puts on the wire.
std::vector<Datagram> datagrams(uint32_t msg_seq, uint64_t lsn, uint32_t payload) {
    std::vector<uint8_t> body(payload), frame(payload + kFrameHeaderBytes);
    for (uint32_t i = 0; i < payload; ++i) body[i] = static_cast<uint8_t>(lsn * 31u + i);
    const uint32_t len = frame_serialize(lsn, 7u, 0u, 1u, body.data(), payload, frame.data(), static_cast<uint32_t>(frame.size()));
    EXPECT_NE(len, 0u);
    const uint32_t count = (len + k_frame_mtu_payload - 1u) / k_frame_mtu_payload;
    std::vector<Datagram> out;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t off = i * k_frame_mtu_payload, n = len - off < k_frame_mtu_payload ? len - off : k_frame_mtu_payload;
        FrameHeader h{};
        frame_init_data(&h, 1u, msg_seq, static_cast<uint16_t>(i), static_cast<uint16_t>(count), frame.data() + off, n, false);
        Datagram d(sizeof(h) + n);
        std::memcpy(d.data(), &h, sizeof(h));
        std::memcpy(d.data() + sizeof(h), frame.data() + off, n);
        out.push_back(d);
    }
    return out;
}

struct Reassembler {
    std::vector<uint8_t> buf = std::vector<uint8_t>(static_cast<size_t>(kWalReasmSlots) * kWalMaxFrameBytes);
    WalReasm r{};
    ParsedFrame got{};
    Reassembler() { wal_reasm_init(&r, buf.data(), static_cast<uint32_t>(buf.size())); }
    WalReasmStatus take(const Datagram& d) { return wal_reasm_ingest(&r, d.data(), static_cast<uint32_t>(d.size()), &got); }
    // The status of the last datagram; `skip` is lost on the way.
    WalReasmStatus take_all(const std::vector<Datagram>& ds, size_t skip = SIZE_MAX) {
        WalReasmStatus s = WalReasmStatus::kIgnored;
        for (size_t i = 0; i < ds.size(); ++i) if (i != skip) s = take(ds[i]);
        return s;
    }
};
}  // namespace

TEST(WalFrag, WholeFramesInAnyOrder) {
    Reassembler x;
    auto ds = datagrams(1u, 5u, 10000u);
    ASSERT_EQ(ds.size(), 7u);
    for (size_t i = ds.size(); i-- > 1u;) EXPECT_EQ(x.take(ds[i]), WalReasmStatus::kNeedMore);
    ASSERT_EQ(x.take(ds[0]), WalReasmStatus::kComplete);
    EXPECT_EQ(x.got.lsn, 5u);
    EXPECT_EQ(x.got.payload_len, 10000u);
    EXPECT_EQ(x.r.dropped, 0u);
}

TEST(WalFrag, FramesThatLostADatagramNeverShutOutLaterOnes) {
    Reassembler x;
    for (uint32_t m = 0; m < 5u * kWalReasmSlots; ++m) {
        EXPECT_EQ(x.take_all(datagrams(100u + m, 100u + m, 10000u), m % 7u), WalReasmStatus::kNeedMore) << m;
        ASSERT_EQ(x.take_all(datagrams(1000u + m, 1000u + m, 3000u)), WalReasmStatus::kComplete) << m;
        EXPECT_EQ(x.got.lsn, 1000u + m);
    }
    EXPECT_GE(x.r.dropped, 4u * kWalReasmSlots);
}

TEST(WalFrag, TheMessageThatWaitedLongestIsGivenUp) {
    Reassembler x;
    std::vector<std::vector<Datagram>> held;
    for (uint32_t m = 0; m < kWalReasmSlots; ++m) {
        held.push_back(datagrams(m, 10u + m, 4000u));
        EXPECT_EQ(x.take(held[m][0]), WalReasmStatus::kNeedMore);
    }
    EXPECT_EQ(x.take(held[0][1]), WalReasmStatus::kNeedMore);          // 0 still moves; 1 is now the oldest
    ASSERT_EQ(x.take_all(datagrams(50u, 99u, 4000u)), WalReasmStatus::kComplete);
    EXPECT_EQ(x.r.dropped, 1u);
    ASSERT_EQ(x.take(held[0][2]), WalReasmStatus::kComplete);
    EXPECT_EQ(x.got.lsn, 10u);
    for (uint32_t m = 2; m < kWalReasmSlots; ++m) {
        EXPECT_EQ(x.take(held[m][1]), WalReasmStatus::kNeedMore);
        ASSERT_EQ(x.take(held[m][2]), WalReasmStatus::kComplete) << m;
        EXPECT_EQ(x.got.lsn, 10u + m);
    }
    EXPECT_EQ(x.take_all(held[1]), WalReasmStatus::kComplete);         // sent again, it arrives
}

TEST(WalFrag, ANumberUsedAgainStartsANewMessage) {
    Reassembler x;
    EXPECT_EQ(x.take_all(datagrams(9u, 1u, 10000u), 3u), WalReasmStatus::kNeedMore);
    ASSERT_EQ(x.take_all(datagrams(9u, 2u, 3000u)), WalReasmStatus::kComplete);
    EXPECT_EQ(x.got.lsn, 2u);
    // Of the same length too: a fragment seen with other bytes is the new message's.
    EXPECT_EQ(x.take_all(datagrams(9u, 3u, 3000u), 1u), WalReasmStatus::kNeedMore);
    ASSERT_EQ(x.take_all(datagrams(9u, 4u, 3000u)), WalReasmStatus::kComplete);
    EXPECT_EQ(x.got.lsn, 4u);
    // A repeat of a fragment changes nothing.
    const auto ds = datagrams(9u, 5u, 3000u);
    EXPECT_EQ(x.take(ds[0]), WalReasmStatus::kNeedMore);
    EXPECT_EQ(x.take(ds[0]), WalReasmStatus::kNeedMore);
    EXPECT_EQ(x.take(ds[1]), WalReasmStatus::kNeedMore);
    ASSERT_EQ(x.take(ds[2]), WalReasmStatus::kComplete);
    EXPECT_EQ(x.got.lsn, 5u);
}
