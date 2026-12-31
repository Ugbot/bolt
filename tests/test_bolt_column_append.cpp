// Joining columns end to end: null bits at any offset, text whose long values move (bolt/kernels/bolt_column_append.h).
#include "bolt/kernels/bolt_column_append.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace {

bool bit(const std::vector<std::uint8_t>& v, std::size_t i) { return (v[i >> 3] >> (i & 7u) & 1u) != 0; }

TEST(BoltColumnAppend, BitsAtAnyOffsetAndLength) {
    std::mt19937_64 rng(7);
    for (std::size_t at = 0; at < 70; ++at) {
        for (std::size_t n : {0, 1, 2, 7, 8, 9, 15, 16, 17, 55, 63, 64, 65, 71, 72, 127, 128, 129, 200, 1000}) {
            std::vector<std::uint8_t> src((n + 7) / 8 + 1);
            for (auto& b : src) b = static_cast<std::uint8_t>(rng());      // bits past n are noise and must not travel
            std::vector<std::uint8_t> dst((at + n + 7) / 8 + 9, 0), want;
            for (std::size_t i = 0; i < at; ++i) dst[i >> 3] |= static_cast<std::uint8_t>((rng() & 1u) << (i & 7u));
            want = dst;
            for (std::size_t i = 0; i < n; ++i)
                if (bit(src, i)) want[(at + i) >> 3] |= static_cast<std::uint8_t>(1u << ((at + i) & 7u));
            bolt::bitmap_append(dst.data(), at, src.data(), n);
            ASSERT_EQ(dst, want) << "at " << at << " n " << n;
        }
    }
}

TEST(BoltColumnAppend, TouchesNoByteItDoesNotNeed) {     // the address sanitizer watches both ends
    for (std::size_t at = 0; at < 17; ++at) {
        for (std::size_t n = 1; n < 140; ++n) {
            std::vector<std::uint8_t> src((n + 7) / 8, 0xFF), dst((at + n + 7) / 8, 0);
            bolt::bitmap_append(dst.data(), at, src.data(), n);
            for (std::size_t i = 0; i < dst.size() * 8; ++i) ASSERT_EQ(bit(dst, i), i >= at && i < at + n) << at << " " << n << " " << i;
        }
    }
}

TEST(BoltColumnAppend, OnlyLongTextMoves) {
    std::vector<bolt::StringView> v(100);
    for (std::uint32_t i = 0; i < v.size(); ++i) {
        std::memset(static_cast<void*>(&v[i]), 0, sizeof(v[i]));
        v[i].length = i % 30;                                              // 0..12 are held in the view itself
        if (v[i].length > 12) { v[i].ref.offset = i * 100; }
        else std::memset(v[i].prefix, 'a', v[i].length < 4 ? v[i].length : 4);
    }
    const auto was = v;
    bolt::sv_shift_spilled(v.data(), static_cast<std::int64_t>(v.size()), 5000);
    for (std::size_t i = 0; i < v.size(); ++i) {
        bolt::StringView want = was[i];
        if (want.length > 12) want.ref.offset += 5000;
        EXPECT_EQ(std::memcmp(&v[i], &want, sizeof(want)), 0) << i;
    }
}

}  // namespace
