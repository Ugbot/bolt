// test_nn_norm.cpp — bolt::nn GroupNorm / LayerNorm (MAXX-105) against
// double-precision references written here, plus known values and slot
// invariance.

#include "bolt/nn/norm.h"
#include "nn_test_util.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <vector>

namespace {

using namespace bolt::nn;
using nn_test::rand_vec;

void ref_norm(const float* x, uint64_t n, const float* ga, const float* be, uint64_t per, double eps,
              std::vector<double>* y) {
    double mean = 0.0, var = 0.0;
    for (uint64_t i = 0; i < n; ++i) mean += x[i];
    mean /= static_cast<double>(n);
    for (uint64_t i = 0; i < n; ++i) var += (x[i] - mean) * (x[i] - mean);
    var /= static_cast<double>(n);
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t c = i / per;  // affine index
        const double g = ga != nullptr ? ga[c] : 1.0, b = be != nullptr ? be[c] : 0.0;
        y->push_back((x[i] - mean) / std::sqrt(var + eps) * g + b);
    }
}

TEST(NnNorm, GroupNormMatchesDoubleReference) {
    struct Case { uint32_t c, groups; uint64_t len; };
    for (const Case cs : {Case{48, 1, 1000}, Case{96, 4, 333}, Case{384, 1, 336 * 8}, Case{12, 12, 7}}) {
        // Offset + scale so a one-pass variance would lose digits.
        const auto x = rand_vec(cs.c * cs.len, cs.c, 99.0f, 101.0f);
        const auto ga = rand_vec(cs.c, 2), be = rand_vec(cs.c, 3);
        std::vector<float> y(x.size());
        group_norm(x.data(), y.data(), cs.c, cs.len, cs.groups, ga.data(), be.data(), 1e-5f);
        const uint32_t cpg = cs.c / cs.groups;
        std::vector<double> want;
        for (uint32_t g = 0; g < cs.groups; ++g) {
            ref_norm(x.data() + g * cpg * cs.len, cpg * cs.len, ga.data() + g * cpg, be.data() + g * cpg, cs.len,
                     1e-5, &want);
        }
        double worst = 0.0;
        for (size_t i = 0; i < y.size(); ++i) worst = std::fmax(worst, std::fabs(y[i] - want[i]));
        EXPECT_LT(worst, 1e-5) << cs.c << " " << cs.groups;  // outputs are O(1)
    }
}

TEST(NnNorm, LayerNormMatchesDoubleReference) {
    const uint32_t rows = 37, d = 512, ld = 520;
    const auto x = rand_vec(rows * ld, 7, -3.0f, 5.0f);
    const auto ga = rand_vec(d, 8), be = rand_vec(d, 9);
    std::vector<float> y(rows * ld, -7.0f);
    layer_norm(x.data(), ld, y.data(), ld, rows, d, ga.data(), be.data(), 1e-5f);
    for (uint32_t r = 0; r < rows; ++r) {
        std::vector<double> want;
        ref_norm(x.data() + r * ld, d, ga.data(), be.data(), 1, 1e-5, &want);
        for (uint32_t i = 0; i < d; ++i) EXPECT_NEAR(y[r * ld + i], want[i], 1e-5);
        for (uint32_t i = d; i < ld; ++i) EXPECT_EQ(y[r * ld + i], -7.0f);
    }
}

TEST(NnNorm, KnownValues) {
    const float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float y[4];
    layer_norm(x, 4, y, 4, 1, 4, nullptr, nullptr, 0.0f);  // mean 2.5, var 1.25
    const float s = static_cast<float>(1.0 / std::sqrt(1.25));
    EXPECT_FLOAT_EQ(y[0], -1.5f * s);
    EXPECT_FLOAT_EQ(y[3], 1.5f * s);
    const float c[4] = {5.0f, 5.0f, 5.0f, 5.0f};
    group_norm(c, y, 2, 2, 1, nullptr, nullptr, 1e-5f);  // constant: all zero
    for (float v : y) EXPECT_EQ(v, 0.0f);
}

TEST(NnNorm, InPlaceAndParallelAreBitIdentical) {
    const uint32_t batch = 3, c = 64, groups = 8;
    const uint64_t len = 500;
    const auto x = rand_vec(batch * c * len, 11);
    const auto ga = rand_vec(c, 12), be = rand_vec(c, 13);
    std::vector<float> base(x.size());
    for (uint32_t b = 0; b < batch; ++b) {
        group_norm(x.data() + b * c * len, base.data() + b * c * len, c, len, groups, ga.data(), be.data(), 1e-5f);
    }
    const uint32_t rows = 300, d = 96;
    const auto lg = rand_vec(d, 14);
    std::vector<float> lbase(rows * d);
    layer_norm(x.data(), d, lbase.data(), d, rows, d, lg.data(), nullptr, 1e-6f);
    for (uint32_t slots : {1u, 2u, 5u, 24u}) {
        const NnParallel par = nn_test::reverse_par(slots);
        std::vector<float> y = x;  // in place
        group_norm_parallel(y.data(), y.data(), batch, c, len, groups, ga.data(), be.data(), 1e-5f, &par);
        EXPECT_EQ(std::memcmp(y.data(), base.data(), y.size() * sizeof(float)), 0) << slots;
        std::vector<float> ly(rows * d);
        layer_norm_parallel(x.data(), d, ly.data(), d, rows, d, lg.data(), nullptr, 1e-6f, &par);
        EXPECT_EQ(std::memcmp(ly.data(), lbase.data(), ly.size() * sizeof(float)), 0) << slots;
    }
}

// One or two large groups are split over threads by channel.
TEST(NnNorm, SplitGroupsAreBitIdentical) {
    const uint32_t c = 70;
    const uint64_t len = 333;
    const auto x = rand_vec(c * len, 21), ga = rand_vec(c, 22), be = rand_vec(c, 23);
    for (uint32_t groups : {1u, 2u, 35u}) {
        std::vector<float> base(x.size());
        group_norm(x.data(), base.data(), c, len, groups, ga.data(), be.data(), 1e-5f);
        for (uint32_t slots : {1u, 2u, 40u}) {
            const NnParallel par = nn_test::reverse_par(slots);
            std::vector<float> y = x;
            group_norm_parallel(y.data(), y.data(), 1, c, len, groups, ga.data(), be.data(), 1e-5f, &par);
            EXPECT_EQ(std::memcmp(y.data(), base.data(), y.size() * sizeof(float)), 0) << groups << " " << slots;
        }
    }
}

}  // namespace
