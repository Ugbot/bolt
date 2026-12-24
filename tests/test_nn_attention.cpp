// test_nn_attention.cpp — bolt::nn multi-head attention (MAXX-105) against a
// double-precision softmax(q k^T / sqrt(dh)) v reference written here, for
// self- and cross-attention, strided (fused-QKV) inputs, ragged query blocks
// and slot invariance.

#include "bolt/nn/attention.h"
#include "bolt/nn/nn_parallel_scheduler.h"
#include "nn_test_util.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <vector>

namespace {

using namespace bolt::nn;
using nn_test::rand_vec;

struct Problem {
    uint32_t tq, tk, dim, heads;
    std::vector<float> q, kv, out;  // kv holds k then v columns (ld = 2*dim)
    AttnArgs args() {
        AttnArgs a{};
        a.tq = tq;
        a.tk = tk;
        a.dim = dim;
        a.heads = heads;
        a.q = q.data();
        a.ldq = dim + 3;
        a.k = kv.data();
        a.ldk = 2 * dim;
        a.v = kv.data() + dim;
        a.ldv = 2 * dim;
        a.out = out.data();
        a.ldo = dim;
        return a;
    }
};

Problem make(uint32_t tq, uint32_t tk, uint32_t dim, uint32_t heads, uint64_t seed) {
    Problem p{tq, tk, dim, heads, rand_vec(uint64_t{tq} * (dim + 3), seed, -2.0f, 2.0f),
              rand_vec(uint64_t{tk} * 2 * dim, seed + 1, -2.0f, 2.0f), std::vector<float>(uint64_t{tq} * dim)};
    return p;
}

double check(Problem& p) {
    const AttnArgs a = p.args();
    const uint32_t dh = p.dim / p.heads;
    double worst = 0.0;
    std::vector<double> s(p.tk);
    for (uint32_t h = 0; h < p.heads; ++h) {
        for (uint32_t i = 0; i < p.tq; ++i) {
            double mx = -1e300, sum = 0.0;
            for (uint32_t j = 0; j < p.tk; ++j) {
                double d = 0.0;
                for (uint32_t c = 0; c < dh; ++c) d += double{a.q[i * a.ldq + h * dh + c]} * a.k[j * a.ldk + h * dh + c];
                s[j] = d / std::sqrt(static_cast<double>(dh));
                mx = std::fmax(mx, s[j]);
            }
            for (uint32_t j = 0; j < p.tk; ++j) sum += (s[j] = std::exp(s[j] - mx));
            for (uint32_t c = 0; c < dh; ++c) {
                double o = 0.0, mag = 0.0;
                for (uint32_t j = 0; j < p.tk; ++j) {
                    o += s[j] / sum * a.v[j * a.ldv + h * dh + c];
                    mag += s[j] / sum * std::fabs(a.v[j * a.ldv + h * dh + c]);
                }
                worst = std::fmax(worst, std::fabs(p.out[i * a.ldo + h * dh + c] - o) / (mag + 1e-30));
            }
        }
    }
    return worst;
}

bool run(Problem& p, const NnParallel* par) {
    const AttnArgs a = p.args();
    std::vector<float> ws(attention_workspace_floats(a, nn_max_slots(par)));
    return attention(a, ws.data(), ws.size(), par);
}

TEST(NnAttention, SelfAttentionMatchesDoubleReference) {
    Problem p = make(200, 200, 64, 8, 1);  // 200 = 3 full query blocks + a ragged one
    ASSERT_TRUE(run(p, nullptr));
    EXPECT_LT(check(p), 1e-5);
}

TEST(NnAttention, CrossAttentionMatchesDoubleReference) {
    Problem p = make(37, 150, 96, 4, 2);  // tq != tk
    ASSERT_TRUE(run(p, nullptr));
    EXPECT_LT(check(p), 1e-5);
    Problem one = make(5, 1, 8, 1, 3);    // single key: out = v
    ASSERT_TRUE(run(one, nullptr));
    for (uint32_t i = 0; i < 5; ++i) {
        for (uint32_t c = 0; c < 8; ++c) EXPECT_FLOAT_EQ(one.out[i * 8 + c], one.kv[8 + c]);
    }
}

// Scores far past 2^24, where rounding alone moves the exponent by many units:
// the output is still a finite average of V.
TEST(NnAttention, HugeScoresStayFinite) {
    Problem p = make(40, 70, 64, 2, 7);
    for (float& q : p.q) q *= 1e12f;
    ASSERT_TRUE(run(p, nullptr));
    for (float o : p.out) ASSERT_LE(std::fabs(o), 2.0001f);
}

TEST(NnAttention, HtdemucsSizedHeadsMatchReference) {
    Problem p = make(130, 300, 512, 8, 4);
    ASSERT_TRUE(run(p, nullptr));
    EXPECT_LT(check(p), 1e-5);
}

TEST(NnAttention, BitIdenticalForAnySlotCount) {
    Problem p = make(300, 257, 128, 8, 5);
    ASSERT_TRUE(run(p, nullptr));
    const std::vector<float> base = p.out;
    for (uint32_t slots : {2u, 3u, 9u, 40u}) {
        const NnParallel par = nn_test::reverse_par(slots);
        std::fill(p.out.begin(), p.out.end(), 0.0f);
        ASSERT_TRUE(run(p, &par));
        EXPECT_EQ(std::memcmp(p.out.data(), base.data(), base.size() * sizeof(float)), 0) << slots;
    }
    bolt::Scheduler sched;
    ASSERT_TRUE(sched.init(4u));
    const NnParallel par = nn_parallel_from_scheduler(&sched);
    std::fill(p.out.begin(), p.out.end(), 0.0f);
    ASSERT_TRUE(run(p, &par));
    sched.shutdown();
    EXPECT_EQ(std::memcmp(p.out.data(), base.data(), base.size() * sizeof(float)), 0);
}

TEST(NnAttention, RefusesBadArgs) {
    Problem p = make(4, 4, 10, 3, 6);  // dim % heads != 0
    AttnArgs a = p.args();
    EXPECT_FALSE(attention_args_valid(a));
    Problem q = make(4, 4, 8, 2, 7);
    a = q.args();
    std::vector<float> ws(4);
    EXPECT_FALSE(attention(a, ws.data(), ws.size(), nullptr));  // short workspace
}

}  // namespace
