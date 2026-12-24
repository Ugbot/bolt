// test_nn_gemm.cpp — bolt::nn GEMM (MAXX-104) against a double-precision
// reference computed here, across transposes, f16 storage, batches, bias,
// accumulate, prepacked operands, ISA paths and slot counts.

#include "bolt/nn/gemm.h"
#include "bolt/nn/gemm_ref.h"
#include "bolt/nn/nn_parallel_scheduler.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <vector>

namespace {

using namespace bolt::nn;

struct Rng {
    uint64_t s;
    float next() noexcept {  // uniform in [-1, 1)
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<float>((s >> 40) & 0xFFFFFFu) / 8388608.0f - 1.0f;
    }
};

std::vector<float> rand_vec(uint64_t n, uint64_t seed) {
    Rng r{seed * 0x9E3779B97F4A7C15ull + 1u};
    std::vector<float> v(n);
    for (auto& x : v) x = r.next();
    return v;
}

// Logical element (r, c) of a stored matrix.
float at(const std::vector<float>& s, uint64_t ld, bool trans, uint64_t r, uint64_t c) {
    return trans ? s[c * ld + r] : s[r * ld + c];
}

struct Case {
    uint32_t m, n, k;
    bool ta, tb;
};

// Max over C of |c - ref| / sum_k |a_ik * b_kj| (the forward error bound
// scale), computed in double.
double max_scaled_err(const Case& cs, const std::vector<float>& a, uint64_t lda,
                      const std::vector<float>& b, uint64_t ldb, const float* c, uint64_t ldc) {
    double worst = 0.0;
    for (uint32_t i = 0; i < cs.m; ++i) {
        for (uint32_t j = 0; j < cs.n; ++j) {
            double ref = 0.0, mag = 0.0;
            for (uint32_t kk = 0; kk < cs.k; ++kk) {
                const double p = static_cast<double>(at(a, lda, cs.ta, i, kk)) *
                                 static_cast<double>(at(b, ldb, cs.tb, kk, j));
                ref += p;
                mag += std::fabs(p);
            }
            const double e = std::fabs(static_cast<double>(c[i * ldc + j]) - ref) / (mag + 1e-30);
            if (e > worst) worst = e;
        }
    }
    return worst;
}

struct Problem {
    Case cs;
    std::vector<float> a, b, c;
    uint64_t lda, ldb, ldc;
    GemmArgs args() {
        return gemm_args(cs.m, cs.n, cs.k, mat_f32(a.data(), lda, cs.ta), mat_f32(b.data(), ldb, cs.tb),
                         c.data(), ldc);
    }
};

Problem make_problem(Case cs, uint64_t seed) {
    Problem p;
    p.cs = cs;
    p.lda = (cs.ta ? cs.m : cs.k) + 3u;
    p.ldb = (cs.tb ? cs.k : cs.n) + 1u;
    p.ldc = cs.n + 5u;
    p.a = rand_vec((cs.ta ? cs.k : cs.m) * p.lda, seed);
    p.b = rand_vec((cs.tb ? cs.n : cs.k) * p.ldb, seed + 7u);
    p.c.assign(cs.m * p.ldc, -99.0f);
    return p;
}

template <class Isa>
void run(const GemmArgs& g, const NnParallel* par) {
    std::vector<float> ws(gemm_workspace_floats(g) + 1u);
    ASSERT_TRUE(gemm_isa<Isa>(g, ws.data(), ws.size(), par));
}

const Case kCases[] = {
    {1, 1, 1, false, false},     {8, 12, 4, false, false},   {7, 11, 3, false, false},
    {13, 29, 300, false, false}, {64, 64, 64, true, false},  {33, 47, 257, false, true},
    {130, 200, 513, true, true}, {256, 37, 1024, false, true}, {3, 400, 17, false, false},
    {129, 193, 2, true, false},
};

TEST(NnGemm, MatchesDoubleReferenceDefaultIsa) {
    uint64_t seed = 1;
    for (const Case& cs : kCases) {
        Problem p = make_problem(cs, seed++);
        run<DefaultIsa>(p.args(), nullptr);
        const double e = max_scaled_err(cs, p.a, p.lda, p.b, p.ldb, p.c.data(), p.ldc);
        EXPECT_LT(e, 1e-5) << cs.m << "x" << cs.n << "x" << cs.k;
    }
}

TEST(NnGemm, ScalarPathMatchesDoubleReference) {
    uint64_t seed = 100;
    for (const Case& cs : kCases) {
        Problem p = make_problem(cs, seed++);
        run<IsaScalar>(p.args(), nullptr);
        EXPECT_LT(max_scaled_err(cs, p.a, p.lda, p.b, p.ldb, p.c.data(), p.ldc), 1e-5);
    }
}

// SME2 where the machine has it, against NEON: the same bits, so a render
// does not depend on which one ran.
TEST(NnGemm, Sme2IsBitIdenticalToNeon) {
#if BOLT_NN_HAS_SME2
    if (!gemm_sme2_available()) GTEST_SKIP() << "no SME2 on this machine";
    uint64_t seed = 200;
    std::vector<Case> cases(std::begin(kCases), std::end(kCases));
    for (uint32_t m : {1u, 15u, 16u, 17u, 31u, 32u, 33u, 48u, 49u}) {
        for (uint32_t n : {1u, 16u, 31u, 33u, 48u, 49u, 64u, 95u}) cases.push_back(Case{m, n, 260, false, false});
    }
    for (const Case& cs : cases) {
        for (bool accumulate : {false, true}) {
            Problem p = make_problem(cs, seed++);
            p.a[p.a.size() / 2] = 1e-42f;  // a subnormal
            GemmArgs g = p.args();
            g.accumulate = accumulate;
            run<IsaNeon>(g, nullptr);
            const std::vector<float> want = p.c;
            std::fill(p.c.begin(), p.c.end(), -99.0f);
            run<IsaSme2>(g, nullptr);
            ASSERT_EQ(std::memcmp(p.c.data(), want.data(), want.size() * sizeof(float)), 0)
                << cs.m << "x" << cs.n << "x" << cs.k << (accumulate ? " accumulate" : "");
        }
    }
#else
    GTEST_SKIP() << "built without SME2";
#endif
}

TEST(NnGemm, GemmRefMatchesDoubleReference) {
    Problem p = make_problem(Case{37, 41, 333, true, false}, 5);
    ASSERT_TRUE(gemm_ref(p.args()));
    EXPECT_LT(max_scaled_err(p.cs, p.a, p.lda, p.b, p.ldb, p.c.data(), p.ldc), 1e-5);
}

TEST(NnGemm, LdcPaddingIsUntouched) {
    Problem p = make_problem(Case{19, 23, 40, false, false}, 9);
    run<DefaultIsa>(p.args(), nullptr);
    for (uint32_t i = 0; i < p.cs.m; ++i) {
        for (uint64_t j = p.cs.n; j < p.ldc; ++j) EXPECT_EQ(p.c[i * p.ldc + j], -99.0f);
    }
}

TEST(NnGemm, F16StorageMatchesWidenedF32) {
    const Case cs{45, 70, 129, false, true};
    Problem p = make_problem(cs, 11);
    std::vector<uint16_t> bh(p.b.size());
    for (size_t i = 0; i < p.b.size(); ++i) {
        bh[i] = float_to_half(p.b[i]);
        p.b[i] = half_to_float(bh[i]);  // the reference sees the rounded weights
    }
    GemmArgs g = p.args();
    g.b = mat_f16(bh.data(), p.ldb, true);
    run<DefaultIsa>(g, nullptr);
    EXPECT_LT(max_scaled_err(cs, p.a, p.lda, p.b, p.ldb, p.c.data(), p.ldc), 1e-5);
}

TEST(NnGemm, HalfConversionRoundTripsAndRounds) {
    for (uint32_t h = 0; h < 0x10000u; ++h) {
        const uint16_t hv = static_cast<uint16_t>(h);
        const float f = half_to_float(hv);
        if (f != f) continue;  // NaN
        EXPECT_EQ(float_to_half(f), hv) << h;
    }
    EXPECT_EQ(half_to_float(0x3C00u), 1.0f);
    EXPECT_EQ(half_to_float(0x0001u), std::ldexp(1.0f, -24));
    EXPECT_EQ(float_to_half(1.0f + std::ldexp(1.0f, -11)), 0x3C00u);  // tie to even
    EXPECT_EQ(float_to_half(1.0f + 3.0f * std::ldexp(1.0f, -11)), 0x3C02u);
    EXPECT_EQ(float_to_half(70000.0f), 0x7C00u);
}

TEST(NnGemm, BatchAccumulateAndBias) {
    const uint32_t m = 21, n = 34, k = 50, batch = 3;
    std::vector<float> a = rand_vec(uint64_t{batch} * m * k, 21);
    std::vector<float> b = rand_vec(uint64_t{k} * n, 22);  // shared across batch
    std::vector<float> c0 = rand_vec(uint64_t{batch} * m * n, 23);
    std::vector<float> bias = rand_vec(uint64_t{batch} * m, 24);
    std::vector<float> c = c0;
    GemmArgs g = gemm_args(m, n, k, mat_f32(a.data(), k), mat_f32(b.data(), n), c.data(), n);
    g.batch = batch;
    g.stride_a = uint64_t{m} * k;
    g.stride_c = uint64_t{m} * n;
    g.bias = bias.data();
    g.bias_mode = BiasMode::PerRow;
    g.stride_bias = m;
    g.accumulate = true;
    run<DefaultIsa>(g, nullptr);
    for (uint32_t bi = 0; bi < batch; ++bi) {
        for (uint32_t i = 0; i < m; ++i) {
            for (uint32_t j = 0; j < n; ++j) {
                double ref = c0[(bi * m + i) * n + j] + double{bias[bi * m + i]};
                for (uint32_t kk = 0; kk < k; ++kk) ref += double{a[(bi * m + i) * k + kk]} * b[kk * n + j];
                EXPECT_NEAR(c[(bi * m + i) * n + j], ref, 2e-5);
            }
        }
    }
}

TEST(NnGemm, PerColBiasAndZeroK) {
    const uint32_t m = 5, n = 9;
    std::vector<float> bias = rand_vec(n, 31);
    std::vector<float> c(m * n, 7.0f);
    float dummy = 0.0f;
    GemmArgs g = gemm_args(m, n, 0, mat_f32(&dummy, 1), mat_f32(&dummy, n), c.data(), n);
    g.bias = bias.data();
    g.bias_mode = BiasMode::PerCol;
    EXPECT_EQ(gemm_workspace_floats(g), 0u);
    ASSERT_TRUE(gemm(g, nullptr, 0, nullptr));
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < n; ++j) EXPECT_EQ(c[i * n + j], bias[j]);
    }
}

TEST(NnGemm, PrepackedIsBitIdenticalToPackedPerCall) {
    const Case cs{77, 150, 300, false, true};
    Problem p = make_problem(cs, 41);
    run<DefaultIsa>(p.args(), nullptr);
    std::vector<float> pa(gemm_packed_a_floats(cs.m, cs.k));
    std::vector<float> pb(gemm_packed_b_floats(cs.k, cs.n));
    gemm_pack_a(mat_f32(p.a.data(), p.lda, cs.ta), cs.m, cs.k, pa.data(), nullptr);
    gemm_pack_b(mat_f32(p.b.data(), p.ldb, cs.tb), cs.k, cs.n, pb.data(), nullptr);
    std::vector<float> c2(p.c.size(), -99.0f);
    GemmArgs g = p.args();
    g.c = c2.data();
    g.packed_a = pa.data();
    g.packed_b = pb.data();
    EXPECT_EQ(gemm_workspace_floats(g), 0u);
    ASSERT_TRUE(gemm(g, nullptr, 0, nullptr));
    EXPECT_EQ(std::memcmp(c2.data(), p.c.data(), c2.size() * sizeof(float)), 0);
}

// Runs every slot inline, in reverse order: a stand-in for any interleaving.
void reverse_run(void*, NnSlotFn fn, void* ctx, uint32_t num_slots) noexcept {
    for (uint32_t s = num_slots; s-- > 0u;) fn(ctx, s, num_slots);
}

TEST(NnGemm, BitIdenticalForAnySlotCountAndOrder) {
    const Case cs{300, 500, 700, false, true};
    Problem p = make_problem(cs, 51);
    run<DefaultIsa>(p.args(), nullptr);
    const std::vector<float> want = p.c;
    for (uint32_t slots : {2u, 3u, 5u, 16u, 64u}) {
        NnParallel par{nullptr, &reverse_run, slots};
        std::fill(p.c.begin(), p.c.end(), -99.0f);
        run<DefaultIsa>(p.args(), &par);
        EXPECT_EQ(std::memcmp(p.c.data(), want.data(), want.size() * sizeof(float)), 0) << slots;
    }
    for (uint32_t workers : {2u, 4u, 8u}) {
        bolt::Scheduler sched;
        ASSERT_TRUE(sched.init(workers));
        const NnParallel par = nn_parallel_from_scheduler(&sched);
        std::fill(p.c.begin(), p.c.end(), -99.0f);
        run<DefaultIsa>(p.args(), &par);
        sched.shutdown();
        EXPECT_EQ(std::memcmp(p.c.data(), want.data(), want.size() * sizeof(float)), 0) << workers;
    }
}

TEST(NnGemm, OneWorkerSchedulerRunsInline) {
    bolt::Scheduler sched;
    ASSERT_TRUE(sched.init(1u));
    const NnParallel par = nn_parallel_from_scheduler(&sched);
    EXPECT_EQ(par.run, nullptr);
    EXPECT_EQ(nn_slots_for(&par, 1000u), 1u);
    sched.shutdown();
}

TEST(NnGemm, RefusesInvalidArgs) {
    std::vector<float> a(16), b(16), c(16), ws(64);
    GemmArgs g = gemm_args(4, 4, 4, mat_f32(a.data(), 4), mat_f32(b.data(), 4), c.data(), 4);
    EXPECT_TRUE(gemm_args_valid(g));
    GemmArgs bad = g;
    bad.ldc = 3;
    EXPECT_FALSE(gemm_args_valid(bad));
    bad = g;
    bad.b.ld = 2;
    EXPECT_FALSE(gemm_args_valid(bad));
    bad = g;
    bad.bias_mode = BiasMode::PerRow;
    EXPECT_FALSE(gemm_args_valid(bad));
    EXPECT_FALSE(gemm(g, ws.data(), 1u, nullptr));  // short workspace
}

}  // namespace
