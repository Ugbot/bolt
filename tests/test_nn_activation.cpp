// test_nn_activation.cpp — bolt::nn elementwise kernels, softmax and the
// HTDemucs positional embeddings (MAXX-105) against double-precision
// references and known values.

#include "bolt/nn/activation.h"
#include "bolt/nn/posenc.h"
#include "bolt/nn/softmax.h"
#include "nn_test_util.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <vector>

namespace {

using namespace bolt::nn;
using nn_test::rand_vec;

TEST(NnActivation, ExpMatchesLibm) {
    double worst = 0.0;
    for (int i = -870000; i <= 880000; ++i) {
        const float x = static_cast<float>(i) * 1e-4f;
        const double want = std::exp(static_cast<double>(x));
        worst = std::fmax(worst, std::fabs(exp_f32(x) - want) / want);
    }
    EXPECT_LT(worst, 3e-7);
    EXPECT_EQ(exp_f32(0.0f), 1.0f);
    EXPECT_EQ(exp_f32(-100.0f), 0.0f);
    EXPECT_TRUE(std::isinf(exp_f32(100.0f)));
    EXPECT_EQ(exp_f32(-INFINITY), 0.0f);
}

TEST(NnActivation, Exp2MatchesLibm) {
    double worst = 0.0;
    for (int i = -1260000; i <= 1; ++i) {
        const float x = static_cast<float>(i) * 1e-4f;
        const double want = std::exp2(static_cast<double>(x));
        worst = std::fmax(worst, std::fabs(exp2_f32(x) - want) / want);
    }
    EXPECT_LT(worst, 3e-7);
    EXPECT_EQ(exp2_f32(0.0f), 1.0f);
    EXPECT_EQ(exp2_f32(-3.0f), 0.125f);
    EXPECT_EQ(exp2_f32(-INFINITY), std::ldexp(1.0f, -126));
    EXPECT_EQ(exp2_f32(1e9f), 2.0f);
    EXPECT_TRUE(std::isnan(exp2_f32(NAN)));
}

TEST(NnActivation, ErfTanhSigmoidMatchLibm) {
    double we = 0.0, wt = 0.0, ws = 0.0;
    for (int i = -100000; i <= 100000; ++i) {
        const float x = static_cast<float>(i) * 1e-4f;
        const double xd = x;
        we = std::fmax(we, std::fabs(erf_f32(x) - std::erf(xd)));
        wt = std::fmax(wt, std::fabs(tanh_f32(x) - std::tanh(xd)) / std::fmax(std::fabs(std::tanh(xd)), 1e-30));
        const double sg = 1.0 / (1.0 + std::exp(-xd));
        ws = std::fmax(ws, std::fabs(sigmoid_f32(x) - sg) / sg);
    }
    EXPECT_LT(we, 5e-7);  // a few float ulps of 1
    EXPECT_LT(wt, 1e-6);
    EXPECT_LT(ws, 1e-6);
    EXPECT_EQ(erf_f32(0.0f), 0.0f);
    EXPECT_EQ(tanh_f32(0.0f), 0.0f);
    EXPECT_EQ(sigmoid_f32(0.0f), 0.5f);
    EXPECT_EQ(erf_f32(9.0f), 1.0f);
}

TEST(NnActivation, GeluIsTorchExactForm) {
    // torch.nn.GELU()(x) = 0.5 x (1 + erf(x / sqrt 2)). For x << 0 the
    // 1 + erf term cancels in float (torch's float GELU does the same), so the
    // bound is relative plus |x| times erf's absolute error.
    double worst = 0.0;
    for (int i = -80000; i <= 80000; ++i) {
        const float x = static_cast<float>(i) * 1e-4f;
        const double want = 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0)));
        const double tol = 1e-5 * std::fabs(want) + 5e-7 * std::fabs(x);
        worst = std::fmax(worst, std::fabs(gelu_f32(x) - want) / (tol + 1e-30));
    }
    EXPECT_LT(worst, 1.0);
    EXPECT_NEAR(gelu_f32(1.0f), 0.8413447460685429, 1e-6);
    EXPECT_NEAR(gelu_f32(-1.0f), -0.15865525393145707, 1e-6);
    std::vector<float> v = {-2.0f, 0.0f, 3.0f};
    gelu(v.data(), v.data(), v.size());  // in place
    EXPECT_NEAR(v[2], 2.9959502743, 1e-6);
}

TEST(NnActivation, GluLayerScaleAndBasics) {
    const uint32_t c = 4, l = 5;
    const auto x = rand_vec(2 * c * l, 5, -4.0f, 4.0f);
    std::vector<float> y(c * l);
    glu(x.data(), x.data() + c * l, y.data(), c * l);  // torch.nn.GLU(dim=1) on [2C][L]
    for (uint32_t i = 0; i < c * l; ++i) {
        EXPECT_NEAR(y[i], x[i] / (1.0 + std::exp(-double{x[c * l + i]})), 1e-6);
    }
    const auto s = rand_vec(c, 6);
    std::vector<float> r(c * l), q(c * l);
    scale_rows(x.data(), s.data(), r.data(), c, l);
    scale_cols(x.data(), s.data(), q.data(), l, c);
    for (uint32_t i = 0; i < c * l; ++i) {
        EXPECT_EQ(r[i], x[i] * s[i / l]);
        EXPECT_EQ(q[i], x[i] * s[i % c]);
    }
    std::vector<float> a(3), b = {1, 2, 3}, d = {4, 5, 6};
    add(b.data(), d.data(), a.data(), 3);
    EXPECT_EQ(a[2], 9.0f);
    mul(b.data(), d.data(), a.data(), 3);
    EXPECT_EQ(a[1], 10.0f);
    scale(b.data(), 0.5f, a.data(), 3);
    EXPECT_EQ(a[0], 0.5f);
}

TEST(NnSoftmax, MatchesDoubleReference) {
    const uint32_t rows = 9, n = 2689, ld = 2700;
    const auto x = rand_vec(rows * ld, 7, -30.0f, 30.0f);
    std::vector<float> y(rows * ld);
    softmax_rows(x.data(), ld, y.data(), ld, rows, n, 0.125f);
    for (uint32_t r = 0; r < rows; ++r) {
        double mx = -1e300, sum = 0.0;
        for (uint32_t j = 0; j < n; ++j) mx = std::fmax(mx, 0.125 * x[r * ld + j]);
        for (uint32_t j = 0; j < n; ++j) sum += std::exp(0.125 * x[r * ld + j] - mx);
        double rs = 0.0;
        for (uint32_t j = 0; j < n; ++j) {
            const double want = std::exp(0.125 * x[r * ld + j] - mx) / sum;
            EXPECT_NEAR(y[r * ld + j], want, 1e-5 * want + 1e-12);
            rs += y[r * ld + j];
        }
        EXPECT_NEAR(rs, 1.0, 1e-5);
    }
    const float one[3] = {5.0f, 5.0f, 5.0f};
    float out[3];
    softmax_row(one, out, 3, 1.0f);
    EXPECT_FLOAT_EQ(out[0], 1.0f / 3.0f);
}

TEST(NnSoftmax, ParallelIsBitIdentical) {
    const uint32_t rows = 200, n = 333;
    const auto x = rand_vec(rows * n, 8, -5.0f, 5.0f);
    std::vector<float> base(rows * n);
    softmax_rows(x.data(), n, base.data(), n, rows, n, 1.0f);
    for (uint32_t slots : {2u, 3u, 16u}) {
        const NnParallel par = nn_test::reverse_par(slots);
        std::vector<float> y = x;
        softmax_rows_parallel(y.data(), n, y.data(), n, rows, n, 1.0f, &par);
        EXPECT_EQ(std::memcmp(y.data(), base.data(), y.size() * sizeof(float)), 0);
    }
}

TEST(NnPosEnc, SinEmbeddingMatchesDemucsFormula) {
    const uint32_t len = 2688, dim = 512, shift = 3;
    std::vector<float> pe(len * dim);
    ASSERT_TRUE(sin_embedding(pe.data(), len, dim, shift, 10000.0f));
    for (uint32_t t = 0; t < len; t += 97) {
        for (uint32_t i = 0; i < dim / 2; i += 13) {
            // float32 pipeline: ratio, power and phase rounded to float.
            const float ratio = static_cast<float>(i) / static_cast<float>(dim / 2 - 1);
            const float denom = static_cast<float>(std::pow(10000.0, double{ratio}));
            const float phase = static_cast<float>(shift + t) / denom;
            EXPECT_NEAR(pe[t * dim + i], std::cos(double{phase}), 1e-6);
            EXPECT_NEAR(pe[t * dim + dim / 2 + i], std::sin(double{phase}), 1e-6);
        }
    }
    EXPECT_EQ(pe[0 * dim + dim / 2 - 1], static_cast<float>(std::cos(3.0 / 10000.0)));
    EXPECT_FALSE(sin_embedding(pe.data(), 4, 5, 0, 10000.0f));
}

TEST(NnPosEnc, Sin2dEmbeddingMatchesDemucsFormula) {
    const uint32_t d = 512, h = 8, w = 336;
    std::vector<float> pe(uint64_t{d} * h * w);
    ASSERT_TRUE(sin_embedding_2d(pe.data(), d, h, w, 10000.0f));
    const uint32_t half = d / 2;
    const float coef = static_cast<float>(-(std::log(10000.0) / half));
    for (uint32_t k = 0; k < half / 2; k += 11) {
        const float div = static_cast<float>(std::exp(double{static_cast<float>(2 * k) * coef}));
        for (uint32_t y = 0; y < h; y += 3) {
            for (uint32_t x = 0; x < w; x += 41) {
                const uint64_t at = uint64_t{y} * w + x, plane = uint64_t{h} * w;
                const double pw = static_cast<float>(x) * div, ph = static_cast<float>(y) * div;
                EXPECT_NEAR(pe[(2 * k) * plane + at], std::sin(pw), 1e-6);
                EXPECT_NEAR(pe[(2 * k + 1) * plane + at], std::cos(pw), 1e-6);
                EXPECT_NEAR(pe[(half + 2 * k) * plane + at], std::sin(ph), 1e-6);
                EXPECT_NEAR(pe[(half + 2 * k + 1) * plane + at], std::cos(ph), 1e-6);
            }
        }
    }
    EXPECT_EQ(pe[0], 0.0f);                  // sin(0)
    EXPECT_EQ(pe[uint64_t{h} * w], 1.0f);    // cos(0)
}

}  // namespace
