// test_nn_activation_nan.cpp — NaN propagation through bolt::nn exp_f32,
// tanh_f32, sigmoid_f32 and softmax (BOLT-NN-CPU review).
//
// exp_f32 used to cast floor(NaN) to int32_t, which is undefined behaviour.
// At runtime arm64 and x86_64 still produced NaN, but when the compiler could
// see the NaN it folded tanh_f32(NAN) to -0 or a denormal (clang -O1/-O2),
// silently replacing a NaN in a model with a near-zero value.
//
// The checks run twice: on NaN literals the optimiser can fold, and on NaN
// read through a volatile so it cannot. Where the compiler supports it, this
// target is built with -fsanitize=float-cast-overflow in trap mode
// (tests/CMakeLists.txt), so the old code aborts here in every build type,
// not only in optimised or UBSan builds.

#include "bolt/nn/activation.h"
#include "bolt/nn/softmax.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

namespace {

using namespace bolt::nn;

float runtime_nan() noexcept {
    static volatile float v = std::numeric_limits<float>::quiet_NaN();
    return v;
}

TEST(NnActivationNan, ExpOfNanIsNan) {
    EXPECT_TRUE(std::isnan(exp_f32(NAN)));
    EXPECT_TRUE(std::isnan(exp_f32(-NAN)));
    EXPECT_TRUE(std::isnan(exp_f32(runtime_nan())));
}

TEST(NnActivationNan, TanhOfNanIsNan) {
    EXPECT_TRUE(std::isnan(tanh_f32(NAN)));
    EXPECT_TRUE(std::isnan(tanh_f32(runtime_nan())));
}

TEST(NnActivationNan, SigmoidOfNanIsNan) {
    EXPECT_TRUE(std::isnan(sigmoid_f32(NAN)));
    EXPECT_TRUE(std::isnan(sigmoid_f32(runtime_nan())));
}

TEST(NnActivationNan, KernelsPassNanThrough) {
    const float in[4] = {0.5f, NAN, -2.0f, runtime_nan()};
    float out[4];
    tanh_act(in, out, 4);
    EXPECT_FALSE(std::isnan(out[0]));
    EXPECT_TRUE(std::isnan(out[1]));
    EXPECT_FALSE(std::isnan(out[2]));
    EXPECT_TRUE(std::isnan(out[3]));
    sigmoid(in, out, 4);
    EXPECT_FALSE(std::isnan(out[0]));
    EXPECT_TRUE(std::isnan(out[1]));
    EXPECT_FALSE(std::isnan(out[2]));
    EXPECT_TRUE(std::isnan(out[3]));
}

// The clamp edges still behave: the boundary value itself goes through the
// polynomial, -inf gives 0, +inf gives +inf.
TEST(NnActivationNan, ClampEdgesUnchanged) {
    const float lo = -87.3365447505531f, hi = 88.3762626647949f;
    EXPECT_GT(exp_f32(lo), 0.0f);
    EXPECT_NEAR(exp_f32(lo), std::exp(static_cast<double>(lo)), 1e-6 * std::exp(static_cast<double>(lo)));
    EXPECT_NEAR(exp_f32(hi), std::exp(static_cast<double>(hi)), 1e-6 * std::exp(static_cast<double>(hi)));
    EXPECT_EQ(exp_f32(std::nextafter(lo, -INFINITY)), 0.0f);
    EXPECT_TRUE(std::isinf(exp_f32(std::nextafter(hi, INFINITY))));
    EXPECT_EQ(exp_f32(-INFINITY), 0.0f);
    EXPECT_TRUE(std::isinf(exp_f32(INFINITY)));
}

// softmax_row documents that an all -inf row comes out all NaN (as torch).
TEST(NnActivationNan, SoftmaxAllNegInfRowIsNan) {
    for (uint32_t n : {1u, 3u, 8u, 13u}) {
        float x[13], y[13];
        for (uint32_t j = 0; j < n; ++j) x[j] = -INFINITY;
        softmax_row(x, y, n, 1.0f);
        for (uint32_t j = 0; j < n; ++j) EXPECT_TRUE(std::isnan(y[j])) << "n=" << n << " j=" << j;
    }
    const float row[3] = {1.0f, runtime_nan(), 2.0f};
    float out[3];
    softmax_row(row, out, 3, 1.0f);
    EXPECT_TRUE(std::isnan(out[0]) && std::isnan(out[1]) && std::isnan(out[2]));
}

}  // namespace
