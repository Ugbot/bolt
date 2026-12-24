// test_nn_conv.cpp — bolt::nn conv1d / conv2d / conv_transpose1d / 2d
// (MAXX-105) against direct double-precision convolutions written here, with
// the shapes HTDemucs uses (stride-4 K=8 encoders, dilated K=3 DConv, 1x1
// rewrites, (8,1)-kernel freq convs, transposed decoders) plus groups,
// padding, output_padding, prepacked and f16 weights, and slot invariance.

#include "bolt/nn/conv.h"
#include "bolt/nn/conv_blocked.h"
#include "nn_test_util.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <vector>

namespace {

using namespace bolt::nn;
using nn_test::rand_vec;

// Direct conv2d in double. Returns y [Cout][Ho][Wo] and the per-output sum of
// |terms| (error scale).
void ref_conv(const ConvShape& s, const std::vector<float>& x, const std::vector<float>& w,
              const float* bias, std::vector<double>* y, std::vector<double>* mag) {
    const uint32_t ho = conv_out_h(s), wo = conv_out_w(s), cig = s.cin / s.groups, cog = s.cout / s.groups;
    y->assign(uint64_t{s.cout} * ho * wo, 0.0);
    mag->assign(y->size(), 0.0);
    for (uint32_t co = 0; co < s.cout; ++co) {
        const uint32_t g = co / cog;
        for (uint32_t oh = 0; oh < ho; ++oh) {
            for (uint32_t ow = 0; ow < wo; ++ow) {
                double acc = bias != nullptr ? bias[co] : 0.0, m = std::fabs(acc);
                for (uint32_t c = 0; c < cig; ++c) {
                    for (uint32_t ki = 0; ki < s.kh; ++ki) {
                        for (uint32_t kj = 0; kj < s.kw; ++kj) {
                            const int64_t ih = int64_t{oh} * s.sh + int64_t{ki} * s.dh - s.ph;
                            const int64_t iw = int64_t{ow} * s.sw + int64_t{kj} * s.dw - s.pw;
                            if (ih < 0 || iw < 0 || ih >= s.h || iw >= s.w) continue;
                            const double p = double{x[((g * cig + c) * uint64_t{s.h} + uint64_t(ih)) * s.w + uint64_t(iw)]} *
                                             w[((uint64_t{co} * cig + c) * s.kh + ki) * s.kw + kj];
                            acc += p;
                            m += std::fabs(p);
                        }
                    }
                }
                (*y)[(uint64_t{co} * ho + oh) * wo + ow] = acc;
                (*mag)[(uint64_t{co} * ho + oh) * wo + ow] = m;
            }
        }
    }
}

// Direct transposed conv2d in double (scatter form).
void ref_conv_t(const ConvShape& s, const std::vector<float>& x, const std::vector<float>& w,
                const float* bias, std::vector<double>* y, std::vector<double>* mag) {
    const uint32_t ho = conv_transpose_out_h(s), wo = conv_transpose_out_w(s);
    const uint32_t cig = s.cin / s.groups, cog = s.cout / s.groups;
    y->assign(uint64_t{s.cout} * ho * wo, 0.0);
    mag->assign(y->size(), 0.0);
    for (uint32_t co = 0; co < s.cout; ++co) {
        for (uint64_t i = 0; i < uint64_t{ho} * wo; ++i) {
            (*y)[co * uint64_t{ho} * wo + i] = bias != nullptr ? bias[co] : 0.0;
            (*mag)[co * uint64_t{ho} * wo + i] = std::fabs((*y)[co * uint64_t{ho} * wo + i]);
        }
    }
    for (uint32_t ci = 0; ci < s.cin; ++ci) {
        const uint32_t g = ci / cig;
        for (uint32_t col = 0; col < cog; ++col) {
            const uint32_t co = g * cog + col;
            for (uint32_t ih = 0; ih < s.h; ++ih) {
                for (uint32_t iw = 0; iw < s.w; ++iw) {
                    for (uint32_t ki = 0; ki < s.kh; ++ki) {
                        for (uint32_t kj = 0; kj < s.kw; ++kj) {
                            const int64_t oh = int64_t{ih} * s.sh + int64_t{ki} * s.dh - s.ph;
                            const int64_t ow = int64_t{iw} * s.sw + int64_t{kj} * s.dw - s.pw;
                            if (oh < 0 || ow < 0 || oh >= ho || ow >= wo) continue;
                            const double p = double{x[(uint64_t{ci} * s.h + ih) * s.w + iw]} *
                                             w[((uint64_t{ci} * cog + col) * s.kh + ki) * s.kw + kj];
                            (*y)[(uint64_t{co} * ho + uint64_t(oh)) * wo + uint64_t(ow)] += p;
                            (*mag)[(uint64_t{co} * ho + uint64_t(oh)) * wo + uint64_t(ow)] += std::fabs(p);
                        }
                    }
                }
            }
        }
    }
}

double max_err(const std::vector<float>& got, const std::vector<double>& want, const std::vector<double>& mag) {
    double worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        worst = std::fmax(worst, std::fabs(got[i] - want[i]) / (mag[i] + 1e-30));
    }
    return worst;
}

ConvShape shape2d(uint32_t cin, uint32_t cout, uint32_t h, uint32_t w, uint32_t kh, uint32_t kw, uint32_t sh,
                  uint32_t sw, uint32_t ph, uint32_t pw, uint32_t groups) {
    return ConvShape{cin, cout, h, w, kh, kw, sh, sw, ph, pw, 1u, 1u, 0u, 0u, groups};
}

void check_forward(const ConvShape& s, uint64_t seed, const NnParallel* par = nullptr) {
    const uint32_t cig = s.cin / s.groups;
    const auto x = rand_vec(uint64_t{s.cin} * s.h * s.w, seed);
    const auto w = rand_vec(uint64_t{s.cout} * cig * s.kh * s.kw, seed + 1);
    const auto bias = rand_vec(s.cout, seed + 2);
    std::vector<float> y(uint64_t{s.cout} * conv_out_h(s) * conv_out_w(s));
    std::vector<float> ws(conv_workspace_floats(s, false));
    ASSERT_TRUE(conv2d(s, x.data(), mat_f32(w.data(), 0), nullptr, bias.data(), y.data(), ws.data(), ws.size(), par));
    std::vector<double> want, mag;
    ref_conv(s, x, w, bias.data(), &want, &mag);
    EXPECT_LT(max_err(y, want, mag), 1e-5) << s.cin << "->" << s.cout << " k" << s.kh << "x" << s.kw;
    // Prepacked weights: same bits.
    std::vector<float> pw(conv_packed_weight_floats(s)), y2(y.size());
    ASSERT_TRUE(conv_prepack_weights(s, mat_f32(w.data(), 0), pw.data(), par));
    std::vector<float> ws2(conv_workspace_floats(s, true));
    ASSERT_TRUE(conv2d(s, x.data(), MatView{}, pw.data(), bias.data(), y2.data(), ws2.data(), ws2.size(), par));
    EXPECT_EQ(std::memcmp(y.data(), y2.data(), y.size() * sizeof(float)), 0);
    // The blocked version (conv_blocked.h): same bits, for any slot count.
    for (uint32_t slots : {1u, 3u}) {
        const NnParallel some = nn_test::reverse_par(slots);
        std::vector<float> ws3(conv_blocked_workspace_floats(s, slots)), y3(y.size());
        ASSERT_TRUE(conv2d_blocked(s, x.data(), mat_f32(w.data(), 0), bias.data(), y3.data(), ws3.data(), ws3.size(), &some));
        EXPECT_EQ(std::memcmp(y.data(), y3.data(), y.size() * sizeof(float)), 0) << slots;
        EXPECT_FALSE(conv2d_blocked(s, x.data(), mat_f32(w.data(), 0), bias.data(), y3.data(), ws3.data(), ws3.size() - 1u, &some));
    }
}

TEST(NnConv, Conv1dDemucsShapes) {
    check_forward(conv1d_shape(2, 48, 4000, 8, 4, 0, 1, 1), 1);       // time encoder 0
    check_forward(conv1d_shape(48, 96, 1000, 8, 4, 2, 1, 1), 2);      // with padding
    check_forward(conv1d_shape(48, 12, 333, 3, 1, 1, 1, 1), 3);       // DConv K=3
    check_forward(conv1d_shape(48, 12, 333, 3, 1, 2, 2, 1), 4);       // dilation 2
    check_forward(conv1d_shape(12, 96, 333, 1, 1, 0, 1, 1), 5);       // 1x1 rewrite (pointwise)
    check_forward(conv1d_shape(16, 24, 100, 5, 2, 2, 3, 4), 6);       // groups + dilation + stride
}

TEST(NnConv, Conv2dDemucsShapes) {
    check_forward(shape2d(4, 48, 2048, 9, 8, 1, 4, 1, 2, 0, 1), 11);  // freq encoder (8,1)/(4,1)
    check_forward(shape2d(6, 10, 17, 13, 3, 3, 1, 1, 1, 1, 1), 12);   // 3x3 same
    check_forward(shape2d(8, 8, 15, 11, 3, 2, 2, 3, 1, 0, 2), 13);    // grouped, strided
    check_forward(shape2d(20, 30, 7, 9, 1, 1, 1, 1, 0, 0, 1), 14);    // pointwise 2-D
    check_forward(shape2d(40, 50, 9, 61, 3, 3, 1, 1, 1, 1, 1), 15);   // taps past one KC slice, two NC blocks
    check_forward(shape2d(2, 3, 5, 4, 7, 9, 2, 5, 3, 4, 1), 16);      // kernel wider than the image
}

void check_transpose(const ConvShape& s, uint64_t seed, const NnParallel* par = nullptr) {
    const uint32_t cog = s.cout / s.groups;
    const auto x = rand_vec(uint64_t{s.cin} * s.h * s.w, seed);
    const auto w = rand_vec(uint64_t{s.cin} * cog * s.kh * s.kw, seed + 1);
    const auto bias = rand_vec(s.cout, seed + 2);
    std::vector<float> y(uint64_t{s.cout} * conv_transpose_out_h(s) * conv_transpose_out_w(s));
    std::vector<float> ws(conv_transpose_workspace_floats(s, false));
    ASSERT_TRUE(conv_transpose2d(s, x.data(), mat_f32(w.data(), 0), nullptr, bias.data(), y.data(), ws.data(),
                                 ws.size(), par));
    std::vector<double> want, mag;
    ref_conv_t(s, x, w, bias.data(), &want, &mag);
    EXPECT_LT(max_err(y, want, mag), 1e-5) << s.cin << "->" << s.cout;
    std::vector<float> pw(conv_transpose_packed_weight_floats(s)), y2(y.size());
    ASSERT_TRUE(conv_transpose_prepack_weights(s, mat_f32(w.data(), 0), pw.data(), par));
    std::vector<float> ws2(conv_transpose_workspace_floats(s, true));
    ASSERT_TRUE(conv_transpose2d(s, x.data(), MatView{}, pw.data(), bias.data(), y2.data(), ws2.data(),
                                 ws2.size(), par));
    EXPECT_EQ(std::memcmp(y.data(), y2.data(), y.size() * sizeof(float)), 0);
}

TEST(NnConv, ConvTransposeDemucsShapes) {
    check_transpose(conv1d_shape(96, 48, 250, 8, 4, 0, 1, 1), 21);    // time decoder
    check_transpose(shape2d(96, 48, 128, 9, 8, 1, 4, 1, 0, 0, 1), 22); // freq decoder (8,1)/(4,1)
    ConvShape s = conv1d_shape(12, 6, 40, 5, 3, 2, 2, 3);              // groups, dilation
    s.opw = 1;                                                          // output_padding
    check_transpose(s, 23);
    check_transpose(shape2d(4, 6, 5, 7, 3, 3, 2, 2, 1, 1, 2), 24);
}

TEST(NnConv, F16WeightsMatchRoundedF32) {
    const ConvShape s = conv1d_shape(16, 32, 200, 8, 4, 0, 1, 1);
    const auto x = rand_vec(16 * 200, 31);
    auto w = rand_vec(32 * 16 * 8, 32);
    std::vector<uint16_t> wh(w.size());
    for (size_t i = 0; i < w.size(); ++i) {
        wh[i] = float_to_half(w[i]);
        w[i] = half_to_float(wh[i]);
    }
    std::vector<float> y(32 * conv_out_w(s)), ws(conv_workspace_floats(s, false));
    ASSERT_TRUE(conv1d(s, x.data(), mat_f16(wh.data(), 0), nullptr, nullptr, y.data(), ws.data(), ws.size(), nullptr));
    std::vector<double> want, mag;
    ref_conv(s, x, w, nullptr, &want, &mag);
    EXPECT_LT(max_err(y, want, mag), 1e-5);
}

TEST(NnConv, BitIdenticalForAnySlotCount) {
    const ConvShape s = conv1d_shape(48, 96, 2000, 8, 4, 0, 1, 1);
    const ConvShape t = conv1d_shape(96, 48, 500, 8, 4, 0, 1, 1);
    const auto x = rand_vec(48 * 2000, 41), w = rand_vec(96 * 48 * 8, 42), b = rand_vec(96, 43);
    std::vector<float> base(96 * conv_out_w(s)), ws(conv_workspace_floats(s, false));
    std::vector<float> tbase(48 * conv_transpose_out_w(t)), tws(conv_transpose_workspace_floats(t, false));
    ASSERT_TRUE(conv1d(s, x.data(), mat_f32(w.data(), 0), nullptr, b.data(), base.data(), ws.data(), ws.size(), nullptr));
    ASSERT_TRUE(conv_transpose1d(t, x.data(), mat_f32(w.data(), 0), nullptr, b.data(), tbase.data(), tws.data(),
                                 tws.size(), nullptr));
    for (uint32_t slots : {2u, 3u, 7u, 32u}) {
        const NnParallel par = nn_test::reverse_par(slots);
        std::vector<float> y(base.size()), ty(tbase.size());
        ASSERT_TRUE(conv1d(s, x.data(), mat_f32(w.data(), 0), nullptr, b.data(), y.data(), ws.data(), ws.size(), &par));
        ASSERT_TRUE(conv_transpose1d(t, x.data(), mat_f32(w.data(), 0), nullptr, b.data(), ty.data(), tws.data(),
                                     tws.size(), &par));
        EXPECT_EQ(std::memcmp(y.data(), base.data(), y.size() * sizeof(float)), 0) << slots;
        EXPECT_EQ(std::memcmp(ty.data(), tbase.data(), ty.size() * sizeof(float)), 0) << slots;
    }
}

TEST(NnConv, RefusesBadShapes) {
    std::vector<float> x(64), w(64), y(64), ws(1024);
    EXPECT_FALSE(conv1d(conv1d_shape(3, 4, 16, 3, 1, 0, 1, 2), x.data(), mat_f32(w.data(), 0), nullptr, nullptr,
                        y.data(), ws.data(), ws.size(), nullptr));  // cin % groups
    EXPECT_FALSE(conv1d(conv1d_shape(2, 2, 4, 8, 1, 0, 1, 1), x.data(), mat_f32(w.data(), 0), nullptr, nullptr,
                        y.data(), ws.data(), ws.size(), nullptr));  // kernel longer than input
    EXPECT_FALSE(conv1d(conv1d_shape(2, 2, 16, 3, 1, 0, 1, 1), x.data(), mat_f32(w.data(), 0), nullptr, nullptr,
                        y.data(), ws.data(), 1, nullptr));  // short workspace
}

}  // namespace
