// nn_ops.metal — the NN ops of the bolt::compute device layer on Metal
// (MAXX-108). Embedded into metal_nn_ops.mm and compiled at device_open with
// MTLMathModeSafe. What each dispatch does and its parameter block:
// src/compute/device/gpu_nn_plan.h; the ops' definitions: bolt/compute/nn_ops.h.
//
// Tile kernels run one 32-thread SIMD-group per threadgroup (checked at
// open: threadExecutionWidth 32) and multiply 8x8 SIMD-group matrices (MSL
// 2.4, 6.8). Reductions run in index order within a tile and never use
// atomics or simd_sum, so bits do not depend on scheduling.
//
// At most 8 matrix accumulators are live at a time: with 16 (a 32 x 32 tile)
// the compiler spills and a gemm runs 13 times slower on an M5 Max.
//
// Reads near an edge go through threadgroup memory with a bounds check per
// element ("gather"), and so do F16 operands of gemm; everything inside loads 8x8 blocks from device memory.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint kTransA = 1u << 0;
constant uint kTransB = 1u << 1;
constant uint kAccumulate = 1u << 2;
constant uint kBias = 1u << 3;
constant uint kBiasPerRow = 1u << 4;
constant uint kHalfA = 1u << 5;
constant uint kHalfB = 1u << 6;
constant uint kWeight = 1u << 7;
constant uint kTransposed = 1u << 8;
constant uint kOddA = 1u << 9;  // an F16 argument starts one half into its binding
constant uint kOddB = 1u << 10;

constant uint T = 32;  // tile columns and SIMD-group width
constant uint R = 16;  // tile rows of gemm and conv
constant uint RB = R / 8;
constant uint kAttnCols = 64;

typedef simdgroup_float8x8 Mat;

inline Mat zero_mat() { return make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }

// ---- scalar functions, as bolt/nn/activation.h --------------------------------

inline float exp_f32(float x) {
    const float hi = 88.3762626647949f, lo = -87.3365447505531f;
    const float xc = x > hi ? hi : (x >= lo ? x : lo);
    const float n = floor(xc * 1.44269504088896341f + 0.5f);
    float r = xc - n * 0.693359375f;
    r = r - n * -2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    p = p * r * r + r + 1.0f;
    const float y = p * as_type<float>((int(n) + 127) << 23);
    return x > hi ? INFINITY : (x >= lo ? y : (x < lo ? 0.0f : x));
}

inline float erf_f32(float x) {
    const float xc = x > 4.0f ? 4.0f : (x < -4.0f ? -4.0f : x);
    const float x2 = xc * xc;
    float p = -2.72614225801306e-10f;
    p = p * x2 + 2.77068142495902e-08f;
    p = p * x2 + -2.10102402082508e-06f;
    p = p * x2 + -5.69250639462346e-05f;
    p = p * x2 + -7.34990630326855e-04f;
    p = p * x2 + -2.95459980854025e-03f;
    p = p * x2 + -1.60960333262415e-02f;
    float q = -1.45660718464996e-05f;
    q = q * x2 + -2.13374055278905e-04f;
    q = q * x2 + -1.68282697438203e-03f;
    q = q * x2 + -7.37332916720468e-03f;
    q = q * x2 + -1.42647390514189e-02f;
    const float y = xc * p / q;
    return y > 1.0f ? 1.0f : (y < -1.0f ? -1.0f : y);
}

inline float tanh_f32(float x) {
    const float ax = fabs(x);
    const float z = x * x;
    float p = -5.70498872745e-3f;
    p = p * z + 2.06390887954e-2f;
    p = p * z + -5.37397155531e-2f;
    p = p * z + 1.33314422036e-1f;
    p = p * z + -3.33332819422e-1f;
    const float small = x + x * z * p;
    const float big = 1.0f - 2.0f / (exp_f32(2.0f * ax) + 1.0f);
    return ax < 0.625f ? small : copysign(big, x);
}

inline float sigmoid_f32(float x) { return 1.0f / (1.0f + exp_f32(-x)); }
inline float gelu_f32(float x) { return 0.5f * x * (1.0f + erf_f32(x * 0.70710678118654752f)); }

// ---- gemm ----------------------------------------------------------------------

struct GemmParams {
    uint tiles, flags, m, n, k, batch;
    uint lda, ldb, ldc;
    uint stride_a, stride_b, stride_c, stride_bias;
};

// A row-major matrix, maybe transposed, maybe F16.
struct View {
    device const float* data;
    uint ld;
    bool trans, is_half;

    float at(uint r, uint c) const {
        const uint i = trans ? c * ld + r : r * ld + c;
        return is_half ? float(((device const half*)data)[i]) : data[i];
    }
    // The 8x8 block at (r, c), all of it inside the matrix. F32 only: MSL has
    // no conversion between SIMD-group matrix types.
    Mat block(uint r, uint c) const {
        Mat m;
        simdgroup_load(m, data + (trans ? c * ld + r : r * ld + c), ld, ulong2(0), trans);
        return m;
    }
};

inline View view_of(device const float* p, uint offset, uint ld, bool trans, bool is_half) {
    device const float* at = is_half ? (device const float*)((device const half*)p + offset) : p + offset;
    return View{at, ld, trans, is_half};
}

// The whole-block part of an interior gemm tile; returns the k it stopped at.
// The transposes are template arguments: as run-time flags of simdgroup_load
// they double the time.
template <bool TA, bool TB>
uint gemm_blocks(device const float* a, uint lda, device const float* b, uint ldb, uint k, thread Mat (&acc)[RB][4]) {
    uint k0 = 0;
    for (; k0 + 8 <= k; k0 += 8) {
        Mat am[RB], bm[4];
        for (uint i = 0; i < RB; ++i) simdgroup_load(am[i], a + 8 * i * (TA ? 1 : lda), lda, ulong2(0), TA);
        for (uint j = 0; j < 4; ++j) simdgroup_load(bm[j], b + 8 * j * (TB ? ldb : 1), ldb, ulong2(0), TB);
        for (uint i = 0; i < RB; ++i) for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], am[i], bm[j], acc[i][j]);
        a += TA ? 8 * lda : 8;
        b += TB ? 8 : 8 * ldb;
    }
    return k0;
}

// As gemm_blocks for an F16 b: MSL cannot convert a SIMD-group matrix, so
// 32 x 32 values at a time are widened into threadgroup memory.
template <bool TA, bool TB>
uint gemm_blocks_half(device const float* a, uint lda, device const half* b, uint ldb, uint k, thread Mat (&acc)[RB][4],
                      threadgroup float* wide, uint l) {
    uint k0 = 0;
    for (; k0 + T <= k; k0 += T) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const packed_half4* from = (device const packed_half4*)(b + l * ldb);
        threadgroup float4* to = (threadgroup float4*)(wide + l * T);
        for (uint i = 0; i < T / 4; ++i) to[i] = float4(half4(from[i]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = 0; q < T; q += 8) {
            Mat am[RB], bm[4];
            for (uint i = 0; i < RB; ++i) simdgroup_load(am[i], a + 8 * i * (TA ? 1 : lda), lda, ulong2(0), TA);
            for (uint j = 0; j < 4; ++j) simdgroup_load(bm[j], wide + (TB ? 8 * j * T + q : q * T + 8 * j), T, ulong2(0), TB);
            for (uint i = 0; i < RB; ++i) for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], am[i], bm[j], acc[i][j]);
            a += TA ? 8 * lda : 8;
        }
        b += TB ? T : T * ldb;
    }
    return k0;
}

kernel void bolt_nn_gemm(device const float* a [[buffer(0)]],
                         device const float* b [[buffer(1)]],
                         device const float* bias [[buffer(2)]],
                         device float* c [[buffer(3)]],
                         constant GemmParams& p [[buffer(6)]],
                         uint gid [[threadgroup_position_in_grid]],
                         uint groups [[threadgroups_per_grid]],
                         uint l [[thread_index_in_simdgroup]]) {
    threadgroup float edge_a[R * 8];
    threadgroup float edge_b[T * T];
    threadgroup float out[R * T];
    const uint mt = (p.m + R - 1) / R, nt = (p.n + T - 1) / T;
    for (uint t = gid; t < p.tiles; t += groups) {
        const uint item = t / (mt * nt), at = t % (mt * nt);
        const uint i0 = at / nt * R, j0 = at % nt * T;
        const uint rows = min(R, p.m - i0), cols = min(T, p.n - j0);
        const uint rb = (rows + 7) / 8, cb = (cols + 7) / 8;
        const View av = view_of(a, item * p.stride_a + ((p.flags & kOddA) != 0 ? 1 : 0), p.lda, (p.flags & kTransA) != 0, (p.flags & kHalfA) != 0);
        const View bv = view_of(b, item * p.stride_b + ((p.flags & kOddB) != 0 ? 1 : 0), p.ldb, (p.flags & kTransB) != 0, (p.flags & kHalfB) != 0);
        Mat acc[RB][4];
        for (uint i = 0; i < RB; ++i) for (uint j = 0; j < 4; ++j) acc[i][j] = zero_mat();
        uint k0 = 0;
        if (rows == R && cols == T && !av.is_half && !av.trans && bv.is_half) {
            device const float* pa = av.data + i0 * av.ld;
            device const half* pb = (device const half*)bv.data + (bv.trans ? j0 * bv.ld : j0);
            k0 = bv.trans ? gemm_blocks_half<false, true>(pa, av.ld, pb, bv.ld, p.k, acc, edge_b, l) : gemm_blocks_half<false, false>(pa, av.ld, pb, bv.ld, p.k, acc, edge_b, l);
        } else if (rows == R && cols == T && !av.is_half && !bv.is_half) {  // the common case, without a branch per block
            device const float* pa = av.data + (av.trans ? i0 : i0 * av.ld);
            device const float* pb = bv.data + (bv.trans ? j0 * bv.ld : j0);
            if (av.trans) {
                k0 = bv.trans ? gemm_blocks<true, true>(pa, av.ld, pb, bv.ld, p.k, acc) : gemm_blocks<true, false>(pa, av.ld, pb, bv.ld, p.k, acc);
            } else {
                k0 = bv.trans ? gemm_blocks<false, true>(pa, av.ld, pb, bv.ld, p.k, acc) : gemm_blocks<false, false>(pa, av.ld, pb, bv.ld, p.k, acc);
            }
        }
        for (; k0 < p.k; k0 += 8) {
            const bool inside = k0 + 8 <= p.k;
            Mat am[RB], bm[4];
            const bool direct_a = inside && rows == R && !av.is_half, direct_b = inside && cols == T && !bv.is_half;
            if (direct_a) {
                for (uint i = 0; i < RB; ++i) am[i] = av.block(i0 + 8 * i, k0);
            }
            if (direct_b) {
                for (uint j = 0; j < 4; ++j) bm[j] = bv.block(k0, j0 + 8 * j);
            }
            if (!direct_a || !direct_b) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint q = 0; q < 8; ++q) {
                    const bool in_k = k0 + q < p.k;
                    if (!direct_a && l < R) edge_a[l * 8 + q] = in_k && l < rows ? av.at(i0 + l, k0 + q) : 0.0f;
                    if (!direct_b) edge_b[q * T + l] = in_k && l < cols ? bv.at(k0 + q, j0 + l) : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (!direct_a) for (uint i = 0; i < RB; ++i) simdgroup_load(am[i], edge_a + i * 64, 8);
                if (!direct_b) for (uint j = 0; j < 4; ++j) simdgroup_load(bm[j], edge_b + j * 8, T);
            }
            for (uint i = 0; i < RB; ++i) {
                if (i >= rb) continue;
                for (uint j = 0; j < 4; ++j) {
                    if (j < cb) simdgroup_multiply_accumulate(acc[i][j], am[i], bm[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < RB; ++i) for (uint j = 0; j < 4; ++j) simdgroup_store(acc[i][j], out + i * 8 * T + j * 8, T);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (l < cols) {
            device float* col = c + item * p.stride_c + i0 * p.ldc + j0 + l;
            device const float* bs = bias + item * p.stride_bias;
            const bool per_row = (p.flags & kBiasPerRow) != 0;
            for (uint i = 0; i < rows; ++i) {
                float v = out[i * T + l];
                if ((p.flags & kBias) != 0) v += bs[per_row ? i0 + i : j0 + l];
                if ((p.flags & kAccumulate) != 0) v += col[i * p.ldc];
                col[i * p.ldc] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- convolution -----------------------------------------------------------------
//
// One GEMM per output row: W [cout][taps x cin] times the input columns the
// row reads, which are plain sub-rows of x and are never materialised. The
// weights are first copied to [group][tap][cout][cin], padded to whole 8s,
// so that an 8x8 block of them is contiguous rows.

struct ConvParams {
    uint tiles, flags;
    uint gi, go, groups, batch;
    uint h, w, ho, wo;
    uint kh, kw, sh, sw, ph, pw, dh, dw;
    uint phases, qtiles;
};

kernel void bolt_nn_conv_pack(device const float* w [[buffer(1)]],
                              device float* packed [[buffer(4)]],
                              constant ConvParams& p [[buffer(6)]],
                              uint gid [[thread_position_in_grid]],
                              uint grid [[threads_per_grid]]) {
    const uint gip = (p.gi + 7) / 8 * 8, gop = (p.go + 7) / 8 * 8, taps = p.kh * p.kw;
    for (uint i = gid; i < p.tiles; i += grid) {
        const uint ci = i % gip, co = i / gip % gop, tap = i / (gip * gop) % taps, g = i / (gip * gop) / taps;
        float v = 0.0f;
        if (ci < p.gi && co < p.go) {
            const uint at = (p.flags & kTransposed) != 0 ? ((g * p.gi + ci) * p.go + co) * taps + tap
                                                         : ((g * p.go + co) * p.gi + ci) * taps + tap;
            v = (p.flags & kHalfB) != 0 ? float(((device const half*)w)[at + ((p.flags & kOddB) != 0 ? 1 : 0)]) : w[at];
        }
        packed[i] = v;
    }
}

// Input rows or columns that output position o0 + j * ostep reads through
// tap k: base + j * step, or nothing (step 0).
struct Reads {
    int base, step;
};

inline Reads conv_reads(bool transposed, int o0, int k, int stride, int pad, int dil) {
    if (!transposed) return Reads{o0 * stride + k * dil - pad, stride};
    const int num = o0 + pad - k * dil;
    const int rem = ((num % stride) + stride) % stride;
    if (rem != 0) return Reads{0, 0};
    return Reads{(num - rem) / stride, 1};  // o0 advances by `stride`
}

kernel void bolt_nn_conv(device const float* x [[buffer(0)]],
                         device const float* bias [[buffer(2)]],
                         device float* y [[buffer(3)]],
                         device const float* packed [[buffer(4)]],
                         constant ConvParams& p [[buffer(6)]],
                         uint gid [[threadgroup_position_in_grid]],
                         uint groups [[threadgroups_per_grid]],
                         uint l [[thread_index_in_simdgroup]]) {
    threadgroup float edge[T * 8];
    threadgroup float out[R * T];
    const bool transposed = (p.flags & kTransposed) != 0;
    const uint gip = (p.gi + 7) / 8 * 8, gop = (p.go + 7) / 8 * 8;
    const uint ctiles = (p.go + R - 1) / R, plane = p.h * p.w, oplane = p.ho * p.wo;
    const uint ostep = transposed ? p.sw : 1;
    for (uint t = gid; t < p.tiles; t += groups) {
        uint r = t;
        const uint q0 = r % p.qtiles * T; r /= p.qtiles;
        const uint phase = r % p.phases; r /= p.phases;
        const uint oh = r % p.ho; r /= p.ho;
        const uint co0 = r % ctiles * R; r /= ctiles;
        const uint g = r % p.groups, item = r / p.groups;
        const uint ow0 = q0 * ostep + phase;
        const uint cols = ow0 < p.wo ? min(T, (p.wo - ow0 + ostep - 1) / ostep) : 0;
        const uint rows = min(R, p.go - co0), rb = (rows + 7) / 8, cb = (cols + 7) / 8;
        if (cols == 0) continue;
        device const float* xg = x + (item * p.groups + g) * p.gi * plane;
        Mat acc[RB][4];
        for (uint i = 0; i < RB; ++i) for (uint j = 0; j < 4; ++j) acc[i][j] = zero_mat();
        for (uint ki = 0; ki < p.kh; ++ki) {
            const Reads rh = conv_reads(transposed, int(oh), int(ki), int(p.sh), int(p.ph), int(p.dh));
            if (rh.step == 0 || rh.base < 0 || rh.base >= int(p.h)) continue;
            for (uint kj = 0; kj < p.kw; ++kj) {
                const Reads rw = conv_reads(transposed, transposed ? int(ow0) : int(q0), int(kj), int(p.sw), int(p.pw), int(p.dw));
                if (rw.step == 0 || rw.base >= int(p.w) || rw.base + int(cols - 1) * rw.step < 0) continue;
                const bool inside = rw.step == 1 && rw.base >= 0 && rw.base + int(T) <= int(p.w);
                device const float* line = xg + uint(rh.base) * p.w;
                device const float* wt = packed + ((g * p.kh + ki) * p.kw + kj) * (gop * gip) + co0 * gip;
                uint c0 = 0;
                if (inside && rows == R) {
                    device const float* xc = line + rw.base;
                    for (; c0 + 8 <= p.gi; c0 += 8, xc += 8 * plane, wt += 8) {
                        Mat wm[RB], xm[4];
                        for (uint i = 0; i < RB; ++i) simdgroup_load(wm[i], wt + 8 * i * gip, gip);
                        for (uint j = 0; j < 4; ++j) simdgroup_load(xm[j], xc + 8 * j, plane);
                        for (uint i = 0; i < RB; ++i) for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], wm[i], xm[j], acc[i][j]);
                    }
                    wt -= c0;
                }
                for (; c0 < p.gi; c0 += 8) {
                    Mat xm[4];
                    if (inside && c0 + 8 <= p.gi) {
                        for (uint j = 0; j < 4; ++j) simdgroup_load(xm[j], line + c0 * plane + uint(rw.base) + 8 * j, plane);
                    } else {
                        const int iw = rw.base + int(l) * rw.step;
                        const bool in_w = l < cols && iw >= 0 && iw < int(p.w);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint q = 0; q < 8; ++q) {
                            edge[q * T + l] = in_w && c0 + q < p.gi ? line[(c0 + q) * plane + uint(iw)] : 0.0f;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint j = 0; j < 4; ++j) simdgroup_load(xm[j], edge + 8 * j, T);
                    }
                    for (uint i = 0; i < RB; ++i) {
                        if (i >= rb) continue;
                        Mat wm;
                        simdgroup_load(wm, wt + 8 * i * gip + c0, gip);
                        for (uint j = 0; j < 4; ++j) {
                            if (j < cb) simdgroup_multiply_accumulate(acc[i][j], wm, xm[j], acc[i][j]);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < RB; ++i) for (uint j = 0; j < 4; ++j) simdgroup_store(acc[i][j], out + i * 8 * T + j * 8, T);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (l < cols) {
            const uint ch = g * p.go + co0;
            device float* col = y + (item * p.groups * p.go + ch) * oplane + oh * p.wo + ow0 + l * ostep;
            for (uint i = 0; i < rows; ++i) {
                col[i * oplane] = out[i * T + l] + ((p.flags & kBias) != 0 ? bias[ch + i] : 0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- norms -----------------------------------------------------------------------
//
// The CPU sums in double. Here a pair of floats holds a sum (Knuth two-sum,
// product error by fma), about 48 bits, of x minus the unit's first element,
// which keeps a large common offset out of the squares.

struct Pair {
    float hi, lo;
};

inline Pair quick_sum(float a, float b) {
    const float s = a + b;
    return Pair{s, b - (s - a)};
}
inline Pair add(Pair a, Pair b) {
    const float s = a.hi + b.hi, bb = s - a.hi;
    const float e = (a.hi - (s - bb)) + (b.hi - bb);
    return quick_sum(s, e + (a.lo + b.lo));
}
inline Pair mul(Pair a, Pair b) {
    const float q = a.hi * b.hi;
    return quick_sum(q, fma(a.hi, b.hi, -q) + (a.hi * b.lo + a.lo * b.hi));
}
inline Pair div(Pair a, Pair b) {
    const float q = a.hi / b.hi;
    const Pair r = add(a, mul(b, Pair{-q, 0.0f}));
    return quick_sum(q, r.hi / b.hi);
}

struct Sums {
    Pair x, xx;
};

inline Sums no_sums() { return Sums{{0.0f, 0.0f}, {0.0f, 0.0f}}; }
inline Sums add(Sums a, Sums b) { return Sums{add(a.x, b.x), add(a.xx, b.xx)}; }
inline Sums add_value(Sums s, float d) {
    const float q = d * d;
    return Sums{add(s.x, Pair{d, 0.0f}), add(s.xx, Pair{q, fma(d, d, -q)})};
}

// Adds the 32 threads' sums in a fixed tree; the result is in lane[0].
inline void add_lanes(threadgroup Sums* lane, uint l) {
    for (uint half_width = T / 2; half_width > 0; half_width /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (l < half_width) lane[l] = add(Sums(lane[l]), Sums(lane[l + half_width]));
    }
}

// Mean (of x itself) and 1 / sqrt(var + eps) from sums of x - origin.
inline float2 finish_stats(Sums s, uint n, float origin, float eps) {
    const Pair cnt = quick_sum(float(n & 0xFFFF0000u), float(n & 0xFFFFu));  // exact, normalised
    const Pair mean = div(s.x, cnt);
    const Pair sq = mul(mean, mean);
    const Pair var = add(div(s.xx, cnt), Pair{-sq.hi, -sq.lo});
    const Pair full = add(Pair{origin, 0.0f}, mean);
    return float2(full.hi + full.lo, 1.0f / sqrt(max(var.hi, 0.0f) + eps));
}

struct NormParams {
    uint tiles, flags, channels, height, groups, length;
    uint unit0, units;
    uint chunks, chunk;
    uint total;
    float eps;
};

// Element 0 of a unit; its channel rows are height * length apart.
inline uint norm_origin(constant NormParams& p, uint unit) {
    const uint h = unit % p.height, group = unit / p.height;  // group counts across items
    return (group * (p.channels / p.groups) * p.height + h) * p.length;
}

kernel void bolt_nn_norm_part(device const float* x [[buffer(0)]],
                              device float4* parts [[buffer(4)]],
                              constant NormParams& p [[buffer(6)]],
                              uint gid [[threadgroup_position_in_grid]],
                              uint groups [[threadgroups_per_grid]],
                              uint l [[thread_index_in_simdgroup]]) {
    threadgroup Sums lane[T];
    for (uint t = gid; t < p.tiles; t += groups) {
        const uint origin = norm_origin(p, p.unit0 + t / p.chunks), first = t % p.chunks * p.chunk;
        const uint end = min(p.total, first + p.chunk), plane = p.height * p.length;
        const float x0 = x[origin];
        Sums s = no_sums();
        uint e = first + l, c = e / p.length, i = e % p.length;
        for (; e < end; e += T) {
            s = add_value(s, x[origin + c * plane + i] - x0);
            i += T;
            while (i >= p.length) { i -= p.length; ++c; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lane[l] = s;
        add_lanes(lane, l);
        if (l == 0) parts[t] = float4(lane[0].x.hi, lane[0].x.lo, lane[0].xx.hi, lane[0].xx.lo);
    }
}

constant uint kNormParts = 1u << 17;  // kGpuNormParts: results follow the chunk sums

kernel void bolt_nn_norm_stats(device const float* x [[buffer(0)]],
                               device float4* parts [[buffer(4)]],
                               constant NormParams& p [[buffer(6)]],
                               uint gid [[threadgroup_position_in_grid]],
                               uint groups [[threadgroups_per_grid]],
                               uint l [[thread_index_in_simdgroup]]) {
    threadgroup Sums lane[T];
    device float2* results = (device float2*)(parts + kNormParts);
    for (uint t = gid; t < p.tiles; t += groups) {
        Sums s = no_sums();
        for (uint c = l; c < p.chunks; c += T) {
            const float4 v = parts[t * p.chunks + c];
            s = add(s, Sums{{v.x, v.y}, {v.z, v.w}});
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lane[l] = s;
        add_lanes(lane, l);
        if (l == 0) results[t] = finish_stats(Sums(lane[0]), p.total, x[norm_origin(p, p.unit0 + t)], p.eps);
    }
}

kernel void bolt_nn_norm_apply(device const float* x [[buffer(0)]],
                               device const float* weight [[buffer(1)]],
                               device const float* bias [[buffer(2)]],
                               device float* y [[buffer(3)]],
                               device const float4* parts [[buffer(4)]],
                               constant NormParams& p [[buffer(6)]],
                               uint gid [[thread_position_in_grid]],
                               uint grid [[threads_per_grid]]) {
    device const float2* results = (device const float2*)(parts + kNormParts);
    const uint cpg = p.channels / p.groups, plane = p.height * p.length;
    for (uint t = gid; t < p.tiles; t += grid) {
        const uint u = t / p.total, e = t % p.total, c = e / p.length, unit = p.unit0 + u;
        const uint at = norm_origin(p, unit) + c * plane + e % p.length;
        const uint ch = unit / p.height % p.groups * cpg + c;
        const float2 st = results[u];
        const float ga = (p.flags & kWeight) != 0 ? weight[ch] : 1.0f;
        const float be = (p.flags & kBias) != 0 ? bias[ch] : 0.0f;
        y[at] = (x[at] - st.x) * st.y * ga + be;
    }
}

struct LayerNormParams {
    uint tiles, flags, d, ldx, ldy;
    float eps;
};

kernel void bolt_nn_layer_norm(device const float* x [[buffer(0)]],
                               device const float* weight [[buffer(1)]],
                               device const float* bias [[buffer(2)]],
                               device float* y [[buffer(3)]],
                               constant LayerNormParams& p [[buffer(6)]],
                               uint gid [[threadgroup_position_in_grid]],
                               uint groups [[threadgroups_per_grid]],
                               uint l [[thread_index_in_simdgroup]]) {
    threadgroup Sums lane[T];
    threadgroup float2 shared_stats;
    for (uint r = gid; r < p.tiles; r += groups) {
        device const float* xr = x + r * p.ldx;
        device float* yr = y + r * p.ldy;
        const float x0 = xr[0];
        Sums s = no_sums();
        for (uint i = l; i < p.d; i += T) s = add_value(s, xr[i] - x0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lane[l] = s;
        add_lanes(lane, l);
        if (l == 0) shared_stats = finish_stats(Sums(lane[0]), p.d, x0, p.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);  // also: every x0 was read before y (maybe x) is written
        const float2 st = shared_stats;
        for (uint i = l; i < p.d; i += T) {
            const float ga = (p.flags & kWeight) != 0 ? weight[i] : 1.0f;
            const float be = (p.flags & kBias) != 0 ? bias[i] : 0.0f;
            yr[i] = (xr[i] - st.x) * st.y * ga + be;
        }
    }
}

// ---- elementwise -----------------------------------------------------------------
// `op` is the bolt::compute::OpKind.

struct UnaryParams {
    uint n, op;
    float factor;
};

kernel void bolt_nn_unary(device const float* x [[buffer(0)]],
                          device float* y [[buffer(1)]],
                          constant UnaryParams& p [[buffer(6)]],
                          uint gid [[thread_position_in_grid]],
                          uint grid [[threads_per_grid]]) {
    for (uint i = gid; i < p.n; i += grid) {
        const float v = x[i];
        switch (p.op) {
            case 10: y[i] = gelu_f32(v); break;
            case 11: y[i] = sigmoid_f32(v); break;
            case 12: y[i] = tanh_f32(v); break;
            default: y[i] = v * p.factor; break;  // 14, Scale
        }
    }
}

kernel void bolt_nn_glu(device const float* a [[buffer(0)]],
                        device const float* b [[buffer(1)]],
                        device float* y [[buffer(2)]],
                        constant UnaryParams& p [[buffer(6)]],
                        uint gid [[thread_position_in_grid]],
                        uint grid [[threads_per_grid]]) {
    for (uint i = gid; i < p.n; i += grid) y[i] = a[i] * sigmoid_f32(b[i]);
}

struct RowsParams {
    uint n, op, cols;
};

kernel void bolt_nn_rows(device const float* x [[buffer(0)]],
                         device const float* v [[buffer(1)]],
                         device float* y [[buffer(2)]],
                         constant RowsParams& p [[buffer(6)]],
                         uint gid [[thread_position_in_grid]],
                         uint grid [[threads_per_grid]]) {
    const bool per_col = p.op == 16 || p.op == 22;  // ScaleCols, AddCols
    const bool scale = p.op == 15 || p.op == 16;    // ScaleRows, ScaleCols
    for (uint i = gid; i < p.n; i += grid) {
        const float f = v[per_col ? i % p.cols : i / p.cols];
        y[i] = scale ? x[i] * f : x[i] + f;
    }
}

// ---- softmax and attention ---------------------------------------------------------

struct SoftmaxParams {
    uint tiles, n, ldx, ldy;
    float scale;
};

kernel void bolt_nn_softmax(device const float* x [[buffer(0)]],
                            device float* y [[buffer(1)]],
                            constant SoftmaxParams& p [[buffer(6)]],
                            uint gid [[threadgroup_position_in_grid]],
                            uint groups [[threadgroups_per_grid]],
                            uint l [[thread_index_in_simdgroup]]) {
    threadgroup float lane[T];
    for (uint r = gid; r < p.tiles; r += groups) {
        device const float* xr = x + r * p.ldx;
        device float* yr = y + r * p.ldy;
        float top = -INFINITY;
        for (uint i = l; i < p.n; i += T) top = max(top, xr[i] * p.scale);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lane[l] = top;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        top = lane[0];
        for (uint i = 1; i < T; ++i) top = max(top, lane[i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum = 0.0f;
        for (uint i = l; i < p.n; i += T) {
            const float e = exp_f32(xr[i] * p.scale - top);
            yr[i] = e;
            sum += e;
        }
        lane[l] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = 0.0f;
        for (uint i = 0; i < T; ++i) sum += lane[i];
        const float inv = 1.0f / sum;
        for (uint i = l; i < p.n; i += T) yr[i] *= inv;
    }
}

struct AttentionParams {
    uint tiles, tq, tk, head_dim, heads, batch;
    uint ldq, ldk, ldv, ldo;
    uint stride_q, stride_k, stride_v, stride_o;
    float scale;
};

// One tile: 32 queries of one head against every key, 32 keys at a time,
// for 64 of the head's columns. The softmax runs along: each query keeps the
// largest score so far, and when a block raises it the sums so far are
// scaled down by exp(old - new). Scores are never stored whole (tq x tk per
// head would be hundreds of MB).
kernel void bolt_nn_attention(device const float* q [[buffer(0)]],
                              device const float* k [[buffer(1)]],
                              device const float* v [[buffer(2)]],
                              device float* y [[buffer(3)]],
                              constant AttentionParams& p [[buffer(6)]],
                              uint gid [[threadgroup_position_in_grid]],
                              uint groups [[threadgroups_per_grid]],
                              uint l [[thread_index_in_simdgroup]]) {
    threadgroup float score[T * T];
    threadgroup float edge_a[R * 8];
    threadgroup float edge_b[8 * T];
    threadgroup float out[T * kAttnCols];
    const uint qt = (p.tq + T - 1) / T, vt = (p.head_dim + kAttnCols - 1) / kAttnCols;
    for (uint t = gid; t < p.tiles; t += groups) {
        const uint v0 = t % vt * kAttnCols, q0 = t / vt % qt * T;
        const uint head = t / (vt * qt) % p.heads, item = t / (vt * qt) / p.heads;
        const uint rows = min(T, p.tq - q0), cols = min(kAttnCols, p.head_dim - v0);
        const uint h0 = head * p.head_dim;
        device const float* qh = q + item * p.stride_q + q0 * p.ldq + h0;
        device const float* kh = k + item * p.stride_k + h0;
        device const float* vh = v + item * p.stride_v + h0 + v0;
        for (uint j = 0; j < kAttnCols; ++j) out[l * kAttnCols + j] = 0.0f;
        float top = -INFINITY, total = 0.0f;  // of query l
        for (uint k0 = 0; k0 < p.tk; k0 += T) {
            const uint keys = min(T, p.tk - k0);
            for (uint half_tile = 0; half_tile < 2; ++half_tile) {  // 16 queries at a time
                const uint i0 = half_tile * R;
                Mat s[RB][4];
                for (uint i = 0; i < RB; ++i) for (uint j = 0; j < 4; ++j) s[i][j] = zero_mat();
                uint d0 = 0;
                if (rows == T && keys == T) {
                    device const float* qa = qh + i0 * p.ldq;
                    device const float* ka = kh + k0 * p.ldk;
                    for (; d0 + 8 <= p.head_dim; d0 += 8) {
                        Mat qm[RB], km[4];
                        for (uint i = 0; i < RB; ++i) simdgroup_load(qm[i], qa + 8 * i * p.ldq + d0, p.ldq);
                        for (uint j = 0; j < 4; ++j) simdgroup_load(km[j], ka + 8 * j * p.ldk + d0, p.ldk, ulong2(0), true);
                        for (uint i = 0; i < RB; ++i) for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(s[i][j], qm[i], km[j], s[i][j]);
                    }
                }
                for (; d0 < p.head_dim; d0 += 8) {
                    Mat qm[RB], km[4];
                    const bool inside = d0 + 8 <= p.head_dim, direct_q = inside && rows == T, direct_k = inside && keys == T;
                    if (direct_q) for (uint i = 0; i < RB; ++i) simdgroup_load(qm[i], qh + (i0 + 8 * i) * p.ldq + d0, p.ldq);
                    if (direct_k) for (uint j = 0; j < 4; ++j) simdgroup_load(km[j], kh + (k0 + 8 * j) * p.ldk + d0, p.ldk, ulong2(0), true);
                    if (!direct_q || !direct_k) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint d = 0; d < 8; ++d) {
                            const bool in_d = d0 + d < p.head_dim;
                            if (!direct_q && l < R) edge_a[l * 8 + d] = in_d && i0 + l < rows ? qh[(i0 + l) * p.ldq + d0 + d] : 0.0f;
                            if (!direct_k) edge_b[d * T + l] = in_d && l < keys ? kh[(k0 + l) * p.ldk + d0 + d] : 0.0f;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (!direct_q) for (uint i = 0; i < RB; ++i) simdgroup_load(qm[i], edge_a + i * 64, 8);
                        if (!direct_k) for (uint j = 0; j < 4; ++j) simdgroup_load(km[j], edge_b + j * 8, T);
                    }
                    for (uint i = 0; i < RB; ++i) for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(s[i][j], qm[i], km[j], s[i][j]);
                }
                for (uint i = 0; i < RB; ++i) for (uint j = 0; j < 4; ++j) simdgroup_store(s[i][j], score + (i0 + i * 8) * T + j * 8, T);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Row l: this block's part of the softmax.
            threadgroup float* row = score + l * T;
            float best = top;
            for (uint j = 0; j < keys; ++j) best = max(best, row[j] * p.scale);
            const float keep = k0 == 0 ? 1.0f : exp_f32(top - best);
            float sum = 0.0f;
            for (uint j = 0; j < T; ++j) {
                const float e = j < keys ? exp_f32(row[j] * p.scale - best) : 0.0f;
                row[j] = e;
                sum += e;
            }
            top = best;
            total = total * keep + sum;
            if (keep != 1.0f) for (uint j = 0; j < cols; ++j) out[l * kAttnCols + j] *= keep;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint part = 0; part < 4; ++part) {  // 16 queries by 32 columns at a time
                const uint i0 = part / 2 * R, c0 = part % 2 * T;
                if (c0 >= cols) continue;
                threadgroup float* o_at = out + i0 * kAttnCols + c0;
                Mat o[RB][4];
                for (uint i = 0; i < RB; ++i) for (uint j = 0; j < 4; ++j) simdgroup_load(o[i][j], o_at + i * 8 * kAttnCols + j * 8, kAttnCols);
                for (uint u0 = 0; u0 < keys; u0 += 8) {
                    Mat e[RB], vm[4];
                    for (uint i = 0; i < RB; ++i) simdgroup_load(e[i], score + (i0 + i * 8) * T + u0, T);
                    if (u0 + 8 <= keys && c0 + T <= cols) {
                        for (uint j = 0; j < 4; ++j) simdgroup_load(vm[j], vh + (k0 + u0) * p.ldv + c0 + 8 * j, p.ldv);
                    } else {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint u = 0; u < 8; ++u) {
                            edge_b[u * T + l] = u0 + u < keys && c0 + l < cols ? vh[(k0 + u0 + u) * p.ldv + c0 + l] : 0.0f;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint j = 0; j < 4; ++j) simdgroup_load(vm[j], edge_b + 8 * j, T);
                    }
                    for (uint i = 0; i < RB; ++i) for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(o[i][j], e[i], vm[j], o[i][j]);
                }
                for (uint i = 0; i < RB; ++i) for (uint j = 0; j < 4; ++j) simdgroup_store(o[i][j], o_at + i * 8 * kAttnCols + j * 8, kAttnCols);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (l < rows) {
            const float inv = 1.0f / total;
            device float* row = y + item * p.stride_o + (q0 + l) * p.ldo + h0 + v0;
            for (uint j = 0; j < cols; ++j) row[j] = out[l * kAttnCols + j] * inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- layout ----------------------------------------------------------------------

struct CopyParams {
    uint n, flags, cols, lds, ldd;
};

kernel void bolt_nn_copy(device const float* x [[buffer(0)]],
                         device float* y [[buffer(1)]],
                         constant CopyParams& p [[buffer(6)]],
                         uint gid [[thread_position_in_grid]],
                         uint grid [[threads_per_grid]]) {
    for (uint i = gid; i < p.n; i += grid) {
        const uint r = i / p.cols, c = i % p.cols, from = r * p.lds + c;
        y[r * p.ldd + c] = (p.flags & kHalfA) != 0 ? float(((device const half*)x)[from + ((p.flags & kOddA) != 0 ? 1 : 0)]) : x[from];
    }
}

struct PermuteParams {
    uint n;
    uint dims[4];
    uint stride[4];
};

kernel void bolt_nn_permute(device const float* x [[buffer(0)]],
                            device float* y [[buffer(1)]],
                            constant PermuteParams& p [[buffer(6)]],
                            uint gid [[thread_position_in_grid]],
                            uint grid [[threads_per_grid]]) {
    for (uint i = gid; i < p.n; i += grid) {
        uint r = i, from = 0;
        for (uint a = 4; a-- > 0;) {
            from += r % p.dims[a] * p.stride[a];
            r /= p.dims[a];
        }
        y[i] = x[from];
    }
}
