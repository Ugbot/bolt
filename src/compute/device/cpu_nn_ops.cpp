// cpu_nn_ops.cpp — the NN ops of the CPU backend (MAXX-106): bolt::nn
// kernels behind the op table. Records arrive validated (nn_ops.cpp).
//
// Threads: gemm, conv, norms, softmax and attention fan out through
// NnParallel (work striped over a slot count, one owner per output element);
// the rest split into blocks on the Scheduler. Either way the split never
// changes a result, and small ops or a single worker run inline.

#include <cassert>
#include <cmath>
#include <cstring>

#include "bolt/bolt_scheduler.h"
#include "bolt/compute/cpu_backend.h"
#include "bolt/compute/nn_ops.h"
#include "bolt/nn/activation.h"
#include "bolt/nn/attention.h"
#include "bolt/nn/conv.h"
#include "bolt/nn/gemm.h"
#include "bolt/nn/nn_half.h"
#include "bolt/nn/nn_parallel_scheduler.h"
#include "bolt/nn/norm.h"
#include "bolt/nn/softmax.h"

namespace bolt {
namespace compute {

namespace {

float* f32(const OpRecord* op, uint32_t arg) noexcept {
    assert(op->bufs[arg].buf != nullptr && op->bufs[arg].dtype == DType::F32);
    return static_cast<float*>(op->bufs[arg].buf->host) + op->bufs[arg].offset;
}

float* f32_or_null(const OpRecord* op, uint32_t arg) noexcept {
    return op->bufs[arg].buf != nullptr ? f32(op, arg) : nullptr;
}

const uint16_t* f16(const OpRecord* op, uint32_t arg) noexcept {
    assert(op->bufs[arg].dtype == DType::F16);
    return static_cast<const uint16_t*>(op->bufs[arg].buf->host) + op->bufs[arg].offset;
}

nn::MatView view(const OpRecord* op, uint32_t arg, uint64_t ld, bool trans) noexcept {
    if (op->bufs[arg].dtype == DType::F16) return nn::mat_f16(f16(op, arg), ld, trans);
    return nn::mat_f32(f32(op, arg), ld, trans);
}

DevStatus done(DeviceCtx* ctx, bool ok) noexcept {
    // The record was validated and its scratch sized, so a refusal here is a
    // bug in this file, reported rather than ignored.
    assert(ok);
    return ok ? DevStatus::Ok : device_fail(ctx, DevStatus::BackendError, "cpu backend: kernel refused a valid record");
}

nn::NnParallel fan_out(const DeviceCtx* ctx, uint64_t work, uint64_t min_work) noexcept {
    return nn::nn_parallel_from_scheduler(work >= min_work ? ctx->scheduler : nullptr);
}

// ---- gemm and conv ---------------------------------------------------------

nn::GemmArgs gemm_args_of(const OpRecord* op) noexcept {
    const GemmShape s = nn_shape<GemmShape>(*op);
    nn::GemmArgs g{};
    g.m = s.m;
    g.n = s.n;
    g.k = s.k;
    g.batch = s.batch;
    g.stride_a = s.stride_a;
    g.stride_b = s.stride_b;
    g.ldc = s.ldc;
    g.stride_c = s.stride_c;
    g.bias_mode = static_cast<nn::BiasMode>(s.bias);
    g.stride_bias = s.stride_bias;
    g.accumulate = s.accumulate;
    return g;
}
static_assert(static_cast<int>(GemmBias::PerRow) == static_cast<int>(nn::BiasMode::PerRow));
static_assert(static_cast<int>(GemmBias::PerCol) == static_cast<int>(nn::BiasMode::PerCol));

DevStatus run_gemm(DeviceCtx* ctx, void*, const OpRecord* op) noexcept {
    const GemmShape s = nn_shape<GemmShape>(*op);
    nn::GemmArgs g = gemm_args_of(op);
    g.a = view(op, 0, s.lda, s.trans_a);
    g.b = view(op, 1, s.ldb, s.trans_b);
    g.bias = f32_or_null(op, 2);
    g.c = f32(op, 3);
    const nn::NnParallel par = fan_out(ctx, uint64_t{s.m} * s.n * s.k, kDeviceCpuMinParallelMacs);
    return done(ctx, nn::gemm(g, f32(op, 4), op->bufs[4].elems, &par));
}

nn::ConvShape conv_shape_of(const Conv2dShape& s) noexcept {
    return nn::ConvShape{s.cin, s.cout, s.h, s.w, s.kh, s.kw, s.sh, s.sw, s.ph, s.pw, s.dh, s.dw, s.oph, s.opw, s.groups};
}

// Forward conv over tiles of kDeviceCpuConvTile output positions: weights
// packed once, then per tile im2col + GEMM. nn::conv2d is the same with one
// tile for the whole image, whose columns (kernel taps x image) reach
// hundreds of MB on a spectrogram.
struct ConvTile {
    const nn::ConvShape* s;
    const float* x;
    float* cols;  // [cin * kh * kw][n]
    uint32_t wo, begin, n;
};

uint32_t conv_tile_positions(const nn::ConvShape& s) noexcept {
    const uint32_t n = nn::conv_out_h(s) * nn::conv_out_w(s);
    return n < kDeviceCpuConvTile ? n : kDeviceCpuConvTile;
}

uint64_t conv_tile_floats(const nn::ConvShape& s) noexcept {
    const uint32_t n = conv_tile_positions(s), kk = (s.cin / s.groups) * s.kh * s.kw;
    const uint64_t cols = nn::conv_detail::is_pointwise(s) ? 0u : uint64_t{s.groups} * kk * n;
    return nn::conv_packed_weight_floats(s) + s.groups * nn::gemm_packed_b_floats(kk, n) + cols;
}

// One tap (row of cols) at output positions [begin, begin + n).
void conv_tile_row(const ConvTile& t, uint32_t row) noexcept {
    const nn::ConvShape& s = *t.s;
    const uint32_t ci = row / (s.kh * s.kw), ki = row / s.kw % s.kh, kj = row % s.kw;
    const float* xc = t.x + uint64_t{ci} * s.h * s.w;
    float* out = t.cols + uint64_t{row} * t.n;
    const int64_t left = int64_t{kj} * s.dw - s.pw;
    for (uint32_t done = 0; done < t.n;) {
        const uint32_t oh = (t.begin + done) / t.wo, ow = (t.begin + done) % t.wo;
        const uint32_t run = t.wo - ow < t.n - done ? t.wo - ow : t.n - done;
        const int64_t ih = int64_t{oh} * s.sh + int64_t{ki} * s.dh - s.ph;
        const float* line = ih >= 0 && ih < int64_t{s.h} ? xc + ih * s.w : nullptr;
        for (uint32_t i = 0; i < run; ++i) {
            const int64_t iw = int64_t{ow + i} * s.sw + left;
            out[done + i] = line != nullptr && iw >= 0 && iw < int64_t{s.w} ? line[iw] : 0.0f;
        }
        done += run;
    }
}

void conv_tile_slot(void* ctx, uint32_t slot, uint32_t num_slots) noexcept {
    const ConvTile& t = *static_cast<const ConvTile*>(ctx);
    assert(slot < num_slots);
    for (uint32_t r = slot; r < t.s->cin * t.s->kh * t.s->kw; r += num_slots) conv_tile_row(t, r);
}

bool conv_tiled(const nn::ConvShape& s, const float* x, nn::MatView w, const float* bias, float* y, float* ws,
                uint64_t ws_floats, const nn::NnParallel* par) noexcept {
    if (ws_floats < conv_tile_floats(s) || !nn::conv_prepack_weights(s, w, ws, par)) return false;
    const uint32_t kk = (s.cin / s.groups) * s.kh * s.kw, tile = conv_tile_positions(s);
    const uint64_t total = uint64_t{nn::conv_out_h(s)} * nn::conv_out_w(s);
    const bool pointwise = nn::conv_detail::is_pointwise(s);
    float* cols = ws + nn::conv_packed_weight_floats(s);
    float* gemm_ws = cols + (pointwise ? 0u : uint64_t{s.groups} * kk * tile);
    bool ok = true;
    for (uint64_t p = 0; ok && p < total; p += tile) {
        const uint32_t n = static_cast<uint32_t>(total - p < tile ? total - p : tile);
        ConvTile t{&s, x, cols, nn::conv_out_w(s), static_cast<uint32_t>(p), n};
        if (!pointwise) nn::nn_run(par, &conv_tile_slot, &t, nn::nn_slots_for(par, s.cin * s.kh * s.kw));
        const float* b = pointwise ? x + p : cols;
        nn::GemmArgs g = nn::conv_detail::forward_gemm(s, w, ws, b, pointwise ? total : n, y + p, bias);
        g.n = n;  // forward_gemm set the whole image; ldc and stride_c stay
        ok = nn::gemm(g, gemm_ws, ws_floats - static_cast<uint64_t>(gemm_ws - ws), par);
    }
    return ok;
}

DevStatus run_conv(DeviceCtx* ctx, void*, const OpRecord* op) noexcept {
    const Conv2dShape s = nn_shape<Conv2dShape>(*op);
    const nn::ConvShape c = conv_shape_of(s);
    const bool transposed = op->kind == OpKind::ConvTranspose2d;
    const uint64_t in = uint64_t{s.cin} * s.h * s.w;
    const uint64_t out = op->bufs[3].elems / s.batch;
    const uint64_t macs = (transposed ? in * (s.cout / s.groups) : out * (s.cin / s.groups)) * s.kh * s.kw;
    const nn::NnParallel par = fan_out(ctx, macs, kDeviceCpuMinParallelMacs);
    bool ok = true;
    for (uint32_t b = 0; ok && b < s.batch; ++b) {
        const float* x = f32(op, 0) + b * in;
        float* y = f32(op, 3) + b * out;
        const nn::MatView w = view(op, 1, 0u, false);  // the kernel sets the stride
        ok = transposed ? nn::conv_transpose2d(c, x, w, nullptr, f32_or_null(op, 2), y, f32(op, 4), op->bufs[4].elems, &par)
                        : conv_tiled(c, x, w, f32_or_null(op, 2), y, f32(op, 4), op->bufs[4].elems, &par);
    }
    return done(ctx, ok);
}

// ---- norms -----------------------------------------------------------------

struct RowNormJob {
    GroupNormShape s;
    const float* x;
    float* y;
    const float* gamma;
    const float* beta;
};

// Mean and variance as nn/norm.h (double, two passes, four fixed lanes per
// channel row), over the cpg channel rows of one (item, group, row).
void row_group_norm(const RowNormJob& j, uint64_t item, uint32_t g, uint32_t h) noexcept {
    const uint32_t cpg = j.s.channels / j.s.groups;
    const uint64_t len = j.s.length, plane = j.s.height * len;
    const uint64_t off = (item * j.s.channels + uint64_t{g} * cpg) * plane + h * len;
    const double n = static_cast<double>(cpg) * static_cast<double>(len);
    const auto sum = [&](double mean, bool square) noexcept {
        double s[4] = {0.0, 0.0, 0.0, 0.0};
        for (uint32_t c = 0; c < cpg; ++c) {
            const float* r = j.x + off + c * plane;
            uint64_t i = 0;
            for (; i + 4u <= len; i += 4u) {
                for (uint32_t l = 0; l < 4u; ++l) {
                    const double d = r[i + l] - mean;
                    s[l] += square ? d * d : d;
                }
            }
            for (; i < len; ++i) s[0] += square ? (r[i] - mean) * (r[i] - mean) : r[i] - mean;
        }
        return (s[0] + s[1]) + (s[2] + s[3]);
    };
    const double mean = sum(0.0, false) / n;
    const float rstd = static_cast<float>(1.0 / std::sqrt(sum(mean, true) / n + j.s.eps));
    const float m = static_cast<float>(mean);
    for (uint32_t c = 0; c < cpg; ++c) {
        const float ga = j.gamma != nullptr ? j.gamma[g * cpg + c] : 1.0f;
        const float be = j.beta != nullptr ? j.beta[g * cpg + c] : 0.0f;
        const float* r = j.x + off + c * plane;
        float* o = j.y + off + c * plane;
        for (uint64_t i = 0; i < len; ++i) o[i] = (r[i] - m) * rstd * ga + be;
    }
}

void row_norm_slot(void* ctx, uint32_t slot, uint32_t num_slots) noexcept {
    const RowNormJob& j = *static_cast<const RowNormJob*>(ctx);
    assert(slot < num_slots);
    const uint64_t per_item = uint64_t{j.s.groups} * j.s.height;
    for (uint64_t t = slot; t < j.s.batch * per_item; t += num_slots) {
        const uint64_t in = t % per_item;
        row_group_norm(j, t / per_item, static_cast<uint32_t>(in / j.s.height), static_cast<uint32_t>(in % j.s.height));
    }
}

DevStatus run_group_norm(DeviceCtx* ctx, void*, const OpRecord* op) noexcept {
    const GroupNormShape s = nn_shape<GroupNormShape>(*op);
    const nn::NnParallel par = fan_out(ctx, op->n, kDeviceCpuGrainElems);
    if (s.height == 1u) {
        nn::group_norm_parallel(f32(op, 0), f32(op, 3), s.batch, s.channels, s.length, s.groups, f32_or_null(op, 1),
                                f32_or_null(op, 2), s.eps, &par);
        return DevStatus::Ok;
    }
    RowNormJob j{s, f32(op, 0), f32(op, 3), f32_or_null(op, 1), f32_or_null(op, 2)};
    nn::nn_run(&par, &row_norm_slot, &j, nn::nn_slots_for(&par, uint64_t{s.batch} * s.groups * s.height));
    return DevStatus::Ok;
}

DevStatus run_layer_norm(DeviceCtx* ctx, void*, const OpRecord* op) noexcept {
    const LayerNormShape s = nn_shape<LayerNormShape>(*op);
    const nn::NnParallel par = fan_out(ctx, uint64_t{s.rows} * s.d, kDeviceCpuGrainElems);
    nn::layer_norm_parallel(f32(op, 0), s.ldx, f32(op, 3), s.ldy, s.rows, s.d, f32_or_null(op, 1), f32_or_null(op, 2),
                            s.eps, &par);
    return DevStatus::Ok;
}

// ---- softmax and attention -------------------------------------------------

DevStatus run_softmax(DeviceCtx* ctx, void*, const OpRecord* op) noexcept {
    const SoftmaxShape s = nn_shape<SoftmaxShape>(*op);
    const nn::NnParallel par = fan_out(ctx, uint64_t{s.rows} * s.n, kDeviceCpuGrainElems);
    nn::softmax_rows_parallel(f32(op, 0), s.ldx, f32(op, 1), s.ldy, s.rows, s.n, s.scale, &par);
    return DevStatus::Ok;
}

nn::AttnArgs attn_args_of(const AttentionShape& s) noexcept {
    // Placeholders so the sizing helper's null checks pass; never read.
    static const float kNone = 0.0f;
    static float none_out = 0.0f;
    return nn::AttnArgs{s.tq, s.tk, s.dim, s.heads, &kNone, s.ldq, &kNone, s.ldk, &kNone, s.ldv, &none_out, s.ldo, s.scale};
}

DevStatus run_attention(DeviceCtx* ctx, void*, const OpRecord* op) noexcept {
    const AttentionShape s = nn_shape<AttentionShape>(*op);
    const uint64_t macs = 2u * uint64_t{s.tq} * s.tk * s.dim;
    const nn::NnParallel par = fan_out(ctx, macs, kDeviceCpuMinParallelMacs);
    bool ok = true;
    for (uint32_t b = 0; ok && b < s.batch; ++b) {
        nn::AttnArgs a = attn_args_of(s);
        a.q = f32(op, 0) + b * s.stride_q;
        a.k = f32(op, 1) + b * s.stride_k;
        a.v = f32(op, 2) + b * s.stride_v;
        a.out = f32(op, 3) + b * s.stride_o;
        ok = nn::attention(a, f32(op, 4), op->bufs[4].elems, &par);
    }
    return done(ctx, ok);
}

// ---- block-split ops -------------------------------------------------------

// `fn` handles units [begin, end) of the op, each unit_elems elements.
using RangeFn = void (*)(const OpRecord* op, uint64_t begin, uint64_t end) noexcept;
struct RangeJob {
    const OpRecord* op;
    RangeFn fn;
};

void range_task(void* user, uint32_t begin, uint32_t end, uint32_t) noexcept {
    const RangeJob* j = static_cast<const RangeJob*>(user);
    j->fn(j->op, begin, end);
}

DevStatus split(DeviceCtx* ctx, const OpRecord* op, uint64_t units, uint64_t unit_elems, RangeFn fn) noexcept {
    assert(units > 0u && units <= UINT32_MAX && unit_elems > 0u);
    Scheduler* sched = ctx->scheduler;
    if (sched == nullptr || sched->num_workers <= 1u || units * unit_elems < 2ull * kDeviceCpuGrainElems) {
        fn(op, 0, units);
        return DevStatus::Ok;
    }
    const uint64_t grain = unit_elems >= kDeviceCpuGrainElems ? 1u : kDeviceCpuGrainElems / unit_elems;
    RangeJob j{op, fn};
    sched->submit_range(&range_task, &j, static_cast<uint32_t>(units), static_cast<uint32_t>(grain));
    sched->wait_all();
    return DevStatus::Ok;
}

template <float (*F)(float) noexcept>
void map_range(const OpRecord* op, uint64_t begin, uint64_t end) noexcept {
    const float* x = f32(op, 0);
    float* y = f32(op, 1);
    for (uint64_t i = begin; i < end; ++i) y[i] = F(x[i]);
}

void scale_range(const OpRecord* op, uint64_t begin, uint64_t end) noexcept {
    const float* x = f32(op, 0);
    float* y = f32(op, 1);
    const float a = op->f[0];
    for (uint64_t i = begin; i < end; ++i) y[i] = x[i] * a;
}

void glu_range(const OpRecord* op, uint64_t begin, uint64_t end) noexcept {
    nn::glu(f32(op, 0) + begin, f32(op, 1) + begin, f32(op, 2) + begin, end - begin);
}

DevStatus run_elementwise(DeviceCtx* ctx, void*, const OpRecord* op) noexcept {
    switch (op->kind) {
        case OpKind::Gelu: return split(ctx, op, op->n, 1u, &map_range<nn::gelu_f32>);
        case OpKind::Sigmoid: return split(ctx, op, op->n, 1u, &map_range<nn::sigmoid_f32>);
        case OpKind::Tanh: return split(ctx, op, op->n, 1u, &map_range<nn::tanh_f32>);
        case OpKind::Scale: return split(ctx, op, op->n, 1u, &scale_range);
        case OpKind::Glu: return split(ctx, op, op->n, 1u, &glu_range);
        default: return done(ctx, false);
    }
}

void rows_range(const OpRecord* op, uint64_t begin, uint64_t end) noexcept {
    const uint64_t cols = nn_shape<RowsShape>(*op).cols;
    const float* v = f32(op, 1);
    for (uint64_t r = begin; r < end; ++r) {
        const float* x = f32(op, 0) + r * cols;
        float* y = f32(op, 2) + r * cols;
        if (op->kind == OpKind::ScaleRows) {
            const float a = v[r];
            for (uint64_t c = 0; c < cols; ++c) y[c] = x[c] * a;
        } else if (op->kind == OpKind::AddRows) {
            const float a = v[r];
            for (uint64_t c = 0; c < cols; ++c) y[c] = x[c] + a;
        } else if (op->kind == OpKind::AddCols) {
            for (uint64_t c = 0; c < cols; ++c) y[c] = x[c] + v[c];
        } else {
            assert(op->kind == OpKind::ScaleCols);
            for (uint64_t c = 0; c < cols; ++c) y[c] = x[c] * v[c];
        }
    }
}

DevStatus run_rows(DeviceCtx* ctx, void*, const OpRecord* op) noexcept {
    const RowsShape s = nn_shape<RowsShape>(*op);
    return split(ctx, op, s.rows, s.cols, &rows_range);
}

void copy_range(const OpRecord* op, uint64_t begin, uint64_t end) noexcept {
    const CopyShape s = nn_shape<CopyShape>(*op);
    for (uint64_t r = begin; r < end; ++r) {
        float* d = f32(op, 1) + r * s.ldd;
        if (op->bufs[0].dtype == DType::F16) {
            const uint16_t* h = f16(op, 0) + r * s.lds;
            for (uint64_t c = 0; c < s.cols; ++c) d[c] = nn::half_to_float(h[c]);
        } else {
            std::memcpy(d, f32(op, 0) + r * s.lds, static_cast<size_t>(s.cols * sizeof(float)));
        }
    }
}

DevStatus run_copy(DeviceCtx* ctx, void*, const OpRecord* op) noexcept {
    const CopyShape s = nn_shape<CopyShape>(*op);
    return split(ctx, op, s.rows, s.cols, &copy_range);
}

// A unit is one innermost output row. Rows of the same output plane are
// walked in tiles, so a transpose reads whole cache lines of the source.
void permute_range(const OpRecord* op, uint64_t begin, uint64_t end) noexcept {
    constexpr uint64_t kTile = 16u;
    const PermuteShape s = nn_shape<PermuteShape>(*op);
    const uint64_t in_stride[4] = {uint64_t{s.dims[1]} * s.dims[2] * s.dims[3], uint64_t{s.dims[2]} * s.dims[3], s.dims[3], 1u};
    uint64_t d[4], st[4];
    for (uint32_t i = 0; i < 4u; ++i) {
        d[i] = s.dims[s.perm[i]];
        st[i] = in_stride[s.perm[i]];
    }
    const float* x = f32(op, 0);
    float* y = f32(op, 1);
    while (begin < end) {
        const uint64_t plane = begin / d[2], r0 = begin % d[2];
        const uint64_t left = d[2] - r0;
        const uint64_t rows = end - begin < left ? end - begin : left;
        const uint64_t tile = rows < kTile ? rows : kTile;
        const float* src = x + (plane / d[1]) * st[0] + (plane % d[1]) * st[1] + r0 * st[2];
        float* dst = y + begin * d[3];
        if (st[3] == 1u) {
            for (uint64_t r = 0; r < tile; ++r) std::memcpy(dst + r * d[3], src + r * st[2], static_cast<size_t>(d[3] * sizeof(float)));
        } else {
            for (uint64_t c = 0; c < d[3]; ++c) {
                for (uint64_t r = 0; r < tile; ++r) dst[r * d[3] + c] = src[r * st[2] + c * st[3]];
            }
        }
        begin += tile;
    }
}

DevStatus run_permute(DeviceCtx* ctx, void*, const OpRecord* op) noexcept {
    const PermuteShape s = nn_shape<PermuteShape>(*op);
    const uint64_t inner = s.dims[s.perm[3]];
    return split(ctx, op, op->n / inner, inner, &permute_range);
}

// ---- scratch ---------------------------------------------------------------

uint64_t cpu_scratch_floats(const DeviceCtx* ctx, const OpRecord* op) noexcept {
    switch (op->kind) {
        case OpKind::Gemm: return nn::gemm_workspace_floats(gemm_args_of(op));
        case OpKind::Conv2d: return conv_tile_floats(conv_shape_of(nn_shape<Conv2dShape>(*op)));
        case OpKind::ConvTranspose2d:
            return nn::conv_transpose_workspace_floats(conv_shape_of(nn_shape<Conv2dShape>(*op)), false);
        case OpKind::Attention: {
            const nn::NnParallel par = nn::nn_parallel_from_scheduler(ctx->scheduler);
            return nn::attention_workspace_floats(attn_args_of(nn_shape<AttentionShape>(*op)), nn::nn_max_slots(&par));
        }
        default: return 0u;
    }
}

}  // namespace

void cpu_nn_register(DeviceOps* ops) noexcept {
    assert(ops != nullptr);
    const auto set = [ops](OpKind kind, OpFn fn) noexcept { ops->op[static_cast<uint32_t>(kind)] = fn; };
    set(OpKind::Gemm, &run_gemm);
    set(OpKind::Conv2d, &run_conv);
    set(OpKind::ConvTranspose2d, &run_conv);
    set(OpKind::GroupNorm, &run_group_norm);
    set(OpKind::LayerNorm, &run_layer_norm);
    for (OpKind k : {OpKind::Gelu, OpKind::Sigmoid, OpKind::Tanh, OpKind::Glu, OpKind::Scale}) set(k, &run_elementwise);
    for (OpKind k : {OpKind::ScaleRows, OpKind::ScaleCols, OpKind::AddRows, OpKind::AddCols}) set(k, &run_rows);
    set(OpKind::Softmax, &run_softmax);
    set(OpKind::Attention, &run_attention);
    set(OpKind::Copy, &run_copy);
    set(OpKind::Permute, &run_permute);
    ops->scratch_floats = &cpu_scratch_floats;
}

}  // namespace compute
}  // namespace bolt
