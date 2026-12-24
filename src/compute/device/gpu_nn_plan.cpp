// gpu_nn_plan.cpp — see gpu_nn_plan.h.
//
// 64-bit strides narrow to 32 bits here. A stride that is ever multiplied by
// something other than zero lies inside a validated range of at most 2^31
// elements (nn_ops.cpp), so only strides nobody uses can lose bits.

#include "gpu_nn_plan.h"

#include <cassert>
#include <cmath>
#include <cstring>

#include "bolt/compute/nn_ops.h"

namespace bolt {
namespace compute {

namespace {

uint32_t u32(uint64_t v) noexcept { return static_cast<uint32_t>(v); }
uint32_t tiles_of(uint64_t n, uint32_t tile) noexcept { return u32((n + tile - 1u) / tile); }

struct Emit {
    GpuEmitFn fn;
    void* user;
};

// `items` work items, `per_group` of them in one workgroup.
template <class Params>
DevStatus emit(const Emit& e, GpuNnKernel kernel, const Params& p, uint64_t items, uint32_t per_group = 1u) noexcept {
    static_assert(sizeof(Params) <= kGpuParamWords * sizeof(uint32_t), "parameter block size");
    assert(items >= 1u && items <= UINT32_MAX);
    GpuDispatch d;
    d.kernel = kernel;
    const uint32_t groups = tiles_of(items, per_group);
    d.groups = groups < kDeviceMaxGroupsX ? groups : kDeviceMaxGroupsX;
    d.param_bytes = sizeof(Params);
    std::memcpy(d.params, &p, sizeof(Params));
    return e.fn(e.user, d);
}

// The flags of argument 0 or 1 when it is F16.
uint32_t half_flags(const OpRecord& op, uint32_t arg) noexcept {
    assert(arg <= 1u);
    const BufArg& a = op.bufs[arg];
    if (a.dtype != DType::F16) return 0u;
    return (arg == 0u ? kGpuHalfA : kGpuHalfB) | ((a.offset & 1u) == 0u ? 0u : (arg == 0u ? kGpuOddA : kGpuOddB));
}

DevStatus plan_gemm(const OpRecord& op, const Emit& e) noexcept {
    const GemmShape s = nn_shape<GemmShape>(op);
    GpuGemmParams p{};
    p.flags = (s.trans_a ? kGpuTransA : 0u) | (s.trans_b ? kGpuTransB : 0u) | (s.accumulate ? kGpuAccumulate : 0u) |
              (s.bias != GemmBias::None ? kGpuBias : 0u) | (s.bias == GemmBias::PerRow ? kGpuBiasPerRow : 0u) |
              half_flags(op, 0) | half_flags(op, 1);
    p.m = s.m, p.n = s.n, p.k = s.k, p.batch = s.batch;
    p.lda = u32(s.lda), p.ldb = u32(s.ldb), p.ldc = u32(s.ldc);
    p.stride_a = u32(s.stride_a), p.stride_b = u32(s.stride_b), p.stride_c = u32(s.stride_c), p.stride_bias = u32(s.stride_bias);
    const uint64_t tiles = uint64_t{s.batch} * tiles_of(s.m, kGpuTileRows) * tiles_of(s.n, kGpuTile);
    p.tiles = u32(tiles);
    return emit(e, GpuNnKernel::Gemm, p, tiles);
}

uint32_t pack_up(uint32_t n) noexcept { return tiles_of(n, kGpuPackAlign) * kGpuPackAlign; }

uint64_t packed_weights(const Conv2dShape& s) noexcept {
    return uint64_t{s.groups} * s.kh * s.kw * pack_up(s.cin / s.groups) * pack_up(s.cout / s.groups);
}

DevStatus plan_conv(const OpRecord& op, const Emit& e) noexcept {
    const Conv2dShape s = nn_shape<Conv2dShape>(op);
    const bool transposed = op.kind == OpKind::ConvTranspose2d;
    GpuConvParams p{};
    const bool ok = transposed ? conv_transpose2d_out(s, &p.ho, &p.wo) : conv2d_out(s, &p.ho, &p.wo);
    assert(ok);
    if (!ok) return DevStatus::InvalidArg;
    p.flags = (transposed ? kGpuTransposed : 0u) | (op.bufs[2].buf != nullptr ? kGpuBias : 0u) | half_flags(op, 1);
    p.gi = s.cin / s.groups, p.go = s.cout / s.groups, p.groups = s.groups, p.batch = s.batch;
    p.h = s.h, p.w = s.w, p.kh = s.kh, p.kw = s.kw, p.sh = s.sh, p.sw = s.sw;
    p.ph = s.ph, p.pw = s.pw, p.dh = s.dh, p.dw = s.dw;
    // A transposed conv's columns of one residue mod sw read consecutive
    // input columns, like a forward conv of stride 1.
    p.phases = !transposed ? 1u : (s.sw < p.wo ? s.sw : p.wo);
    p.qtiles = tiles_of(transposed ? tiles_of(p.wo, s.sw) : p.wo, kGpuTile);
    const uint64_t packed = packed_weights(s);
    p.tiles = u32(packed);
    const DevStatus st = emit(e, GpuNnKernel::ConvPack, p, packed, kDeviceGroupThreads);
    if (st != DevStatus::Ok) return st;
    const uint64_t tiles = uint64_t{s.batch} * s.groups * tiles_of(p.go, kGpuTileRows) * p.ho * p.phases * p.qtiles;
    p.tiles = u32(tiles);
    return emit(e, GpuNnKernel::Conv, p, tiles);
}

DevStatus plan_group_norm(const OpRecord& op, const Emit& e) noexcept {
    const GroupNormShape s = nn_shape<GroupNormShape>(op);
    GpuNormParams p{};
    p.flags = (op.bufs[1].buf != nullptr ? kGpuWeight : 0u) | (op.bufs[2].buf != nullptr ? kGpuBias : 0u);
    p.channels = s.channels, p.height = s.height, p.groups = s.groups, p.length = u32(s.length);
    p.eps = s.eps;
    p.total = u32(uint64_t{s.channels / s.groups} * s.length);
    const uint32_t wanted = tiles_of(p.total, kGpuNormChunk);
    p.chunk = wanted <= kGpuNormMaxChunks ? kGpuNormChunk : tiles_of(p.total, kGpuNormMaxChunks);
    p.chunks = tiles_of(p.total, p.chunk);
    const uint32_t fit = kGpuNormParts / p.chunks;
    const uint32_t round = fit < kGpuNormUnits ? fit : kGpuNormUnits;
    const uint64_t units = uint64_t{s.batch} * s.groups * s.height;  // at most op.n
    assert(p.chunks >= 1u && p.chunks <= kGpuNormMaxChunks && round >= 1u && units <= op.n);
    DevStatus st = DevStatus::Ok;
    for (uint64_t u = 0; st == DevStatus::Ok && u < units; u += round) {
        p.unit0 = u32(u);
        p.units = u32(units - u < round ? units - u : round);
        p.tiles = p.units * p.chunks;
        st = emit(e, GpuNnKernel::NormPart, p, p.tiles);
        p.tiles = p.units;
        if (st == DevStatus::Ok) st = emit(e, GpuNnKernel::NormStats, p, p.tiles);
        p.tiles = p.units * p.total;
        if (st == DevStatus::Ok) st = emit(e, GpuNnKernel::NormApply, p, p.tiles, kDeviceGroupThreads);
    }
    return st;
}

DevStatus plan_layer_norm(const OpRecord& op, const Emit& e) noexcept {
    const LayerNormShape s = nn_shape<LayerNormShape>(op);
    GpuLayerNormParams p{};
    p.tiles = s.rows;
    p.flags = (op.bufs[1].buf != nullptr ? kGpuWeight : 0u) | (op.bufs[2].buf != nullptr ? kGpuBias : 0u);
    p.d = s.d, p.ldx = u32(s.ldx), p.ldy = u32(s.ldy), p.eps = s.eps;
    return emit(e, GpuNnKernel::LayerNorm, p, s.rows);
}

DevStatus plan_elementwise(const OpRecord& op, const Emit& e) noexcept {
    const GpuUnaryParams p{u32(op.n), static_cast<uint32_t>(op.kind), op.f[0]};
    return emit(e, op.kind == OpKind::Glu ? GpuNnKernel::Glu : GpuNnKernel::Unary, p, op.n, kDeviceGroupThreads);
}

DevStatus plan_rows(const OpRecord& op, const Emit& e) noexcept {
    const RowsShape s = nn_shape<RowsShape>(op);
    const GpuRowsParams p{u32(op.n), static_cast<uint32_t>(op.kind), u32(s.cols)};
    return emit(e, GpuNnKernel::Rows, p, op.n, kDeviceGroupThreads);
}

DevStatus plan_softmax(const OpRecord& op, const Emit& e) noexcept {
    const SoftmaxShape s = nn_shape<SoftmaxShape>(op);
    const GpuSoftmaxParams p{s.rows, s.n, u32(s.ldx), u32(s.ldy), s.scale};
    return emit(e, GpuNnKernel::Softmax, p, s.rows);
}

DevStatus plan_attention(const OpRecord& op, const Emit& e) noexcept {
    const AttentionShape s = nn_shape<AttentionShape>(op);
    GpuAttentionParams p{};
    p.tq = s.tq, p.tk = s.tk, p.head_dim = s.dim / s.heads, p.heads = s.heads, p.batch = s.batch;
    p.ldq = u32(s.ldq), p.ldk = u32(s.ldk), p.ldv = u32(s.ldv), p.ldo = u32(s.ldo);
    p.stride_q = u32(s.stride_q), p.stride_k = u32(s.stride_k), p.stride_v = u32(s.stride_v), p.stride_o = u32(s.stride_o);
    p.scale = s.scale != 0.0f ? s.scale : static_cast<float>(1.0 / std::sqrt(static_cast<double>(p.head_dim)));
    const uint64_t tiles = uint64_t{s.batch} * s.heads * tiles_of(s.tq, kGpuTile) * tiles_of(p.head_dim, kGpuAttnCols);
    p.tiles = u32(tiles);
    return emit(e, GpuNnKernel::Attention, p, tiles);
}

DevStatus plan_copy(const OpRecord& op, const Emit& e) noexcept {
    const CopyShape s = nn_shape<CopyShape>(op);
    const uint64_t n = s.rows * s.cols;  // op.n counts the gaps between rows too
    const GpuCopyParams p{u32(n), half_flags(op, 0), u32(s.cols), u32(s.lds), u32(s.ldd)};
    return emit(e, GpuNnKernel::Copy, p, n, kDeviceGroupThreads);
}

DevStatus plan_permute(const OpRecord& op, const Emit& e) noexcept {
    const PermuteShape s = nn_shape<PermuteShape>(op);
    const uint32_t in[4] = {s.dims[1] * s.dims[2] * s.dims[3], s.dims[2] * s.dims[3], s.dims[3], 1u};
    GpuPermuteParams p{};
    p.n = u32(op.n);
    for (uint32_t i = 0; i < 4u; ++i) {
        p.dims[i] = s.dims[s.perm[i]];
        p.stride[i] = in[s.perm[i]];
    }
    return emit(e, GpuNnKernel::Permute, p, op.n, kDeviceGroupThreads);
}

}  // namespace

DevStatus gpu_nn_plan(const OpRecord& op, GpuEmitFn fn, void* user) noexcept {
    assert(op_is_nn(op.kind) && op.n >= 1u && fn != nullptr);
    const Emit e{fn, user};
    switch (op.kind) {
        case OpKind::Gemm: return plan_gemm(op, e);
        case OpKind::Conv2d:
        case OpKind::ConvTranspose2d: return plan_conv(op, e);
        case OpKind::GroupNorm: return plan_group_norm(op, e);
        case OpKind::LayerNorm: return plan_layer_norm(op, e);
        case OpKind::Gelu:
        case OpKind::Sigmoid:
        case OpKind::Tanh:
        case OpKind::Scale:
        case OpKind::Glu: return plan_elementwise(op, e);
        case OpKind::ScaleRows:
        case OpKind::ScaleCols:
        case OpKind::AddRows:
        case OpKind::AddCols: return plan_rows(op, e);
        case OpKind::Softmax: return plan_softmax(op, e);
        case OpKind::Attention: return plan_attention(op, e);
        case OpKind::Copy: return plan_copy(op, e);
        case OpKind::Permute: return plan_permute(op, e);
        default: return DevStatus::Unsupported;
    }
}

uint64_t gpu_nn_scratch_floats(const DeviceCtx*, const OpRecord* op) noexcept {
    assert(op != nullptr);
    const bool conv = op->kind == OpKind::Conv2d || op->kind == OpKind::ConvTranspose2d;
    return conv ? packed_weights(nn_shape<Conv2dShape>(*op)) : 0u;
}

}  // namespace compute
}  // namespace bolt
