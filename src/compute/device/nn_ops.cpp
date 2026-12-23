// nn_ops.cpp — recorders and record validation of the NN ops
// (bolt/compute/nn_ops.h, MAXX-106). Validation is a function of the record
// alone and runs inside stream_record, so a hand-made record is checked like
// a recorded one.

#include "bolt/compute/nn_ops.h"

#include <cassert>
#include <cmath>
#include <type_traits>

#include "bolt/nn/nn_limits.h"

namespace bolt {
namespace compute {

namespace {

constexpr uint32_t kMaxDim = nn::kNnMaxDim;
// Past every buffer and still far from overflowing a sum of a few of them.
constexpr uint64_t kHuge = 1ull << 60;

uint64_t mul(uint64_t a, uint64_t b) noexcept { return (b != 0u && a > kHuge / b) ? kHuge : a * b; }

// Elements spanned by `count` runs of `inner` elements, `stride` apart.
uint64_t span(uint64_t count, uint64_t stride, uint64_t inner) noexcept {
    assert(count >= 1u);
    const uint64_t s = mul(count - 1u, stride) + inner;
    return s > kHuge ? kHuge : s;
}

bool dim_ok(uint64_t v) noexcept { return v >= 1u && v <= kMaxDim; }

// What validation derives per argument.
struct Extents {
    uint64_t elems[kDeviceMaxOpBufs] = {};
    uint32_t nbufs = 0;
    uint32_t out = 0;           // index of the output
    uint32_t optional = 0;      // bit i: argument i may be null
    uint32_t f16 = 0;           // bit i: argument i may be F16
    bool in_place = false;      // out may equal an input range
    bool scratch = false;       // the last argument is scratch
    const char* why = nullptr;  // set on refusal
};

bool no(Extents* e, const char* why) noexcept {
    e->why = why;
    return false;
}

bool ext_gemm(const OpRecord& op, Extents* e) noexcept {
    const GemmShape g = nn_shape<GemmShape>(op);
    if (!dim_ok(g.m) || !dim_ok(g.n) || !dim_ok(g.k) || g.batch == 0u || g.batch > nn::kNnMaxBatch) return no(e, "gemm: bad size");
    if (g.lda < (g.trans_a ? g.m : g.k) || g.ldb < (g.trans_b ? g.k : g.n) || g.ldc < g.n) return no(e, "gemm: row stride is too small");
    if (g.batch > 1u && g.stride_c < mul(g.m, g.ldc)) return no(e, "gemm: batch items of c overlap");
    if (static_cast<uint8_t>(g.bias) > 2u) return no(e, "gemm: bad bias mode");
    const uint64_t a = g.trans_a ? span(g.k, g.lda, g.m) : span(g.m, g.lda, g.k);
    const uint64_t b = g.trans_b ? span(g.n, g.ldb, g.k) : span(g.k, g.ldb, g.n);
    e->elems[0] = span(g.batch, g.stride_a, a);
    e->elems[1] = span(g.batch, g.stride_b, b);
    const bool has_bias = g.bias != GemmBias::None;
    if (has_bias != (op.bufs[2].buf != nullptr)) return no(e, "gemm: bias mode and bias buffer disagree");
    e->elems[2] = has_bias ? span(g.batch, g.stride_bias, g.bias == GemmBias::PerRow ? g.m : g.n) : 0u;
    e->elems[3] = span(g.batch, g.stride_c, span(g.m, g.ldc, g.n));
    e->nbufs = 5;
    e->out = 3;
    e->optional = 1u << 2;
    e->f16 = 1u << 0 | 1u << 1;
    e->scratch = true;
    return true;
}

bool conv_common(const Conv2dShape& s) noexcept {
    if (!dim_ok(s.cin) || !dim_ok(s.cout) || !dim_ok(s.h) || !dim_ok(s.w)) return false;
    if (s.groups == 0u || s.groups > nn::kConvMaxGroups || s.cin % s.groups != 0u || s.cout % s.groups != 0u) return false;
    if (s.kh == 0u || s.kw == 0u || s.kh > nn::kConvMaxKernel || s.kw > nn::kConvMaxKernel) return false;
    if (s.sh == 0u || s.sw == 0u || s.sh > nn::kConvMaxStride || s.sw > nn::kConvMaxStride) return false;
    if (!dim_ok(s.dh) || !dim_ok(s.dw) || s.ph > kMaxDim || s.pw > kMaxDim) return false;
    return s.batch >= 1u && s.batch <= nn::kNnMaxBatch;
}

// Output extent when it is in 1..kMaxDim.
bool extent(int64_t v, uint32_t* out) noexcept {
    if (v < 1 || v > int64_t{kMaxDim}) return false;
    *out = static_cast<uint32_t>(v);
    return true;
}

bool forward_extent(uint32_t in, uint32_t k, uint32_t s, uint32_t p, uint32_t d, uint32_t* out) noexcept {
    const int64_t room = int64_t{in} + 2 * int64_t{p} - int64_t{d} * (int64_t{k} - 1) - 1;
    return room >= 0 && extent(room / s + 1, out);
}

bool transposed_extent(uint32_t in, uint32_t k, uint32_t s, uint32_t p, uint32_t d, uint32_t op, uint32_t* out) noexcept {
    if (op != 0u && op >= s && op >= d) return false;  // torch's rule
    return extent((int64_t{in} - 1) * s - 2 * int64_t{p} + int64_t{d} * (int64_t{k} - 1) + op + 1, out);
}

bool ext_conv(const OpRecord& op, bool transposed, Extents* e) noexcept {
    const Conv2dShape s = nn_shape<Conv2dShape>(op);
    uint32_t ho = 0, wo = 0;
    if (!(transposed ? conv_transpose2d_out(s, &ho, &wo) : conv2d_out(s, &ho, &wo))) return no(e, "conv: bad shape or empty output");
    // The kernels run one GEMM of taps x positions per group.
    const uint64_t taps = mul((transposed ? s.cout : s.cin) / s.groups, uint64_t{s.kh} * s.kw);
    const uint64_t positions = transposed ? uint64_t{s.h} * s.w : uint64_t{ho} * wo;
    if (!dim_ok(taps) || !dim_ok(positions) || !dim_ok(mul(taps, s.groups))) return no(e, "conv: kernel or image is too large");
    e->elems[0] = mul(mul(s.batch, s.cin), uint64_t{s.h} * s.w);
    e->elems[1] = mul(mul(s.cout, s.cin / s.groups), uint64_t{s.kh} * s.kw);
    e->elems[2] = s.cout;
    e->elems[3] = mul(mul(s.batch, s.cout), uint64_t{ho} * wo);
    e->nbufs = 5;
    e->out = 3;
    e->optional = 1u << 2;
    e->f16 = 1u << 1;
    e->scratch = true;
    return true;
}

bool ext_group_norm(const OpRecord& op, Extents* e) noexcept {
    const GroupNormShape s = nn_shape<GroupNormShape>(op);
    if (!dim_ok(s.channels) || !dim_ok(s.height) || s.batch == 0u || s.batch > nn::kNnMaxBatch) return no(e, "group_norm: bad size");
    if (s.groups == 0u || s.groups > nn::kNormMaxGroups || s.channels % s.groups != 0u) return no(e, "group_norm: bad group count");
    if (s.length == 0u || s.length > kDeviceMaxOpElems) return no(e, "group_norm: bad length");
    if (!(s.eps >= 0.0f) || !std::isfinite(s.eps)) return no(e, "group_norm: bad eps");
    e->elems[0] = e->elems[3] = mul(mul(s.batch, s.channels), mul(s.height, s.length));
    e->elems[1] = e->elems[2] = s.channels;
    e->nbufs = 4;
    e->out = 3;
    e->optional = 1u << 1 | 1u << 2;
    e->in_place = true;
    return true;
}

bool ext_layer_norm(const OpRecord& op, Extents* e) noexcept {
    const LayerNormShape s = nn_shape<LayerNormShape>(op);
    if (!dim_ok(s.rows) || !dim_ok(s.d) || s.ldx < s.d || s.ldy < s.d) return no(e, "layer_norm: bad size or stride");
    if (!(s.eps >= 0.0f) || !std::isfinite(s.eps)) return no(e, "layer_norm: bad eps");
    e->elems[0] = span(s.rows, s.ldx, s.d);
    e->elems[1] = e->elems[2] = s.d;
    e->elems[3] = span(s.rows, s.ldy, s.d);
    e->nbufs = 4;
    e->out = 3;
    e->optional = 1u << 1 | 1u << 2;
    e->in_place = s.ldx == s.ldy;
    return true;
}

bool ext_elementwise(const OpRecord& op, uint32_t inputs, Extents* e) noexcept {
    if (op.n == 0u || op.n > kDeviceMaxOpElems) return no(e, "elementwise: n must be in 1..2^31");
    for (uint32_t i = 0; i <= inputs; ++i) e->elems[i] = op.n;
    e->nbufs = inputs + 1u;
    e->out = inputs;
    e->in_place = true;
    return true;
}

bool ext_rows(const OpRecord& op, bool per_col, Extents* e) noexcept {
    const RowsShape s = nn_shape<RowsShape>(op);
    if (!dim_ok(s.rows) || s.cols == 0u || s.cols > kDeviceMaxOpElems) return no(e, "rows op: bad size");
    e->elems[0] = e->elems[2] = mul(s.rows, s.cols);
    e->elems[1] = per_col ? s.cols : s.rows;
    e->nbufs = 3;
    e->out = 2;
    e->in_place = true;
    return true;
}

bool ext_softmax(const OpRecord& op, Extents* e) noexcept {
    const SoftmaxShape s = nn_shape<SoftmaxShape>(op);
    if (!dim_ok(s.rows) || !dim_ok(s.n) || s.ldx < s.n || s.ldy < s.n) return no(e, "softmax: bad size or stride");
    e->elems[0] = span(s.rows, s.ldx, s.n);
    e->elems[1] = span(s.rows, s.ldy, s.n);
    e->nbufs = 2;
    e->out = 1;
    e->in_place = s.ldx == s.ldy;
    return true;
}

bool ext_attention(const OpRecord& op, Extents* e) noexcept {
    const AttentionShape s = nn_shape<AttentionShape>(op);
    if (!dim_ok(s.tq) || !dim_ok(s.tk) || !dim_ok(s.dim) || s.batch == 0u || s.batch > nn::kNnMaxBatch) return no(e, "attention: bad size");
    if (s.heads == 0u || s.heads > nn::kAttnMaxHeads || s.dim % s.heads != 0u) return no(e, "attention: bad head count");
    if (s.ldq < s.dim || s.ldk < s.dim || s.ldv < s.dim || s.ldo < s.dim) return no(e, "attention: row stride is too small");
    if (s.batch > 1u && s.stride_o < mul(s.tq, s.ldo)) return no(e, "attention: batch items of the output overlap");
    e->elems[0] = span(s.batch, s.stride_q, span(s.tq, s.ldq, s.dim));
    e->elems[1] = span(s.batch, s.stride_k, span(s.tk, s.ldk, s.dim));
    e->elems[2] = span(s.batch, s.stride_v, span(s.tk, s.ldv, s.dim));
    e->elems[3] = span(s.batch, s.stride_o, span(s.tq, s.ldo, s.dim));
    e->nbufs = 5;
    e->out = 3;
    e->scratch = true;
    return true;
}

bool ext_copy(const OpRecord& op, Extents* e) noexcept {
    const CopyShape s = nn_shape<CopyShape>(op);
    if (!dim_ok(s.rows) || s.cols == 0u || s.cols > kDeviceMaxOpElems || s.lds < s.cols || s.ldd < s.cols) return no(e, "copy: bad size or stride");
    e->elems[0] = span(s.rows, s.lds, s.cols);
    e->elems[1] = span(s.rows, s.ldd, s.cols);
    e->nbufs = 2;
    e->out = 1;
    e->f16 = 1u << 0;
    return true;
}

bool ext_permute(const OpRecord& op, Extents* e) noexcept {
    const PermuteShape s = nn_shape<PermuteShape>(op);
    uint32_t seen = 0;
    uint64_t n = 1;
    for (uint32_t i = 0; i < 4u; ++i) {
        if (!dim_ok(s.dims[i]) || s.perm[i] > 3u) return no(e, "permute: bad dims or perm");
        seen |= 1u << s.perm[i];
        n = mul(n, s.dims[i]);
    }
    if (seen != 0xFu) return no(e, "permute: perm repeats an axis");
    e->elems[0] = e->elems[1] = n;
    e->nbufs = 2;
    e->out = 1;
    return true;
}

bool extents_of(const OpRecord& op, Extents* e) noexcept {
    switch (op.kind) {
        case OpKind::Gemm: return ext_gemm(op, e);
        case OpKind::Conv2d: return ext_conv(op, false, e);
        case OpKind::ConvTranspose2d: return ext_conv(op, true, e);
        case OpKind::GroupNorm: return ext_group_norm(op, e);
        case OpKind::LayerNorm: return ext_layer_norm(op, e);
        case OpKind::Gelu:
        case OpKind::Sigmoid:
        case OpKind::Tanh:
        case OpKind::Scale: return ext_elementwise(op, 1u, e);
        case OpKind::Glu: return ext_elementwise(op, 2u, e);
        case OpKind::ScaleRows:
        case OpKind::AddRows: return ext_rows(op, false, e);
        case OpKind::ScaleCols:
        case OpKind::AddCols: return ext_rows(op, true, e);
        case OpKind::Softmax: return ext_softmax(op, e);
        case OpKind::Attention: return ext_attention(op, e);
        case OpKind::Copy: return ext_copy(op, e);
        case OpKind::Permute: return ext_permute(op, e);
        default: return no(e, "not an NN op");
    }
}

// Byte range of an argument: by host address when there is one (two wrapped
// buffers may share memory), else within its handle.
struct Range {
    const void* space;
    uint64_t begin, end;
};

Range range_of(const BufArg& a) noexcept {
    const uint64_t esize = a.dtype == DType::F16 ? 2u : 4u;
    const bool host = a.buf->host != nullptr;
    const uint64_t base = host ? reinterpret_cast<uintptr_t>(a.buf->host) : 0u;
    return Range{host ? nullptr : a.buf->handle, base + a.offset * esize, base + (a.offset + a.elems) * esize};
}

bool overlap(const Range& a, const Range& b) noexcept { return a.space == b.space && a.begin < b.end && b.begin < a.end; }

DevStatus check_aliases(DeviceCtx* ctx, const OpRecord& op, const Extents& e) noexcept {
    for (uint32_t w = 0; w < e.nbufs; ++w) {
        const bool scratch = e.scratch && w + 1u == e.nbufs;
        if ((w != e.out && !scratch) || op.bufs[w].buf == nullptr) continue;
        const Range out = range_of(op.bufs[w]);
        for (uint32_t r = 0; r < e.nbufs; ++r) {
            if (r == w || op.bufs[r].buf == nullptr) continue;
            const Range in = range_of(op.bufs[r]);
            if (!overlap(out, in)) continue;
            const bool same = out.begin == in.begin && out.end == in.end;
            if (!scratch && same && e.in_place) continue;
            return device_fail(ctx, DevStatus::InvalidArg, "op %u: buffer %u overlaps buffer %u",
                               static_cast<unsigned>(op.kind), w, r);
        }
    }
    return DevStatus::Ok;
}

bool args_shape_ok(const OpRecord& op, Extents* e) noexcept {
    for (uint32_t i = 0; i < e->nbufs; ++i) {
        const BufArg& a = op.bufs[i];
        const bool scratch = e->scratch && i + 1u == e->nbufs;
        if (a.buf == nullptr) {
            if (scratch ? e->elems[i] != 0u : (e->optional >> i & 1u) == 0u) return no(e, "a required buffer (or scratch) is missing");
            continue;
        }
        // Refused here, before the alias check forms byte ranges from them.
        if (a.offset > kDeviceMaxElemEnd || e->elems[i] > kDeviceMaxOpElems) return no(e, "a buffer range is too large");
        const bool f16_ok = (e->f16 >> i & 1u) != 0u;
        if (a.dtype != DType::F32 && !(f16_ok && a.dtype == DType::F16)) return no(e, "unsupported buffer dtype");
    }
    return true;
}

}  // namespace

DevStatus nn_record_prepare(DeviceCtx* ctx, OpRecord* op) noexcept {
    assert(ctx != nullptr && op != nullptr && op_is_nn(op->kind));
    Extents e;
    bool ok = extents_of(*op, &e);
    if (ok && op->nbufs != e.nbufs) ok = no(&e, "wrong buffer count");
    if (ok && e.scratch) {
        const uint32_t last = e.nbufs - 1u;
        e.elems[last] = ctx->ops.scratch_floats != nullptr ? ctx->ops.scratch_floats(ctx, op) : 0u;
        if (e.elems[last] == 0u) op->bufs[last] = BufArg{};
    }
    ok = ok && args_shape_ok(*op, &e);
    if (!ok) return device_fail(ctx, DevStatus::InvalidArg, "op %u: %s", static_cast<unsigned>(op->kind), e.why);
    for (uint32_t i = 0; i < e.nbufs; ++i) op->bufs[i].elems = op->bufs[i].buf != nullptr ? e.elems[i] : 0u;
    op->n = e.elems[e.out];
    return check_aliases(ctx, *op, e);
}

bool conv2d_out(const Conv2dShape& s, uint32_t* ho, uint32_t* wo) noexcept {
    assert(ho != nullptr && wo != nullptr);
    return conv_common(s) && s.oph == 0u && s.opw == 0u && forward_extent(s.h, s.kh, s.sh, s.ph, s.dh, ho) &&
           forward_extent(s.w, s.kw, s.sw, s.pw, s.dw, wo);
}

bool conv_transpose2d_out(const Conv2dShape& s, uint32_t* ho, uint32_t* wo) noexcept {
    assert(ho != nullptr && wo != nullptr);
    return conv_common(s) && transposed_extent(s.h, s.kh, s.sh, s.ph, s.dh, s.oph, ho) &&
           transposed_extent(s.w, s.kw, s.sw, s.pw, s.dw, s.opw, wo);
}

// ---- recorders -------------------------------------------------------------

namespace {

template <class Shape>
OpRecord make(OpKind kind, const Shape& shape) noexcept {
    static_assert(std::is_trivially_copyable_v<Shape> && sizeof(Shape) <= sizeof(OpRecord::i));
    OpRecord op;
    op.kind = kind;
    op.n = 1;  // nn_record_prepare sets the real count
    std::memcpy(op.i, &shape, sizeof(Shape));
    return op;
}

template <class... Args>
DevStatus record(Stream* s, OpRecord* op, const Args&... args) noexcept {
    static_assert(sizeof...(Args) <= kDeviceMaxOpBufs);
    uint8_t n = 0;
    ((op->bufs[n++] = args), ...);
    op->nbufs = n;
    return stream_record(s, op);
}

template <class Shape>
uint64_t scratch_of(const DeviceCtx* ctx, OpKind kind, const Shape& shape) noexcept {
    if (ctx == nullptr || !ctx->open || ctx->ops.scratch_floats == nullptr) return 0u;
    OpRecord op = make(kind, shape);
    static const Buf kSomeBias{};
    if (kind == OpKind::Gemm && nn_shape<GemmShape>(op).bias != GemmBias::None) op.bufs[2].buf = &kSomeBias;
    Extents e;
    return extents_of(op, &e) ? ctx->ops.scratch_floats(ctx, &op) : 0u;
}

DevStatus elementwise(Stream* s, OpKind kind, uint64_t n, float factor, const BufArg* args, uint8_t count) noexcept {
    OpRecord op;
    op.kind = kind;
    op.n = n;
    op.f[0] = factor;
    for (uint8_t i = 0; i < count; ++i) op.bufs[i] = args[i];
    op.nbufs = count;
    return stream_record(s, &op);
}

}  // namespace

uint64_t gemm_scratch(const DeviceCtx* ctx, const GemmShape& shape) noexcept { return scratch_of(ctx, OpKind::Gemm, shape); }
uint64_t conv2d_scratch(const DeviceCtx* ctx, const Conv2dShape& shape) noexcept { return scratch_of(ctx, OpKind::Conv2d, shape); }
uint64_t conv_transpose2d_scratch(const DeviceCtx* ctx, const Conv2dShape& shape) noexcept {
    return scratch_of(ctx, OpKind::ConvTranspose2d, shape);
}
uint64_t attention_scratch(const DeviceCtx* ctx, const AttentionShape& shape) noexcept {
    return scratch_of(ctx, OpKind::Attention, shape);
}

DevStatus op_gemm(Stream* s, const GemmShape& shape, BufArg a, BufArg b, BufArg bias, BufArg c, BufArg scratch) noexcept {
    OpRecord op = make(OpKind::Gemm, shape);
    return record(s, &op, a, b, bias, c, scratch);
}

DevStatus op_conv2d(Stream* s, const Conv2dShape& shape, BufArg x, BufArg w, BufArg bias, BufArg y, BufArg scratch) noexcept {
    OpRecord op = make(OpKind::Conv2d, shape);
    return record(s, &op, x, w, bias, y, scratch);
}

DevStatus op_conv_transpose2d(Stream* s, const Conv2dShape& shape, BufArg x, BufArg w, BufArg bias, BufArg y,
                              BufArg scratch) noexcept {
    OpRecord op = make(OpKind::ConvTranspose2d, shape);
    return record(s, &op, x, w, bias, y, scratch);
}

DevStatus op_group_norm(Stream* s, const GroupNormShape& shape, BufArg x, BufArg weight, BufArg bias, BufArg y) noexcept {
    OpRecord op = make(OpKind::GroupNorm, shape);
    return record(s, &op, x, weight, bias, y);
}

DevStatus op_layer_norm(Stream* s, const LayerNormShape& shape, BufArg x, BufArg weight, BufArg bias, BufArg y) noexcept {
    OpRecord op = make(OpKind::LayerNorm, shape);
    return record(s, &op, x, weight, bias, y);
}

DevStatus op_gelu(Stream* s, BufArg x, BufArg y, uint64_t n) noexcept {
    const BufArg args[] = {x, y};
    return elementwise(s, OpKind::Gelu, n, 0.0f, args, 2);
}
DevStatus op_sigmoid(Stream* s, BufArg x, BufArg y, uint64_t n) noexcept {
    const BufArg args[] = {x, y};
    return elementwise(s, OpKind::Sigmoid, n, 0.0f, args, 2);
}
DevStatus op_tanh(Stream* s, BufArg x, BufArg y, uint64_t n) noexcept {
    const BufArg args[] = {x, y};
    return elementwise(s, OpKind::Tanh, n, 0.0f, args, 2);
}
DevStatus op_scale(Stream* s, BufArg x, float factor, BufArg y, uint64_t n) noexcept {
    const BufArg args[] = {x, y};
    return elementwise(s, OpKind::Scale, n, factor, args, 2);
}
DevStatus op_glu(Stream* s, BufArg a, BufArg b, BufArg y, uint64_t n) noexcept {
    const BufArg args[] = {a, b, y};
    return elementwise(s, OpKind::Glu, n, 0.0f, args, 3);
}

DevStatus op_scale_rows(Stream* s, const RowsShape& shape, BufArg x, BufArg v, BufArg y) noexcept {
    OpRecord op = make(OpKind::ScaleRows, shape);
    return record(s, &op, x, v, y);
}
DevStatus op_scale_cols(Stream* s, const RowsShape& shape, BufArg x, BufArg v, BufArg y) noexcept {
    OpRecord op = make(OpKind::ScaleCols, shape);
    return record(s, &op, x, v, y);
}
DevStatus op_add_rows(Stream* s, const RowsShape& shape, BufArg x, BufArg v, BufArg y) noexcept {
    OpRecord op = make(OpKind::AddRows, shape);
    return record(s, &op, x, v, y);
}
DevStatus op_add_cols(Stream* s, const RowsShape& shape, BufArg x, BufArg v, BufArg y) noexcept {
    OpRecord op = make(OpKind::AddCols, shape);
    return record(s, &op, x, v, y);
}

DevStatus op_softmax(Stream* s, const SoftmaxShape& shape, BufArg x, BufArg y) noexcept {
    OpRecord op = make(OpKind::Softmax, shape);
    return record(s, &op, x, y);
}

DevStatus op_attention(Stream* s, const AttentionShape& shape, BufArg q, BufArg k, BufArg v, BufArg out,
                       BufArg scratch) noexcept {
    OpRecord op = make(OpKind::Attention, shape);
    return record(s, &op, q, k, v, out, scratch);
}

DevStatus op_copy(Stream* s, const CopyShape& shape, BufArg src, BufArg dst) noexcept {
    OpRecord op = make(OpKind::Copy, shape);
    return record(s, &op, src, dst);
}

DevStatus op_permute(Stream* s, const PermuteShape& shape, BufArg x, BufArg y) noexcept {
    OpRecord op = make(OpKind::Permute, shape);
    return record(s, &op, x, y);
}

}  // namespace compute
}  // namespace bolt
