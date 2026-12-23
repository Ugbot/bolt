// bolt/compute/nn_ops.h — the neural-net ops of bolt::compute streams
// (MAXX-106): gemm, conv, conv-transpose, norms, activations, softmax,
// attention, copy and permute. The kernels and their exact semantics are
// bolt::nn's (include/bolt/nn/); this header is the device-independent call.
//
// An op is a POD shape plus buffer arguments. BufArg names a buffer, an
// element offset and a dtype; a weight may be F16 where noted, everything
// else is F32. Recording validates the shape, computes the element range of
// every buffer, and refuses anything out of bounds, so a backend never
// checks. A backend without a kernel refuses with Unsupported. Today that is
// every backend but the CPU (Metal: MAXX-108, Vulkan: MAXX-109).
//
// Scratch: some kernels need working memory (packing, im2col). A stream
// never allocates, so the caller passes it: size it once with the *_scratch
// function for the context that will run the op, share one buffer between
// all ops of a stream (they run in order), and pass BufArg{} when the answer
// is 0. The size depends on the device and its worker count, not on data.
//
// Aliasing: an output never overlaps an input partially. In-place (same
// range) is allowed for the norms, activations, scales, AddRows, AddCols and Softmax;
// Gemm, Conv*, Attention, Copy and Permute need a separate output. Scratch
// overlaps nothing.
//
// Numerics: same device, same build, same inputs give the same bits at any
// worker count (device.h). Across devices only a tolerance holds.

#pragma once

#include <cstdint>
#include <cstring>

#include "bolt/compute/device.h"

namespace bolt {
namespace compute {

inline BufArg buf_f32(const Buf* buf, uint64_t offset = 0) noexcept { return BufArg{buf, offset, DType::F32, 0}; }
inline BufArg buf_f16(const Buf* buf, uint64_t offset = 0) noexcept { return BufArg{buf, offset, DType::F16, 0}; }

// ---- gemm ------------------------------------------------------------------

enum class GemmBias : uint8_t { None = 0, PerRow = 1, PerCol = 2 };

// C[i] = A[i] * B[i] (+ C[i]) (+ bias), i < batch; A is m x k, B k x n, C
// m x n, row-major. trans_*: the operand is stored transposed (B = W^T is a
// Linear layer). A stride of 0 shares the operand between batch items.
// A and B may be F16.
struct GemmShape {
    uint32_t m = 0, n = 0, k = 0, batch = 1;
    uint64_t lda = 0, ldb = 0, ldc = 0;
    uint64_t stride_a = 0, stride_b = 0, stride_c = 0, stride_bias = 0;
    bool trans_a = false, trans_b = false, accumulate = false;
    GemmBias bias = GemmBias::None;
};
uint64_t gemm_scratch(const DeviceCtx* ctx, const GemmShape& shape) noexcept;
DevStatus op_gemm(Stream* s, const GemmShape& shape, BufArg a, BufArg b, BufArg bias, BufArg c,
                  BufArg scratch) noexcept;

// ---- convolution -----------------------------------------------------------

// torch.nn.Conv2d / ConvTranspose2d on `batch` dense [cin][h][w] items; 1-D
// is h = kh = 1. Weights as torch stores them, F32 or F16:
// [cout][cin/groups][kh][kw], transposed [cin][cout/groups][kh][kw]. Bias is
// cout floats, or BufArg{}. oph / opw: output_padding, transposed only.
struct Conv2dShape {
    uint32_t cin = 0, cout = 0, h = 1, w = 0;
    uint32_t kh = 1, kw = 1, sh = 1, sw = 1;
    uint32_t ph = 0, pw = 0, dh = 1, dw = 1;
    uint32_t oph = 0, opw = 0, groups = 1, batch = 1;
};
// Output extents; false when the shape is invalid or the output is empty.
bool conv2d_out(const Conv2dShape& shape, uint32_t* ho, uint32_t* wo) noexcept;
bool conv_transpose2d_out(const Conv2dShape& shape, uint32_t* ho, uint32_t* wo) noexcept;
uint64_t conv2d_scratch(const DeviceCtx* ctx, const Conv2dShape& shape) noexcept;
uint64_t conv_transpose2d_scratch(const DeviceCtx* ctx, const Conv2dShape& shape) noexcept;
DevStatus op_conv2d(Stream* s, const Conv2dShape& shape, BufArg x, BufArg w, BufArg bias, BufArg y,
                    BufArg scratch) noexcept;
DevStatus op_conv_transpose2d(Stream* s, const Conv2dShape& shape, BufArg x, BufArg w, BufArg bias, BufArg y,
                              BufArg scratch) noexcept;

// ---- normalisation ---------------------------------------------------------

// torch.nn.GroupNorm on dense [batch][channels][height][length]. Statistics
// are per (item, group, row): height = 1 is GroupNorm on [C][L] (a [C][H][W]
// tensor normalised as a whole has length = H * W), and height = H is
// GroupNorm applied to H separate [C][L] items held as [C][H][L], which
// saves the two permutes around it. weight and bias are `channels` floats,
// or BufArg{}.
struct GroupNormShape {
    uint32_t batch = 1, channels = 0, height = 1, groups = 1;
    uint64_t length = 0;
    float eps = 1e-5f;
};
DevStatus op_group_norm(Stream* s, const GroupNormShape& shape, BufArg x, BufArg weight, BufArg bias,
                        BufArg y) noexcept;

// torch.nn.LayerNorm(d) on rows x d with row strides.
struct LayerNormShape {
    uint32_t rows = 0, d = 0;
    uint64_t ldx = 0, ldy = 0;
    float eps = 1e-5f;
};
DevStatus op_layer_norm(Stream* s, const LayerNormShape& shape, BufArg x, BufArg weight, BufArg bias,
                        BufArg y) noexcept;

// ---- elementwise -----------------------------------------------------------

DevStatus op_gelu(Stream* s, BufArg x, BufArg y, uint64_t n) noexcept;  // exact (erf) form
DevStatus op_sigmoid(Stream* s, BufArg x, BufArg y, uint64_t n) noexcept;
DevStatus op_tanh(Stream* s, BufArg x, BufArg y, uint64_t n) noexcept;
// y = a * sigmoid(b). torch GLU over channels: b = a + half the tensor.
DevStatus op_glu(Stream* s, BufArg a, BufArg b, BufArg y, uint64_t n) noexcept;
DevStatus op_scale(Stream* s, BufArg x, float factor, BufArg y, uint64_t n) noexcept;

// Dense rows x cols with one value per row or per column.
struct RowsShape {
    uint32_t rows = 0;
    uint64_t cols = 0;
};
DevStatus op_scale_rows(Stream* s, const RowsShape& shape, BufArg x, BufArg v, BufArg y) noexcept;  // x * v[row]
DevStatus op_scale_cols(Stream* s, const RowsShape& shape, BufArg x, BufArg v, BufArg y) noexcept;  // x * v[col]
DevStatus op_add_rows(Stream* s, const RowsShape& shape, BufArg x, BufArg v, BufArg y) noexcept;    // x + v[row]
DevStatus op_add_cols(Stream* s, const RowsShape& shape, BufArg x, BufArg v, BufArg y) noexcept;    // x + v[col]

// ---- softmax and attention -------------------------------------------------

// Row softmax of scale * x. In place needs ldx == ldy.
struct SoftmaxShape {
    uint32_t rows = 0, n = 0;
    uint64_t ldx = 0, ldy = 0;
    float scale = 1.0f;
};
DevStatus op_softmax(Stream* s, const SoftmaxShape& shape, BufArg x, BufArg y) noexcept;

// Non-causal multi-head attention after the in-projections (nn/attention.h):
// q and out are tq x dim, k and v tk x dim, with row strides, `batch` items
// apart by stride_* elements. scale 0 = 1 / sqrt(dim / heads).
struct AttentionShape {
    uint32_t tq = 0, tk = 0, dim = 0, heads = 0, batch = 1;
    float scale = 0.0f;
    uint64_t ldq = 0, ldk = 0, ldv = 0, ldo = 0;
    uint64_t stride_q = 0, stride_k = 0, stride_v = 0, stride_o = 0;
};
uint64_t attention_scratch(const DeviceCtx* ctx, const AttentionShape& shape) noexcept;
DevStatus op_attention(Stream* s, const AttentionShape& shape, BufArg q, BufArg k, BufArg v, BufArg out,
                       BufArg scratch) noexcept;

// ---- layout ----------------------------------------------------------------

// rows x cols between row strides. src may be F16 (widened exactly).
struct CopyShape {
    uint32_t rows = 0;
    uint64_t cols = 0;
    uint64_t lds = 0, ldd = 0;
};
DevStatus op_copy(Stream* s, const CopyShape& shape, BufArg src, BufArg dst) noexcept;

// numpy.transpose on a dense tensor of rank 4 (use leading 1s for less):
// output axis i is input axis perm[i].
struct PermuteShape {
    uint32_t dims[4] = {1, 1, 1, 1};
    uint32_t perm[4] = {0, 1, 2, 3};
};
DevStatus op_permute(Stream* s, const PermuteShape& shape, BufArg x, BufArg y) noexcept;

// ---- for backends ----------------------------------------------------------

// Argument positions in OpRecord::bufs. An optional argument that was not
// given has a null buf.
//   Gemm             a, b, bias?, c, scratch?
//   Conv*            x, w, bias?, y, scratch?
//   GroupNorm, LayerNorm  x, weight?, bias?, y
//   Gelu, Sigmoid, Tanh, Scale, Softmax, Copy, Permute   x, y
//   Glu              a, b, y
//   Scale/AddRows/Cols    x, v, y
//   Attention        q, k, v, out, scratch?
// OpRecord::i holds the shape struct, OpRecord::f[0] the factor of Scale.
template <class Shape>
inline Shape nn_shape(const OpRecord& op) noexcept {
    static_assert(sizeof(Shape) <= sizeof(op.i), "a shape fits OpRecord::i");
    Shape shape;
    std::memcpy(&shape, op.i, sizeof(Shape));
    return shape;
}

inline bool op_is_nn(OpKind kind) noexcept { return kind >= OpKind::Gemm && kind < OpKind::Count; }

// Called by stream_record: validates the shape, fills n and every
// BufArg::elems, and checks dtypes and aliasing. ctx->error says why not.
DevStatus nn_record_prepare(DeviceCtx* ctx, OpRecord* op) noexcept;

}  // namespace compute
}  // namespace bolt
