// gpu_nn_plan.h — how the GPU backends run the NN ops (MAXX-108, MAXX-109).
//
// One OpRecord becomes one to a few dispatches: a kernel id, a parameter
// block and a workgroup count. The plan is the same for Metal and Vulkan,
// whose kernels share these parameter structs, tile sizes and algorithms;
// a backend only binds buffers and dispatches.
//
// Every kernel takes its work item index from the group id and steps by the
// group count, so the count (capped at kDeviceMaxGroupsX) never changes a
// result. Each dispatch must see the previous one's writes.
//
// Private to src/compute.

#pragma once

#include <cstdint>

#include "bolt/compute/device.h"
#include "bolt/compute/device_limits.h"

namespace bolt {
namespace compute {

enum class GpuNnKernel : uint8_t {
    Gemm = 0,
    ConvPack,
    Conv,
    NormPart,   // GroupNorm: sums of one chunk of one normalised unit
    NormStats,  // chunks -> mean and 1 / deviation
    NormApply,
    LayerNorm,
    Unary,  // gelu, sigmoid, tanh, scale
    Glu,
    Rows,  // scale / add by row or column
    Softmax,
    Attention,
    Copy,
    Permute,
    Count,
};
inline constexpr uint32_t kGpuNnKernelCount = static_cast<uint32_t>(GpuNnKernel::Count);

// Output elements one workgroup computes per tile. Kernel sources repeat
// these; changing one means changing both shader languages.
inline constexpr uint32_t kGpuTile = 32u;        // gemm, conv: output columns
inline constexpr uint32_t kGpuTileRows = 16u;    // gemm, conv: output rows
inline constexpr uint32_t kGpuAttnCols = 64u;    // attention: 32 queries x 64 of a head's columns
inline constexpr uint32_t kGpuPackAlign = 8u;    // packed conv weights: rows and columns to whole 8s

// GroupNorm chunks: at least kGpuNormChunk elements, at most kGpuNormMaxChunks
// per unit. The context owns the buffer between the passes: kGpuNormParts
// chunk sums (4 floats each), then kGpuNormUnits results (2 floats each). An
// op with more runs in several rounds.
inline constexpr uint32_t kGpuNormChunk = 2048u;
inline constexpr uint32_t kGpuNormMaxChunks = 1024u;
inline constexpr uint32_t kGpuNormParts = 1u << 17;
inline constexpr uint32_t kGpuNormUnits = 1u << 16;
inline constexpr uint64_t kGpuNormStatsFloats = 4ull * kGpuNormParts + 2ull * kGpuNormUnits;
static_assert(kGpuNormMaxChunks <= kGpuNormParts, "one unit fits a round");

// Flag bits, shared by the parameter blocks.
inline constexpr uint32_t kGpuTransA = 1u << 0;
inline constexpr uint32_t kGpuTransB = 1u << 1;
inline constexpr uint32_t kGpuAccumulate = 1u << 2;
inline constexpr uint32_t kGpuBias = 1u << 3;        // conv, norms: argument 2 is given
inline constexpr uint32_t kGpuBiasPerRow = 1u << 4;  // gemm
inline constexpr uint32_t kGpuHalfA = 1u << 5;       // argument 0 is F16
inline constexpr uint32_t kGpuHalfB = 1u << 6;       // argument 1 is F16
inline constexpr uint32_t kGpuWeight = 1u << 7;      // norms: argument 1 is given
inline constexpr uint32_t kGpuTransposed = 1u << 8;  // conv
// The F16 argument 0 / 1 starts in the second half of a word. Metal binds at
// whole words and adds this; Vulkan has an offset per argument instead.
inline constexpr uint32_t kGpuOddA = 1u << 9;
inline constexpr uint32_t kGpuOddB = 1u << 10;

struct GpuGemmParams {
    uint32_t tiles, flags, m, n, k, batch;
    uint32_t lda, ldb, ldc;
    uint32_t stride_a, stride_b, stride_c, stride_bias;
};
struct GpuConvParams {  // ConvPack and Conv
    uint32_t tiles, flags;  // ConvPack: tiles counts packed elements
    uint32_t gi, go, groups, batch;  // channels per group
    uint32_t h, w, ho, wo;
    uint32_t kh, kw, sh, sw, ph, pw, dh, dw;
    uint32_t phases, qtiles;  // output columns split into sw phases when transposed
};
struct GpuNormParams {  // the three GroupNorm passes
    uint32_t tiles, flags, channels, height, groups, length;
    uint32_t unit0, units;     // of this round: (item, group, row) in that order
    uint32_t chunks, chunk;    // per unit; elements per chunk
    uint32_t total;            // elements per unit
    float eps;
};
struct GpuLayerNormParams {
    uint32_t tiles, flags, d, ldx, ldy;
    float eps;
};
struct GpuUnaryParams {
    uint32_t n, op;  // op: OpKind
    float factor;
};
struct GpuRowsParams {
    uint32_t n, op, cols;
};
struct GpuSoftmaxParams {
    uint32_t tiles, n, ldx, ldy;
    float scale;
};
struct GpuAttentionParams {
    uint32_t tiles, tq, tk, head_dim, heads, batch;
    uint32_t ldq, ldk, ldv, ldo;
    uint32_t stride_q, stride_k, stride_v, stride_o;
    float scale;
};
struct GpuCopyParams {
    uint32_t n, flags, cols, lds, ldd;
};
struct GpuPermuteParams {
    uint32_t n;
    uint32_t dims[4];    // of the output
    uint32_t stride[4];  // of the input, by output axis
};

inline constexpr uint32_t kGpuParamWords = 26u;  // plus 6 binding offsets on Vulkan: 128 bytes

struct GpuDispatch {
    GpuNnKernel kernel = GpuNnKernel::Count;
    uint32_t groups = 0;
    uint32_t param_bytes = 0;
    uint32_t params[kGpuParamWords] = {};
};

// Backend callback for one dispatch.
using GpuEmitFn = DevStatus (*)(void* user, const GpuDispatch& d) noexcept;

// Plans a validated record; stops at the first status that is not Ok.
// Bindings of every dispatch: OpRecord::bufs by argument index. The GroupNorm
// passes also use the context's stats buffer, at kGpuStatsBinding.
inline constexpr uint32_t kGpuStatsBinding = 4u;
DevStatus gpu_nn_plan(const OpRecord& op, GpuEmitFn emit, void* user) noexcept;

// DeviceOps::scratch_floats of the GPU backends: packed conv weights.
uint64_t gpu_nn_scratch_floats(const DeviceCtx* ctx, const OpRecord* op) noexcept;

}  // namespace compute
}  // namespace bolt
