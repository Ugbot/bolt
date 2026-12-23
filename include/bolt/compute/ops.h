// bolt/compute/ops.h — op recorders for bolt::compute streams (MAXX-106).
//
// Each recorder validates its arguments (device match, bounds, element
// caps, backend support) and appends one OpRecord to the stream. Nothing
// runs until stream_submit(). A recorder that fails leaves the stream as it
// was and returns the reason; it never records a partial op.
//
// Buffer offsets and `n` are in elements (f32 here). Every buffer must
// belong to the stream's device.
//
// Numerics (the basis of the cross-backend equality tests):
//   fill  y[i] = value                      exact everywhere
//   add   out[i] = a[i] + b[i]              correctly rounded everywhere
//   mul   out[i] = a[i] * b[i]              correctly rounded everywhere
//   axpy  y[i] = fma(a, x[i], y[i])         correctly rounded everywhere: CPU
//                                           (std::fma), Metal (fma, rounded
//                                           once) and Vulkan, which does not
//                                           use GLSL fma (the spec lets it round
//                                           twice, thousands of ulp off where
//                                           a*x nearly cancels y) but an exact
//                                           emulation from adds and multiplies
//                                           (device_basic.comp, MAXX-112). The
//                                           emulation needs |a*x| >= 2^-102 or
//                                           a*x == 0 (normal-range data, as
//                                           everywhere in this layer).
// Aliasing: out may alias a or b exactly (same buffer and offset); partial
// overlaps are refused.
//
// The NN ops (gemm, conv, norms, activations, attention, copy, permute) are
// in nn_ops.h.
//
// Adding an op: append an OpKind in
// device.h, add a recorder here built on stream_record(), and fill
// DeviceOps::op[kind] in each backend that has a kernel for it. Backends
// without one leave the slot null and the recorder returns Unsupported.

#pragma once

#include <cstdint>

#include "bolt/compute/device.h"

namespace bolt {
namespace compute {

DevStatus op_fill_f32(Stream* s, const Buf* y, uint64_t y_off, uint64_t n, float value) noexcept;

DevStatus op_axpy_f32(Stream* s, float a, const Buf* x, uint64_t x_off, const Buf* y,
                      uint64_t y_off, uint64_t n) noexcept;

DevStatus op_add_f32(Stream* s, const Buf* a, uint64_t a_off, const Buf* b, uint64_t b_off,
                     const Buf* out, uint64_t out_off, uint64_t n) noexcept;

DevStatus op_mul_f32(Stream* s, const Buf* a, uint64_t a_off, const Buf* b, uint64_t b_off,
                     const Buf* out, uint64_t out_off, uint64_t n) noexcept;

}  // namespace compute
}  // namespace bolt
