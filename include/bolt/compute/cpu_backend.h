// bolt/compute/cpu_backend.h — the CPU backend of the bolt::compute device
// layer (MAXX-106), and its kernels as plain functions.
//
// The kernels are elementwise and have no reductions, so the result is the
// same bits however the range is split across workers. They are written as
// restrict-qualified loops the compiler vectorises (NEON / SSE / AVX);
// axpy uses std::fma so it rounds once, like the Metal kernel. On an x86
// build without FMA hardware enabled, std::fma is a correct but slower
// library call.

#pragma once

#include <cmath>
#include <cstdint>

#include "bolt/bolt_port.h"
#include "bolt/compute/device.h"

namespace bolt {
namespace compute {

inline void cpu_fill_f32(float* BOLT_RESTRICT y, uint64_t n, float value) noexcept {
    for (uint64_t i = 0; i < n; ++i) y[i] = value;
}

inline void cpu_axpy_f32(float a, const float* BOLT_RESTRICT x, float* BOLT_RESTRICT y,
                         uint64_t n) noexcept {
    for (uint64_t i = 0; i < n; ++i) y[i] = std::fma(a, x[i], y[i]);
}

// out may equal a or b (exact aliasing), so no restrict here.
inline void cpu_add_f32(const float* a, const float* b, float* out, uint64_t n) noexcept {
    BOLT_LOOP_IN_PLACE
    for (uint64_t i = 0; i < n; ++i) out[i] = a[i] + b[i];
}

inline void cpu_mul_f32(const float* a, const float* b, float* out, uint64_t n) noexcept {
    BOLT_LOOP_IN_PLACE
    for (uint64_t i = 0; i < n; ++i) out[i] = a[i] * b[i];
}

// Fills `ctx` with the CPU backend. Always available. With a Scheduler of
// two or more workers in `options`, ops of at least 2 * kDeviceCpuGrainElems
// elements split into morsels of kDeviceCpuGrainElems; otherwise they run
// inline on the submitting thread.
DevStatus cpu_backend_open(const DeviceOpenOptions* options, DeviceCtx* ctx) noexcept;

// Fills the NN op slots and the scratch hook (cpu_nn_ops.cpp).
void cpu_nn_register(DeviceOps* ops) noexcept;

}  // namespace compute
}  // namespace bolt
