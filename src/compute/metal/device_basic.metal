// device_basic.metal — the bolt::compute device layer's elementwise kernels
// for Metal (MAXX-106). Embedded into bolt_metal.mm at build time and
// compiled at device_open with MTLMathModeSafe, so + and * are correctly
// rounded and fma rounds once: results match the CPU backend bit for bit.
//
// Buffers are bound whole; element offsets come in Params. Each thread walks
// the range grid-stride, so the result never depends on the grid size.

#include <metal_stdlib>
using namespace metal;

struct BoltDevParams {
    uint n;
    uint off0;
    uint off1;
    uint off2;
    float a;
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void bolt_dev_fill_f32(device float* y [[buffer(0)]],
                              constant BoltDevParams& p [[buffer(4)]],
                              uint gid [[thread_position_in_grid]],
                              uint grid [[threads_per_grid]]) {
    for (uint i = gid; i < p.n; i += grid) y[p.off0 + i] = p.a;
}

kernel void bolt_dev_axpy_f32(device const float* x [[buffer(0)]],
                              device float* y [[buffer(1)]],
                              constant BoltDevParams& p [[buffer(4)]],
                              uint gid [[thread_position_in_grid]],
                              uint grid [[threads_per_grid]]) {
    for (uint i = gid; i < p.n; i += grid) {
        const uint yi = p.off1 + i;
        y[yi] = fma(p.a, x[p.off0 + i], y[yi]);
    }
}

kernel void bolt_dev_add_f32(device const float* a [[buffer(0)]],
                             device const float* b [[buffer(1)]],
                             device float* out [[buffer(2)]],
                             constant BoltDevParams& p [[buffer(4)]],
                             uint gid [[thread_position_in_grid]],
                             uint grid [[threads_per_grid]]) {
    for (uint i = gid; i < p.n; i += grid) out[p.off2 + i] = a[p.off0 + i] + b[p.off1 + i];
}

kernel void bolt_dev_mul_f32(device const float* a [[buffer(0)]],
                             device const float* b [[buffer(1)]],
                             device float* out [[buffer(2)]],
                             constant BoltDevParams& p [[buffer(4)]],
                             uint gid [[thread_position_in_grid]],
                             uint grid [[threads_per_grid]]) {
    for (uint i = gid; i < p.n; i += grid) out[p.off2 + i] = a[p.off0 + i] * b[p.off1 + i];
}
