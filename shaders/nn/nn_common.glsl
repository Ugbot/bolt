// nn_common.glsl — shared by the NN kernels of the Vulkan backend (MAXX-109).
// What each dispatch does and its parameter block:
// src/compute/device/gpu_nn_plan.h; the ops' definitions: bolt/compute/nn_ops.h.
//
// SPIR-V 1.0 for a Vulkan 1.0 device, no extensions, no subgroup operations,
// and only what every device has: 128 invocations per workgroup, 16 KiB of
// shared memory, 128 bytes of push constants (Vulkan spec, "Limits").
//
// Buffers are bound as the sub-range an op touches; `off` in the push
// constants is each argument's first element inside its binding, in elements
// of the argument's own type. Arguments that may be F16 are declared as uint
// words and read with load_f32: 16-bit storage would need an extension.

const uint kTransA = 1u << 0;
const uint kTransB = 1u << 1;
const uint kAccumulate = 1u << 2;
const uint kBias = 1u << 3;
const uint kBiasPerRow = 1u << 4;
const uint kHalfA = 1u << 5;
const uint kHalfB = 1u << 6;
const uint kWeight = 1u << 7;
const uint kTransposed = 1u << 8;

// Element i of a word buffer holding F16 or F32.
#define load_f32(words, i, is_half) \
    ((is_half) ? unpackHalf2x16(words[(i) >> 1])[(i) & 1u] : uintBitsToFloat(words[i]))

// Kernels that give each invocation whole elements: their width is
// specialization constant 0 (create_pipeline).
#ifdef NN_FLAT
layout(local_size_x_id = 0, local_size_y = 1, local_size_z = 1) in;
#else
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
const uint kLanes = 128u;
#endif

// ---- scalar functions, as bolt/nn/activation.h ----

// Finite arguments only: Vulkan need not preserve infinities.
float exp_f32(float x) {
    const float hi = 88.3762626647949, lo = -87.3365447505531;
    float xc = clamp(x, lo, hi);
    float n = floor(xc * 1.44269504088896341 + 0.5);
    precise float r = xc - n * 0.693359375;  // as written: the two steps split ln 2
    r = r - n * -2.12194440e-4;
    float p = 1.9875691500e-4;
    p = p * r + 1.3981999507e-3;
    p = p * r + 8.3334519073e-3;
    p = p * r + 4.1665795894e-2;
    p = p * r + 1.6666665459e-1;
    p = p * r + 5.0000001201e-1;
    p = p * r * r + r + 1.0;
    float y = p * uintBitsToFloat(uint(int(n) + 127) << 23);
    return x < lo ? 0.0 : (x > hi ? uintBitsToFloat(0x7F800000u) : y);
}

float sigmoid_f32(float x) { return 1.0 / (1.0 + exp_f32(-x)); }

// ---- sums in pairs of floats, about 48 bits ----
//
// (hi, lo), hi the rounded sum. Knuth's two-sum and Dekker's product: Vulkan
// lets fma() round twice. `precise` (NoContraction) forbids re-association.

vec2 quick_sum(float a, float b) {
    precise float s = a + b;
    precise float e = b - (s - a);
    return vec2(s, e);
}

vec2 pair_add(vec2 a, vec2 b) {
    precise float s = a.x + b.x;
    precise float bb = s - a.x;
    precise float e = (a.x - (s - bb)) + (b.x - bb);
    precise float t = e + (a.y + b.y);
    return quick_sum(s, t);
}

vec2 two_prod(float a, float b) {
    precise float ca = 4097.0 * a;
    precise float ah = ca - (ca - a);
    precise float al = a - ah;
    precise float cb = 4097.0 * b;
    precise float bh = cb - (cb - b);
    precise float bl = b - bh;
    precise float q = a * b;
    precise float e = ((ah * bh - q) + ah * bl + al * bh) + al * bl;
    return vec2(q, e);
}

vec2 pair_mul(vec2 a, vec2 b) {
    vec2 q = two_prod(a.x, b.x);
    precise float e = q.y + (a.x * b.y + a.y * b.x);
    return quick_sum(q.x, e);
}

vec2 pair_div(vec2 a, vec2 b) {
    precise float q = a.x / b.x;
    vec2 r = pair_add(a, pair_mul(b, vec2(-q, 0.0)));
    precise float e = r.x / b.x;
    return quick_sum(q, e);
}

// xy: sum of d, zw: sum of d * d, for d = x minus the unit's first element,
// which keeps a large common offset out of the squares.
vec4 sums_add(vec4 a, vec4 b) { return vec4(pair_add(a.xy, b.xy), pair_add(a.zw, b.zw)); }
vec4 sums_add_value(vec4 s, float d) { return sums_add(s, vec4(d, 0.0, two_prod(d, d))); }

// Mean (of x itself) and 1 / sqrt(var + eps).
vec2 finish_stats(vec4 s, uint n, float origin, float eps) {
    vec2 count = quick_sum(float(n & 0xFFFF0000u), float(n & 0xFFFFu));  // exact
    vec2 mean = pair_div(s.xy, count);
    vec2 sq = pair_mul(mean, mean);
    vec2 var = pair_add(pair_div(s.zw, count), -sq);
    vec2 full = pair_add(vec2(origin, 0.0), mean);
    return vec2(full.x + full.y, 1.0 / sqrt(max(var.x, 0.0) + eps));
}
