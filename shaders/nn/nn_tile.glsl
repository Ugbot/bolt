// nn_tile.glsl — the 16 x 32 output tile of gemm and conv: A (16 x 32) times
// B (32 x 32), both gathered into shared memory with zeros past their edges.
// Each invocation holds four columns of one row.

shared float s_a[16 * 32];
shared vec4 s_b[32 * 8];

vec4 tile_acc = vec4(0.0);

// Between two barriers; `inner` <= 32 terms.
void tile_multiply(uint inner) {
    const uint l = gl_LocalInvocationIndex, row = l / 8u, col4 = l % 8u;
    for (uint k = 0u; k < inner; ++k) tile_acc += s_a[row * 32u + k] * s_b[k * 8u + col4];
}
