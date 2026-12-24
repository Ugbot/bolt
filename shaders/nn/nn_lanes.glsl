// nn_lanes.glsl — adds one partial sum per invocation in a fixed tree.

shared vec4 s_lane[kLanes];

vec4 add_lanes(vec4 mine) {
    const uint l = gl_LocalInvocationIndex;
    barrier();
    s_lane[l] = mine;
    for (uint width = kLanes / 2u; width > 0u; width /= 2u) {
        barrier();
        if (l < width) s_lane[l] = sums_add(s_lane[l], s_lane[l + width]);
    }
    barrier();
    return s_lane[0];
}
