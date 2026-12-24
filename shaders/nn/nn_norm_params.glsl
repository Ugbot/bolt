layout(push_constant) uniform Params {
    uint off[6];
    uint tiles, flags, channels, height, groups, len;
    uint unit0, units;
    uint chunks, chunk;
    uint total;
    float eps;
} p;

// The context's statistics buffer: four floats of sums per chunk, then, after
// kGpuNormParts of those, mean and 1 / deviation per unit.
const uint kNormParts = 1u << 17;

// Element 0 of a unit; its channel rows are height * length apart.
uint norm_origin(uint unit) {
    const uint h = unit % p.height, group = unit / p.height;  // group counts across items
    return p.off[0] + (group * (p.channels / p.groups) * p.height + h) * p.len;
}
