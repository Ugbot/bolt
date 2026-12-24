layout(push_constant) uniform Params {
    uint off[6];
    uint tiles, flags;
    uint gi, go, groups, batch;
    uint h, w, ho, wo;
    uint kh, kw, sh, sw, ph, pw, dh, dw;
    uint phases, qtiles;
} p;
