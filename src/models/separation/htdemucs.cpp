// htdemucs.cpp — HTDemucs on bolt::compute (MAXX-107). Follows
// demucs/htdemucs.py, hdemucs.py (HEncLayer, HDecLayer), demucs.py (DConv)
// and transformer.py; tensor names are the checkpoint's.
//
// Layouts: frequency branch [channels][bins][frames], time branch
// [channels][samples], transformer [tokens][dim]. A frequency-branch DConv
// treats each bin as its own sequence; it runs here as 1 x k convolutions
// and per-row group norms, without Demucs' permutes.
//
// The graph is one function, run_graph. With no stream it only plays the
// arena allocations, which gives the arena size; with a stream it records
// the ops at the same offsets.

#include "bolt/models/separation/htdemucs.h"

#include <cassert>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <new>

#include "bolt/bolt_arena.h"
#include "bolt/bolt_port.h"
#include "bolt/compute/nn_ops.h"
#include "bolt/compute/ops.h"
#include "bolt/kernels/dsp/stft.h"
#include "bolt/nn/nn_half.h"
#include "bolt/nn/nn_parallel_scheduler.h"
#include "bolt/nn/posenc.h"

namespace bolt {
namespace models {

using namespace compute;

namespace {

constexpr uint64_t kAlign = 16;  // floats: 64 bytes

uint64_t align_up(uint64_t n) noexcept { return (n + kAlign - 1u) / kAlign * kAlign; }

struct Block {
    uint64_t off = 0, n = 0;  // floats
};

struct Affine {  // a conv or linear layer: weight and bias
    BufArg w, b;
};
struct Norm {
    BufArg w, b;
};
struct DconvBlock {
    Affine narrow, widen;
    Norm n1, n2;
    BufArg scale;
};
struct Layer {  // encoder or decoder layer
    Affine conv, rewrite;
    DconvBlock dconv[kHtdemucsMaxDconvDepth];
};
struct TransformerLayer {
    Norm norm1, norm2, norm3, norm_out;
    Affine in_proj, out_proj, linear1, linear2;
    BufArg gamma1, gamma2;
};
struct Branch {
    Layer enc[kHtdemucsMaxDepth], dec[kHtdemucsMaxDepth];
    Affine up, down;
    Norm norm_in;
    TransformerLayer layers[kHtdemucsMaxTransformer];
};

}  // namespace

// What one chunk in flight owns. Everything else in the arena is read-only
// once loaded, or host work space (one thread serves the model).
struct Lane {
    Stream* stream = nullptr;
    uint64_t start = 0;  // floats from the arena's start
    Block input, output;
    // Set by run_graph (the inputs also by lay_out, which plays it once).
    Block x_in, xt_in, x_out, xt_out;
    float mean = 0, dev = 1, mean_t = 0, dev_t = 1;
    bool busy = false;  // begun and not ended
};

struct Htdemucs {
    DeviceCtx* ctx = nullptr;
    HtdemucsConfig cfg;
    io::WeightsFile file;
    Buf weights, arena;
    Lane lanes[kHtdemucsMaxLanes];
    uint32_t lane_count = 1;
    Branch freq, time;
    uint32_t frames = 0;  // STFT frames of a segment
    // Arena layout, in floats from its start.
    uint64_t params = 0;  // widened vectors, at offset 0
    Block emb, pos_freq, pos_time, stft_work;
    uint64_t stft_work_each = 0;
    uint64_t shared = 0;       // floats before the first lane
    uint64_t activations = 0;  // where the graph's blocks begin in a lane
    HtdemucsTapFn tap = nullptr;
    void* tap_user = nullptr;
    // One STFT plan per host thread.
    Arena plan_memory;
    dsp::StftPlan* plans[kHtdemucsMaxStftSlots] = {};
    uint32_t plan_count = 0;
};

namespace {

ModelStatus fail(ModelError* err, ModelStatus status, const char* fmt, ...) noexcept {
    if (err != nullptr) {
        err->status = status;
        va_list args;
        va_start(args, fmt);
        std::vsnprintf(err->text, sizeof(err->text), fmt, args);
        va_end(args);
    }
    return status;
}

float* host(const Htdemucs* m, const Block& b) noexcept { return static_cast<float*>(m->arena.host) + b.off; }

// ---- weights -----------------------------------------------------------------

// Runs twice over the same tensor list: first to check shapes and count the
// widened vectors, then, with the arena allocated, to fill them in.
struct Binder {
    Htdemucs* m;
    ModelError* err;
    bool fill;
    uint64_t next = 0;  // floats of vectors so far
    uint32_t used = 0;
    bool ok = true;
};

const io::WeightsTensorEntry* find(Binder* b, const char* name, uint32_t rank, const uint32_t* dims) noexcept {
    if (!b->ok) return nullptr;
    const io::WeightsTensorEntry* t = io::weights_find(b->m->file.view, name);
    bool good = t != nullptr && t->rank == rank;
    for (uint32_t d = 0; good && d < rank; ++d) good = t->dims[d] == dims[d];
    good = good && (t->dtype == static_cast<uint32_t>(DType::F32) || t->dtype == static_cast<uint32_t>(DType::F16));
    if (!good) {
        fail(b->err, ModelStatus::BadWeights, "htdemucs: tensor %s is missing or has the wrong shape or dtype", name);
        b->ok = false;
        return nullptr;
    }
    b->used++;
    return t;
}

void widen(const Binder& b, const io::WeightsTensorEntry* t, float* out, uint64_t n) noexcept {
    const void* data = io::weights_data(b.m->file.view, t);
    if (t->dtype == static_cast<uint32_t>(DType::F32)) {
        std::memcpy(out, data, static_cast<size_t>(n * sizeof(float)));
    } else {
        for (uint64_t i = 0; i < n; ++i) out[i] = nn::half_to_float(static_cast<const uint16_t*>(data)[i]);
    }
}

BufArg vec(Binder* b, const char* prefix, const char* suffix, uint32_t n) noexcept {
    char name[io::kWeightsNameBytes];
    std::snprintf(name, sizeof(name), "%s%s", prefix, suffix);
    const io::WeightsTensorEntry* t = find(b, name, 1u, &n);
    const uint64_t at = b->next;
    b->next += align_up(n);
    if (t != nullptr && b->fill) widen(*b, t, static_cast<float*>(b->m->arena.host) + at, n);
    return buf_f32(&b->m->arena, at);
}

BufArg mat(Binder* b, const char* prefix, const char* suffix, uint32_t rank, const uint32_t* dims) noexcept {
    char name[io::kWeightsNameBytes];
    std::snprintf(name, sizeof(name), "%s%s", prefix, suffix);
    const io::WeightsTensorEntry* t = find(b, name, rank, dims);
    if (t == nullptr) return BufArg{};
    const bool half = t->dtype == static_cast<uint32_t>(DType::F16);
    return half ? buf_f16(&b->m->weights, t->offset / 2u) : buf_f32(&b->m->weights, t->offset / 4u);
}

struct Name {
    char s[io::kWeightsNameBytes];
};
Name name_of(const char* fmt, ...) noexcept {
    Name n;
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(n.s, sizeof(n.s), fmt, args);
    va_end(args);
    return n;
}

Norm bind_norm(Binder* b, const char* prefix, uint32_t n) noexcept { return Norm{vec(b, prefix, ".weight", n), vec(b, prefix, ".bias", n)}; }

// kh == 0: a 1-D layer. The bias has `bias` elements.
Affine bind_conv(Binder* b, const char* prefix, uint32_t d0, uint32_t d1, uint32_t kh, uint32_t kw, uint32_t bias) noexcept {
    const uint32_t two[4] = {d0, d1, kh, kw}, one[3] = {d0, d1, kw};
    return Affine{kh != 0u ? mat(b, prefix, ".weight", 4u, two) : mat(b, prefix, ".weight", 3u, one), vec(b, prefix, ".bias", bias)};
}

void bind_dconv(Binder* b, const char* prefix, uint32_t ch, DconvBlock* blocks) noexcept {
    const uint32_t hidden = ch / b->m->cfg.dconv_comp;
    for (uint32_t d = 0; d < b->m->cfg.dconv_depth; ++d) {
        const Name p = name_of("%s.dconv.layers.%u", prefix, d);
        blocks[d].narrow = bind_conv(b, name_of("%s.0", p.s).s, hidden, ch, 0u, 3u, hidden);
        blocks[d].n1 = bind_norm(b, name_of("%s.1", p.s).s, hidden);
        blocks[d].widen = bind_conv(b, name_of("%s.3", p.s).s, 2u * ch, hidden, 0u, 1u, 2u * ch);
        blocks[d].n2 = bind_norm(b, name_of("%s.4", p.s).s, 2u * ch);
        blocks[d].scale = vec(b, p.s, ".6.scale", ch);
    }
}

void bind_transformer(Binder* b, const char* list, TransformerLayer* layers) noexcept {
    const HtdemucsConfig& c = b->m->cfg;
    const uint32_t d = c.bottom_channels, in[2] = {3u * d, d}, sq[2] = {d, d}, l1[2] = {c.t_hidden, d}, l2[2] = {d, c.t_hidden};
    for (uint32_t i = 0; i < c.t_layers; ++i) {
        const Name p = name_of("crosstransformer.%s.%u", list, i);
        const bool cross = i % 2u == 1u;
        const char* a = cross ? ".cross_attn" : ".self_attn";
        TransformerLayer& t = layers[i];
        t.norm1 = bind_norm(b, name_of("%s.norm1", p.s).s, d);
        t.norm2 = bind_norm(b, name_of("%s.norm2", p.s).s, d);
        t.norm3 = cross ? bind_norm(b, name_of("%s.norm3", p.s).s, d) : Norm{};
        t.norm_out = bind_norm(b, name_of("%s.norm_out", p.s).s, d);
        const Name attn = name_of("%s%s", p.s, a);
        t.in_proj = Affine{mat(b, attn.s, ".in_proj_weight", 2u, in), vec(b, attn.s, ".in_proj_bias", 3u * d)};
        t.out_proj = Affine{mat(b, attn.s, ".out_proj.weight", 2u, sq), vec(b, attn.s, ".out_proj.bias", d)};
        t.linear1 = Affine{mat(b, p.s, ".linear1.weight", 2u, l1), vec(b, p.s, ".linear1.bias", c.t_hidden)};
        t.linear2 = Affine{mat(b, p.s, ".linear2.weight", 2u, l2), vec(b, p.s, ".linear2.bias", d)};
        t.gamma1 = vec(b, p.s, ".gamma_1.scale", d);
        t.gamma2 = vec(b, p.s, ".gamma_2.scale", d);
    }
}

// `t` is "" for the frequency branch and "t" for the time branch.
void bind_branch(Binder* b, bool time, Branch* br) noexcept {
    const HtdemucsConfig& c = b->m->cfg;
    const char* t = time ? "t" : "";
    const char* suffix = time ? "_t" : "";
    const uint32_t k = c.kernel, kh = time ? 0u : k, kw = time ? k : 1u, widen_in = time ? 1u : 2u;
    const uint32_t one = time ? 0u : 1u, three = time ? 0u : 3u;
    for (uint32_t i = 0; i < c.depth; ++i) {
        const uint32_t ch = htdemucs_layer_channels(c, i);
        const uint32_t in = i == 0u ? c.audio_channels * widen_in : ch / c.growth;
        const uint32_t out = i == 0u ? c.sources * c.audio_channels * widen_in : ch / c.growth;
        const Name e = name_of("%sencoder.%u", t, i), d = name_of("%sdecoder.%u", t, c.depth - 1u - i);
        br->enc[i].conv = bind_conv(b, name_of("%s.conv", e.s).s, ch, in, kh, kw, ch);
        br->enc[i].rewrite = bind_conv(b, name_of("%s.rewrite", e.s).s, 2u * ch, ch, one, 1u, 2u * ch);
        bind_dconv(b, e.s, ch, br->enc[i].dconv);
        br->dec[i].conv = bind_conv(b, name_of("%s.conv_tr", d.s).s, ch, out, kh, kw, out);
        br->dec[i].rewrite = bind_conv(b, name_of("%s.rewrite", d.s).s, 2u * ch, ch, three, 3u, 2u * ch);
        bind_dconv(b, d.s, ch, br->dec[i].dconv);
    }
    const uint32_t last = htdemucs_layer_channels(c, c.depth - 1u), dim = c.bottom_channels;
    br->up = bind_conv(b, name_of("channel_upsampler%s", suffix).s, dim, last, 0u, 1u, dim);
    br->down = bind_conv(b, name_of("channel_downsampler%s", suffix).s, last, dim, 0u, 1u, last);
    br->norm_in = bind_norm(b, name_of("crosstransformer.norm_in%s", suffix).s, dim);
    bind_transformer(b, time ? "layers_t" : "layers", br->layers);
}

// Bins the first layer leaves, where the frequency embedding is added.
uint32_t emb_bins(const HtdemucsConfig& c) noexcept { return c.nfft / 2u / c.stride; }

bool bind_all(Htdemucs* m, bool fill, ModelError* err) noexcept {
    Binder b{m, err, fill};
    bind_branch(&b, false, &m->freq);
    bind_branch(&b, true, &m->time);
    const uint32_t dims[2] = {emb_bins(m->cfg), m->cfg.channels};
    const io::WeightsTensorEntry* emb = find(&b, "freq_emb.embedding.weight", 2u, dims);
    if (!b.ok) return false;
    if (b.used != m->file.view.header->tensor_count) {
        // A tensor nobody reads means a layer this graph does not have.
        fail(err, ModelStatus::Unsupported, "htdemucs: %u of %u tensors are not part of this graph",
             m->file.view.header->tensor_count - b.used, m->file.view.header->tensor_count);
        return false;
    }
    m->params = b.next;
    if (fill) {  // [bins][channels] -> [channels][bins], scaled
        float* out = host(m, m->emb);
        const void* data = io::weights_data(m->file.view, emb);
        const bool half = emb->dtype == static_cast<uint32_t>(DType::F16);
        for (uint32_t f = 0; f < dims[0]; ++f) {
            for (uint32_t c = 0; c < dims[1]; ++c) {
                const uint64_t at = uint64_t{f} * dims[1] + c;
                const float v = half ? nn::half_to_float(static_cast<const uint16_t*>(data)[at]) : static_cast<const float*>(data)[at];
                out[uint64_t{c} * dims[0] + f] = v * m->cfg.freq_emb;
            }
        }
    }
    return true;
}

// ---- graph -------------------------------------------------------------------

struct Graph {
    Htdemucs* m;
    Lane* lane;
    Stream* s;        // null: play the allocations only
    ModelError* err;  // first failure
    bool ok = true;
    uint64_t peak = 0;
    uint32_t count = 0;
    Block live[kHtdemucsMaxBlocks] = {};  // sorted by offset
};

// First fit in the lane, above its input and output.
Block take(Graph* g, uint64_t n) noexcept {
    assert(n > 0u);
    Block b{g->lane->start + g->m->activations, align_up(n)};
    if (g->count >= kHtdemucsMaxBlocks) {
        if (g->ok) fail(g->err, ModelStatus::Unsupported, "htdemucs: more than %u live blocks", kHtdemucsMaxBlocks);
        g->ok = false;
        return b;
    }
    uint32_t at = 0;
    for (; at < g->count && g->live[at].off < b.off + b.n; ++at) b.off = g->live[at].off + g->live[at].n;
    for (uint32_t i = g->count; i > at; --i) g->live[i] = g->live[i - 1u];
    g->live[at] = b;
    g->count++;
    if (b.off + b.n > g->peak) g->peak = b.off + b.n;
    return b;
}

void drop(Graph* g, const Block& b) noexcept {
    uint32_t at = 0;
    while (at < g->count && g->live[at].off != b.off) ++at;
    assert(at < g->count || !g->ok);
    if (at >= g->count) return;
    for (uint32_t i = at; i + 1u < g->count; ++i) g->live[i] = g->live[i + 1u];
    g->count--;
}

// Keeps the first n floats of a block.
void trim(Graph* g, Block* b, uint64_t n) noexcept {
    assert(align_up(n) <= b->n);
    b->n = align_up(n);
    for (uint32_t i = 0; i < g->count; ++i) {
        if (g->live[i].off == b->off) g->live[i].n = b->n;
    }
}

BufArg at(const Graph* g, const Block& b, uint64_t offset = 0) noexcept { return buf_f32(&g->m->arena, b.off + offset); }

bool submit(Graph* g) noexcept {
    if (stream_submit(g->s) == DevStatus::Ok) return true;
    fail(g->err, ModelStatus::DeviceError, "htdemucs: %s", g->m->ctx->error);
    g->ok = false;
    return false;
}

bool finish(Htdemucs* m, Stream* s, ModelError* err) noexcept {
    if (stream_wait(s) == DevStatus::Ok && stream_reset(s) == DevStatus::Ok) return true;
    fail(err, ModelStatus::DeviceError, "htdemucs: %s", m->ctx->error);
    return false;
}

// The stream is full: run what it holds.
bool flush(Graph* g) noexcept {
    if (g->s->count != 0u) g->ok = submit(g) && finish(g->m, g->s, g->err);
    return g->ok;
}

// True when an op should be recorded now.
bool recording(Graph* g) noexcept {
    if (g->s == nullptr || !g->ok) return false;
    return g->s->count < kDeviceMaxStreamOps || flush(g);
}

void did(Graph* g, DevStatus st) noexcept {
    if (st == DevStatus::Ok) return;
    if (g->ok) fail(g->err, ModelStatus::DeviceError, "htdemucs: %s", g->m->ctx->error);
    g->ok = false;
}

void conv(Graph* g, const Conv2dShape& s, bool transposed, const Affine& w, const Block& x, const Block& y) noexcept {
    const uint64_t floats = transposed ? conv_transpose2d_scratch(g->m->ctx, s) : conv2d_scratch(g->m->ctx, s);
    const Block tmp = floats != 0u ? take(g, floats) : Block{};
    const BufArg scratch = floats != 0u ? at(g, tmp) : BufArg{};
    if (recording(g)) did(g, (transposed ? op_conv_transpose2d : op_conv2d)(g->s, s, at(g, x), w.w, w.b, at(g, y), scratch));
    if (floats != 0u) drop(g, tmp);
}

// y [rows][out] = x [rows][in] * W^T + b, on row strides.
void linear(Graph* g, uint32_t rows, uint32_t in, uint32_t out, const Affine& w, const Block& x, const Block& y) noexcept {
    GemmShape s;
    s.m = rows, s.n = out, s.k = in;
    s.lda = in, s.ldb = in, s.ldc = out;
    s.trans_b = true;
    s.bias = GemmBias::PerCol;
    const uint64_t floats = gemm_scratch(g->m->ctx, s);
    const Block tmp = floats != 0u ? take(g, floats) : Block{};
    if (recording(g)) did(g, op_gemm(g->s, s, at(g, x), w.w, w.b, at(g, y), floats != 0u ? at(g, tmp) : BufArg{}));
    if (floats != 0u) drop(g, tmp);
}

void gelu(Graph* g, const Block& x, uint64_t n) noexcept {
    if (recording(g)) did(g, op_gelu(g->s, at(g, x), at(g, x), n));
}

// GLU over channels: x [2 * half] -> its first half, and trims the block.
void glu(Graph* g, Block* x, uint64_t half) noexcept {
    if (recording(g)) did(g, op_glu(g->s, at(g, *x), at(g, *x, half), at(g, *x), half));
    trim(g, x, half);
}

void add_to(Graph* g, const Block& x, const Block& y, uint64_t n) noexcept {
    const Buf* a = &g->m->arena;
    if (recording(g)) did(g, op_add_f32(g->s, a, x.off, a, y.off, a, x.off, n));
}

// Extent of one branch at some depth; the time branch has bins = 1.
struct Extent {
    uint32_t ch, bins, len;
    uint64_t cells() const noexcept { return uint64_t{bins} * len; }
    uint64_t n() const noexcept { return ch * cells(); }
};

Conv2dShape shape_of(const Extent& in, uint32_t cout) noexcept {
    Conv2dShape s;
    s.cin = in.ch, s.cout = cout, s.h = in.bins, s.w = in.len;
    return s;
}

// x += scale * glu(norm(conv1(gelu(norm(conv3(x)))))), dilation doubling.
void dconv(Graph* g, const Extent& e, const DconvBlock* blocks, const Block& x) noexcept {
    const uint32_t hidden = e.ch / g->m->cfg.dconv_comp;
    for (uint32_t d = 0; d < g->m->cfg.dconv_depth; ++d) {
        const DconvBlock& b = blocks[d];
        const Extent he{hidden, e.bins, e.len};
        GroupNormShape norm;
        norm.channels = hidden, norm.height = e.bins, norm.length = e.len;
        const Block h = take(g, he.n());
        Conv2dShape s = shape_of(e, hidden);
        s.kw = 3u, s.pw = s.dw = 1u << d;
        conv(g, s, false, b.narrow, x, h);
        if (recording(g)) did(g, op_group_norm(g->s, norm, at(g, h), b.n1.w, b.n1.b, at(g, h)));
        gelu(g, h, he.n());
        Block u = take(g, 2u * e.n());
        conv(g, shape_of(he, 2u * e.ch), false, b.widen, h, u);
        drop(g, h);
        norm.channels = 2u * e.ch;
        if (recording(g)) did(g, op_group_norm(g->s, norm, at(g, u), b.n2.w, b.n2.b, at(g, u)));
        glu(g, &u, e.n());
        if (recording(g)) did(g, op_scale_rows(g->s, RowsShape{e.ch, e.cells()}, at(g, u), b.scale, at(g, u)));
        add_to(g, x, u, e.n());
        drop(g, u);
    }
}

// Zero-pads the time axis to a multiple of the stride. Consumes x.
Block pad_time(Graph* g, Extent* e, uint32_t stride, const Block& x) noexcept {
    assert(e->bins == 1u);
    if (e->len % stride == 0u) return x;
    const uint32_t padded = e->len + stride - e->len % stride;
    const Block y = take(g, uint64_t{e->ch} * padded);
    if (recording(g)) did(g, op_fill_f32(g->s, &g->m->arena, y.off, uint64_t{e->ch} * padded, 0.0f));
    if (recording(g)) did(g, op_copy(g->s, CopyShape{e->ch, e->len, e->len, padded}, at(g, x), at(g, y)));
    drop(g, x);
    e->len = padded;
    return y;
}

// HEncLayer. Consumes x when told to (a skip connection stays).
Block encode(Graph* g, const Layer& l, uint32_t cout, bool time, bool consume, Extent* e, Block x) noexcept {
    const HtdemucsConfig& c = g->m->cfg;
    if (time && e->len % c.stride != 0u) {
        Block own = x;
        if (!consume) {
            own = take(g, e->n());
            if (recording(g)) did(g, op_copy(g->s, CopyShape{e->ch, e->len, e->len, e->len}, at(g, x), at(g, own)));
        }
        x = pad_time(g, e, c.stride, own);
        consume = true;
    }
    Conv2dShape s = shape_of(*e, cout);
    (time ? s.kw : s.kh) = c.kernel;
    (time ? s.sw : s.sh) = c.stride;
    (time ? s.pw : s.ph) = c.kernel / 4u;
    *e = Extent{cout, time ? 1u : e->bins / c.stride, time ? e->len / c.stride : e->len};
    const Block y = take(g, e->n());
    conv(g, s, false, l.conv, x, y);
    if (consume) drop(g, x);
    gelu(g, y, e->n());
    dconv(g, *e, l.dconv, y);
    Block z = take(g, 2u * e->n());
    conv(g, shape_of(*e, 2u * cout), false, l.rewrite, y, z);
    drop(g, y);
    glu(g, &z, e->n());
    return z;
}

// HDecLayer. Consumes x and skip; `len` is the time length to keep.
Block decode(Graph* g, const Layer& l, uint32_t cout, bool time, bool last, uint32_t len, Extent* e, const Block& x, const Block& skip) noexcept {
    const HtdemucsConfig& c = g->m->cfg;
    add_to(g, x, skip, e->n());
    drop(g, skip);
    Block y = take(g, 2u * e->n());
    Conv2dShape s = shape_of(*e, 2u * e->ch);
    s.kw = 3u, s.pw = 1u;
    if (!time) s.kh = 3u, s.ph = 1u;
    conv(g, s, false, l.rewrite, x, y);
    drop(g, x);
    glu(g, &y, e->n());
    dconv(g, *e, l.dconv, y);
    // Demucs transposes without padding and cuts kernel/4 off both ends.
    s = shape_of(*e, cout);
    (time ? s.kw : s.kh) = c.kernel;
    (time ? s.sw : s.sh) = c.stride;
    (time ? s.pw : s.ph) = c.kernel / 4u;
    *e = Extent{cout, time ? 1u : e->bins * c.stride, time ? e->len * c.stride : e->len};
    Block z = take(g, e->n());
    conv(g, s, true, l.conv, y, z);
    drop(g, y);
    if (e->len != len) {
        assert(time && len < e->len);
        const Block cut = take(g, uint64_t{cout} * len);
        if (recording(g)) did(g, op_copy(g->s, CopyShape{cout, len, e->len, len}, at(g, z), at(g, cut)));
        drop(g, z);
        z = cut;
        e->len = len;
    }
    if (!last) gelu(g, z, e->n());
    return z;
}

// ---- transformer -------------------------------------------------------------

Block normed(Graph* g, uint32_t rows, const Norm& n, const Block& x) noexcept {
    const uint32_t d = g->m->cfg.bottom_channels;
    const Block y = take(g, uint64_t{rows} * d);
    if (recording(g)) did(g, op_layer_norm(g->s, LayerNormShape{rows, d, d, d}, at(g, x), n.w, n.b, at(g, y)));
    return y;
}

// x += gamma * y; consumes y.
void residual(Graph* g, uint32_t rows, BufArg gamma, const Block& x, const Block& y) noexcept {
    const uint32_t d = g->m->cfg.bottom_channels;
    if (recording(g)) did(g, op_scale_cols(g->s, RowsShape{rows, d}, at(g, y), gamma, at(g, y)));
    add_to(g, x, y, uint64_t{rows} * d);
    drop(g, y);
}

// Attention of x (tq rows) over mem (tk rows); mem == nullptr is self
// attention. Adds the scaled result to x.
void attend(Graph* g, const TransformerLayer& l, uint32_t tq, uint32_t tk, const Block& x, const Block* mem) noexcept {
    const uint32_t d = g->m->cfg.bottom_channels;
    const Block h = normed(g, tq, l.norm1, x);
    AttentionShape s;
    s.tq = tq, s.tk = tk, s.dim = d, s.heads = g->m->cfg.t_heads, s.ldo = d;
    Block q, kv;
    BufArg k, v;
    if (mem == nullptr) {  // one product makes q, k and v side by side
        q = take(g, 3ull * tq * d);
        linear(g, tq, d, 3u * d, l.in_proj, h, q);
        s.ldq = s.ldk = s.ldv = 3ull * d;
        k = at(g, q, d), v = at(g, q, 2ull * d);
    } else {
        Affine kv_proj = l.in_proj;  // rows d .. 3d of the packed projection
        kv_proj.w.offset += uint64_t{d} * d;
        kv_proj.b.offset += d;
        q = take(g, uint64_t{tq} * d);
        linear(g, tq, d, d, l.in_proj, h, q);
        const Block hm = normed(g, tk, l.norm2, *mem);
        kv = take(g, 2ull * tk * d);
        linear(g, tk, d, 2u * d, kv_proj, hm, kv);
        drop(g, hm);
        s.ldq = d, s.ldk = s.ldv = 2ull * d;
        k = at(g, kv), v = at(g, kv, d);
    }
    const uint64_t floats = attention_scratch(g->m->ctx, s);
    const Block tmp = floats != 0u ? take(g, floats) : Block{};
    if (recording(g)) did(g, op_attention(g->s, s, at(g, q), k, v, at(g, h), floats != 0u ? at(g, tmp) : BufArg{}));
    if (floats != 0u) drop(g, tmp);
    drop(g, q);
    if (mem != nullptr) drop(g, kv);
    const Block o = take(g, uint64_t{tq} * d);
    linear(g, tq, d, d, l.out_proj, h, o);
    drop(g, h);
    residual(g, tq, l.gamma1, x, o);
}

// The feed-forward half and norm_out, a one-group GroupNorm over all tokens.
void feed_forward(Graph* g, const TransformerLayer& l, const Norm& norm, uint32_t rows, const Block& x) noexcept {
    const uint32_t d = g->m->cfg.bottom_channels, hidden = g->m->cfg.t_hidden;
    const Block h = normed(g, rows, norm, x);
    const Block f = take(g, uint64_t{rows} * hidden);
    linear(g, rows, d, hidden, l.linear1, h, f);
    gelu(g, f, uint64_t{rows} * hidden);
    linear(g, rows, hidden, d, l.linear2, f, h);
    drop(g, f);
    residual(g, rows, l.gamma2, x, h);
    GroupNormShape s;
    s.channels = 1u, s.length = uint64_t{rows} * d;
    const RowsShape r{rows, d};
    if (recording(g)) did(g, op_group_norm(g->s, s, at(g, x), BufArg{}, BufArg{}, at(g, x)));
    if (recording(g)) did(g, op_scale_cols(g->s, r, at(g, x), l.norm_out.w, at(g, x)));
    if (recording(g)) did(g, op_add_cols(g->s, r, at(g, x), l.norm_out.b, at(g, x)));
}

// [ch][bins][len] -> tokens [len * bins][dim], normalised, plus positions.
Block to_tokens(Graph* g, const Branch& br, const Extent& e, const Block& pos, const Block& x) noexcept {
    const uint32_t d = g->m->cfg.bottom_channels, rows = static_cast<uint32_t>(e.cells());
    const uint64_t n = uint64_t{rows} * d;
    const Block up = take(g, n);
    conv(g, shape_of(e, d), false, br.up, x, up);
    const Block t = take(g, n);
    const PermuteShape p{{1u, d, e.bins, e.len}, {0u, 3u, 2u, 1u}};
    if (recording(g)) did(g, op_permute(g->s, p, at(g, up), at(g, t)));
    drop(g, up);
    if (recording(g)) did(g, op_layer_norm(g->s, LayerNormShape{rows, d, d, d}, at(g, t), br.norm_in.w, br.norm_in.b, at(g, t)));
    add_to(g, t, pos, n);
    return t;
}

Block from_tokens(Graph* g, const Branch& br, const Extent& e, const Block& t) noexcept {
    const uint32_t d = g->m->cfg.bottom_channels;
    const Block up = take(g, e.cells() * d);
    const PermuteShape p{{1u, e.len, e.bins, d}, {0u, 3u, 2u, 1u}};
    if (recording(g)) did(g, op_permute(g->s, p, at(g, t), at(g, up)));
    drop(g, t);
    const Block x = take(g, e.n());
    conv(g, shape_of(Extent{d, e.bins, e.len}, e.ch), false, br.down, up, x);
    drop(g, up);
    return x;
}

// Both branches in, both out; the inputs stay (they are skip connections).
void transformer(Graph* g, const Extent& e, const Extent& et, Block* x, Block* xt) noexcept {
    const Htdemucs* m = g->m;
    const uint32_t rows = static_cast<uint32_t>(e.cells()), rows_t = et.len;
    const uint64_t n = uint64_t{rows} * m->cfg.bottom_channels;
    const Block a = to_tokens(g, m->freq, e, m->pos_freq, *x);
    const Block b = to_tokens(g, m->time, et, m->pos_time, *xt);
    for (uint32_t i = 0; i < m->cfg.t_layers; ++i) {
        const TransformerLayer& l = m->freq.layers[i];
        const TransformerLayer& lt = m->time.layers[i];
        if (i % 2u == 0u) {
            attend(g, l, rows, rows, a, nullptr);
            feed_forward(g, l, l.norm2, rows, a);
            attend(g, lt, rows_t, rows_t, b, nullptr);
            feed_forward(g, lt, lt.norm2, rows_t, b);
            continue;
        }
        const Block old = take(g, n);  // the time branch attends to a as it was
        if (recording(g)) did(g, op_copy(g->s, CopyShape{1u, n, n, n}, at(g, a), at(g, old)));
        attend(g, l, rows, rows_t, a, &b);
        feed_forward(g, l, l.norm3, rows, a);
        attend(g, lt, rows_t, rows, b, &old);
        feed_forward(g, lt, lt.norm3, rows_t, b);
        drop(g, old);
    }
    *x = from_tokens(g, m->freq, e, a);
    *xt = from_tokens(g, m->time, et, b);
}

// Hands a finished layer to the caller's tap; needs the ops so far done.
void tap(Graph* g, const char* fmt, uint32_t index, const Block& x, uint64_t n) noexcept {
    if (g->m->tap == nullptr || g->s == nullptr || !g->ok || !flush(g)) return;
    assert(n <= x.n);
    g->m->tap(g->m->tap_user, name_of(fmt, index).s, host(g->m, x), n);
}

// The network between the normalised inputs and the raw outputs.
// Leaves the last ops submitted, not waited for.
bool run_graph(Graph* g) noexcept {
    Htdemucs* m = g->m;
    Lane* lane = g->lane;
    const HtdemucsConfig& c = m->cfg;
    Extent e{2u * c.audio_channels, c.nfft / 2u, m->frames}, et{c.audio_channels, 1u, c.segment};
    Block x = lane->x_in = take(g, e.n());
    Block xt = lane->xt_in = take(g, et.n());
    Block skip[kHtdemucsMaxDepth], skip_t[kHtdemucsMaxDepth];
    uint32_t len_t[kHtdemucsMaxDepth] = {};
    tap(g, "x", 0u, x, e.n());
    tap(g, "tx", 0u, xt, et.n());
    for (uint32_t i = 0; i < c.depth; ++i) {
        const uint32_t ch = htdemucs_layer_channels(c, i);
        len_t[i] = et.len;
        xt = skip_t[i] = encode(g, m->time.enc[i], ch, true, i == 0u, &et, xt);
        x = encode(g, m->freq.enc[i], ch, false, i == 0u, &e, x);
        if (i == 0u && recording(g)) did(g, op_add_rows(g->s, RowsShape{e.ch * e.bins, e.len}, at(g, x), at(g, m->emb), at(g, x)));
        skip[i] = x;
        tap(g, "enc%u", i, x, e.n());
        tap(g, "tenc%u", i, xt, et.n());
    }
    transformer(g, e, et, &x, &xt);
    tap(g, "cross", 0u, x, e.n());
    tap(g, "tcross", 0u, xt, et.n());
    for (uint32_t i = c.depth; i-- > 0u;) {
        const uint32_t up = i == 0u ? c.sources * c.audio_channels : htdemucs_layer_channels(c, i - 1u);
        x = decode(g, m->freq.dec[i], i == 0u ? 2u * up : up, false, i == 0u, m->frames, &e, x, skip[i]);
        xt = decode(g, m->time.dec[i], up, true, i == 0u, len_t[i], &et, xt, skip_t[i]);
        tap(g, "dec%u", c.depth - 1u - i, x, e.n());
        tap(g, "tdec%u", c.depth - 1u - i, xt, et.n());
    }
    lane->x_out = x;
    lane->xt_out = xt;
    if (g->ok && g->s != nullptr) submit(g);
    assert(!g->ok || g->count == 2u);
    return g->ok;
}

// ---- host side: STFT and normalisation ---------------------------------------

// Mean and unbiased deviation, then x = (x - mean) / (1e-5 + dev).
void normalize(float* x, uint64_t n, float* mean, float* dev) noexcept {
    double sum = 0.0, sq = 0.0;
    for (uint64_t i = 0; i < n; ++i) sum += x[i];
    const double mu = sum / static_cast<double>(n);
    for (uint64_t i = 0; i < n; ++i) sq += (x[i] - mu) * (x[i] - mu);
    *mean = static_cast<float>(mu);
    *dev = static_cast<float>(std::sqrt(sq / static_cast<double>(n - 1u)));
    const float m = *mean, d = 1e-5f + *dev;
    for (uint64_t i = 0; i < n; ++i) x[i] = (x[i] - m) / d;
}

struct StftJob {
    Htdemucs* m;
    Lane* lane;
    uint32_t count;       // transforms
    bool inverse;
    bool ok[kHtdemucsMaxStftSlots];
};

// Transform `i`: audio channel i forward, or output plane i back to audio.
bool stft_one(Htdemucs* m, const Lane& l, uint32_t slot, uint32_t i, bool inverse) noexcept {
    const HtdemucsConfig& c = m->cfg;
    const uint64_t bins = c.nfft / 2u, plane = bins * m->frames;
    float* work = host(m, m->stft_work) + slot * m->stft_work_each;
    if (!inverse) {
        float* re = host(m, l.x_in) + 2ull * i * plane;
        const dsp::StftOut out{re, re + plane, m->frames, static_cast<uint32_t>(bins)};
        return dsp::demucs_spec(m->plans[slot], host(m, l.input) + uint64_t{i} * c.segment, c.segment, out, work);
    }
    float* re = host(m, l.x_out) + 2ull * i * plane;
    for (uint64_t k = 0; k < 2u * plane; ++k) re[k] = re[k] * l.dev + l.mean;
    float* y = host(m, l.output) + uint64_t{i} * c.segment;
    const dsp::StftIn in{re, re + plane, m->frames, static_cast<uint32_t>(bins)};
    if (!dsp::demucs_ispec(m->plans[slot], in, m->frames, c.segment, y, work)) return false;
    const float* xt = host(m, l.xt_out) + uint64_t{i} * c.segment;
    for (uint32_t k = 0; k < c.segment; ++k) y[k] += xt[k] * l.dev_t + l.mean_t;
    return true;
}

void stft_slot(void* user, uint32_t slot, uint32_t num_slots) noexcept {
    StftJob* j = static_cast<StftJob*>(user);
    assert(num_slots <= j->m->plan_count);
    for (uint32_t i = slot; i < j->count; i += num_slots) j->ok[slot] = stft_one(j->m, *j->lane, slot, i, j->inverse) && j->ok[slot];
}

bool stft_all(Htdemucs* m, Lane* lane, uint32_t count, bool inverse) noexcept {
    StftJob j{m, lane, count, inverse, {}};
    for (bool& ok : j.ok) ok = true;
    const nn::NnParallel par = nn::nn_parallel_from_scheduler(m->ctx->scheduler);
    const uint32_t slots = nn::nn_slots_for(&par, count < m->plan_count ? count : m->plan_count);
    nn::nn_run(&par, &stft_slot, &j, slots);
    bool all = true;
    for (bool ok : j.ok) all = all && ok;
    return all;
}

// ---- load --------------------------------------------------------------------

ModelStatus open_file(Htdemucs* m, const char* path, const HtdemucsLoadOptions& o, ModelError* err) noexcept {
    const io::WeightsStatus st = io::weights_open(path, &m->file);
    if (st != io::WeightsStatus::Ok) {
        return fail(err, st == io::WeightsStatus::IoError ? ModelStatus::IoError : ModelStatus::BadWeights, "htdemucs: cannot open %s", path);
    }
    const io::WeightsLicence licence = static_cast<io::WeightsLicence>(m->file.view.header->licence);
    if (io::weights_licence_is_research(licence) && !o.allow_research_weights) {
        return fail(err, ModelStatus::Licence, "htdemucs: these weights are %s; loading them needs allow_research_weights",
                    io::weights_licence_name(licence));
    }
    if (o.verify_weights && io::weights_verify(m->file.view) != io::WeightsStatus::Ok) {
        return fail(err, ModelStatus::BadWeights, "htdemucs: a tensor's checksum does not match");
    }
    ModelError why;
    if (!htdemucs_config_parse(m->file.view, &m->cfg, &why)) return fail(err, why.status, "%s", why.text);
    return ModelStatus::Ok;
}

ModelStatus wrap_weights(Htdemucs* m, ModelError* err) noexcept {
    const io::WeightsView& v = m->file.view;
    // The mapping is read-only; the graph only ever reads this buffer.
    if (buf_wrap_host(m->ctx, const_cast<uint8_t*>(v.base), v.size, &m->weights) == DevStatus::Ok) return ModelStatus::Ok;
    if (buf_alloc(m->ctx, v.size, BufMode::DeviceLocal, &m->weights) != DevStatus::Ok ||
        buf_write(m->ctx, &m->weights, 0, v.base, v.size) != DevStatus::Ok) {
        return fail(err, ModelStatus::DeviceError, "htdemucs: %s", m->ctx->error);
    }
    return ModelStatus::Ok;
}

ModelStatus make_plans(Htdemucs* m, ModelError* err) noexcept {
    const HtdemucsConfig& c = m->cfg;
    const nn::NnParallel par = nn::nn_parallel_from_scheduler(m->ctx->scheduler);
    m->plan_count = nn::nn_slots_for(&par, c.sources * c.audio_channels);
    assert(m->plan_count >= 1u && m->plan_count <= kHtdemucsMaxStftSlots);
    for (uint32_t i = 0; i < m->plan_count; ++i) {
        m->plans[i] = dsp::make_stft_plan(&m->plan_memory, c.nfft, c.hop, true);
        if (m->plans[i] == nullptr) return fail(err, ModelStatus::OutOfMemory, "htdemucs: cannot plan the STFT");
    }
    return ModelStatus::Ok;
}

// Assigns every arena offset and allocates the arena.
ModelStatus lay_out(Htdemucs* m, ModelError* err) noexcept {
    const HtdemucsConfig& c = m->cfg;
    uint64_t next = m->params;
    const auto place = [&next](uint64_t n) noexcept {
        const Block b{next, align_up(n)};
        next += b.n;
        return b;
    };
    uint32_t bins = c.nfft / 2u, len = c.segment;
    for (uint32_t i = 0; i < c.depth; ++i) {
        bins /= c.stride;
        len = (len + c.stride - 1u) / c.stride;
    }
    m->frames = dsp::demucs_spec_frames(c.segment, c.hop);
    const uint64_t fwd = dsp::demucs_spec_work_floats(c.segment, c.hop), inv = dsp::demucs_ispec_work_floats(c.nfft, c.hop, m->frames);
    m->stft_work_each = align_up(fwd > inv ? fwd : inv);
    m->emb = place(uint64_t{c.channels} * emb_bins(c));
    m->pos_freq = place(uint64_t{c.bottom_channels} * bins * m->frames);
    m->pos_time = place(uint64_t{c.bottom_channels} * len);
    m->stft_work = place(m->plan_count * m->stft_work_each);
    m->shared = next;
    Lane* first = &m->lanes[0];
    first->start = next;
    first->input = place(uint64_t{c.audio_channels} * c.segment);
    first->output = place(uint64_t{c.sources} * c.audio_channels * c.segment);
    m->activations = next - m->shared;
    Graph g{m, first, nullptr, err};
    if (!run_graph(&g)) return err != nullptr ? err->status : ModelStatus::Unsupported;
    const uint64_t span = align_up(g.peak - m->shared);
    for (uint32_t i = 1; i < m->lane_count; ++i) {
        const auto moved = [i, span](const Block& b) noexcept { return Block{b.off + i * span, b.n}; };
        Lane* l = &m->lanes[i];
        l->start = first->start + i * span;
        l->input = moved(first->input), l->output = moved(first->output);
        l->x_in = moved(first->x_in), l->xt_in = moved(first->xt_in);  // the host fills these before the graph runs
    }
    // Shared: the host transforms and normalises in place.
    if (buf_alloc(m->ctx, (m->shared + m->lane_count * span) * sizeof(float), BufMode::Shared, &m->arena) != DevStatus::Ok) {
        return fail(err, ModelStatus::OutOfMemory, "htdemucs: %s", m->ctx->error);
    }
    std::memset(m->arena.host, 0, static_cast<size_t>(m->shared * sizeof(float)));
    return ModelStatus::Ok;
}

// The positional embeddings, scaled, in token layout.
bool fill_positions(Htdemucs* m) noexcept {
    const HtdemucsConfig& c = m->cfg;
    const uint32_t d = c.bottom_channels;
    uint32_t bins = c.nfft / 2u;
    for (uint32_t i = 0; i < c.depth; ++i) bins /= c.stride;
    const uint64_t cells = uint64_t{bins} * m->frames;
    float* pt = host(m, m->pos_time);
    if (!nn::sin_embedding(pt, static_cast<uint32_t>(m->pos_time.n / d), d, 0u, c.max_period)) return false;
    // [d][bins][frames], built where the first activations will go.
    float* tmp = static_cast<float*>(m->arena.host) + m->shared;
    assert((m->shared + cells * d) * sizeof(float) <= m->arena.bytes);
    if (!nn::sin_embedding_2d(tmp, d, bins, m->frames, c.max_period)) return false;
    float* pf = host(m, m->pos_freq);
    for (uint32_t t = 0; t < m->frames; ++t) {
        for (uint32_t f = 0; f < bins; ++f) {
            for (uint32_t k = 0; k < d; ++k) pf[(uint64_t{t} * bins + f) * d + k] = tmp[k * cells + uint64_t{f} * m->frames + t] * c.weight_pos_embed;
        }
    }
    for (uint64_t i = 0; i < m->pos_time.n / d * d; ++i) pt[i] *= c.weight_pos_embed;
    return true;
}

ModelStatus load(Htdemucs* m, const char* path, const HtdemucsLoadOptions& o, ModelError* err) noexcept {
    for (uint32_t k = static_cast<uint32_t>(OpKind::Gemm); k < kOpKindCount; ++k) {
        if (!device_supports(m->ctx, static_cast<OpKind>(k))) return fail(err, ModelStatus::Unsupported, "htdemucs: this device lacks op %u", k);
    }
    if (o.lanes > kHtdemucsMaxLanes) return fail(err, ModelStatus::InvalidArg, "htdemucs: at most %u lanes", kHtdemucsMaxLanes);
    m->lane_count = o.lanes != 0u ? o.lanes : (m->ctx->device == Device::CPU ? 1u : kHtdemucsMaxLanes);
    ModelStatus st = open_file(m, path, o, err);
    if (st == ModelStatus::Ok) st = wrap_weights(m, err);
    if (st != ModelStatus::Ok) return st;
    ModelError why;
    if (!bind_all(m, false, &why)) return fail(err, why.status, "%s", why.text);
    st = make_plans(m, err);
    if (st == ModelStatus::Ok) st = lay_out(m, err);
    if (st != ModelStatus::Ok) return st;
    if (!bind_all(m, true, &why)) return fail(err, why.status, "%s", why.text);
    if (!fill_positions(m)) return fail(err, ModelStatus::Unsupported, "htdemucs: positional embedding sizes");
    for (uint32_t i = 0; i < m->lane_count; ++i) {
        if (stream_create(m->ctx, &m->lanes[i].stream) != DevStatus::Ok) return fail(err, ModelStatus::OutOfMemory, "htdemucs: %s", m->ctx->error);
    }
    return ModelStatus::Ok;
}

}  // namespace

ModelStatus htdemucs_load(const char* path, DeviceCtx* ctx, const HtdemucsLoadOptions& options, Htdemucs** out,
                          ModelError* err) noexcept {
    ModelError local;
    if (err == nullptr) err = &local;
    if (out != nullptr) *out = nullptr;
    if (path == nullptr || ctx == nullptr || out == nullptr || !ctx->open) return fail(err, ModelStatus::InvalidArg, "htdemucs: bad argument");
    Htdemucs* m = new (std::nothrow) Htdemucs;
    if (m == nullptr) return fail(err, ModelStatus::OutOfMemory, "htdemucs: out of memory");
    m->ctx = ctx;
    const ModelStatus st = load(m, path, options, err);
    if (st != ModelStatus::Ok) {
        htdemucs_destroy(m);
        return st;
    }
    *out = m;
    return st;
}

void htdemucs_destroy(Htdemucs* m) noexcept {
    if (m == nullptr) return;
    for (Lane& l : m->lanes) {
        if (l.stream != nullptr) stream_destroy(l.stream);  // waits for its work
    }
    if (m->arena.flags != 0u) buf_free(m->ctx, &m->arena);
    if (m->weights.flags != 0u) buf_free(m->ctx, &m->weights);
    io::weights_close(&m->file);
    delete m;
}

const HtdemucsConfig& htdemucs_config(const Htdemucs* m) noexcept {
    assert(m != nullptr);
    return m->cfg;
}
uint64_t htdemucs_arena_bytes(const Htdemucs* m) noexcept {
    assert(m != nullptr);
    return m->arena.bytes;
}
uint32_t htdemucs_lanes(const Htdemucs* m) noexcept {
    assert(m != nullptr);
    return m->lane_count;
}
float* htdemucs_input(Htdemucs* m, uint32_t lane) noexcept {
    assert(m != nullptr && lane < m->lane_count);
    return host(m, m->lanes[lane].input);
}
const float* htdemucs_output(const Htdemucs* m, uint32_t lane) noexcept {
    assert(m != nullptr && lane < m->lane_count);
    return host(m, m->lanes[lane].output);
}

ModelStatus htdemucs_begin(Htdemucs* m, uint32_t lane, ModelError* err) noexcept {
    ModelError local;
    if (err == nullptr) err = &local;
    if (m == nullptr || lane >= m->lane_count || m->lanes[lane].busy) return fail(err, ModelStatus::InvalidArg, "htdemucs: null model or bad lane");
    const HtdemucsConfig& c = m->cfg;
    Lane* l = &m->lanes[lane];
    if (!stft_all(m, l, c.audio_channels, false)) return fail(err, ModelStatus::DeviceError, "htdemucs: STFT failed");
    normalize(host(m, l->x_in), 2ull * c.audio_channels * (c.nfft / 2u) * m->frames, &l->mean, &l->dev);
    const uint64_t n = uint64_t{c.audio_channels} * c.segment;
    std::memcpy(host(m, l->xt_in), host(m, l->input), static_cast<size_t>(n * sizeof(float)));
    normalize(host(m, l->xt_in), n, &l->mean_t, &l->dev_t);
    Graph g{m, l, l->stream, err};
    if (!run_graph(&g)) {
        (void)stream_reset(l->stream);
        return err->status;
    }
    l->busy = true;
    return ModelStatus::Ok;
}

ModelStatus htdemucs_end(Htdemucs* m, uint32_t lane, ModelError* err) noexcept {
    ModelError local;
    if (err == nullptr) err = &local;
    if (m == nullptr || lane >= m->lane_count || !m->lanes[lane].busy) return fail(err, ModelStatus::InvalidArg, "htdemucs: null model or idle lane");
    const HtdemucsConfig& c = m->cfg;
    Lane* l = &m->lanes[lane];
    l->busy = false;
    if (!finish(m, l->stream, err)) {
        (void)stream_reset(l->stream);
        return err->status;
    }
    if (!stft_all(m, l, c.sources * c.audio_channels, true)) return fail(err, ModelStatus::DeviceError, "htdemucs: inverse STFT failed");
    return ModelStatus::Ok;
}

void htdemucs_set_tap(Htdemucs* m, HtdemucsTapFn fn, void* user) noexcept {
    assert(m != nullptr);
    m->tap = fn;
    m->tap_user = user;
}

ModelStatus htdemucs_forward(Htdemucs* m, ModelError* err) noexcept {
    const ModelStatus st = htdemucs_begin(m, 0u, err);
    return st == ModelStatus::Ok ? htdemucs_end(m, 0u, err) : st;
}

}  // namespace models
}  // namespace bolt
