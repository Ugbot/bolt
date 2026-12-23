// htdemucs_test_util.h — a small HTDemucs with seeded random weights, and an
// independent forward pass in double precision (MAXX-107). The reference
// follows demucs' Python line by line with plain loops and Demucs' own
// layouts (permute, pad, transpose, cut), sharing with the library only the
// STFT framing, which test_bolt_dsp covers.

#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "bolt/bolt_arena.h"
#include "bolt/io/bolt_weights.h"
#include "bolt/kernels/dsp/stft.h"
#include "bolt/nn/nn_half.h"

namespace htd_test {

using namespace bolt::io;
using D = std::vector<double>;

struct Spec {
    uint32_t channels = 8, growth = 2, depth = 2, nfft = 512, kernel = 8, stride = 4;
    uint32_t dconv_depth = 2, comp = 4, bottom = 16, layers = 3, heads = 2, hidden = 32;
    uint32_t sources = 3, audio = 2, rate = 1000, seg_num = 1003, seg_den = 1000;  // 1003 samples
    uint32_t segment() const { return rate * seg_num / seg_den; }
};

struct Param {
    std::vector<uint32_t> dims;
    std::vector<float> v;
};
using Params = std::map<std::string, Param>;

struct Rng {
    uint64_t s;
    float next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<float>(static_cast<double>(s >> 40) / 8388608.0 - 1.0);
    }
};

// Random values, rounded to binary16 so that both precisions of the file
// denote the same network.
inline void put(Params* p, Rng* r, const std::string& name, std::vector<uint32_t> dims, float scale, float offset = 0.0f) {
    Param t{dims, {}};
    size_t n = 1;
    for (uint32_t d : dims) n *= d;
    t.v.resize(n);
    for (float& f : t.v) f = bolt::nn::half_to_float(bolt::nn::float_to_half(offset + scale * r->next()));
    (*p)[name] = t;
}

inline Params make_params(const Spec& c, uint64_t seed) {
    Params p;
    Rng r{seed * 0x9E3779B97F4A7C15ull + 1u};
    const auto conv = [&](const std::string& n, uint32_t out, uint32_t in, std::vector<uint32_t> k, bool tr = false) {
        std::vector<uint32_t> d = tr ? std::vector<uint32_t>{in, out} : std::vector<uint32_t>{out, in};
        uint32_t taps = in;
        for (uint32_t x : k) taps *= x, d.push_back(x);
        put(&p, &r, n + ".weight", d, 1.7f / std::sqrt(static_cast<float>(taps)));
        put(&p, &r, n + ".bias", {out}, 0.1f);
    };
    const auto norm = [&](const std::string& n, uint32_t d) {
        put(&p, &r, n + ".weight", {d}, 0.3f, 1.0f);
        put(&p, &r, n + ".bias", {d}, 0.2f);
    };
    const auto dconv = [&](const std::string& n, uint32_t ch) {
        for (uint32_t d = 0; d < c.dconv_depth; ++d) {
            const std::string b = n + ".dconv.layers." + std::to_string(d);
            conv(b + ".0", ch / c.comp, ch, {3});
            norm(b + ".1", ch / c.comp);
            conv(b + ".3", 2 * ch, ch / c.comp, {1});
            norm(b + ".4", 2 * ch);
            put(&p, &r, b + ".6.scale", {ch}, 0.3f, 0.5f);
        }
    };
    uint32_t ch = c.channels;
    for (uint32_t i = 0; i < c.depth; ++i, ch *= c.growth) {
        for (bool time : {false, true}) {
            const std::string t = time ? "t" : "", e = t + "encoder." + std::to_string(i), d = t + "decoder." + std::to_string(c.depth - 1 - i);
            const uint32_t w = time ? 1 : 2, in = i ? ch / c.growth : c.audio * w, out = i ? ch / c.growth : c.audio * c.sources * w;
            const std::vector<uint32_t> k = time ? std::vector<uint32_t>{c.kernel} : std::vector<uint32_t>{c.kernel, 1};
            conv(e + ".conv", ch, in, k);
            conv(e + ".rewrite", 2 * ch, ch, time ? std::vector<uint32_t>{1} : std::vector<uint32_t>{1, 1});
            dconv(e, ch);
            conv(d + ".conv_tr", out, ch, k, true);
            conv(d + ".rewrite", 2 * ch, ch, time ? std::vector<uint32_t>{3} : std::vector<uint32_t>{3, 3});
            dconv(d, ch);
        }
    }
    ch /= c.growth;
    put(&p, &r, "freq_emb.embedding.weight", {c.nfft / 2 / c.stride, c.channels}, 0.1f);
    for (const char* t : {"", "_t"}) {
        const std::string s = t;
        conv("channel_upsampler" + s, c.bottom, ch, {1});
        conv("channel_downsampler" + s, ch, c.bottom, {1});
        norm("crosstransformer.norm_in" + s, c.bottom);
        for (uint32_t i = 0; i < c.layers; ++i) {
            const std::string l = "crosstransformer.layers" + s + "." + std::to_string(i), a = l + (i % 2 ? ".cross_attn" : ".self_attn");
            conv(a + ".in_proj_", 3 * c.bottom, c.bottom, {});
            p[a + ".in_proj_weight"] = p[a + ".in_proj_.weight"];
            p[a + ".in_proj_bias"] = p[a + ".in_proj_.bias"];
            p.erase(a + ".in_proj_.weight");
            p.erase(a + ".in_proj_.bias");
            conv(a + ".out_proj", c.bottom, c.bottom, {});
            conv(l + ".linear1", c.hidden, c.bottom, {});
            conv(l + ".linear2", c.bottom, c.hidden, {});
            for (const char* n : {".norm1", ".norm2", ".norm_out"}) norm(l + n, c.bottom);
            if (i % 2) norm(l + ".norm3", c.bottom);
            put(&p, &r, l + ".gamma_1.scale", {c.bottom}, 0.3f, 0.5f);
            put(&p, &r, l + ".gamma_2.scale", {c.bottom}, 0.3f, 0.5f);
        }
    }
    return p;
}

inline WeightsConfigEntry entry(const std::string& key, WeightsConfigType type, int64_t i = 0, double f = 0, const char* str = "") {
    WeightsConfigEntry e{};
    std::snprintf(e.key, sizeof(e.key), "%s", key.c_str());
    std::snprintf(e.str, sizeof(e.str), "%s", str);
    e.type = static_cast<uint32_t>(type);
    e.i[0] = i;
    e.f = f;
    return e;
}

inline std::vector<WeightsConfigEntry> make_config(const Spec& c) {
    using T = WeightsConfigType;
    std::vector<WeightsConfigEntry> v;
    const auto num = [&](const char* k, int64_t x) { v.push_back(entry(k, T::Int, x)); };
    const auto real = [&](const char* k, double x) { v.push_back(entry(k, T::Float, 0, x)); };
    num("audio_channels", c.audio), num("channels", c.channels), num("growth", c.growth), num("depth", c.depth);
    num("nfft", c.nfft), num("kernel_size", c.kernel), num("stride", c.stride), num("dconv_depth", c.dconv_depth);
    num("dconv_comp", c.comp), num("bottom_channels", c.bottom), num("t_layers", c.layers), num("t_heads", c.heads);
    num("samplerate", c.rate), num("context", 1), num("context_enc", 0), num("dconv_mode", 3), num("norm_starts", 4);
    num("t_sin_random_shift", 0), num("emb_scale", 10);
    real("freq_emb", 0.2), real("t_max_period", 10000.0), real("t_weight_pos_embed", 1.0);
    real("t_hidden_scale", static_cast<double>(c.hidden) / c.bottom);
    for (const char* k : {"cac", "rewrite", "t_norm_first", "t_norm_in", "t_norm_out", "t_layer_scale", "t_gelu"}) v.push_back(entry(k, T::Bool, 1));
    for (const char* k : {"t_cross_first", "t_norm_in_group", "t_group_norm", "t_sparse_self_attn", "t_sparse_cross_attn"}) v.push_back(entry(k, T::Bool, 0));
    v.push_back(entry("klass", T::Str, 0, 0, "demucs.htdemucs HTDemucs"));
    v.push_back(entry("t_emb", T::Str, 0, 0, "sin"));
    v.push_back(entry("channels_time", T::None));
    v.push_back(entry("multi_freqs", T::List, 0));
    v.push_back(entry("segment", T::Fraction, c.seg_num));
    v.back().i[1] = c.seg_den;
    v.push_back(entry("sources", T::List, c.sources));
    for (uint32_t s = 0; s < c.sources; ++s) v.push_back(entry("sources." + std::to_string(s), T::Str, 0, 0, ("s" + std::to_string(s)).c_str()));
    return v;
}

inline WeightsStatus write_model(const std::string& path, const Params& p, std::vector<WeightsConfigEntry> config, bool half,
                                 WeightsLicence licence = WeightsLicence::Own) {
    std::vector<std::vector<uint16_t>> halves;
    halves.reserve(p.size());
    std::vector<WeightsTensorSrc> src;
    for (const auto& kv : p) {
        WeightsTensorSrc t;
        std::snprintf(t.name, sizeof(t.name), "%s", kv.first.c_str());
        t.rank = static_cast<uint32_t>(kv.second.dims.size());
        for (uint32_t d = 0; d < t.rank; ++d) t.dims[d] = kv.second.dims[d];
        t.dtype = half ? bolt::DType::F16 : bolt::DType::F32;
        t.data = kv.second.v.data();
        if (half) {
            halves.emplace_back();
            for (float f : kv.second.v) halves.back().push_back(bolt::nn::float_to_half(f));
            t.data = halves.back().data();
        }
        src.push_back(t);
    }
    WeightsWriteDesc d;
    d.model = "htdemucs-test";
    d.licence = licence;
    d.tensors = src.data();
    d.tensor_count = static_cast<uint32_t>(src.size());
    d.config = config.data();
    d.config_count = static_cast<uint32_t>(config.size());
    return weights_write(path.c_str(), d);
}

// ---- reference ----------------------------------------------------------------

struct T3 {  // [c][h][w]
    uint32_t c, h, w;
    D v;
    T3(uint32_t c_, uint32_t h_, uint32_t w_) : c(c_), h(h_), w(w_), v(size_t{c_} * h_ * w_) {}
    double& at(uint32_t i, uint32_t j, uint32_t k) { return v[(size_t{i} * h + j) * w + k]; }
    double at(uint32_t i, uint32_t j, uint32_t k) const { return v[(size_t{i} * h + j) * w + k]; }
};

struct Ref {
    const Spec& c;
    const Params& p;
    const std::vector<float>& W(const std::string& n) const { return p.at(n).v; }

    static double gelu(double x) { return 0.5 * x * std::erfc(-x / std::sqrt(2.0)); }

    T3 conv(const T3& x, const std::string& n, uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw, uint32_t dw) const {
        const auto &w = W(n + ".weight"), &b = W(n + ".bias");
        T3 y(static_cast<uint32_t>(b.size()), (x.h + 2 * ph - kh) / sh + 1, (x.w + 2 * pw - dw * (kw - 1) - 1) / sw + 1);
        for (uint32_t o = 0; o < y.c; ++o)
            for (uint32_t i = 0; i < y.h; ++i)
                for (uint32_t j = 0; j < y.w; ++j) {
                    double s = b[o];
                    for (uint32_t k = 0; k < x.c; ++k)
                        for (uint32_t u = 0; u < kh; ++u)
                            for (uint32_t v = 0; v < kw; ++v) {
                                const int64_t r = int64_t{i} * sh + u - ph, q = int64_t{j} * sw + v * dw - int64_t{pw};
                                if (r < 0 || q < 0 || r >= x.h || q >= x.w) continue;
                                s += x.at(k, static_cast<uint32_t>(r), static_cast<uint32_t>(q)) * w[((size_t{o} * x.c + k) * kh + u) * kw + v];
                            }
                    y.at(o, i, j) = s;
                }
        return y;
    }
    // Unpadded transposed conv along h or w.
    T3 conv_tr(const T3& x, const std::string& n, bool time) const {
        const auto &w = W(n + ".weight"), &b = W(n + ".bias");
        const uint32_t k = c.kernel, s = c.stride, out = static_cast<uint32_t>(b.size());
        T3 y(out, time ? 1 : (x.h - 1) * s + k, time ? (x.w - 1) * s + k : x.w);
        for (uint32_t o = 0; o < out; ++o)
            for (uint32_t i = 0; i < y.h * y.w; ++i) y.v[size_t{o} * y.h * y.w + i] = b[o];
        for (uint32_t i = 0; i < x.c; ++i)
            for (uint32_t h = 0; h < x.h; ++h)
                for (uint32_t t = 0; t < x.w; ++t)
                    for (uint32_t o = 0; o < out; ++o)
                        for (uint32_t u = 0; u < k; ++u) (time ? y.at(o, 0, t * s + u) : y.at(o, h * s + u, t)) += x.at(i, h, t) * w[(size_t{i} * out + o) * k + u];
        return y;
    }
    static void norm1(D* v) {  // one group over everything, eps 1e-5
        double m = 0, q = 0;
        for (double x : *v) m += x;
        m /= static_cast<double>(v->size());
        for (double x : *v) q += (x - m) * (x - m);
        const double r = std::sqrt(q / static_cast<double>(v->size()) + 1e-5);
        for (double& x : *v) x = (x - m) / r;
    }
    void group_norm(T3* x, const std::string& n) const {
        norm1(&x->v);
        for (uint32_t i = 0; i < x->c; ++i)
            for (uint32_t j = 0; j < x->h * x->w; ++j) {
                double& d = x->v[size_t{i} * x->h * x->w + j];
                d = d * W(n + ".weight")[i] + W(n + ".bias")[i];
            }
    }
    static T3 glu(const T3& x) {
        T3 y(x.c / 2, x.h, x.w);
        for (size_t i = 0; i < y.v.size(); ++i) y.v[i] = x.v[i] / (1 + std::exp(-x.v[y.v.size() + i]));
        return y;
    }
    // Every row on its own, as Demucs' permute(0, 2, 1, 3).reshape(-1, C, T).
    void dconv(T3* x, const std::string& n) const {
        for (uint32_t row = 0; row < x->h; ++row) {
            T3 y(x->c, 1, x->w);
            for (uint32_t i = 0; i < x->c; ++i) for (uint32_t t = 0; t < x->w; ++t) y.at(i, 0, t) = x->at(i, row, t);
            for (uint32_t d = 0; d < c.dconv_depth; ++d) {
                const std::string b = n + ".dconv.layers." + std::to_string(d);
                T3 z = conv(y, b + ".0", 1, 3, 1, 1, 0, 1u << d, 1u << d);
                group_norm(&z, b + ".1");
                for (double& v : z.v) v = gelu(v);
                z = conv(z, b + ".3", 1, 1, 1, 1, 0, 0, 1);
                group_norm(&z, b + ".4");
                z = glu(z);
                for (uint32_t i = 0; i < y.c; ++i) for (uint32_t t = 0; t < y.w; ++t) y.at(i, 0, t) += W(b + ".6.scale")[i] * z.at(i, 0, t);
            }
            for (uint32_t i = 0; i < x->c; ++i) for (uint32_t t = 0; t < x->w; ++t) x->at(i, row, t) = y.at(i, 0, t);
        }
    }
    T3 encode(T3 x, const std::string& n, bool time) const {
        const uint32_t k = c.kernel, s = c.stride;
        if (time && x.w % s) {
            T3 q(x.c, 1, x.w + s - x.w % s);
            for (uint32_t i = 0; i < x.c; ++i) for (uint32_t t = 0; t < x.w; ++t) q.at(i, 0, t) = x.at(i, 0, t);
            x = q;
        }
        T3 y = time ? conv(x, n + ".conv", 1, k, 1, s, 0, k / 4, 1) : conv(x, n + ".conv", k, 1, s, 1, k / 4, 0, 1);
        for (double& v : y.v) v = gelu(v);
        dconv(&y, n);
        return glu(conv(y, n + ".rewrite", 1, 1, 1, 1, 0, 0, 1));
    }
    T3 decode(T3 x, const T3& skip, const std::string& n, bool time, bool last, uint32_t length) const {
        for (size_t i = 0; i < x.v.size(); ++i) x.v[i] += skip.v[i];
        T3 y = glu(conv(x, n + ".rewrite", time ? 1 : 3, 3, 1, 1, time ? 0 : 1, 1, 1));
        dconv(&y, n);
        const T3 z = conv_tr(y, n + ".conv_tr", time);
        const uint32_t cut = c.kernel / 4;
        T3 o(z.c, time ? 1 : z.h - 2 * cut, time ? length : z.w);
        for (uint32_t i = 0; i < o.c; ++i)
            for (uint32_t h = 0; h < o.h; ++h)
                for (uint32_t t = 0; t < o.w; ++t) o.at(i, h, t) = time ? z.at(i, 0, t + cut) : z.at(i, h + cut, t);
        if (!last) for (double& v : o.v) v = gelu(v);
        return o;
    }

    // Tokens are [rows][d].
    D layer_norm(const D& x, const std::string& n) const {
        const uint32_t d = c.bottom;
        D y = x;
        for (size_t r = 0; r < x.size() / d; ++r) {
            D row(x.begin() + static_cast<long>(r * d), x.begin() + static_cast<long>((r + 1) * d));
            norm1(&row);
            for (uint32_t i = 0; i < d; ++i) y[r * d + i] = row[i] * W(n + ".weight")[i] + W(n + ".bias")[i];
        }
        return y;
    }
    D linear(const D& x, uint32_t in, const std::vector<float>& w, const std::vector<float>& b, uint32_t first, uint32_t out) const {
        const size_t rows = x.size() / in;
        D y(rows * out);
        for (size_t r = 0; r < rows; ++r)
            for (uint32_t o = 0; o < out; ++o) {
                double s = b[first + o];
                for (uint32_t i = 0; i < in; ++i) s += x[r * in + i] * w[size_t{first + o} * in + i];
                y[r * out + o] = s;
            }
        return y;
    }
    D attention(const D& qx, const D& kx, const std::string& n) const {
        const uint32_t d = c.bottom, dh = d / c.heads;
        const auto &w = W(n + ".in_proj_weight"), &b = W(n + ".in_proj_bias");
        const D q = linear(qx, d, w, b, 0, d), k = linear(kx, d, w, b, d, d), v = linear(kx, d, w, b, 2 * d, d);
        D o(q.size());
        for (uint32_t h = 0; h < c.heads; ++h)
            for (size_t t = 0; t < q.size() / d; ++t) {
                D s(k.size() / d);
                double sum = 0;
                for (size_t u = 0; u < s.size(); ++u) {
                    double dot = 0;
                    for (uint32_t i = h * dh; i < (h + 1) * dh; ++i) dot += q[t * d + i] * k[u * d + i];
                    sum += s[u] = std::exp(dot / std::sqrt(static_cast<double>(dh)));
                }
                for (size_t u = 0; u < s.size(); ++u) for (uint32_t i = h * dh; i < (h + 1) * dh; ++i) o[t * d + i] += s[u] / sum * v[u * d + i];
            }
        return linear(o, d, W(n + ".out_proj.weight"), W(n + ".out_proj.bias"), 0, d);
    }
    D block(D x, const D* mem, const std::string& n) const {
        const uint32_t d = c.bottom;
        const auto add = [&](const D& y, const char* g) { for (size_t i = 0; i < x.size(); ++i) x[i] += W(n + g)[i % d] * y[i]; };
        const D q = layer_norm(x, n + ".norm1");
        add(mem ? attention(q, layer_norm(*mem, n + ".norm2"), n + ".cross_attn") : attention(q, q, n + ".self_attn"), ".gamma_1.scale");
        D f = linear(layer_norm(x, n + (mem ? ".norm3" : ".norm2")), d, W(n + ".linear1.weight"), W(n + ".linear1.bias"), 0, c.hidden);
        for (double& v : f) v = gelu(v);
        add(linear(f, c.hidden, W(n + ".linear2.weight"), W(n + ".linear2.bias"), 0, d), ".gamma_2.scale");
        norm1(&x);
        for (size_t i = 0; i < x.size(); ++i) x[i] = x[i] * W(n + ".norm_out.weight")[i % d] + W(n + ".norm_out.bias")[i % d];
        return x;
    }
    void transformer(T3* x, T3* xt) const {
        const uint32_t d = c.bottom;
        const T3 u = conv(*x, "channel_upsampler", 1, 1, 1, 1, 0, 0, 1), ut = conv(*xt, "channel_upsampler_t", 1, 1, 1, 1, 0, 0, 1);
        D a(u.v.size()), b(ut.v.size());
        for (uint32_t t = 0; t < u.w; ++t) for (uint32_t f = 0; f < u.h; ++f) for (uint32_t i = 0; i < d; ++i) a[(size_t{t} * u.h + f) * d + i] = u.at(i, f, t);
        for (uint32_t t = 0; t < ut.w; ++t) for (uint32_t i = 0; i < d; ++i) b[size_t{t} * d + i] = ut.at(i, 0, t);
        a = layer_norm(a, "crosstransformer.norm_in");
        b = layer_norm(b, "crosstransformer.norm_in_t");
        for (uint32_t t = 0; t < u.w; ++t)
            for (uint32_t f = 0; f < u.h; ++f)
                for (uint32_t i = 0; i < d; ++i) {
                    const uint32_t half = d / 2, j = i % half;
                    const double ph = (i < half ? t : f) * std::exp(-(std::log(10000.0) / half) * (j - j % 2));
                    a[(size_t{t} * u.h + f) * d + i] += j % 2 ? std::cos(ph) : std::sin(ph);
                }
        for (uint32_t t = 0; t < ut.w; ++t)
            for (uint32_t i = 0; i < d; ++i) {
                const uint32_t half = d / 2;
                const double ph = t / std::pow(10000.0, static_cast<double>(i % half) / (half - 1));
                b[size_t{t} * d + i] += i < half ? std::cos(ph) : std::sin(ph);
            }
        for (uint32_t l = 0; l < c.layers; ++l) {
            const std::string s = std::to_string(l);
            const D old = a;
            a = block(a, l % 2 ? &b : nullptr, "crosstransformer.layers." + s);
            b = block(b, l % 2 ? &old : nullptr, "crosstransformer.layers_t." + s);
        }
        T3 y(d, u.h, u.w), yt(d, 1, ut.w);
        for (uint32_t t = 0; t < u.w; ++t) for (uint32_t f = 0; f < u.h; ++f) for (uint32_t i = 0; i < d; ++i) y.at(i, f, t) = a[(size_t{t} * u.h + f) * d + i];
        for (uint32_t t = 0; t < ut.w; ++t) for (uint32_t i = 0; i < d; ++i) yt.at(i, 0, t) = b[size_t{t} * d + i];
        *x = conv(y, "channel_downsampler", 1, 1, 1, 1, 0, 0, 1);
        *xt = conv(yt, "channel_downsampler_t", 1, 1, 1, 1, 0, 0, 1);
    }
    static void standardize(D* v, double* mean, double* dev) {
        double m = 0, q = 0;
        for (double x : *v) m += x;
        m /= static_cast<double>(v->size());
        for (double x : *v) q += (x - m) * (x - m);
        *mean = m;
        *dev = std::sqrt(q / static_cast<double>(v->size() - 1));
        for (double& x : *v) x = (x - m) / (1e-5 + *dev);
    }

    // mix: [audio][segment]; returns [sources][audio][segment].
    D forward(const std::vector<float>& mix) const {
        const uint32_t n = c.segment(), bins = c.nfft / 2, hop = c.nfft / 4, T = (n + hop - 1) / hop;
        bolt::Arena arena;
        bolt::dsp::StftPlan* plan = bolt::dsp::make_stft_plan(&arena, c.nfft, hop, true);
        std::vector<float> work(bolt::dsp::demucs_spec_work_floats(n, hop) + bolt::dsp::demucs_ispec_work_floats(c.nfft, hop, T));
        std::vector<float> z(size_t{2} * bins * T);
        T3 x(2 * c.audio, bins, T), xt(c.audio, 1, n);
        for (uint32_t a = 0; a < c.audio; ++a) {
            bolt::dsp::demucs_spec(plan, mix.data() + size_t{a} * n, n, {z.data(), z.data() + size_t{bins} * T, T, bins}, work.data());
            for (size_t i = 0; i < z.size(); ++i) x.v[a * z.size() + i] = z[i];
        }
        for (size_t i = 0; i < xt.v.size(); ++i) xt.v[i] = mix[i];
        double mean, dev, mean_t, dev_t;
        standardize(&x.v, &mean, &dev);
        standardize(&xt.v, &mean_t, &dev_t);
        std::vector<T3> saved, saved_t;
        std::vector<uint32_t> lengths;
        for (uint32_t i = 0; i < c.depth; ++i) {
            lengths.push_back(xt.w);
            xt = encode(xt, "tencoder." + std::to_string(i), true);
            x = encode(x, "encoder." + std::to_string(i), false);
            if (i == 0)
                for (uint32_t k = 0; k < x.c; ++k) for (uint32_t f = 0; f < x.h; ++f) for (uint32_t t = 0; t < x.w; ++t)
                    x.at(k, f, t) += 0.2 * 10.0 * W("freq_emb.embedding.weight")[size_t{f} * x.c + k];
            saved.push_back(x);
            saved_t.push_back(xt);
        }
        transformer(&x, &xt);
        for (uint32_t i = 0; i < c.depth; ++i) {
            const uint32_t s = c.depth - 1 - i;
            x = decode(x, saved[s], "decoder." + std::to_string(i), false, s == 0, 0);
            xt = decode(xt, saved_t[s], "tdecoder." + std::to_string(i), true, s == 0, lengths[s]);
        }
        D out(size_t{c.sources} * c.audio * n);
        std::vector<float> y(n);
        for (uint32_t k = 0; k < c.sources * c.audio; ++k) {
            for (size_t i = 0; i < z.size(); ++i) z[i] = static_cast<float>(x.v[k * z.size() + i] * dev + mean);
            bolt::dsp::demucs_ispec(plan, {z.data(), z.data() + size_t{bins} * T, T, bins}, T, n, y.data(), work.data());
            for (uint32_t i = 0; i < n; ++i) out[size_t{k} * n + i] = y[i] + xt.v[size_t{k} * n + i] * dev_t + mean_t;
        }
        return out;
    }
};

inline double snr_db(const float* got, const double* want, size_t n) {
    double s = 0, e = 0;
    for (size_t i = 0; i < n; ++i) s += want[i] * want[i], e += (got[i] - want[i]) * (got[i] - want[i]);
    return 10.0 * std::log10(s / (e + 1e-300));
}

}  // namespace htd_test
