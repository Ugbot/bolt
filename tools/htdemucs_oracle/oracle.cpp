// oracle <ggml.bin> <clip dir> <out dir> [--upstream-norms] [--upstream-pad] [--upstream-context] [--no-layers]
// Runs demucs.cpp's model_inference over <clip dir>/mix.f32 (planar stereo float32, 44.1 kHz) with the chunking of
// demucs/apply.py (split, overlap 0.25, shifts 0, TensorChunk.padded) and the normalisation of demucs/separate.py.
// Writes <out>/{drums,bass,other,vocals}.f32 and, for chunk 0, <out>/chunk0/<layer>.f32 in C order.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>
#include "model.hpp"
#include "dsp.hpp"
namespace demucscpp { extern bool oracle_torch_reflect, oracle_biased_norms; }
using namespace demucscpp;
static std::vector<float> slurp(const std::string& p) {
    std::vector<float> v(std::filesystem::file_size(p) / 4);
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f || std::fread(v.data(), 4, v.size(), f) != v.size()) std::abort();
    std::fclose(f);
    return v;
}
static void spill(const std::string& p, const std::vector<float>& v) {
    FILE* f = std::fopen(p.c_str(), "wb");
    if (!f || std::fwrite(v.data(), 4, v.size(), f) != v.size() || std::fclose(f)) std::abort();
}
static void dump(const std::string& dir, const char* name, const Eigen::Tensor3dXf& t) {
    std::vector<float> v;
    v.reserve(t.size());
    for (int i = 0; i < t.dimension(0); ++i) for (int j = 0; j < t.dimension(1); ++j) for (int k = 0; k < t.dimension(2); ++k) v.push_back(t(i, j, k));
    spill(dir + "/" + name + ".f32", v);
}
int main(int argc, char** argv) {
    if (argc < 4) return 2;
    bool context = true, layers = true;
    for (int i = 4; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--upstream-norms") oracle_biased_norms = false;
        else if (a == "--upstream-pad") oracle_torch_reflect = false;
        else if (a == "--upstream-context") context = false;
        else if (a == "--no-layers") layers = false;
        else return 2;
    }
    const std::string out = argv[3], first = out + "/chunk0";
    std::filesystem::create_directories(layers ? first : out);
    demucs_model model;
    if (!load_demucs_model(argv[1], &model)) return 1;
    std::vector<float> mix = slurp(std::string(argv[2]) + "/mix.f32");
    const long n = mix.size() / 2, seg = 343980, stride = long(0.75 * seg);
    double sum = 0, sq = 0;
    for (long i = 0; i < n; ++i) sum += (double(mix[i]) + mix[n + i]) / 2;
    const double mean = sum / n;
    for (long i = 0; i < n; ++i) { const double d = (double(mix[i]) + mix[n + i]) / 2 - mean; sq += d * d; }
    const double dev = std::sqrt(sq / (n - 1)) + 1e-8;
    for (float& f : mix) f = float((f - mean) / dev);
    std::vector<double> acc(8 * n), wsum(n);
    demucs_segment_buffers b(2, seg, 4);
    stft_buffers st(b.padded_segment_samples);
    for (long off = 0; off < n; off += stride) {
        const long len = std::min(seg, n - off), lead = (seg - len) / 2;
        for (long i = 0; i < seg; ++i) {
            const long at = off - lead + i;
            const bool in = context ? at >= 0 && at < n : i >= lead && i < lead + len;
            for (int c = 0; c < 2; ++c) b.mix(c, i) = in ? mix[c * n + at] : 0.0f;
        }
        const bool tap = layers && off == 0;
        const auto cb = [&](float, const std::string& m) {
            if (!tap) return;
            const std::string& d = first;
            if (m == "Freq branch: normalized") dump(d, "x", b.x);
            if (m == "Time branch: normalized") dump(d, "tx", b.xt);
            if (m == "Time encoder 0") dump(d, "tenc0", b.xt_0);
            if (m == "Time encoder 1") dump(d, "tenc1", b.xt_1);
            if (m == "Time encoder 2") dump(d, "tenc2", b.xt_2);
            if (m == "Time encoder 3") dump(d, "tenc3", b.xt_3);
            if (m == "Freq branch: applied frequency embedding") dump(d, "enc0", b.x_0);
            if (m == "Freq encoder 1") dump(d, "enc1", b.x_1);
            if (m == "Freq encoder 2") dump(d, "enc2", b.x_2);
            if (m == "Freq encoder 3") dump(d, "enc3", b.x_3);
            if (m == "Freq channels downsampled") dump(d, "cross", b.x_3);
            if (m == "Time channels downsampled") dump(d, "tcross", b.xt_3);
            if (m == "Freq: decoder 0") dump(d, "dec0", b.x_2);
            if (m == "Freq: decoder 1") dump(d, "dec1", b.x_1);
            if (m == "Freq: decoder 2") dump(d, "dec2", b.x_0);
            if (m == "Freq: decoder 3") dump(d, "dec3", b.x_out);
            if (m == "Time: decoder 0") dump(d, "tdec0", b.xt_2);
            if (m == "Time: decoder 1") dump(d, "tdec1", b.xt_1);
            if (m == "Time: decoder 2") dump(d, "tdec2", b.xt_0);
            if (m == "Time: decoder 3") dump(d, "tdec3", b.xt_out);
        };
        const auto t0 = std::chrono::steady_clock::now();
        model_inference(model, b, st, cb, 0, 0);
        std::printf("chunk at %ld (%ld samples): %.1f s\n", off, len, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::fflush(stdout);
        for (long i = 0; i < len; ++i) {
            const double w = double(i < seg / 2 ? i + 1 : seg - i) / (seg / 2);
            wsum[off + i] += w;
            for (int p = 0; p < 8; ++p) acc[p * n + off + i] += w * b.targets_out(p / 2, p % 2, lead + i);
        }
    }
    const char* names[4] = {"drums", "bass", "other", "vocals"};
    for (int s = 0; s < 4; ++s) {
        std::vector<float> v(2 * n);
        for (int c = 0; c < 2; ++c) for (long i = 0; i < n; ++i) v[c * n + i] = float(acc[(s * 2 + c) * n + i] / wsum[i] * dev + mean);
        spill(out + "/" + names[s] + ".f32", v);
    }
}
