// stretch_render.cpp — MAXX-39: render listening tests for
// bolt/kernels/dsp/stretch.h.
//
//   stretch_render <in.wav | synth:drums | synth:pad | synth:vocal> <out_dir> <name>
//                  [time:pitch ...]
//
// Reads a PCM 16/24-bit or float32 WAV (mono or stereo, any rate), or
// synthesises a test signal at 48 kHz, and writes <out_dir>/<name>_t<time>_p<pitch>.wav
// (32-bit float, same rate and channels) for each time:pitch pair. Default
// pairs: 0.5:1 0.8:1 0.9:1 1:1 1.1:1 1.25:1 2:1 1:0.7937 1:1.2599 1.25:1.1225.
// Also writes <name>_orig.wav. The input is fed in 512-frame output blocks
// exactly as a deck would drive the engine.

#include "bolt/bolt_arena.h"
#include "bolt/kernels/dsp/stretch.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace bolt::dsp;
constexpr double kPi = 3.14159265358979323846;

struct Audio {
    uint32_t rate = 48000u;
    uint32_t channels = 2u;
    std::vector<float> ch[2];
};

uint32_t rd32(const unsigned char* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
uint16_t rd16(const unsigned char* p) {
    return static_cast<uint16_t>(p[0] | (p[1] << 8));
}

bool read_wav(const std::string& path, Audio* a) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::vector<unsigned char> d((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (d.size() < 12 || std::memcmp(d.data(), "RIFF", 4) != 0 || std::memcmp(d.data() + 8, "WAVE", 4) != 0) {
        return false;
    }
    uint16_t fmt = 0, bits = 0, chans = 0;
    size_t pos = 12;
    while (pos + 8 <= d.size()) {
        const uint32_t sz = rd32(d.data() + pos + 4);
        const unsigned char* body = d.data() + pos + 8;
        if (std::memcmp(d.data() + pos, "fmt ", 4) == 0 && sz >= 16) {
            fmt = rd16(body);
            chans = rd16(body + 2);
            a->rate = rd32(body + 4);
            bits = rd16(body + 14);
            if (fmt == 0xFFFE && sz >= 26) fmt = rd16(body + 24);  // WAVE_FORMAT_EXTENSIBLE
        } else if (std::memcmp(d.data() + pos, "data", 4) == 0) {
            if (chans < 1 || chans > 2) return false;
            const size_t avail = d.size() - (pos + 8);
            const size_t bytes = sz < avail ? sz : avail;
            const uint32_t bps = bits / 8u;
            const size_t frames = bytes / (static_cast<size_t>(bps) * chans);
            a->channels = chans;
            for (uint32_t c = 0; c < chans; ++c) a->ch[c].resize(frames);
            for (size_t i = 0; i < frames; ++i) {
                for (uint32_t c = 0; c < chans; ++c) {
                    const unsigned char* s = body + (i * chans + c) * bps;
                    float v = 0.0f;
                    if (fmt == 1 && bits == 16) {
                        v = static_cast<float>(static_cast<int16_t>(rd16(s))) / 32768.0f;
                    } else if (fmt == 1 && bits == 24) {
                        const int32_t x = static_cast<int32_t>(rd32(s) << 8) >> 8;
                        v = static_cast<float>(x) / 8388608.0f;
                    } else if (fmt == 3 && bits == 32) {
                        std::memcpy(&v, s, 4);
                    } else {
                        return false;
                    }
                    a->ch[c][i] = v;
                }
            }
            return true;
        }
        pos += 8 + sz + (sz & 1u);
    }
    return false;
}

void put32(std::ofstream& f, uint32_t v) {
    const char b[4] = {static_cast<char>(v), static_cast<char>(v >> 8), static_cast<char>(v >> 16),
                       static_cast<char>(v >> 24)};
    f.write(b, 4);
}
void put16(std::ofstream& f, uint16_t v) {
    const char b[2] = {static_cast<char>(v), static_cast<char>(v >> 8)};
    f.write(b, 2);
}

bool write_wav(const std::string& path, const Audio& a) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const uint32_t frames = static_cast<uint32_t>(a.ch[0].size());
    const uint32_t bytes = frames * a.channels * 4u;
    f.write("RIFF", 4);
    put32(f, 36u + bytes);
    f.write("WAVEfmt ", 8);
    put32(f, 16u);
    put16(f, 3u);
    put16(f, static_cast<uint16_t>(a.channels));
    put32(f, a.rate);
    put32(f, a.rate * a.channels * 4u);
    put16(f, static_cast<uint16_t>(a.channels * 4u));
    put16(f, 32u);
    f.write("data", 4);
    put32(f, bytes);
    for (uint32_t i = 0; i < frames; ++i) {
        for (uint32_t c = 0; c < a.channels; ++c) {
            const float v = a.ch[c][i];
            f.write(reinterpret_cast<const char*>(&v), 4);
        }
    }
    return static_cast<bool>(f);
}

uint64_t g_rng = 0x2545F4914F6CDD1Dull;
float noise() {
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    const uint64_t r = g_rng * 0x2545F4914F6CDD1Dull;
    return static_cast<float>(static_cast<double>(r >> 40) / 8388608.0 - 1.0);
}

// Two-pole resonator (bandpass-ish) used by the synths.
struct Reso {
    double b0 = 0, a1 = 0, a2 = 0, y1 = 0, y2 = 0;
    void set(double f, double bw, double fs) {
        const double r = std::exp(-kPi * bw / fs);
        a1 = 2.0 * r * std::cos(2.0 * kPi * f / fs);
        a2 = -r * r;
        b0 = 1.0 - r;
    }
    double tick(double x) {
        const double y = b0 * x + a1 * y1 + a2 * y2;
        y2 = y1;
        y1 = y;
        return y;
    }
};

// 120 BPM, 4 bars: kick on 1/3, snare on 2/4, closed hats on eighths. Stereo hats.
Audio synth_drums() {
    Audio a;
    const uint32_t beat = 24000u, n = beat * 16u;
    a.ch[0].assign(n, 0.0f);
    a.ch[1].assign(n, 0.0f);
    for (uint32_t b = 0; b < 16u; ++b) {
        const uint32_t t0 = b * beat;
        if (b % 2u == 0u) {  // kick
            double ph = 0;
            for (uint32_t i = 0; i < 12000u && t0 + i < n; ++i) {
                const double f = 45.0 + 110.0 * std::exp(-static_cast<double>(i) / 1200.0);
                ph += 2.0 * kPi * f / 48000.0;
                const float v = static_cast<float>(0.8 * std::sin(ph) * std::exp(-static_cast<double>(i) / 4000.0));
                a.ch[0][t0 + i] += v;
                a.ch[1][t0 + i] += v;
            }
        } else {  // snare
            for (uint32_t i = 0; i < 9000u && t0 + i < n; ++i) {
                const double e = std::exp(-static_cast<double>(i) / 1800.0);
                const float v = static_cast<float>(e * (0.35 * noise() + 0.3 * std::sin(2.0 * kPi * 190.0 * i / 48000.0)));
                a.ch[0][t0 + i] += v;
                a.ch[1][t0 + i] += v;
            }
        }
        for (uint32_t h = 0; h < 2u; ++h) {  // hats
            const uint32_t th = t0 + h * beat / 2u;
            float prev = 0.0f;
            for (uint32_t i = 0; i < 2400u && th + i < n; ++i) {
                const float x = noise();
                const float hp = x - prev;  // crude high-pass
                prev = x;
                const float v = 0.12f * hp * std::exp(-static_cast<float>(i) / 350.0f);
                a.ch[0][th + i] += 0.7f * v;
                a.ch[1][th + i] += v;
            }
        }
    }
    return a;
}

// A slow minor-seventh chord of detuned saws, wide stereo, gentle swell.
Audio synth_pad() {
    Audio a;
    const uint32_t n = 48000u * 8u;
    a.ch[0].assign(n, 0.0f);
    a.ch[1].assign(n, 0.0f);
    const double notes[] = {220.0, 261.63, 329.63, 392.0};
    for (uint32_t k = 0; k < 4; ++k) {
        for (int d = -1; d <= 1; ++d) {
            const double f = notes[k] * (1.0 + 0.003 * d);
            const uint32_t c = d < 0 ? 0u : (d > 0 ? 1u : 2u);
            for (uint32_t i = 0; i < n; ++i) {
                double v = 0.0;
                for (uint32_t h = 1; h <= 12u; ++h) v += std::sin(2.0 * kPi * f * h * i / 48000.0 + h * k) / (h * h * 0.5 + 0.5);
                const double env = std::sin(kPi * i / n) * (0.8 + 0.2 * std::sin(2.0 * kPi * 0.25 * i / 48000.0));
                const float s = static_cast<float>(0.025 * v * env);
                if (c != 1u) a.ch[0][i] += s;
                if (c != 0u) a.ch[1][i] += s;
            }
        }
    }
    return a;
}

// Glottal pulse train with vibrato through three formant resonators, the
// vowels moving a -> i -> u -> a; mono in both channels.
Audio synth_vocal() {
    Audio a;
    const uint32_t n = 48000u * 6u;
    a.ch[0].assign(n, 0.0f);
    const double vowels[4][3] = {{730, 1090, 2440}, {270, 2290, 3010}, {300, 870, 2240}, {730, 1090, 2440}};
    Reso r[3];
    double ph = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / 48000.0;
        const double seg = t / 2.0;
        const uint32_t v0 = static_cast<uint32_t>(seg) < 3u ? static_cast<uint32_t>(seg) : 2u;
        const double fr = seg - v0 > 1.0 ? 1.0 : seg - v0;
        if (i % 64u == 0u) {
            for (uint32_t k = 0; k < 3; ++k) {
                const double f = vowels[v0][k] + (vowels[v0 + 1][k] - vowels[v0][k]) * fr;
                r[k].set(f, 60.0 + 40.0 * k, 48000.0);
            }
        }
        const double f0 = 165.0 * (1.0 + 0.012 * std::sin(2.0 * kPi * 5.5 * t)) * (1.0 + 0.06 * std::sin(kPi * t / 3.0));
        ph += f0 / 48000.0;
        double src = 0.0;
        if (ph >= 1.0) {
            ph -= 1.0;
            src = 1.0;
        }
        src += 0.02 * noise();
        double y = 0.0;
        for (uint32_t k = 0; k < 3; ++k) y += r[k].tick(src) / (1.0 + k);
        const double env = std::fmin(1.0, t * 8.0) * std::fmin(1.0, (6.0 - t) * 8.0);
        a.ch[0][i] = static_cast<float>(3.0 * y * env);
    }
    a.ch[1] = a.ch[0];
    return a;
}

bool render(const Audio& in, float tr, float pr, Audio* out) {
    bolt::Arena arena;
    StretchState* st = make_stretch_state(&arena, StretchConfig{in.channels, in.rate, 0u, 0u});
    if (st == nullptr || !stretch_set_ratios(st, tr, pr)) return false;
    stretch_reset(st);
    const uint64_t in_len = in.ch[0].size();
    const uint32_t out_len = static_cast<uint32_t>(std::llround(static_cast<double>(in_len) * tr));
    out->rate = in.rate;
    out->channels = in.channels;
    std::vector<float> buf[2];
    for (uint32_t c = 0; c < in.channels; ++c) {
        out->ch[c].assign(out_len, 0.0f);
        buf[c].resize(kStretchMaxBlock * 8u);
    }
    uint64_t fed = 0;
    uint32_t got = 0;
    while (got < out_len) {
        const uint32_t want = out_len - got < 512u ? out_len - got : 512u;
        const uint32_t need = stretch_input_needed(st, want);
        const float* ip[2] = {nullptr, nullptr};
        float* op[2] = {nullptr, nullptr};
        for (uint32_t c = 0; c < in.channels; ++c) {
            for (uint32_t i = 0; i < need; ++i) buf[c][i] = fed + i < in_len ? in.ch[c][fed + i] : 0.0f;
            ip[c] = buf[c].data();
            op[c] = out->ch[c].data() + got;
        }
        const StretchIo io = stretch_process(st, ip, need, op, want);
        if (io.out_written != want) return false;
        fed += io.in_used;
        got += io.out_written;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr,
                     "usage: stretch_render <in.wav|synth:drums|synth:pad|synth:vocal> <out_dir> <name> "
                     "[time:pitch ...]\n");
        return 2;
    }
    const std::string src = argv[1], dir = argv[2], name = argv[3];
    Audio in;
    if (src == "synth:drums") {
        in = synth_drums();
    } else if (src == "synth:pad") {
        in = synth_pad();
    } else if (src == "synth:vocal") {
        in = synth_vocal();
    } else if (!read_wav(src, &in)) {
        std::fprintf(stderr, "cannot read %s (PCM16/24 or float32, 1-2 channels)\n", src.c_str());
        return 1;
    }
    std::vector<std::pair<float, float>> pairs;
    for (int i = 4; i < argc; ++i) {
        float t = 1.0f, p = 1.0f;
        if (std::sscanf(argv[i], "%f:%f", &t, &p) != 2) {
            std::fprintf(stderr, "bad pair %s (want time:pitch)\n", argv[i]);
            return 2;
        }
        pairs.emplace_back(t, p);
    }
    if (pairs.empty()) {
        pairs = {{0.5f, 1.0f}, {0.8f, 1.0f}, {0.9f, 1.0f}, {1.0f, 1.0f}, {1.1f, 1.0f},
                 {1.25f, 1.0f}, {2.0f, 1.0f}, {1.0f, 0.7937f}, {1.0f, 1.2599f}, {1.25f, 1.1225f}};
    }
    if (!write_wav(dir + "/" + name + "_orig.wav", in)) {
        std::fprintf(stderr, "cannot write into %s\n", dir.c_str());
        return 1;
    }
    for (const auto& pr : pairs) {
        Audio out;
        if (!render(in, pr.first, pr.second, &out)) {
            std::fprintf(stderr, "render failed at %g:%g\n", static_cast<double>(pr.first),
                         static_cast<double>(pr.second));
            return 1;
        }
        char fn[256];
        std::snprintf(fn, sizeof(fn), "%s_t%.2f_p%.4f.wav", name.c_str(), static_cast<double>(pr.first),
                      static_cast<double>(pr.second));
        if (!write_wav(dir + "/" + fn, out)) return 1;
        std::printf("%s/%s\n", dir.c_str(), fn);
    }
    return 0;
}
