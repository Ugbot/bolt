// bolt_weights_convert — PyTorch checkpoint (.th / .pt) -> .boltw, and
// .boltw inspection (MAXX-102). No Python, no PyTorch, nothing in the input
// is executed (bolt/io/bolt_torch_zip.h).
//
//   bolt_weights_convert <in.th> <out.boltw> --model <name> --licence <tag>
//                        [--expect-sha256 <hex prefix>]
//   bolt_weights_convert --info <file.boltw>
//
// Prints one JSON object on stdout; reasons for a refusal go to stderr.
// Exit codes: 0 ok, 1 refused or failed, 2 usage.

#include <cinttypes>
#include <cstdio>
#include <cstring>

#include "bolt/crypto/sha256.h"
#include "bolt/io/bolt_torch_zip.h"
#include "bolt/io/bolt_weights.h"

using namespace bolt::io;

namespace {

struct Args {
    const char* in = nullptr;
    const char* out = nullptr;
    const char* model = nullptr;
    const char* licence = nullptr;
    const char* expect = "";
    bool info = false;
};

int usage() noexcept {
    std::fprintf(stderr,
                 "usage: bolt_weights_convert <in.th> <out.boltw> --model <name> --licence <tag> "
                 "[--expect-sha256 <hex prefix>]\n"
                 "       bolt_weights_convert --info <file.boltw>\n"
                 "licence tags: research_only, author_declared_mit, mit_verified, own\n");
    return 2;
}

bool parse_args(int argc, char** argv, Args* a) noexcept {
    for (int i = 1; i < argc; ++i) {
        const char* s = argv[i];
        const char** value = nullptr;
        if (std::strcmp(s, "--info") == 0) { a->info = true; continue; }
        if (std::strcmp(s, "--model") == 0) value = &a->model;
        else if (std::strcmp(s, "--licence") == 0) value = &a->licence;
        else if (std::strcmp(s, "--expect-sha256") == 0) value = &a->expect;
        else if (s[0] == '-') return false;
        if (value != nullptr) {
            if (++i >= argc) return false;
            *value = argv[i];
        } else if (a->in == nullptr) {
            a->in = s;
        } else if (a->out == nullptr) {
            a->out = s;
        } else {
            return false;
        }
    }
    if (a->info) return a->in != nullptr && a->out == nullptr;
    return a->in != nullptr && a->out != nullptr && a->model != nullptr && a->licence != nullptr;
}

void hex(const uint8_t digest[32], char out[65]) noexcept {
    for (int i = 0; i < 32; ++i) std::snprintf(out + 2 * i, 3, "%02x", digest[i]);
}

// The model name is printable ASCII but may hold '"' or '\\'.
void json_escape(const char* s, char out[2u * kWeightsModelBytes]) noexcept {
    size_t n = 0;
    for (size_t i = 0; i < kWeightsModelBytes && s[i] != '\0'; ++i) {
        if (s[i] == '"' || s[i] == '\\') out[n++] = '\\';
        out[n++] = s[i];
    }
    out[n] = '\0';
}

int info(const char* path) noexcept {
    WeightsFile f;
    WeightsStatus st = weights_open(path, &f);
    if (st == WeightsStatus::Ok) st = weights_verify(f.view);
    if (st != WeightsStatus::Ok) {
        std::fprintf(stderr, "bolt_weights_convert: %s: %s\n", path, weights_status_name(st));
        weights_close(&f);
        return 1;
    }
    const WeightsHeader& h = *f.view.header;
    char sha[65], model[2u * kWeightsModelBytes];
    hex(h.source_sha256, sha);
    json_escape(h.model, model);
    std::printf("{\"model\":\"%s\",\"licence\":\"%s\",\"source_sha256\":\"%s\",\"tensors\":%u,\"config\":%u,"
                "\"file_bytes\":%" PRIu64 ",\"verified\":true}\n",
                model, weights_licence_name(static_cast<WeightsLicence>(h.licence)), sha, h.tensor_count,
                h.config_count, h.file_bytes);
    weights_close(&f);
    return 0;
}

int convert(const Args& a, const MappedFile& in, WeightsLicence licence) noexcept {
    TorchConvertOptions o;
    o.model = a.model;
    o.licence = licence;
    bolt::crypto::Sha256State sha;
    if (!bolt::crypto::sha256_stream_init(&sha) || !bolt::crypto::sha256_stream_update(&sha, in.base, in.size) ||
        !bolt::crypto::sha256_stream_final(&sha, o.source_sha256)) {
        std::fprintf(stderr, "bolt_weights_convert: sha256 failed\n");
        return 1;
    }
    char digest[65];
    hex(o.source_sha256, digest);
    if (std::strncmp(digest, a.expect, std::strlen(a.expect)) != 0) {
        std::fprintf(stderr, "bolt_weights_convert: sha256 is %s, expected %s\n", digest, a.expect);
        return 1;
    }
    TorchError err;
    TorchArchive archive;
    TorchConvertStats stats;
    const bool ok = torch_open(in.base, in.size, &archive, &err) && torch_convert(archive, o, a.out, &stats, &err);
    torch_close(&archive);
    if (!ok) {
        std::fprintf(stderr, "bolt_weights_convert: %s at %" PRIu64 ": %s\n", torch_status_name(err.status), err.offset,
                     err.text);
        return 1;
    }
    return info(a.out);  // reopens and checks every tensor CRC
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    if (!parse_args(argc, argv, &a)) return usage();
    if (a.info) return info(a.in);
    WeightsLicence licence = WeightsLicence::Invalid;
    if (!weights_licence_parse(a.licence, &licence)) return usage();
    MappedFile in{};
    if (mapped_file_open_bounded(a.in, 1u, kTorchZipMaxBytes, &in) != FileIoStatus::kOk) {
        std::fprintf(stderr, "bolt_weights_convert: cannot read %s\n", a.in);
        return 1;
    }
    const int rc = convert(a, in, licence);
    mapped_file_close(&in);
    return rc;
}
