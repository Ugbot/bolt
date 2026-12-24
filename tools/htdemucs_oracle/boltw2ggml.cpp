// boltw2ggml <in.boltw> <out.bin>: demucs.cpp's weight file (magic dmc4, then per tensor: rank, name length,
// dims, name, F16 data; dims of 1 squeezed out as torch's .squeeze() does) from a verified .boltw. No PyTorch.
#include <cstdio>
#include <cstring>
#include "bolt/io/bolt_weights.h"
using namespace bolt::io;
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    WeightsFile f;
    if (weights_open(argv[1], &f) != WeightsStatus::Ok || weights_verify(f.view) != WeightsStatus::Ok) return 1;
    FILE* o = std::fopen(argv[2], "wb");
    if (!o) return 1;
    const int32_t magic = 0x646d6334;
    std::fwrite(&magic, 4, 1, o);
    uint64_t values = 0;
    for (uint32_t t = 0; t < f.view.header->tensor_count; ++t) {
        const WeightsTensorEntry& e = f.view.tensors[t];
        if (e.dtype != static_cast<uint32_t>(bolt::DType::F16)) { std::printf("%s is not F16\n", e.name); return 1; }
        int32_t dims[4], rank = 0;
        for (uint32_t d = 0; d < e.rank; ++d) if (e.dims[d] != 1) dims[rank++] = static_cast<int32_t>(e.dims[d]);
        const int32_t len = static_cast<int32_t>(std::strlen(e.name));
        std::fwrite(&rank, 4, 1, o), std::fwrite(&len, 4, 1, o), std::fwrite(dims, 4, rank, o), std::fwrite(e.name, 1, len, o);
        std::fwrite(weights_data(f.view, &e), 1, e.nbytes, o);
        values += e.nbytes / 2;
    }
    std::printf("%u tensors, %llu values\n", f.view.header->tensor_count, (unsigned long long)values);
    return std::fclose(o) == 0 ? 0 : 1;
}
