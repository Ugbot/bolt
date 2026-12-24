#!/bin/sh
# build.sh <scratch dir> <bolt build dir>
# Fetches demucs.cpp (MIT) and its pinned Eigen into the scratch directory, applies the patch and builds the two
# programs there. Nothing of demucs.cpp is vendored in Bolt or linked with it.
set -eu
scratch=$1 bolt_build=$2
here=$(cd "$(dirname "$0")" && pwd)
src=$scratch/demucs.cpp
mkdir -p "$scratch"
if [ ! -d "$src/.git" ]; then
    git clone https://github.com/sevagh/demucs.cpp "$src"
    git -C "$src" checkout -q 4edae49
    git -C "$src" apply "$here/demucs-cpp-4edae49.patch"
    git init -q "$src/vendor/eigen"
    git -C "$src/vendor/eigen" fetch -q --depth 1 https://gitlab.com/libeigen/eigen.git dd8c71e62852b2fe429edb6682ac91fd1c578a26
    git -C "$src/vendor/eigen" checkout -q FETCH_HEAD
fi
cxx=${CXX:-c++}
# Plain Eigen: no BLAS, no fast-math, one thread.
$cxx -std=c++17 -O3 -DNDEBUG -mcpu=native -w -I"$src/vendor/eigen" -I"$src/src" "$here/oracle.cpp" \
    "$src"/src/crosstransformer.cpp "$src"/src/dsp.cpp "$src"/src/encdec.cpp "$src"/src/layers.cpp "$src"/src/lstm.cpp \
    "$src"/src/model_inference.cpp "$src"/src/model_load.cpp "$src"/src/model_apply.cpp -o "$scratch/oracle"
$cxx -std=c++20 -O2 -w -I"$here/../../include" "$here/boltw2ggml.cpp" "$bolt_build/libbolt_weights.a" \
    "$bolt_build/libbolt_file_read.a" "$bolt_build/libbolt_io.a" -o "$scratch/boltw2ggml"
