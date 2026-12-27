add_executable(bench_bolt bench_bolt.cpp)

add_executable(bench_csr_dijkstra bench_csr_dijkstra.cpp)
target_link_libraries(bench_csr_dijkstra PRIVATE bolt::bolt)
bolt_apply_hardening(bench_csr_dijkstra)
bolt_apply_bench_tuning(bench_csr_dijkstra)

target_link_libraries(bench_bolt PRIVATE bolt::bolt)

if(NOT MSVC)
    find_package(Threads REQUIRED)
    target_link_libraries(bench_bolt PRIVATE Threads::Threads)
endif()

bolt_apply_hardening(bench_bolt)
bolt_apply_bench_tuning(bench_bolt)

# -----------------------------------------------------------------------
# TPC-H-lite micro-query benchmark (Phase 6)
# -----------------------------------------------------------------------
add_executable(bench_tpch_lite bench_tpch_lite.cpp)

target_link_libraries(bench_tpch_lite PRIVATE bolt::bolt)

if(NOT MSVC)
    if(NOT TARGET Threads::Threads)
        find_package(Threads REQUIRED)
    endif()
    target_link_libraries(bench_tpch_lite PRIVATE Threads::Threads)
endif()

bolt_apply_hardening(bench_tpch_lite)
bolt_apply_bench_tuning(bench_tpch_lite)

# -----------------------------------------------------------------------
# Kernel-level microbenchmarks — isolate SIMD kernels from query glue
# -----------------------------------------------------------------------
add_executable(bench_kernels bench_kernels.cpp)
target_link_libraries(bench_kernels PRIVATE bolt::bolt)
if(NOT MSVC)
    if(NOT TARGET Threads::Threads)
        find_package(Threads REQUIRED)
    endif()
    target_link_libraries(bench_kernels PRIVATE Threads::Threads)
endif()
bolt_apply_hardening(bench_kernels)
bolt_apply_bench_tuning(bench_kernels)

# MAXX-5: DSP kernels — own FFT (scalar, NEON) vs vDSP (when bolt::dsp_vdsp
# exists), biquad / SVF samples per second.
add_executable(bench_dsp bench_dsp.cpp)
target_link_libraries(bench_dsp PRIVATE bolt::kernels)
if(TARGET bolt::dsp_vdsp)
    target_link_libraries(bench_dsp PRIVATE bolt::dsp_vdsp)
endif()
bolt_apply_hardening(bench_dsp)
bolt_apply_bench_tuning(bench_dsp)

# MAXX-39: time-stretch / pitch-shift quality table and throughput, plus the
# listening-test renderer (WAV in, WAV out at several ratios).
add_executable(bench_dsp_stretch bench_dsp_stretch.cpp)
target_link_libraries(bench_dsp_stretch PRIVATE bolt::kernels)
bolt_apply_hardening(bench_dsp_stretch)
bolt_apply_bench_tuning(bench_dsp_stretch)

# MAXX-104: bolt::nn GEMM GFLOP/s by shape at 1, 2, 4 .. N workers.
add_executable(bench_nn_gemm bench_nn_gemm.cpp)
target_link_libraries(bench_nn_gemm PRIVATE bolt::nn)
bolt_apply_hardening(bench_nn_gemm)
bolt_apply_bench_tuning(bench_nn_gemm)

# MAXX-107: HTDemucs end to end; needs the .boltw weights on its command line.
if(TARGET bolt_models)
    add_executable(bench_htdemucs bench_htdemucs.cpp)
    target_link_libraries(bench_htdemucs PRIVATE bolt::models)
    bolt_apply_hardening(bench_htdemucs)
    bolt_apply_bench_tuning(bench_htdemucs)
endif()

add_executable(stretch_render stretch_render.cpp)
target_link_libraries(stretch_render PRIVATE bolt::kernels)
bolt_apply_hardening(stretch_render)
bolt_apply_bench_tuning(stretch_render)

# -----------------------------------------------------------------------
# 1BRC-shape benchmark — per-station min/max/sum over 100M rows
# -----------------------------------------------------------------------
add_executable(bench_1brc bench_1brc.cpp)
target_link_libraries(bench_1brc PRIVATE bolt::bolt)
if(NOT MSVC)
    if(NOT TARGET Threads::Threads)
        find_package(Threads REQUIRED)
    endif()
    target_link_libraries(bench_1brc PRIVATE Threads::Threads)
endif()
bolt_apply_hardening(bench_1brc)
bolt_apply_bench_tuning(bench_1brc)

# -----------------------------------------------------------------------
# Two-input sorted-merge set ops — UNION/INTERSECT/EXCEPT, DISTINCT+ALL.
# -----------------------------------------------------------------------
add_executable(bench_setop bench_setop.cpp)
target_link_libraries(bench_setop PRIVATE bolt::bolt)
bolt_apply_hardening(bench_setop)
bolt_apply_bench_tuning(bench_setop)

# UTF-8 native operator kernel microbenchmarks
add_executable(bench_utf8 bench_utf8.cpp)
target_link_libraries(bench_utf8 PRIVATE bolt::bolt)
if(NOT MSVC)
    if(NOT TARGET Threads::Threads)
        find_package(Threads REQUIRED)
    endif()
    target_link_libraries(bench_utf8 PRIVATE Threads::Threads)
endif()
bolt_apply_hardening(bench_utf8)
bolt_apply_bench_tuning(bench_utf8)

# The capture-group backtracking regex over URL / log rows (G2CHK-1487).
add_executable(bench_regex_backtrack bench_regex_backtrack.cpp)
target_link_libraries(bench_regex_backtrack PRIVATE bolt::bolt)
bolt_apply_hardening(bench_regex_backtrack)
bolt_apply_bench_tuning(bench_regex_backtrack)

# -----------------------------------------------------------------------
# K-JOIN-MM: chained hash-join multi-match + composite-key microbench.
# -----------------------------------------------------------------------
add_executable(bench_hashjoin_multi_match bench_hashjoin_multi_match.cpp)
target_link_libraries(bench_hashjoin_multi_match PRIVATE bolt::bolt)
if(NOT MSVC)
    if(NOT TARGET Threads::Threads)
        find_package(Threads REQUIRED)
    endif()
    target_link_libraries(bench_hashjoin_multi_match PRIVATE Threads::Threads)
endif()
bolt_apply_hardening(bench_hashjoin_multi_match)
bolt_apply_bench_tuning(bench_hashjoin_multi_match)

# -----------------------------------------------------------------------
# Card A2: typed all-shapes SwissTable join kernel microbench
# (int64 fast path + composite + spilled-Utf8 key).
# -----------------------------------------------------------------------
add_executable(bench_joinkernel bench_joinkernel.cpp)
target_link_libraries(bench_joinkernel PRIVATE bolt::bolt)
if(NOT MSVC)
    if(NOT TARGET Threads::Threads)
        find_package(Threads REQUIRED)
    endif()
    target_link_libraries(bench_joinkernel PRIVATE Threads::Threads)
endif()
bolt_apply_hardening(bench_joinkernel)
bolt_apply_bench_tuning(bench_joinkernel)

# -----------------------------------------------------------------------
# K-AGG-A: typed multi-key GROUP BY kernel microbench.
# -----------------------------------------------------------------------
add_executable(bench_groupby bench_groupby.cpp)
target_link_libraries(bench_groupby PRIVATE bolt::bolt)
if(NOT MSVC)
    if(NOT TARGET Threads::Threads)
        find_package(Threads REQUIRED)
    endif()
    target_link_libraries(bench_groupby PRIVATE Threads::Threads)
endif()
bolt_apply_hardening(bench_groupby)
bolt_apply_bench_tuning(bench_groupby)

# -----------------------------------------------------------------------
# INTERVAL arithmetic microbenchmark — date32 + (months, days) paths.
# -----------------------------------------------------------------------
add_executable(bench_interval bench_interval.cpp)
target_link_libraries(bench_interval PRIVATE bolt::bolt)
bolt_apply_hardening(bench_interval)
bolt_apply_bench_tuning(bench_interval)

# -----------------------------------------------------------------------
# LSD radix sort vs merge argsort microbench — pure-int64-key fast path.
# -----------------------------------------------------------------------
add_executable(bench_radixsort bench_radixsort.cpp)
target_link_libraries(bench_radixsort PRIVATE bolt::bolt)
bolt_apply_hardening(bench_radixsort)
bolt_apply_bench_tuning(bench_radixsort)

# -----------------------------------------------------------------------
# JSON parse throughput — tape / SAX / NDJSON (fionn-parity wave).
# -----------------------------------------------------------------------
add_executable(bench_json bench_json.cpp)
target_link_libraries(bench_json PRIVATE bolt::bolt)
bolt_apply_hardening(bench_json)
bolt_apply_bench_tuning(bench_json)

# -----------------------------------------------------------------------
# Indirect multi-key sort + Top-K microbench (K-SORT-A)
# Removed: bench_indirect_sort.cpp not present on this branch.
# -----------------------------------------------------------------------

# -----------------------------------------------------------------------
# Perf Wave 2: col-literal arithmetic (numeric + Decimal128), scale-aware
# d128 compare-filter, f64 mixed-compare filter + coercion helpers.
# -----------------------------------------------------------------------
add_executable(bench_decimal bench_decimal.cpp)
target_link_libraries(bench_decimal PRIVATE bolt::bolt)
if(NOT MSVC)
    if(NOT TARGET Threads::Threads)
        find_package(Threads REQUIRED)
    endif()
    target_link_libraries(bench_decimal PRIVATE Threads::Threads)
endif()
bolt_apply_hardening(bench_decimal)
bolt_apply_bench_tuning(bench_decimal)

# -----------------------------------------------------------------------
# G2FEAT-89/362: salt-in-entry SwissTable probe go/no-go microbenchmark.
# -----------------------------------------------------------------------
add_executable(bench_salt_probe bench_salt_probe.cpp)
target_link_libraries(bench_salt_probe PRIVATE bolt::bolt)
if(NOT MSVC)
    if(NOT TARGET Threads::Threads)
        find_package(Threads REQUIRED)
    endif()
    target_link_libraries(bench_salt_probe PRIVATE Threads::Threads)
endif()
bolt_apply_hardening(bench_salt_probe)
bolt_apply_bench_tuning(bench_salt_probe)

# -----------------------------------------------------------------------
# BLLM-14: int8-activation IDOT GEMV perf tripwire. Times the dispatched
# (CPUID-selected) kernel vs the scalar reference and asserts a GFLOPS-ratio
# floor when a SIMD tier is present -- the only gate that catches a silent
# SIMD->scalar regression (the equality tests can't). Registered as a ctest
# so it runs on x86 CI lanes; no-op PASS on scalar-only hardware. Both kernels
# come from the baseline/per-source-flagged bolt::compute_idot lib, so the
# benchmark TU's own compile flags don't advantage either side.
# -----------------------------------------------------------------------
if(BOLT_BUILD_COMPUTE_IDOT)
    add_executable(bench_compute_idot bench_compute_idot.cpp)
    target_link_libraries(bench_compute_idot PRIVATE bolt::bolt bolt::compute_idot)
    bolt_apply_hardening(bench_compute_idot)
    bolt_apply_bench_tuning(bench_compute_idot)
    add_test(NAME bench_compute_idot COMMAND bench_compute_idot)
    set_tests_properties(bench_compute_idot PROPERTIES RUN_SERIAL TRUE)
endif()

# -----------------------------------------------------------------------
# Snappy + parquet decode. Runs standalone with NO data file (synthesises a
# corpus and compresses it with a reference compressor in the benchmark
# itself), or against a real parquet file when given a path. Both modes verify
# correctness before reporting a time.
# -----------------------------------------------------------------------
add_executable(bench_snappy bench_snappy.cpp)
target_link_libraries(bench_snappy PRIVATE bolt::bolt)
bolt_apply_hardening(bench_snappy)
bolt_apply_bench_tuning(bench_snappy)

add_executable(bench_parquet_vs_arrow bench_parquet_vs_arrow.cpp)
target_link_libraries(bench_parquet_vs_arrow PRIVATE bolt::bolt)
bolt_apply_hardening(bench_parquet_vs_arrow)
bolt_apply_bench_tuning(bench_parquet_vs_arrow)

add_executable(bench_parquet_write bench_parquet_write.cpp)
target_link_libraries(bench_parquet_write PRIVATE bolt::bolt)
if(Threads_FOUND)
    target_link_libraries(bench_parquet_write PRIVATE Threads::Threads)
endif()
bolt_apply_hardening(bench_parquet_write)
bolt_apply_bench_tuning(bench_parquet_write)

add_executable(bench_parquet_decode bench_parquet_decode.cpp)

target_link_libraries(bench_parquet_decode PRIVATE bolt::bolt)

if(NOT MSVC)
    if(NOT TARGET Threads::Threads)
        find_package(Threads REQUIRED)
    endif()
    target_link_libraries(bench_parquet_decode PRIVATE Threads::Threads)
endif()

bolt_apply_hardening(bench_parquet_decode)
bolt_apply_bench_tuning(bench_parquet_decode)

# G2PQ-29: before/after for parquet_read_file's optional decode_pool.
add_executable(bench_parquet_read_file_par bench_parquet_read_file_par.cpp)
target_link_libraries(bench_parquet_read_file_par PRIVATE bolt::bolt)
if(NOT MSVC)
    if(NOT TARGET Threads::Threads)
        find_package(Threads REQUIRED)
    endif()
    target_link_libraries(bench_parquet_read_file_par PRIVATE Threads::Threads)
endif()
bolt_apply_hardening(bench_parquet_read_file_par)
bolt_apply_bench_tuning(bench_parquet_read_file_par)

# -----------------------------------------------------------------------
# SwissTableGrowable vs fixed SwissTable vs std::unordered_map — the
# G2CHK-85 fd-registry swap, quantified (insert / find / churn / registry).
# -----------------------------------------------------------------------
add_executable(bench_swiss_growable bench_swiss_growable.cpp)
target_link_libraries(bench_swiss_growable PRIVATE bolt::bolt)
if(NOT MSVC)
    if(NOT TARGET Threads::Threads)
        find_package(Threads REQUIRED)
    endif()
    target_link_libraries(bench_swiss_growable PRIVATE Threads::Threads)
endif()
bolt_apply_hardening(bench_swiss_growable)
bolt_apply_bench_tuning(bench_swiss_growable)

# G2ICE-141: wire-serialize hot-path benchmark (memset narrowing before/after)
add_executable(bench_wire_serialize bench_wire_serialize.cpp)
target_link_libraries(bench_wire_serialize PRIVATE bolt::bolt)
bolt_apply_hardening(bench_wire_serialize)
bolt_apply_bench_tuning(bench_wire_serialize)

# -----------------------------------------------------------------------
# FastLanes BitPacked / FrameOfRef / DeltaFOR scalar decode (MSEG B1)
# -----------------------------------------------------------------------
add_executable(bench_encodings bench_encodings.cpp)
target_link_libraries(bench_encodings PRIVATE bolt::bolt)
bolt_apply_hardening(bench_encodings)
bolt_apply_bench_tuning(bench_encodings)

# MSEG K3: RLE encode/decode/filter kernels, 1 thread, ns/value per page size.
add_executable(bench_rle_encodings bench_rle_encodings.cpp)
target_link_libraries(bench_rle_encodings PRIVATE bolt::bolt)
bolt_apply_hardening(bench_rle_encodings)
bolt_apply_bench_tuning(bench_rle_encodings)

# Shared-state versus channel-slot alignment, independently selectable.
add_executable(bench_alignment bench_alignment.cpp)
target_link_libraries(bench_alignment PRIVATE bolt::bolt)
if(NOT MSVC)
    target_link_libraries(bench_alignment PRIVATE Threads::Threads)
endif()
bolt_apply_hardening(bench_alignment)
bolt_apply_bench_tuning(bench_alignment)

# SBE bounded schema primitives versus an independent checked typed decoder.
add_executable(bench_sbe_decode bench_sbe_decode.cpp)
target_link_libraries(bench_sbe_decode PRIVATE bolt::core)
bolt_apply_hardening(bench_sbe_decode)
bolt_apply_bench_tuning(bench_sbe_decode)

# perf pass: f32/f16 SIMD GEMV perf tripwire. Times the dispatched (CPUID-
# selected) kernel vs the scalar f64 reference on real model-sized shapes and
# asserts a GFLOPS-ratio floor when a SIMD tier is present -- the only gate that
# catches a silent SIMD->scalar regression. Both kernels come from the
# per-source-flagged bolt::compute_idot lib, so the bench TU's own flags don't
# advantage either side.
if(BOLT_BUILD_COMPUTE_IDOT)
    add_executable(bench_compute_gemv bench_compute_gemv.cpp)
    target_link_libraries(bench_compute_gemv PRIVATE bolt::bolt bolt::compute_idot)
    bolt_apply_hardening(bench_compute_gemv)
    bolt_apply_bench_tuning(bench_compute_gemv)
    add_test(NAME bench_compute_gemv COMMAND bench_compute_gemv)
endif()

# BLLM-188/148: ROCm vs Vulkan vs CPU for the dominant decode GEMV. Needs the
# CPU SIMD GEMV (bolt::compute_idot) plus at least one GPU backend; each backend
# is compiled in via a BOLT_HAVE_* define and self-skips at runtime if absent.
if(BOLT_BUILD_COMPUTE_IDOT AND (BOLT_BUILD_ROCM OR BOLT_BUILD_VULKAN))
    add_executable(bench_gpu_backends bench_gpu_backends.cpp)
    target_link_libraries(bench_gpu_backends PRIVATE bolt::bolt bolt::compute_idot)
    if(BOLT_BUILD_ROCM)
        target_link_libraries(bench_gpu_backends PRIVATE bolt::rocm)
        target_compile_definitions(bench_gpu_backends PRIVATE BOLT_HAVE_ROCM)
    endif()
    if(BOLT_BUILD_VULKAN)
        target_link_libraries(bench_gpu_backends PRIVATE bolt::vulkan)
        target_compile_definitions(bench_gpu_backends PRIVATE BOLT_HAVE_VULKAN)
    endif()
    bolt_apply_hardening(bench_gpu_backends)
    bolt_apply_bench_tuning(bench_gpu_backends)
endif()

# libzstd's decoder vs bolt's own on the same libzstd frames (G2LAUNCH-269 step 0).
if(BOLT_WITH_ZSTD AND TARGET bolt::ingest)
    add_executable(bench_zstd_decoders bench_zstd_decoders.cpp)
    target_link_libraries(bench_zstd_decoders PRIVATE bolt::ingest)
    if(TARGET zstd::libzstd_shared)
        target_link_libraries(bench_zstd_decoders PRIVATE zstd::libzstd_shared)
    elseif(TARGET zstd::libzstd_static)
        target_link_libraries(bench_zstd_decoders PRIVATE zstd::libzstd_static)
    elseif(ZSTD_PC_FOUND)
        target_include_directories(bench_zstd_decoders PRIVATE ${ZSTD_PC_INCLUDE_DIRS})
        target_link_libraries(bench_zstd_decoders PRIVATE ${ZSTD_PC_LINK_LIBRARIES})
    endif()
    target_include_directories(bench_zstd_decoders PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src/ingest)
    bolt_apply_hardening(bench_zstd_decoders)
    bolt_apply_bench_tuning(bench_zstd_decoders)
endif()

# bolt::unicode (G2CHK-1358): property lookups (1350), segmentation (1359),
# normalisation (1360), case (1361), the search tokenizer (1351), the word-filter
# writer / query hash per Bloom tag (1353) and has_word / has_phrase per word rule (1352).
foreach(_bolt_ub IN ITEMS bench_unicode_props bench_unicode_segment bench_unicode_normalize
                          bench_unicode_case bench_text_tokenize bench_text_bloom
                          bench_text_word_search)
    add_executable(${_bolt_ub} ${_bolt_ub}.cpp)
    target_link_libraries(${_bolt_ub} PRIVATE bolt::kernels bolt::unicode)
    bolt_apply_hardening(${_bolt_ub})
    bolt_apply_bench_tuning(${_bolt_ub})
endforeach()

# MAXX-108: a whole track through HTDemucs on Metal, Vulkan or the CPU; needs
# the .boltw weights on its command line.
if(TARGET bolt_models)
    add_executable(bench_htdemucs_gpu bench_htdemucs_gpu.cpp)
    target_link_libraries(bench_htdemucs_gpu PRIVATE bolt::models)
    bolt_apply_hardening(bench_htdemucs_gpu)
    bolt_apply_bench_tuning(bench_htdemucs_gpu)
endif()
