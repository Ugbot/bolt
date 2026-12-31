add_executable(test_bolt_alignment test_bolt_alignment.cpp)

add_executable(test_seqlock test_seqlock.cpp)
target_link_libraries(test_seqlock PRIVATE bolt::bolt GTest::gtest_main)
bolt_apply_hardening(test_seqlock)
add_test(NAME test_seqlock COMMAND test_seqlock)
set_tests_properties(test_seqlock PROPERTIES RUN_SERIAL TRUE TIMEOUT 180)

add_executable(test_obs test_obs.cpp)
target_link_libraries(test_obs PRIVATE bolt::obs GTest::gtest_main)
bolt_apply_hardening(test_obs)
add_test(NAME test_obs COMMAND test_obs)
# Every feature off must compile: built against its own all-off config.
set(BOLT_OBS_LOG_V 0)
set(BOLT_OBS_METRICS_V 0)
set(BOLT_OBS_TRACE_V 0)
set(BOLT_OBS_PROFILE_V 0)
set(BOLT_OBS_CRASH_V 0)
set(BOLT_OBS_LOG_MIN 6)
configure_file(../include/bolt/obs/obs_config.h.in ${CMAKE_CURRENT_BINARY_DIR}/obs_off/bolt/obs/obs_config.h @ONLY)
add_library(test_obs_off OBJECT test_obs_off.cpp)
target_include_directories(test_obs_off BEFORE PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/obs_off ${CMAKE_CURRENT_SOURCE_DIR}/../include)

add_executable(test_entropy test_entropy.cpp)
target_link_libraries(test_entropy PRIVATE bolt::entropy GTest::gtest_main)
bolt_apply_hardening(test_entropy)
add_test(NAME test_entropy COMMAND test_entropy)

# Compile a private renamed OS backend to exercise partial-output failure.
if(UNIX)
    add_executable(test_entropy_failure
        test_entropy_failure.cpp ../src/crypto/random.cpp)
    target_compile_definitions(test_entropy_failure PRIVATE
        getentropy=bolt_entropy_test_backend)
    target_link_libraries(test_entropy_failure PRIVATE bolt::core GTest::gtest_main)
    bolt_apply_hardening(test_entropy_failure)
    add_test(NAME test_entropy_failure COMMAND test_entropy_failure)
endif()

# Checked native thread startup/join, without the callable constructor path.
add_executable(test_stacked_thread_checked test_stacked_thread_checked.cpp)
target_link_libraries(test_stacked_thread_checked PRIVATE bolt::core GTest::gtest_main)
bolt_apply_hardening(test_stacked_thread_checked)
add_test(NAME test_stacked_thread_checked COMMAND test_stacked_thread_checked)
set_tests_properties(test_stacked_thread_checked PROPERTIES TIMEOUT 20)
foreach(_mapped IN ITEMS ring ring_batch write)
    if(NOT _mapped STREQUAL "write" AND NOT TARGET bolt::io_file)
        continue()
    endif()
    add_executable(test_bolt_mapped_${_mapped} test_bolt_mapped_${_mapped}.cpp)
    target_link_libraries(test_bolt_mapped_${_mapped} PRIVATE bolt::bolt GTest::gtest_main)
    bolt_apply_hardening(test_bolt_mapped_${_mapped})
    add_test(NAME test_bolt_mapped_${_mapped} COMMAND test_bolt_mapped_${_mapped})
endforeach()
add_executable(test_order_sim test_order_sim.cpp)
target_link_libraries(test_order_sim PRIVATE bolt::core GTest::gtest_main)
bolt_apply_hardening(test_order_sim)
add_test(NAME test_order_sim COMMAND test_order_sim)
add_executable(test_sbe_writer test_sbe_writer.cpp)
target_link_libraries(test_sbe_writer PRIVATE bolt::core GTest::gtest_main)
bolt_apply_hardening(test_sbe_writer)
add_test(NAME test_sbe_writer COMMAND test_sbe_writer)
add_executable(test_bolt_nested_row test_bolt_nested_row.cpp)
target_link_libraries(test_bolt_nested_row PRIVATE bolt::core GTest::gtest_main)
bolt_apply_hardening(test_bolt_nested_row)
add_test(NAME test_bolt_nested_row COMMAND test_bolt_nested_row)
add_executable(test_bolt_nested_column test_bolt_nested_column.cpp)
target_link_libraries(test_bolt_nested_column PRIVATE bolt::core GTest::gtest_main)
bolt_apply_hardening(test_bolt_nested_column)
add_test(NAME test_bolt_nested_column COMMAND test_bolt_nested_column)

add_executable(test_bolt_groupby_comp test_bolt_groupby_comp.cpp)
target_link_libraries(test_bolt_groupby_comp PRIVATE bolt::core GTest::gtest_main)
bolt_apply_hardening(test_bolt_groupby_comp)
add_test(NAME test_bolt_groupby_comp COMMAND test_bolt_groupby_comp)

add_executable(test_bolt_groupby_pick_duck test_bolt_groupby_pick_duck.cpp)
target_link_libraries(test_bolt_groupby_pick_duck PRIVATE bolt::core GTest::gtest_main)
bolt_apply_hardening(test_bolt_groupby_pick_duck)
add_test(NAME test_bolt_groupby_pick_duck COMMAND test_bolt_groupby_pick_duck)
add_executable(test_bolt_groupby_bool test_bolt_groupby_bool.cpp)
target_link_libraries(test_bolt_groupby_bool PRIVATE bolt::core GTest::gtest_main)
bolt_apply_hardening(test_bolt_groupby_bool)
add_test(NAME test_bolt_groupby_bool COMMAND test_bolt_groupby_bool)
add_executable(test_bolt_groupby_row_gids test_bolt_groupby_row_gids.cpp)
target_link_libraries(test_bolt_groupby_row_gids PRIVATE bolt::core GTest::gtest_main)
bolt_apply_hardening(test_bolt_groupby_row_gids)
add_test(NAME test_bolt_groupby_row_gids COMMAND test_bolt_groupby_row_gids)
add_executable(test_bolt_groupby_uint64 test_bolt_groupby_uint64.cpp)
target_link_libraries(test_bolt_groupby_uint64 PRIVATE bolt::core GTest::gtest_main)
bolt_apply_hardening(test_bolt_groupby_uint64)
add_test(NAME test_bolt_groupby_uint64 COMMAND test_bolt_groupby_uint64)
target_link_libraries(test_bolt_alignment PRIVATE bolt::bolt GTest::gtest_main)
bolt_apply_hardening(test_bolt_alignment)
add_test(NAME test_bolt_alignment COMMAND test_bolt_alignment)

# Read-only xchannel FORMAT4 framing over caller-pinned mapped bytes.
if(TARGET bolt::io)
    add_executable(test_xchannel test_xchannel.cpp)
    target_link_libraries(test_xchannel PRIVATE bolt::core bolt::io GTest::gtest_main)
    bolt_apply_hardening(test_xchannel)
    add_test(NAME test_xchannel COMMAND test_xchannel)
    # Explicit external-fixture tool; no implicit Rust download or test execution.
    add_executable(verify_xchannel_fixture interop/verify_xchannel_fixture.cpp)
    target_link_libraries(verify_xchannel_fixture PRIVATE bolt::core bolt::io bolt::io_file)
    bolt_apply_hardening(verify_xchannel_fixture)
endif()

# IOCP's bounded association transaction is portable; actual IOCP stays Windows-only.
add_executable(test_associated_handle_registry test_associated_handle_registry.cpp)
target_link_libraries(test_associated_handle_registry
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_associated_handle_registry)
add_test(NAME test_associated_handle_registry COMMAND test_associated_handle_registry)

add_executable(test_event_handler_registry test_event_handler_registry.cpp)
target_link_libraries(test_event_handler_registry
    PRIVATE bolt::bolt GTest::gtest_main)
bolt_apply_hardening(test_event_handler_registry)
add_test(NAME test_event_handler_registry COMMAND test_event_handler_registry)

add_executable(test_bolt_primitives test_bolt_primitives.cpp)

target_link_libraries(test_bolt_primitives
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_primitives)

add_test(NAME test_bolt_primitives COMMAND test_bolt_primitives)

# ZoneMap primitive — MarbleDB Wave 10.1 consolidation.
# Byte/string hash primitive — bolt::hash_bytes (RDF term interner backbone).
# Single scalar wyhash/xxh3-style block reader finalized through swiss_mix so
# it composes with SwissTable. No SIMD divergence (predecessor join-corruption).
add_executable(test_bolt_hash_bytes test_bolt_hash_bytes.cpp)
target_link_libraries(test_bolt_hash_bytes
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_hash_bytes)
add_test(NAME test_bolt_hash_bytes COMMAND test_bolt_hash_bytes)

# ZoneMap primitive — MarbleDB Wave 10.1 consolidation.
add_executable(test_bolt_zonemap test_bolt_zonemap.cpp)
target_link_libraries(test_bolt_zonemap
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_zonemap)
add_test(NAME test_bolt_zonemap COMMAND test_bolt_zonemap)

# Vector distance kernels — L2/IP/cosine pair + vertical accumulators.
# Math leaf lifted from src/ext/pdx_kernels.cpp during the
# inherited-noodle-agent consolidation.
add_executable(test_bolt_vector_distance test_bolt_vector_distance.cpp)
target_link_libraries(test_bolt_vector_distance
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_vector_distance)
add_test(NAME test_bolt_vector_distance COMMAND test_bolt_vector_distance)

# Wave 9.4 ζ.3 — half-precision (f16) vector distance kernels.
# Cross-checks NEON FP16 / AVX2 cvtph / scalar fallback against the
# well-tested f32 path, modulo f16 quantisation error.
add_executable(test_bolt_vector_distance_f16 test_bolt_vector_distance_f16.cpp)
target_link_libraries(test_bolt_vector_distance_f16
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_vector_distance_f16)
add_test(NAME test_bolt_vector_distance_f16 COMMAND test_bolt_vector_distance_f16)

# Wave 9.4 ζ.4 — 8-bit scalar-quantised vector distance kernels.
# Cross-checks NEON DOTPROD / AVX2 / NEON baseline / scalar against
# a hand-rolled integer reference. Exact-equality assertions (no
# rounding tolerance — u8 L2² is integer arithmetic end-to-end).
add_executable(test_bolt_vector_distance_u8 test_bolt_vector_distance_u8.cpp)
target_link_libraries(test_bolt_vector_distance_u8
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_vector_distance_u8)
add_test(NAME test_bolt_vector_distance_u8 COMMAND test_bolt_vector_distance_u8)

# Rotation kernels — Householder QR + DCT-II.
add_executable(test_bolt_rotation test_bolt_rotation.cpp)
target_link_libraries(test_bolt_rotation
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_rotation)
add_test(NAME test_bolt_rotation COMMAND test_bolt_rotation)

# Column stats f32 kernel — Welford mean/var/min/max.
add_executable(test_bolt_column_stats test_bolt_column_stats.cpp)
target_link_libraries(test_bolt_column_stats
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_column_stats)
add_test(NAME test_bolt_column_stats COMMAND test_bolt_column_stats)

# Bitmap primitive — MarbleDB inherited-noodle agent consolidation.
add_executable(test_bolt_bitmap test_bolt_bitmap.cpp)
target_link_libraries(test_bolt_bitmap
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_bitmap)
add_test(NAME test_bolt_bitmap COMMAND test_bolt_bitmap)

# TopK kernel — argmin + max-heap top-k.
add_executable(test_bolt_topk test_bolt_topk.cpp)
target_link_libraries(test_bolt_topk
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_topk)
add_test(NAME test_bolt_topk COMMAND test_bolt_topk)

# Explicit-comparator permutation merge sort — the std::sort replacement on
# chukonu's ORDER BY / agg-spill / window hot paths (stable, no-alloc).
add_executable(test_bolt_msort_perm test_bolt_msort_perm.cpp)
target_link_libraries(test_bolt_msort_perm
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_msort_perm)
add_test(NAME test_bolt_msort_perm COMMAND test_bolt_msort_perm)

# HyperLogLog++ sketch — approximate COUNT(DISTINCT) / NDV estimation.
add_executable(test_bolt_hll test_bolt_hll.cpp)
target_link_libraries(test_bolt_hll
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_hll)
add_test(NAME test_bolt_hll COMMAND test_bolt_hll)

# K-means kernel — assign / update / convergence delta. Wave 19 Plan D.
add_executable(test_bolt_kmeans test_bolt_kmeans.cpp)
target_link_libraries(test_bolt_kmeans
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_kmeans)
add_test(NAME test_bolt_kmeans COMMAND test_bolt_kmeans)

# Wave 9.4 — vector column primitive + centroid kernels (row-major).
# Covers BoltType::Embedding factories, VectorStats sidecar, wire
# round-trip with fixed_size, k-means train, BOND zone ranking, σ-bound.
add_executable(test_bolt_vector_column test_bolt_vector_column.cpp)
target_link_libraries(test_bolt_vector_column
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_vector_column)
add_test(NAME test_bolt_vector_column COMMAND test_bolt_vector_column)

# Wave 9.4 ζ.5b — PDX-BOND probabilistic Chebyshev LOWER bound kernel.
# Tightens the box-LB block-skip in the canonical PDX-64 walker.
add_executable(test_bolt_vector_bond test_bolt_vector_bond.cpp)
target_link_libraries(test_bolt_vector_bond
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_vector_bond)
add_test(NAME test_bolt_vector_bond COMMAND test_bolt_vector_bond)

# Quantized distance kernels — SQ8 / RaBitQ / F16, scalar-first
# (Wave 19 plan B; AVX2 specialisations deferred).
add_executable(test_bolt_quantized_distance test_bolt_quantized_distance.cpp)
target_link_libraries(test_bolt_quantized_distance
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_quantized_distance)
add_test(NAME test_bolt_quantized_distance COMMAND test_bolt_quantized_distance)

add_executable(test_bolt_scheduler test_bolt_scheduler.cpp)

target_link_libraries(test_bolt_scheduler
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_scheduler)

add_test(NAME test_bolt_scheduler COMMAND test_bolt_scheduler)

# SPMC TaskRing exactly-once delivery (W4-L1). Kept separate from
# test_bolt_scheduler because it needs a SATURATED ring and therefore
# RUN_SERIAL — a shared-box parallel ctest can make it vacuously green.
add_executable(test_bolt_scheduler_ring_exactly_once
    test_bolt_scheduler_ring_exactly_once.cpp)

target_link_libraries(test_bolt_scheduler_ring_exactly_once
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_scheduler_ring_exactly_once)

add_test(NAME test_bolt_scheduler_ring_exactly_once
         COMMAND test_bolt_scheduler_ring_exactly_once)
set_tests_properties(test_bolt_scheduler_ring_exactly_once
                     PROPERTIES RUN_SERIAL TRUE)

# G2ICE-189: concurrent producers on one Scheduler (submit + submit_range).
add_executable(test_bolt_scheduler_multi_producer
    test_bolt_scheduler_multi_producer.cpp)

target_link_libraries(test_bolt_scheduler_multi_producer
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_scheduler_multi_producer)

add_test(NAME test_bolt_scheduler_multi_producer
         COMMAND test_bolt_scheduler_multi_producer)
set_tests_properties(test_bolt_scheduler_multi_producer
                     PROPERTIES RUN_SERIAL TRUE TIMEOUT 180)

# Deterministic simulation of the same ring (T1-L5). The complement of the
# stress pin above: exactly one participant runs at a time and the interleaving
# is drawn from a seed, so the result does NOT depend on the box or its load.
# Deliberately NOT RUN_SERIAL — that is the whole point.
add_executable(test_bolt_sched_sim test_bolt_sched_sim.cpp)

target_link_libraries(test_bolt_sched_sim
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_sched_sim)

add_test(NAME test_bolt_sched_sim COMMAND test_bolt_sched_sim)

add_executable(test_bolt_strtemp test_bolt_strtemp.cpp)

target_link_libraries(test_bolt_strtemp
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_strtemp)

add_test(NAME test_bolt_strtemp COMMAND test_bolt_strtemp)

add_executable(test_bolt_join test_bolt_join.cpp)

target_link_libraries(test_bolt_join
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_join)

add_test(NAME test_bolt_join COMMAND test_bolt_join)

add_executable(test_bolt_mergejoin test_bolt_mergejoin.cpp)

target_link_libraries(test_bolt_mergejoin
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_mergejoin)

add_test(NAME test_bolt_mergejoin COMMAND test_bolt_mergejoin)

add_executable(test_bolt_fintech_phase1 test_bolt_fintech_phase1.cpp)

target_link_libraries(test_bolt_fintech_phase1
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_fintech_phase1)

add_test(NAME test_bolt_fintech_phase1 COMMAND test_bolt_fintech_phase1)

add_executable(test_bolt_fintech_phase2 test_bolt_fintech_phase2.cpp)

target_link_libraries(test_bolt_fintech_phase2
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_fintech_phase2)

add_test(NAME test_bolt_fintech_phase2 COMMAND test_bolt_fintech_phase2)

add_executable(test_bolt_fintech_phase4a test_bolt_fintech_phase4a.cpp)

target_link_libraries(test_bolt_fintech_phase4a
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_fintech_phase4a)

add_test(NAME test_bolt_fintech_phase4a COMMAND test_bolt_fintech_phase4a)

# MAXX-5: DSP kernels (FFT, windows, biquad, SVF). Links the optional vDSP
# backend target when BOLT_DSP_WITH_VDSP=ON (Apple), which enables the
# vDSP-vs-own tests; otherwise they are compiled out.
add_executable(test_bolt_dsp test_bolt_dsp.cpp)
target_link_libraries(test_bolt_dsp
    PRIVATE
        bolt::kernels
        GTest::gtest
        GTest::gtest_main
)
if(TARGET bolt::dsp_vdsp)
    target_link_libraries(test_bolt_dsp PRIVATE bolt::dsp_vdsp)
endif()
bolt_apply_hardening(test_bolt_dsp)
add_test(NAME test_bolt_dsp COMMAND test_bolt_dsp)

# MAXX-39: time-stretch / key-lock / pitch-shift (kernels/dsp/stretch.h).
add_executable(test_bolt_dsp_stretch test_bolt_dsp_stretch.cpp)
target_link_libraries(test_bolt_dsp_stretch
    PRIVATE
        bolt::kernels
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_dsp_stretch)
add_test(NAME test_bolt_dsp_stretch COMMAND test_bolt_dsp_stretch)

# Per-sample DSP blocks (MAXX-35, MAXX-63: SVF modes, LR4), the vocal kernels (MAXX-63: pYIN,
# TD-PSOLA, cepstral envelope), fingerprinting (MAXX-81: peaks2d, pair_hash, quad_hash), and partitioned
# convolution and NMF (MAXX-65).
# Header-only, like the rest of kernels/dsp.
foreach(_dsp_test IN ITEMS test_bolt_dsp_blocks test_bolt_dsp_voice test_bolt_dsp_fingerprint
                          test_bolt_dsp_convolver)
    add_executable(${_dsp_test} ${_dsp_test}.cpp)
    target_link_libraries(${_dsp_test} PRIVATE bolt::kernels GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(${_dsp_test})
    add_test(NAME ${_dsp_test} COMMAND ${_dsp_test})
endforeach()

# MAXX-103/104/105: bolt::nn CPU kernels (GEMM, conv, norms, activations,
# softmax, attention, positional embeddings) and the STFT (kernels/dsp/stft.h).
# Every test checks against a double-precision reference computed in the test,
# so no fixtures are needed.
foreach(_nn_test IN ITEMS test_nn_gemm test_nn_conv test_nn_norm test_nn_activation
                          test_nn_attention test_bolt_stft)
    add_executable(${_nn_test} ${_nn_test}.cpp)
    target_link_libraries(${_nn_test} PRIVATE bolt::nn GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(${_nn_test})
    add_test(NAME ${_nn_test} COMMAND ${_nn_test})
endforeach()

# The kernels every machine has: on one with SME2 the tests above run that.
add_executable(test_nn_no_sme2 test_nn_gemm.cpp test_nn_conv.cpp test_nn_attention.cpp)
target_compile_definitions(test_nn_no_sme2 PRIVATE BOLT_NN_HAS_SME2=0)
target_link_libraries(test_nn_no_sme2 PRIVATE bolt::nn GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_nn_no_sme2)
add_test(NAME test_nn_no_sme2 COMMAND test_nn_no_sme2)

# NaN through exp_f32 / tanh / sigmoid / softmax. A float -> int cast of NaN
# is UB; where the compiler can trap on it without a sanitiser runtime, this
# target is built with that check so a regression aborts in every build type.
add_executable(test_nn_activation_nan test_nn_activation_nan.cpp)
target_link_libraries(test_nn_activation_nan PRIVATE bolt::nn GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_nn_activation_nan)
if(NOT MSVC)
    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_FLAGS "-fsanitize=float-cast-overflow -fsanitize-trap=float-cast-overflow")
    check_cxx_source_compiles("int main(int c, char**) { return static_cast<int>(c * 0.5f); }"
                              BOLT_HAS_FLOAT_CAST_TRAP)
    unset(CMAKE_REQUIRED_FLAGS)
    if(BOLT_HAS_FLOAT_CAST_TRAP)
        target_compile_options(test_nn_activation_nan PRIVATE
            -fsanitize=float-cast-overflow -fsanitize-trap=float-cast-overflow)
        target_link_options(test_nn_activation_nan PRIVATE
            -fsanitize=float-cast-overflow -fsanitize-trap=float-cast-overflow)
    endif()
endif()
add_test(NAME test_nn_activation_nan COMMAND test_nn_activation_nan)

add_executable(test_bolt_fintech_phase4b test_bolt_fintech_phase4b.cpp)

target_link_libraries(test_bolt_fintech_phase4b
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_fintech_phase4b)

add_test(NAME test_bolt_fintech_phase4b COMMAND test_bolt_fintech_phase4b)

add_executable(test_bolt_fintech_phase5r test_bolt_fintech_phase5r.cpp)

target_link_libraries(test_bolt_fintech_phase5r
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_fintech_phase5r)

add_test(NAME test_bolt_fintech_phase5r COMMAND test_bolt_fintech_phase5r)

add_executable(test_bolt_fintech_phase3 test_bolt_fintech_phase3.cpp)

target_link_libraries(test_bolt_fintech_phase3
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_fintech_phase3)

add_test(NAME test_bolt_fintech_phase3 COMMAND test_bolt_fintech_phase3)

add_executable(test_promql_kernels test_promql_kernels.cpp)

target_link_libraries(test_promql_kernels
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_promql_kernels)

add_test(NAME test_promql_kernels COMMAND test_promql_kernels)

add_executable(test_packed_labels test_packed_labels.cpp)
target_link_libraries(test_packed_labels PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_packed_labels)
add_test(NAME test_packed_labels COMMAND test_packed_labels)

add_executable(test_bolt_frame_kernels test_bolt_frame_kernels.cpp)

target_link_libraries(test_bolt_frame_kernels
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_frame_kernels)

add_test(NAME test_bolt_frame_kernels COMMAND test_bolt_frame_kernels)

add_executable(test_bolt_window_agg test_bolt_window_agg.cpp)
target_link_libraries(test_bolt_window_agg PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_window_agg)
add_test(NAME test_bolt_window_agg COMMAND test_bolt_window_agg)

add_executable(test_promql_time_fn test_promql_time_fn.cpp)

target_link_libraries(test_promql_time_fn
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_promql_time_fn)

add_test(NAME test_promql_time_fn COMMAND test_promql_time_fn)

add_executable(test_counter_rate test_counter_rate.cpp)

target_link_libraries(test_counter_rate
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_counter_rate)

add_test(NAME test_counter_rate COMMAND test_counter_rate)

add_executable(test_promql_native_histogram test_promql_native_histogram.cpp)

target_link_libraries(test_promql_native_histogram
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_promql_native_histogram)

add_test(NAME test_promql_native_histogram COMMAND test_promql_native_histogram)

add_executable(test_promql_nh_rate test_promql_nh_rate.cpp)

target_link_libraries(test_promql_nh_rate
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_promql_nh_rate)

add_test(NAME test_promql_nh_rate COMMAND test_promql_nh_rate)

add_executable(test_bolt_fintech_phase5e test_bolt_fintech_phase5e.cpp)

target_link_libraries(test_bolt_fintech_phase5e
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_fintech_phase5e)

add_test(NAME test_bolt_fintech_phase5e COMMAND test_bolt_fintech_phase5e)

add_executable(test_bolt_fintech_phase5w test_bolt_fintech_phase5w.cpp)

target_link_libraries(test_bolt_fintech_phase5w
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_fintech_phase5w)

add_test(NAME test_bolt_fintech_phase5w COMMAND test_bolt_fintech_phase5w)

add_executable(test_bolt_fintech_phase5s_sorted test_bolt_fintech_phase5s_sorted.cpp)

target_link_libraries(test_bolt_fintech_phase5s_sorted
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_fintech_phase5s_sorted)

add_test(NAME test_bolt_fintech_phase5s_sorted COMMAND test_bolt_fintech_phase5s_sorted)

add_executable(test_bolt_fintech_phase5s_core test_bolt_fintech_phase5s_core.cpp)

target_link_libraries(test_bolt_fintech_phase5s_core
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_fintech_phase5s_core)

add_test(NAME test_bolt_fintech_phase5s_core COMMAND test_bolt_fintech_phase5s_core)

add_executable(test_bolt_fintech_phase5s_kalman test_bolt_fintech_phase5s_kalman.cpp)

target_link_libraries(test_bolt_fintech_phase5s_kalman
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_fintech_phase5s_kalman)

add_test(NAME test_bolt_fintech_phase5s_kalman COMMAND test_bolt_fintech_phase5s_kalman)

add_executable(test_bolt_wave2 test_bolt_wave2.cpp)

target_link_libraries(test_bolt_wave2
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_wave2)

add_test(NAME test_bolt_wave2 COMMAND test_bolt_wave2)

# B1 (MSEG): FastLanes block layout for BitPacked / FrameOfRef / DeltaFOR.
add_executable(test_bolt_fastlanes test_bolt_fastlanes.cpp)
target_link_libraries(test_bolt_fastlanes
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_fastlanes)
add_test(NAME test_bolt_fastlanes COMMAND test_bolt_fastlanes)

add_executable(test_bolt_fastlanes_view test_bolt_fastlanes_view.cpp)
target_link_libraries(test_bolt_fastlanes_view
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_fastlanes_view)
add_test(NAME test_bolt_fastlanes_view COMMAND test_bolt_fastlanes_view)

# K7 (MSEG): fused copy + page stats.
add_executable(test_bolt_stats_fused test_bolt_stats_fused.cpp)
target_link_libraries(test_bolt_stats_fused
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_stats_fused)
add_test(NAME test_bolt_stats_fused COMMAND test_bolt_stats_fused)

# K3 (MSEG): ColumnFormat::RLE encode/decode + run-granular predicates.
add_executable(test_bolt_rle test_bolt_rle.cpp)
target_link_libraries(test_bolt_rle
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_rle)
add_test(NAME test_bolt_rle COMMAND test_bolt_rle)

# K4 (MSEG): constant / all-null page detection.
add_executable(test_bolt_constant_detect test_bolt_constant_detect.cpp)
target_link_libraries(test_bolt_constant_detect
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_constant_detect)
add_test(NAME test_bolt_constant_detect COMMAND test_bolt_constant_detect)

add_executable(test_bolt_wire test_bolt_wire.cpp)

target_link_libraries(test_bolt_wire
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_wire)

add_test(NAME test_bolt_wire COMMAND test_bolt_wire)

add_executable(test_bolt_wire_stream test_bolt_wire_stream.cpp)

target_link_libraries(test_bolt_wire_stream
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_wire_stream)

add_test(NAME test_bolt_wire_stream COMMAND test_bolt_wire_stream)

# B4 (MSEG): the wire serializers honour BoltColumn::validity_offset.
add_executable(test_bolt_wire_validity test_bolt_wire_validity.cpp)
target_link_libraries(test_bolt_wire_validity
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_wire_validity)
add_test(NAME test_bolt_wire_validity COMMAND test_bolt_wire_validity)

# B5 (MSEG): persisted wire bytes match bolt_wire_layout.h.
add_executable(test_bolt_wire_layout test_bolt_wire_layout.cpp)
target_link_libraries(test_bolt_wire_layout
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_wire_layout)
add_test(NAME test_bolt_wire_layout COMMAND test_bolt_wire_layout)

# B2 (MSEG): checksummed frames + multi-frame container (WAL / L0 / spill / shuffle).
add_executable(test_bolt_wire_frame test_bolt_wire_frame.cpp)
target_link_libraries(test_bolt_wire_frame
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_wire_frame)
add_test(NAME test_bolt_wire_frame COMMAND test_bolt_wire_frame)

# B3 (MSEG): wire ids for the hot column kinds and the missing types.
add_executable(test_bolt_wire_kinds test_bolt_wire_kinds.cpp)
target_link_libraries(test_bolt_wire_kinds
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_wire_kinds)
add_test(NAME test_bolt_wire_kinds COMMAND test_bolt_wire_kinds)

# G2CHK-1140: reserved address space committed on demand.
add_executable(test_bolt_vmem test_bolt_vmem.cpp)
target_link_libraries(test_bolt_vmem
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_vmem)
add_test(NAME test_bolt_vmem COMMAND test_bolt_vmem)

# Two-input sorted-merge set operations (UNION/INTERSECT/EXCEPT,
# both DISTINCT and ALL). Companion to bolt_kmerge for k = 2.
add_executable(test_bolt_setop test_bolt_setop.cpp)

target_link_libraries(test_bolt_setop
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_setop)

add_test(NAME test_bolt_setop COMMAND test_bolt_setop)

# Null-bitmap-aware filter kernels (SQL three-valued logic): cmp / cmp_scalar
# with validity bitmaps, cmp_is_null / cmp_is_not_null, dense + sparse paths,
# all-valid fast path == no-validity path.
add_executable(test_bolt_filter_null test_bolt_filter_null.cpp)

target_link_libraries(test_bolt_filter_null
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_filter_null)

add_test(NAME test_bolt_filter_null COMMAND test_bolt_filter_null)

add_executable(test_bolt_integer_filter test_bolt_integer_filter.cpp)
target_link_libraries(test_bolt_integer_filter PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_integer_filter)
add_test(NAME test_bolt_integer_filter COMMAND test_bolt_integer_filter)

# Indirect / argsort kernels — return a sorted index permutation (single
# key + lexicographic multi-key) for the triple-store index build and
# ORDER BY (sort perm, then gather columns). Stable, allocation-free.
add_executable(test_bolt_argsort test_bolt_argsort.cpp)

target_link_libraries(test_bolt_argsort
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_argsort)

add_test(NAME test_bolt_argsort COMMAND test_bolt_argsort)

# LSD radix sort — pure-int64-key fast path (direct value sort + indirect
# permutation sort). The linear-time speed upgrade promised by bolt_argsort.h
# for triple-store index build + single-int64-key ORDER BY. Scalar==SIMD
# digit-extract parity is asserted (DigitExtractParity test).
add_executable(test_bolt_radixsort test_bolt_radixsort.cpp)

target_link_libraries(test_bolt_radixsort
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_radixsort)

add_test(NAME test_bolt_radixsort COMMAND test_bolt_radixsort)

# Parallel multi-key radix argsort (G2FEAT-157) — byte-identical to stable sort.
add_executable(test_bolt_radixsort_parallel test_bolt_radixsort_parallel.cpp)

target_link_libraries(test_bolt_radixsort_parallel
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_radixsort_parallel)

add_test(NAME test_bolt_radixsort_parallel COMMAND test_bolt_radixsort_parallel)

add_executable(test_bolt_kmerge test_bolt_kmerge.cpp)

target_link_libraries(test_bolt_kmerge
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_kmerge)

add_test(NAME test_bolt_kmerge COMMAND test_bolt_kmerge)

# B10 (MSEG): k-way merge and merge join over order-preserving byte keys.
add_executable(test_bolt_kmerge_bytes test_bolt_kmerge_bytes.cpp)
target_link_libraries(test_bolt_kmerge_bytes
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_kmerge_bytes)
add_test(NAME test_bolt_kmerge_bytes COMMAND test_bolt_kmerge_bytes)

# MSEG §6.5 (G2CHK-482): canonical key_encode bytes for every key kind.
add_executable(test_bolt_key_encode test_bolt_key_encode.cpp)
target_link_libraries(test_bolt_key_encode
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_key_encode)
add_test(NAME test_bolt_key_encode COMMAND test_bolt_key_encode)

# Partitioned writes: rows routed by key values in one pass.
add_executable(test_bolt_partition_route test_bolt_partition_route.cpp)
target_link_libraries(test_bolt_partition_route
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_partition_route)
add_test(NAME test_bolt_partition_route COMMAND test_bolt_partition_route)

add_executable(test_bolt_kernels test_bolt_kernels.cpp)

target_link_libraries(test_bolt_kernels
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_kernels)

add_test(NAME test_bolt_kernels COMMAND test_bolt_kernels)

add_executable(test_bolt_simd test_bolt_simd.cpp)

target_link_libraries(test_bolt_simd
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_simd)

add_test(NAME test_bolt_simd COMMAND test_bolt_simd)

add_executable(test_bolt_topology test_bolt_topology.cpp)

target_link_libraries(test_bolt_topology
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_topology)

add_test(NAME test_bolt_topology COMMAND test_bolt_topology)

add_executable(test_bolt_parallel test_bolt_parallel.cpp)

target_link_libraries(test_bolt_parallel
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_parallel)

add_test(NAME test_bolt_parallel COMMAND test_bolt_parallel)

add_executable(test_bolt_config test_bolt_config.cpp)

target_link_libraries(test_bolt_config
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_config)

add_test(NAME test_bolt_config COMMAND test_bolt_config)

add_executable(test_bolt_arrow test_bolt_arrow.cpp)

target_link_libraries(test_bolt_arrow
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_arrow)

add_test(NAME test_bolt_arrow COMMAND test_bolt_arrow)

# The C Data Interface export contract (bolt::arrow::export_column) --
# release()-per-spec, per-export state (no thread_local aliasing), real
# Arrow-shaped buffers for Utf8/Bool/Decimal, null_count from the bitmap,
# and fail-closed on unsupported formats. No external Arrow dependency.
add_executable(test_bolt_arrow_export test_bolt_arrow_export.cpp)
target_link_libraries(test_bolt_arrow_export
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_arrow_export)
add_test(NAME test_bolt_arrow_export COMMAND test_bolt_arrow_export)

# G2ARROW-8 (Tier 4) -- property/fuzz export against REAL pyarrow. Companion
# to arrow_probe.cpp's fixed-case Tier 3 in the Gestalt2 superproject, but
# self-contained in bolt: arrow_fuzz_probe is a MODULE lib exposing
# bolt::arrow::export_column over randomized batches (type x nullability x
# length x string-length distribution, explicitly including the 0/12/13/large
# StringView inline/spill boundary); scripts/arrow_fuzz_check.py is the ORACLE
# half (validate(full=True) + independent value recomputation), following the
# exact test_bolt_iceberg_pyiceberg_oracle pattern below: python3 is PATH'd
# (not find_package'd) so the interpreter with pyarrow installed is used, and
# SKIP_RETURN_CODE 2 means a missing pyarrow reports SKIPPED, never a silent
# pass.
add_library(arrow_fuzz_probe MODULE arrow_fuzz_probe.cpp)
target_link_libraries(arrow_fuzz_probe PRIVATE bolt::bolt)
set_target_properties(arrow_fuzz_probe PROPERTIES PREFIX "lib")
set(BOLT_ORACLE_PYTHON python3)
add_test(NAME test_bolt_arrow_fuzz_pyarrow
         COMMAND ${CMAKE_COMMAND} -E env
                 ARROW_FUZZ_PROBE_LIB=$<TARGET_FILE:arrow_fuzz_probe>
                 ${BOLT_ORACLE_PYTHON}
                 ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/arrow_fuzz_check.py)
set_tests_properties(test_bolt_arrow_fuzz_pyarrow PROPERTIES SKIP_RETURN_CODE 2)

# G2ARROW-6: export -> import round-trip entirely within bolt (no external
# Arrow library on either side) -- proves bolt::arrow::export_column and
# bolt::arrow::import_column are mutually consistent, including nulls,
# empty strings, the 12/13-byte Utf8 inline/spill boundary, both bolt Utf8
# physical layouts, and the release()/copy-not-alias contract.
add_executable(test_bolt_arrow_roundtrip test_bolt_arrow_roundtrip.cpp)
target_link_libraries(test_bolt_arrow_roundtrip
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_arrow_roundtrip)
add_test(NAME test_bolt_arrow_roundtrip COMMAND test_bolt_arrow_roundtrip)

# G2ARROW-17: bolt + a real Arrow C ABI header must compile in BOTH include
# orders (two TUs, one per order, one binary). tests/arrow_abi_mimic.h is the
# spec-verbatim global-scope block every real ABI header ships.
add_executable(test_bolt_arrow_guard_order
    test_bolt_arrow_guard_order.cpp
    test_bolt_arrow_guard_order_b.cpp)
target_link_libraries(test_bolt_arrow_guard_order
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_arrow_guard_order)
add_test(NAME test_bolt_arrow_guard_order COMMAND test_bolt_arrow_guard_order)

add_executable(test_bolt_stream test_bolt_stream.cpp)

target_link_libraries(test_bolt_stream
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_stream)

add_test(NAME test_bolt_stream COMMAND test_bolt_stream)

add_executable(test_bolt_branchless test_bolt_branchless.cpp)

target_link_libraries(test_bolt_branchless
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_branchless)

add_test(NAME test_bolt_branchless COMMAND test_bolt_branchless)

add_executable(test_bolt_ebr test_bolt_ebr.cpp)

target_link_libraries(test_bolt_ebr
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)

bolt_apply_hardening(test_bolt_ebr)

add_test(NAME test_bolt_ebr COMMAND test_bolt_ebr)

if(BOLT_BUILD_PARSE)
    add_executable(test_bolt_ascii test_bolt_ascii.cpp)
    target_link_libraries(test_bolt_ascii
        PRIVATE bolt::bolt bolt::parse GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_ascii)
    add_test(NAME test_bolt_ascii COMMAND test_bolt_ascii)
endif()

if(BOLT_BUILD_INGEST)
    add_executable(test_bolt_csv test_bolt_csv.cpp)
    target_link_libraries(test_bolt_csv
        PRIVATE bolt::bolt bolt::ingest GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_csv)
    add_test(NAME test_bolt_csv COMMAND test_bolt_csv)
endif()

if(BOLT_BUILD_IO)
    add_executable(test_bolt_binsearch_crc32c test_bolt_binsearch_crc32c.cpp)
    target_link_libraries(test_bolt_binsearch_crc32c
        PRIVATE bolt::bolt bolt::io GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_binsearch_crc32c)
    add_test(NAME test_bolt_binsearch_crc32c COMMAND test_bolt_binsearch_crc32c)

    add_executable(test_bolt_aligned_writer test_bolt_aligned_writer.cpp)
    target_link_libraries(test_bolt_aligned_writer
        PRIVATE bolt::bolt bolt::io bolt::io_file GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_aligned_writer)
    add_test(NAME test_bolt_aligned_writer COMMAND test_bolt_aligned_writer)

    add_executable(test_bolt_file_io test_bolt_file_io.cpp)
    target_link_libraries(test_bolt_file_io
        PRIVATE bolt::bolt bolt::io bolt::io_file GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_file_io)
    add_test(NAME test_bolt_file_io COMMAND test_bolt_file_io)

    add_executable(test_bolt_crc64nvme test_bolt_crc64nvme.cpp)
    target_link_libraries(test_bolt_crc64nvme
        PRIVATE bolt::bolt bolt::io GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_crc64nvme)
    add_test(NAME test_bolt_crc64nvme COMMAND test_bolt_crc64nvme)
endif()

# Scan/scatter + CSR graph kernels — exclusive_scan / histogram / scatter
# (bolt_scan.h) and csr_build / csr_expand (bolt_csr.h). The array + graph
# primitives under chukonu's CSR adjacency build and 1-hop expand operators.
add_executable(test_bolt_csr test_bolt_csr.cpp)
target_link_libraries(test_bolt_csr
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_csr)
add_test(NAME test_bolt_csr COMMAND test_bolt_csr)

# G2CHK-92 — source-id bounds contract for csr_expand_bounded/_excluding/
# csr_expand, compiled with -DNDEBUG on purpose: the pre-fix `assert(s >= 0)`
# had no upper bound at all and was absent from any -DNDEBUG build. Mirrors
# test_bolt_join_bounds's shape (G2GRAPH-27).
add_executable(test_bolt_csr_bounds test_bolt_csr_bounds.cpp)
target_link_libraries(test_bolt_csr_bounds
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_csr_bounds PRIVATE NDEBUG)
bolt_apply_hardening(test_bolt_csr_bounds)
add_test(NAME test_bolt_csr_bounds COMMAND test_bolt_csr_bounds)

# G2GRAPH-178 — bound-destination probe over dst-sorted blocks, with a seeded
# differential fuzz against the linear bound walk.
add_executable(test_bolt_csr_dst_probe test_bolt_csr_dst_probe.cpp)
target_link_libraries(test_bolt_csr_dst_probe
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_csr_dst_probe)
add_test(NAME test_bolt_csr_dst_probe COMMAND test_bolt_csr_dst_probe)

# G2GRAPH-342 — leapfrog intersection keep term of csr_expand_graph, with a
# seeded differential fuzz against expand-then-membership-filter.
add_executable(test_bolt_csr_isect test_bolt_csr_isect.cpp)
target_link_libraries(test_bolt_csr_isect
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_csr_isect)
add_test(NAME test_bolt_csr_isect COMMAND test_bolt_csr_isect)

# G2GRAPH-359 (GF1) — CSR kernels against a plain edge-list model (seeded;
# BOLT_CSR_FUZZ_SEED / _ITERS / _FIRST replay).
add_executable(test_bolt_csr_fuzz test_bolt_csr_fuzz.cpp)
target_link_libraries(test_bolt_csr_fuzz
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_csr_fuzz)
add_test(NAME test_bolt_csr_fuzz COMMAND test_bolt_csr_fuzz)

# G2GRAPH-359 — materialize() of encoded Int32 columns is Int32-wide.
add_executable(test_bolt_materialize_width test_bolt_materialize_width.cpp)
target_link_libraries(test_bolt_materialize_width
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_materialize_width)
add_test(NAME test_bolt_materialize_width COMMAND test_bolt_materialize_width)

# Variable-length CSR traversal (bolt_csr_bfs.h): WALK/TRAIL/SIMPLE expansion
# and the aggregate-pushdown count twin. Expected values come from
# tests/csr_bfs_enumerate.py and (for the randomized graph) networkx.
add_executable(test_bolt_csr_bfs test_bolt_csr_bfs.cpp)
target_link_libraries(test_bolt_csr_bfs
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_csr_bfs PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_csr_bfs)
add_test(NAME test_bolt_csr_bfs COMMAND test_bolt_csr_bfs)

# Bidirectional unweighted shortest path (bolt_csr_shortest.h) — the kernel
# PhysicalShortestPathBidir has been costed for since Stage 4.
add_executable(test_bolt_csr_shortest test_bolt_csr_shortest.cpp)
target_link_libraries(test_bolt_csr_shortest
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_csr_shortest PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_csr_shortest)
add_test(NAME test_bolt_csr_shortest COMMAND test_bolt_csr_shortest)

# Compact CSR (uint32 arrays over a node window) walks identically to int64.
add_executable(test_bolt_csr_compact test_bolt_csr_compact.cpp)
target_link_libraries(test_bolt_csr_compact
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_csr_compact PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_csr_compact)
add_test(NAME test_bolt_csr_compact COMMAND test_bolt_csr_compact)

# Variable-width payload column — Layer 1.1 of the parse / JSON / doc work.
add_executable(test_bolt_var_column test_bolt_var_column.cpp)
target_link_libraries(test_bolt_var_column
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_var_column)
add_test(NAME test_bolt_var_column COMMAND test_bolt_var_column)

# VarBinary string kernels + str8 zone-map — Layer 1.2.
add_executable(test_bolt_var_kernels test_bolt_var_kernels.cpp)
target_link_libraries(test_bolt_var_kernels
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_var_kernels)
add_test(NAME test_bolt_var_kernels COMMAND test_bolt_var_kernels)

# Variant (sum-type) column primitive — Layer 1.2b.
add_executable(test_bolt_variant_column test_bolt_variant_column.cpp)
target_link_libraries(test_bolt_variant_column
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_variant_column)
add_test(NAME test_bolt_variant_column COMMAND test_bolt_variant_column)

# Skip-aware JSON parser — Layer 1.3.
if(BOLT_BUILD_PARSE)
    add_executable(test_bolt_parse_json test_bolt_parse_json.cpp)
    target_link_libraries(test_bolt_parse_json
        PRIVATE bolt::bolt bolt::parse GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_parse_json)
    add_test(NAME test_bolt_parse_json COMMAND test_bolt_parse_json)
endif()

# JSON writer: byte-faithful compact (STATION-80) + nlohmann-faithful emit
# mode (STATION-87: indent / ensure_ascii / Grisu2 shortest-float).
if(BOLT_BUILD_PARSE)
    add_executable(test_bolt_json_canonical test_bolt_json_canonical.cpp)
    target_link_libraries(test_bolt_json_canonical PRIVATE bolt::bolt bolt::parse GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_json_canonical)
    add_test(NAME test_bolt_json_canonical COMMAND test_bolt_json_canonical)
    # G2GRAPH-453 — YAML -> JSON kernel (frontmatter, configuration).
    add_executable(test_bolt_yaml test_bolt_yaml.cpp)
    target_link_libraries(test_bolt_yaml PRIVATE bolt::bolt bolt::parse GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_yaml)
    add_test(NAME test_bolt_yaml COMMAND test_bolt_yaml)
    # Differential CLI + microbenchmark (not a ctest): --json FILE | --bench CORPUS.
    # -DBOLT_BENCH_RYML=/path/rapidyaml.singlehdr.hpp adds rapidyaml to the bench.
    add_executable(bench_bolt_yaml bench_yaml/bench_bolt_yaml.cpp)
    target_include_directories(bench_bolt_yaml PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/bench_yaml)
    target_link_libraries(bench_bolt_yaml PRIVATE bolt::bolt bolt::parse)
    if(BOLT_BENCH_RYML)
        target_compile_definitions(bench_bolt_yaml PRIVATE BOLT_BENCH_RYML="${BOLT_BENCH_RYML}")
    endif()
    add_executable(test_bolt_json_writer test_bolt_json_writer.cpp)
    target_link_libraries(test_bolt_json_writer
        PRIVATE bolt::bolt bolt::parse GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_json_writer)
    add_test(NAME test_bolt_json_writer COMMAND test_bolt_json_writer)
endif()

# Sandboxed Jinja2-subset lexer for LLM chat templates — BLLM-70/71.
if(BOLT_BUILD_PARSE)
    add_executable(test_bolt_parse_jinja test_bolt_parse_jinja.cpp)
    target_link_libraries(test_bolt_parse_jinja
        PRIVATE bolt::bolt bolt::parse GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_parse_jinja)
    add_test(NAME test_bolt_parse_jinja COMMAND test_bolt_parse_jinja)
endif()

# Sandboxed Jinja2-subset expression parser/AST — BLLM-70/72.
if(BOLT_BUILD_PARSE)
    add_executable(test_bolt_parse_jinja_ast test_bolt_parse_jinja_ast.cpp)
    target_link_libraries(test_bolt_parse_jinja_ast
        PRIVATE bolt::bolt bolt::parse GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_parse_jinja_ast)
    add_test(NAME test_bolt_parse_jinja_ast COMMAND test_bolt_parse_jinja_ast)
endif()

# Sandboxed Jinja2-subset statement parser (if/for/set/macro) — BLLM-70/73.
if(BOLT_BUILD_PARSE)
    add_executable(test_bolt_parse_jinja_stmt test_bolt_parse_jinja_stmt.cpp)
    target_link_libraries(test_bolt_parse_jinja_stmt
        PRIVATE bolt::bolt bolt::parse GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_parse_jinja_stmt)
    add_test(NAME test_bolt_parse_jinja_stmt COMMAND test_bolt_parse_jinja_stmt)
endif()

# Sandboxed Jinja2-subset evaluator (Value/Scope + tree-walking render) — BLLM-70/73.
if(BOLT_BUILD_PARSE)
    add_executable(test_bolt_parse_jinja_eval test_bolt_parse_jinja_eval.cpp)
    target_link_libraries(test_bolt_parse_jinja_eval
        PRIVATE bolt::bolt bolt::parse GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_parse_jinja_eval)
    add_test(NAME test_bolt_parse_jinja_eval COMMAND test_bolt_parse_jinja_eval)
endif()

# MAXX-106: the bolt::compute device layer, parametrised over every compiled
# backend (CPU always, Metal with BOLT_BUILD_METAL, Vulkan with
# BOLT_BUILD_VULKAN) against the CPU backend. A compiled backend with no
# device on the machine skips its cases.
if(TARGET bolt_device)
    add_executable(test_compute_device test_compute_device.cpp)
    target_link_libraries(test_compute_device PRIVATE bolt::bolt bolt::device GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_compute_device)
    # MAXX-112: the host mirror of the shader's fma emulation must not be fused.
    if(NOT MSVC)
        target_compile_options(test_compute_device PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME test_compute_device COMMAND test_compute_device)
    set_tests_properties(test_compute_device PROPERTIES TIMEOUT 300)
endif()

# MAXX-102: .boltw and the PyTorch checkpoint reader. test_bolt_torch_unpickle
# also runs the fuzz target's checks on seeded mutations.
if(TARGET bolt_torch_zip)
    foreach(_bolt_wt IN ITEMS test_bolt_weights test_bolt_torch_unpickle)
        add_executable(${_bolt_wt} ${_bolt_wt}.cpp)
        target_link_libraries(${_bolt_wt} PRIVATE bolt::torch_zip GTest::gtest GTest::gtest_main)
        bolt_apply_hardening(${_bolt_wt})
        add_test(NAME ${_bolt_wt} COMMAND ${_bolt_wt})
    endforeach()
    if(TARGET bolt_device)
        target_link_libraries(test_bolt_weights PRIVATE bolt::device)
        target_compile_definitions(test_bolt_weights PRIVATE BOLT_TEST_WITH_DEVICE=1)
    endif()
    # The published htdemucs checkpoint (research-only weights, never in the
    # repo). Registered only when its path is given, so no build skips it.
    set(BOLT_HTDEMUCS_TH "" CACHE FILEPATH "Path of 955717e8-8726e21a.th for the research_weights tests")
    if(BOLT_HTDEMUCS_TH AND TARGET bolt_weights_convert)
        add_test(NAME bolt_weights_convert_htdemucs
                 COMMAND bolt_weights_convert ${BOLT_HTDEMUCS_TH} ${CMAKE_CURRENT_BINARY_DIR}/htdemucs.boltw
                         --model htdemucs --licence research_only
                         --expect-sha256 8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4)
        set_tests_properties(bolt_weights_convert_htdemucs PROPERTIES LABELS research_weights
                             FIXTURES_SETUP htdemucs_boltw
                             PASS_REGULAR_EXPRESSION "\"tensors\":533,\"config\":70,.*\"verified\":true")
    endif()
endif()

# MAXX-107: HTDemucs on small random networks against a double-precision
# reference. The published weights are research-only: their test needs both
# BOLT_ALLOW_RESEARCH_WEIGHTS and BOLT_HTDEMUCS_TH.
option(BOLT_ALLOW_RESEARCH_WEIGHTS "Register tests that run research-only model weights" OFF)
if(TARGET bolt_models)
    add_executable(test_htdemucs test_htdemucs.cpp)
    target_link_libraries(test_htdemucs PRIVATE bolt::models GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_htdemucs)
    add_test(NAME test_htdemucs COMMAND test_htdemucs)
    set_tests_properties(test_htdemucs PROPERTIES TIMEOUT 300)
    # Parity with demucs.cpp on fixtures kept outside the repository
    # (tools/htdemucs_oracle). Always built; run only where research
    # weights are allowed, as test_htdemucs_weights: anywhere else it could only
    # skip. There it skips, with the reason, without the weights or fixtures.
    set(BOLT_RESEARCH_FIXTURES_DIR "" CACHE PATH "Directory holding stems/ for the HTDemucs oracle tests")
    if(TARGET bolt_crypto)
        add_executable(test_htdemucs_oracle test_htdemucs_oracle.cpp)
        target_link_libraries(test_htdemucs_oracle PRIVATE bolt::models bolt::crypto GTest::gtest GTest::gtest_main)
        target_compile_definitions(test_htdemucs_oracle PRIVATE
            BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
            BOLT_TEST_RESEARCH_FIXTURES_DIR="${BOLT_RESEARCH_FIXTURES_DIR}"
            $<$<BOOL:${BOLT_ALLOW_RESEARCH_WEIGHTS}>:BOLT_ALLOW_RESEARCH_WEIGHTS=1>
            $<$<BOOL:${BOLT_HTDEMUCS_TH}>:BOLT_TEST_HTDEMUCS_BOLTW="${CMAKE_CURRENT_BINARY_DIR}/htdemucs.boltw">)
        bolt_apply_hardening(test_htdemucs_oracle)
        if(BOLT_ALLOW_RESEARCH_WEIGHTS)
            add_test(NAME test_htdemucs_oracle COMMAND test_htdemucs_oracle)
            set_tests_properties(test_htdemucs_oracle PROPERTIES LABELS research_weights TIMEOUT 1200
                                 SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]")
            if(BOLT_HTDEMUCS_TH AND TARGET bolt_weights_convert)
                set_tests_properties(test_htdemucs_oracle PROPERTIES FIXTURES_REQUIRED htdemucs_boltw)
            endif()
        endif()
    endif()
    if(BOLT_ALLOW_RESEARCH_WEIGHTS AND BOLT_HTDEMUCS_TH AND TARGET bolt_weights_convert)
        add_executable(test_htdemucs_weights test_htdemucs_weights.cpp)
        target_link_libraries(test_htdemucs_weights PRIVATE bolt::models)
        bolt_apply_hardening(test_htdemucs_weights)
        add_test(NAME test_htdemucs_weights COMMAND test_htdemucs_weights ${CMAKE_CURRENT_BINARY_DIR}/htdemucs.boltw)
        set_tests_properties(test_htdemucs_weights PROPERTIES LABELS research_weights
                             FIXTURES_REQUIRED htdemucs_boltw TIMEOUT 1200)
    endif()
endif()

# Vulkan device/queue/memory scaffolding — BLLM-46. Runs against whatever
# real Vulkan device this machine has; self-skips (GTEST_SKIP, not a
# failure) if bolt::vulkan::available() is false.
if(BOLT_BUILD_VULKAN)
    add_executable(test_bolt_vulkan test_bolt_vulkan.cpp)
    target_link_libraries(test_bolt_vulkan
        PRIVATE bolt::bolt bolt::vulkan GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_vulkan)
    add_test(NAME test_bolt_vulkan COMMAND test_bolt_vulkan)
endif()

# ROCm/HIP matmul+dequant kernel core — BLLM-78. Runs against whatever
# real ROCm device this machine has; self-skips (GTEST_SKIP, not a
# failure) if bolt::rocm::available() is false. Only built when a real
# hipcc was found (BOLT_BUILD_ROCM) -- not the case on this dev box.
if(BOLT_BUILD_ROCM)
    add_executable(test_bolt_rocm test_bolt_rocm.cpp)
    target_link_libraries(test_bolt_rocm
        PRIVATE bolt::bolt bolt::rocm GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_rocm)
    add_test(NAME test_bolt_rocm COMMAND test_bolt_rocm)
endif()

# CUDA/NVIDIA kernel core — BLLM-182. Mirror of test_bolt_rocm; self-skips
# (GTEST_SKIP) if bolt::cuda::available() is false. Only built when a real
# nvcc was found (BOLT_BUILD_CUDA) -- not the case on this NVIDIA-less box.
if(BOLT_BUILD_CUDA)
    add_executable(test_bolt_cuda test_bolt_cuda.cpp)
    target_link_libraries(test_bolt_cuda
        PRIVATE bolt::bolt bolt::cuda GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_cuda)
    add_test(NAME test_bolt_cuda COMMAND test_bolt_cuda)
endif()

# Atomic-bitmap primitives — soft-delete / live-mask substrate.
add_executable(test_bolt_atomic_bitmap test_bolt_atomic_bitmap.cpp)
target_link_libraries(test_bolt_atomic_bitmap
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_atomic_bitmap)
add_test(NAME test_bolt_atomic_bitmap COMMAND test_bolt_atomic_bitmap)

# JSONB sorted-keys binary container — Layer 1.4.
add_executable(test_bolt_jsonb test_bolt_jsonb.cpp)
target_link_libraries(test_bolt_jsonb
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_jsonb)
add_test(NAME test_bolt_jsonb COMMAND test_bolt_jsonb)

# Small-array sort kernels — fixed-cap insertion sorts for hot top-k drains.
add_executable(test_bolt_smallsort test_bolt_smallsort.cpp)
target_link_libraries(test_bolt_smallsort
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_smallsort)
add_test(NAME test_bolt_smallsort COMMAND test_bolt_smallsort)

# FST term dictionary — Layer 1.5 (Lucene-style minimal acyclic FST).
add_executable(test_bolt_fst test_bolt_fst.cpp)
target_link_libraries(test_bolt_fst
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_fst)
add_test(NAME test_bolt_fst COMMAND test_bolt_fst)

# PFOR-Delta scalar block kernels — Layer 2 substrate (Lemire 2015 / Lucene104).
add_executable(test_bolt_pfor test_bolt_pfor.cpp)
target_link_libraries(test_bolt_pfor
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_pfor)
add_test(NAME test_bolt_pfor COMMAND test_bolt_pfor)

# PFOR-Delta SIMD overlay — Layer 2.1b (AVX2 + SSE4.2). Bit-exact equivalence
# with the scalar path is the load-bearing correctness gate.
add_executable(test_bolt_pfor_simd test_bolt_pfor_simd.cpp)
target_link_libraries(test_bolt_pfor_simd
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_pfor_simd)
add_test(NAME test_bolt_pfor_simd COMMAND test_bolt_pfor_simd)

# Window function ranking kernels — ROW_NUMBER / RANK / DENSE_RANK / LAG /
# LEAD / FIRST_VALUE / LAST_VALUE / NTILE. Operate on already-partitioned +
# sorted input; the kernel walks the sequence and emits ranks / offsets,
# detecting partition breaks by key change. TPC-DS prerequisite.
add_executable(test_bolt_window test_bolt_window.cpp)
target_link_libraries(test_bolt_window
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_window)
add_test(NAME test_bolt_window COMMAND test_bolt_window)

# Holistic + two-input group-stats kernels — exact MEDIAN / QUANTILE
# (sort-based, reuses the integer argsort over a sortable-key transform) and
# single-pass Pearson CORRELATION / COVARIANCE moments. Back chukonu's
# PhysicalHashAggregate holistic + 2-arg aggregate path.
add_executable(test_bolt_group_stats test_bolt_group_stats.cpp)
target_link_libraries(test_bolt_group_stats
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_group_stats)
add_test(NAME test_bolt_group_stats COMMAND test_bolt_group_stats)

# Decimal128 kernel family (add/sub/mul/div, filter_{gt,lt,eq,ne,ge,le},
# sum/min/max). Backs SQL Decimal monetary columns (l_extendedprice,
# o_totalprice, p_retailprice). Branchless scalar with cross-checks
# against __int128 where available.
add_executable(test_bolt_decimal test_bolt_decimal.cpp)
target_link_libraries(test_bolt_decimal
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_decimal)
add_test(NAME test_bolt_decimal COMMAND test_bolt_decimal)

# UTF-8 native operator kernels — compare/eq/ne/hash/LIKE (compiled)/SUBSTRING/
# TRIM/UPPER/LOWER/LENGTH/POSITION/CONCAT/REPLACE.  Backs SQL VARCHAR/TEXT
# without falling back to Arrow compute (TPC-H Q14, Q16, Q19, Q20).
add_executable(test_bolt_utf8 test_bolt_utf8.cpp)
target_link_libraries(test_bolt_utf8
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_utf8)
add_test(NAME test_bolt_utf8 COMMAND test_bolt_utf8)

# UTF-8 code-point primitives + the kernels built on them (G2CHK-294).
add_executable(test_bolt_utf8_cp test_bolt_utf8_cp.cpp)
target_link_libraries(test_bolt_utf8_cp
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_utf8_cp)
add_test(NAME test_bolt_utf8_cp COMMAND test_bolt_utf8_cp)

# MD5 (RFC 1321) — backs SQL md5(s) (dbt.hash / generate_surrogate_key).
add_executable(test_bolt_md5 test_bolt_md5.cpp)
target_link_libraries(test_bolt_md5
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_md5)
add_test(NAME test_bolt_md5 COMMAND test_bolt_md5)

# SQL INTERVAL arithmetic kernels (date32 + months/days, sub_date, mul, filter).
# Tiny semantic, ubiquitous in TPC-H predicates like
# `l_shipdate <= DATE '1998-12-01' - INTERVAL '90' DAY`.
add_executable(test_bolt_interval test_bolt_interval.cpp)
target_link_libraries(test_bolt_interval
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_interval)
add_test(NAME test_bolt_interval COMMAND test_bolt_interval)

# Date32 extract kernel (year/month/day/quarter/week/dow/doy + filter wrappers).
add_executable(test_bolt_date test_bolt_date.cpp)
target_link_libraries(test_bolt_date PRIVATE bolt::bolt GTest::gtest_main)
bolt_apply_hardening(test_bolt_date PRIVATE)
add_test(NAME bolt_date COMMAND test_bolt_date)

# Embedded IANA tz rules, calendar math, Spark datetime patterns.
add_executable(test_bolt_tz test_bolt_tz.cpp)
target_link_libraries(test_bolt_tz PRIVATE bolt::bolt GTest::gtest_main)
bolt_apply_hardening(test_bolt_tz PRIVATE)
add_test(NAME bolt_tz COMMAND test_bolt_tz)

# Locale-independent double <-> text (std::to_chars / from_chars semantics
# without the availability-gated <charconv> float overloads).
add_executable(test_bolt_float_chars test_bolt_float_chars.cpp)
target_link_libraries(test_bolt_float_chars PRIVATE bolt::bolt GTest::gtest_main)
bolt_apply_hardening(test_bolt_float_chars PRIVATE)
add_test(NAME bolt_float_chars COMMAND test_bolt_float_chars)

add_executable(test_bolt_parquet_write_ts_local test_bolt_parquet_write_ts_local.cpp)
target_link_libraries(test_bolt_parquet_write_ts_local PRIVATE bolt::bolt GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_write_ts_local PRIVATE)
add_test(NAME bolt_parquet_write_ts_local COMMAND test_bolt_parquet_write_ts_local)

# Lock-free queue zoo (Wave: morsel-distribution substrate).
# Borrowed from chukonu-v1 lockfree_queue.h, stripped of Arrow / shared_ptr
# and rebuilt to Bolt's Tiger-Style header-only rules.
add_executable(test_bolt_sharded_mpsc test_bolt_sharded_mpsc.cpp)
target_link_libraries(test_bolt_sharded_mpsc
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_sharded_mpsc)
add_test(NAME test_bolt_sharded_mpsc COMMAND test_bolt_sharded_mpsc)

add_executable(test_bolt_node_pool test_bolt_node_pool.cpp)
target_link_libraries(test_bolt_node_pool
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_node_pool)
add_test(NAME test_bolt_node_pool COMMAND test_bolt_node_pool)

add_executable(test_bolt_work_stealing_deque test_bolt_work_stealing_deque.cpp)
target_link_libraries(test_bolt_work_stealing_deque
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_work_stealing_deque)
add_test(NAME test_bolt_work_stealing_deque COMMAND test_bolt_work_stealing_deque)

# COUNT(DISTINCT) / SUM(DISTINCT) per-cell tracker — K-AGG-B substrate.
add_executable(test_bolt_groupby_distinct test_bolt_groupby_distinct.cpp)
target_link_libraries(test_bolt_groupby_distinct
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_groupby_distinct)
add_test(NAME test_bolt_groupby_distinct COMMAND test_bolt_groupby_distinct)

# G2CHK-92 — out-of-bounds contract for DistinctCellArray::cell_at, compiled
# with -DNDEBUG so it exercises the assert-free configuration consumers
# ship (the out-of-range case would abort wherever the asserts are live —
# see the file header comment). Same fix shape as test_bolt_join_bounds.
add_executable(test_bolt_groupby_distinct_bounds test_bolt_groupby_distinct_bounds.cpp)
target_link_libraries(test_bolt_groupby_distinct_bounds
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_groupby_distinct_bounds PRIVATE NDEBUG)
bolt_apply_hardening(test_bolt_groupby_distinct_bounds)
add_test(NAME test_bolt_groupby_distinct_bounds COMMAND test_bolt_groupby_distinct_bounds)

# K-AGG-A typed multi-key GROUP BY kernel — correctness on small inputs.
add_executable(test_bolt_groupby_typed test_bolt_groupby_typed.cpp)
target_link_libraries(test_bolt_groupby_typed
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_groupby_typed)
add_test(NAME test_bolt_groupby_typed COMMAND test_bolt_groupby_typed)

# WI-1 value-canonical keys (numeric_key.h) + the group-by paths using them.
add_executable(test_bolt_numeric_key test_bolt_numeric_key.cpp)
target_link_libraries(test_bolt_numeric_key
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_numeric_key)
add_test(NAME test_bolt_numeric_key COMMAND test_bolt_numeric_key)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_test(NAME bolt_lint_sv_memcmp
             COMMAND ${Python3_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/lint_sv_memcmp.py)
endif()

# K-AGG-C two-pass typed GROUP BY ingest — cross-path hash/group parity.
add_executable(test_bolt_groupby_twopass test_bolt_groupby_twopass.cpp)
target_link_libraries(test_bolt_groupby_twopass
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_groupby_twopass)
add_test(NAME test_bolt_groupby_twopass COMMAND test_bolt_groupby_twopass)

# G2FEAT-13 radix route-hash kernels — THE stored-hash invariant property
# test (gb_route_hash_rows == gb_merge_hash_stored for every row) +
# radix_partition_hashes invariants + GbSharedScratch begin differential.
add_executable(test_bolt_groupby_radix_hash test_bolt_groupby_radix_hash.cpp)
target_link_libraries(test_bolt_groupby_radix_hash
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_groupby_radix_hash)
add_test(NAME test_bolt_groupby_radix_hash COMMAND test_bolt_groupby_radix_hash)

# G2GRAPH-27 — WRITE-bound contract for the join probe kernels, compiled with
# -DNDEBUG so it exercises the assert-free configuration consumers ship. Every
# emit bound here used to be an `assert`, i.e. absent from a stock Release.
add_executable(test_bolt_join_bounds test_bolt_join_bounds.cpp)
target_link_libraries(test_bolt_join_bounds
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_join_bounds PRIVATE NDEBUG)
bolt_apply_hardening(test_bolt_join_bounds)
add_test(NAME test_bolt_join_bounds COMMAND test_bolt_join_bounds)

# G2CHK-92 — capacity-overflow contract for GroupByTable::ingest_two_pass,
# compiled with -DNDEBUG so it exercises the assert-free configuration
# consumers ship. Same fix shape as test_bolt_join_bounds above.
add_executable(test_bolt_groupby_bounds test_bolt_groupby_bounds.cpp)
target_link_libraries(test_bolt_groupby_bounds
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_groupby_bounds PRIVATE NDEBUG)
bolt_apply_hardening(test_bolt_groupby_bounds)
add_test(NAME test_bolt_groupby_bounds COMMAND test_bolt_groupby_bounds)

# Typed all-shapes SwissTable join kernel (bolt/join/bolt_joinkernel.h).
add_executable(test_bolt_joinkernel test_bolt_joinkernel.cpp)
target_link_libraries(test_bolt_joinkernel
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_joinkernel)
add_test(NAME test_bolt_joinkernel COMMAND test_bolt_joinkernel)

# Perf Wave 2 kernels — col-literal arithmetic (numeric + Decimal128),
# scale-aware d128 col-col compare-filter, f64 mixed-compare filter and
# the widen/d128_to_f64 coercion helpers. Every kernel vs a scalar oracle
# (the oracle replicates chukonu filter_op.cpp dense_filter_decimal_col).
add_executable(test_bolt_decimal_kernels test_bolt_decimal_kernels.cpp)
target_link_libraries(test_bolt_decimal_kernels
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_decimal_kernels)
add_test(NAME test_bolt_decimal_kernels COMMAND test_bolt_decimal_kernels)

# W3 — parallel CSV parse parity vs the serial parser (value-identical
# output; spilled Utf8 compares by content since overflow offsets differ
# by design between the sequential and chunk-windowed writers).
add_executable(test_bolt_csv_parallel test_bolt_csv_parallel.cpp)
target_link_libraries(test_bolt_csv_parallel
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_csv_parallel)
add_test(NAME test_bolt_csv_parallel COMMAND test_bolt_csv_parallel)

# W-PQ — Parquet footer metadata reader (hand-rolled thrift compact subset)
# vs pyarrow goldens + corrupt-input fuzzing (truncations, byte flips).
add_executable(test_bolt_parquet_meta test_bolt_parquet_meta.cpp)
target_sources(test_bolt_parquet_meta PRIVATE test_bolt_parquet_meta_strict.cpp)
target_link_libraries(test_bolt_parquet_meta
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_parquet_meta PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_parquet_meta)
add_test(NAME test_bolt_parquet_meta COMMAND test_bolt_parquet_meta)

# W-PQ — snappy block decompressor vs cramjam vectors + corrupt fuzzing.
add_executable(test_bolt_snappy test_bolt_snappy.cpp)
target_link_libraries(test_bolt_snappy
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_snappy PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_snappy)
add_test(NAME test_bolt_snappy COMMAND test_bolt_snappy)

# W-PQ increment 2 — Parquet page reader: all-1000-row value verification
# against both goldens (snappy+dict and plain), row-group-granular reads,
# and corrupt-page fuzzing (truncate / flip / zero -> false, never crash).
# G2FEAT-134 — self-contained zstd decoder: byte-exact vs python-zstandard,
# a real zstd parquet file end to end, and malformed-input robustness.
add_executable(test_bolt_zstd_dec test_bolt_zstd_dec.cpp)
target_link_libraries(test_bolt_zstd_dec
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_zstd_dec PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
target_include_directories(test_bolt_zstd_dec PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src/ingest)
bolt_apply_hardening(test_bolt_zstd_dec)
add_test(NAME test_bolt_zstd_dec COMMAND test_bolt_zstd_dec)

# G2FEAT-152: bounded caller-memory incremental Zstandard, shared entropy codec.
add_executable(test_bolt_zstd_stream test_bolt_zstd_stream.cpp)
target_link_libraries(test_bolt_zstd_stream
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_zstd_stream PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_zstd_stream)
add_test(NAME test_bolt_zstd_stream COMMAND test_bolt_zstd_stream)

add_executable(test_bolt_parquet_read test_bolt_parquet_read.cpp)
target_link_libraries(test_bolt_parquet_read
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_parquet_read PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_parquet_read)
add_test(NAME test_bolt_parquet_read COMMAND test_bolt_parquet_read)

add_executable(test_bolt_parquet_source test_bolt_parquet_source.cpp)
target_link_libraries(test_bolt_parquet_source
    PRIVATE bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_parquet_source PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_parquet_source)
add_test(NAME test_bolt_parquet_source COMMAND test_bolt_parquet_source)
set_tests_properties(test_bolt_parquet_source PROPERTIES TIMEOUT 120)

# MAXX-36: the frame budget must also hold unoptimised (a debug consumer builds bolt at -O0, where
# `*p = BigStruct{}` is a stack temporary). CI builds ingest in release, so compile this file once
# at -O0 with the budget on; a frame past it fails the build.
if(NOT MSVC)
    add_library(bolt_parquet_source_o0_frames OBJECT
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/ingest/bolt_parquet_source.cpp)
    target_link_libraries(bolt_parquet_source_o0_frames PRIVATE bolt::ingest)
    bolt_apply_hardening(bolt_parquet_source_o0_frames)
    target_compile_options(bolt_parquet_source_o0_frames PRIVATE -O0)
    add_dependencies(test_bolt_parquet_source bolt_parquet_source_o0_frames)
endif()

# G2PQ-18 — legacy Hadoop-framed LZ4 (parquet CompressionCodec.LZ4 = 5)
# reader support: single- and multi-sub-block fixtures hand-built by
# scripts/make_lz4_hadoop_fixture.py (no local tool emits codec 5), plus a
# truncated-frame refusal case.
add_executable(test_bolt_parquet_lz4_hadoop test_bolt_parquet_lz4_hadoop.cpp)
target_link_libraries(test_bolt_parquet_lz4_hadoop
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_parquet_lz4_hadoop PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_parquet_lz4_hadoop)
add_test(NAME test_bolt_parquet_lz4_hadoop COMMAND test_bolt_parquet_lz4_hadoop)

# G2FEAT-23 — Parquet page index (ColumnIndex/OffsetIndex) + split-block
# bloom filter reader vs pyarrow/duckdb goldens: analytic page-bound ground
# truth, prune-property tests, XXH64 vectors, bloom membership from two
# independent writers, hostile-input fuzzing.
add_executable(test_bolt_parquet_pageindex test_bolt_parquet_pageindex.cpp)
target_link_libraries(test_bolt_parquet_pageindex
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_parquet_pageindex PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_parquet_pageindex)
add_test(NAME test_bolt_parquet_pageindex COMMAND test_bolt_parquet_pageindex)

# W-PQ-W — Parquet writer round-trip vs the reader (Int64/Utf8 plain,
# Int64/Utf8 SNAPPY, nullable Int64).
add_executable(test_bolt_parquet_write test_bolt_parquet_write.cpp)
target_link_libraries(test_bolt_parquet_write
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_write)
add_test(NAME test_bolt_parquet_write COMMAND test_bolt_parquet_write)

# G2ICE-87 — the writer must read BOTH physical Utf8 layouts (StringView +
# spill, and VarBinary offsets + packed pool: the shape every MarbleDB SST
# block carries), and must never leave a footerless file behind. Fixtures are
# re-read by scripts/parquet_varbinary_interop.py with pyarrow.
add_executable(test_bolt_parquet_write_varbinary test_bolt_parquet_write_varbinary.cpp)
target_link_libraries(test_bolt_parquet_write_varbinary
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_write_varbinary)
add_test(NAME test_bolt_parquet_write_varbinary COMMAND test_bolt_parquet_write_varbinary)

# Phase 2 — the parquet MEMORY sink. Asserts byte-EQUALITY with the file sink
# (a "does it parse" test cannot catch a sink that reorders or drops a region,
# since parquet is read through its footer offsets).
# Writer: dictionary encoding (RLE_DICTIONARY), data-page splitting, and the
# ColumnIndex/OffsetIndex page index. Asserts VALUES against an independent
# model, sweeps index bit widths and page-boundary alignments, and proves the
# comparison discriminates.
add_executable(test_bolt_parquet_write_dict test_bolt_parquet_write_dict.cpp)
target_link_libraries(test_bolt_parquet_write_dict
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_write_dict)
add_test(NAME test_bolt_parquet_write_dict COMMAND test_bolt_parquet_write_dict)

# Writer chunk-level Statistics fixture (G2PQ-21/22). The gtest only WRITES
# the fixture; scripts/parquet_stats_check.py decodes the chunk Statistics +
# column_orders with a from-spec thrift reader and holds the assertions
# (unsigned BYTE_ARRAY ordering on bytes >= 0x80, NaN never a bound, all-NaN
# omission, conservative signed zeros, deprecated min/max absent).
add_executable(test_bolt_parquet_write_stats test_bolt_parquet_write_stats.cpp)
target_link_libraries(test_bolt_parquet_write_stats
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_write_stats)
add_test(NAME test_bolt_parquet_write_stats COMMAND test_bolt_parquet_write_stats)

# G2PQ-19/B8: RowGroup.file_offset / total_compressed_size / ordinal (fields
# 5/6/7, all optional in the spec but never populated before this) -- checked
# by cross-validating against the independently-parsed per-chunk
# ColumnMetaData.total_compressed_size field, since pyarrow's Python binding
# does not expose any of these three fields at all.
add_executable(test_bolt_parquet_write_rowgroup_meta test_bolt_parquet_write_rowgroup_meta.cpp)
target_link_libraries(test_bolt_parquet_write_rowgroup_meta
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_write_rowgroup_meta)
add_test(NAME test_bolt_parquet_write_rowgroup_meta COMMAND test_bolt_parquet_write_rowgroup_meta)

# G2PQ-26: RowGroup.sorting_columns (field 4, B6). scripts/parquet_sorting_columns_check.py
# is the pyarrow-oracle sibling check over the fixtures this test writes.
add_executable(test_bolt_parquet_write_sorting_columns test_bolt_parquet_write_sorting_columns.cpp)
target_link_libraries(test_bolt_parquet_write_sorting_columns
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_write_sorting_columns)
add_test(NAME test_bolt_parquet_write_sorting_columns COMMAND test_bolt_parquet_write_sorting_columns)

# G2PQ-24: ColumnMetaData.encoding_stats (field 13). scripts/parquet_encoding_stats_check.py holds the assertions.
add_executable(test_bolt_parquet_write_encoding_stats test_bolt_parquet_write_encoding_stats.cpp)
target_link_libraries(test_bolt_parquet_write_encoding_stats
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_write_encoding_stats)
add_test(NAME test_bolt_parquet_write_encoding_stats COMMAND test_bolt_parquet_write_encoding_stats)

# G2PQ-23: FileMetaData/ColumnMetaData key_value_metadata (fields 5/8).
# scripts/parquet_kv_metadata_check.py cross-checks the file-level fixture
# via a real pyarrow.parquet.read_metadata().
add_executable(test_bolt_parquet_write_kv_metadata test_bolt_parquet_write_kv_metadata.cpp)
target_link_libraries(test_bolt_parquet_write_kv_metadata
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_write_kv_metadata)
add_test(NAME test_bolt_parquet_write_kv_metadata COMMAND test_bolt_parquet_write_kv_metadata)

# G2PQ-25: ColumnMetaData.size_statistics (field 16). scripts/parquet_size_statistics_check.py holds the assertions.
add_executable(test_bolt_parquet_write_size_statistics test_bolt_parquet_write_size_statistics.cpp)
target_link_libraries(test_bolt_parquet_write_size_statistics
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_write_size_statistics)
add_test(NAME test_bolt_parquet_write_size_statistics COMMAND test_bolt_parquet_write_size_statistics)

# Writer: BYTE_STREAM_SPLIT + the three DELTA encodings. bolt's reader already
# decoded all four; these close the asymmetry and sweep block/miniblock
# boundaries, bit widths, int64 delta wraparound and front-coding edge shapes.
add_executable(test_bolt_parquet_write_enc test_bolt_parquet_write_enc.cpp)
target_link_libraries(test_bolt_parquet_write_enc
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_write_enc)
add_test(NAME test_bolt_parquet_write_enc COMMAND test_bolt_parquet_write_enc)

# Writer: split-block bloom filters, checked against bolt's own probe. Asserts
# BOTH properties: no false negatives (correctness -- a miss drops real rows)
# and a bounded false-positive rate (usefulness -- a saturated filter parses
# fine and prunes nothing).
add_executable(test_bolt_parquet_write_bloom test_bolt_parquet_write_bloom.cpp)
target_link_libraries(test_bolt_parquet_write_bloom
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_write_bloom)
add_test(NAME test_bolt_parquet_write_bloom COMMAND test_bolt_parquet_write_bloom)
# Fixtures for scripts/parquet_pageindex_check.py, which decodes the
# ColumnIndex/OffsetIndex straight from the thrift compact protocol and
# checks every page's declared bounds BRACKET that page. pyarrow gives Python
# no way to read either struct, and DuckDB was measured NOT to consult the
# ColumnIndex (flipping every byte of the index region changes no query
# result), so a from-spec decoder is the only independent oracle available.
# Emits the fixtures scripts/parquet_bloom_check.py probes with DuckDB's
# INDEPENDENT split-block bloom implementation. A bloom filter's only
# consumer is a reader deciding what to SKIP, so a wrong one loses rows with
# no diagnostic anywhere -- and bolt's own probe cannot detect that, since a
# writer and probe sharing a misunderstanding of the salts, block index or
# hash agree perfectly. The pyarrow gate only checks such a file still READS.

# Writer: parallel column encoding. Acceptance is BYTE-IDENTITY with a serial
# write at every pool size, repeated -- not "the threaded run still parses".
add_executable(test_bolt_parquet_write_par test_bolt_parquet_write_par.cpp)
target_link_libraries(test_bolt_parquet_write_par
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_write_par)
add_test(NAME test_bolt_parquet_write_par COMMAND test_bolt_parquet_write_par)

# G2PQ-29: reader's mirror of the above -- parquet_read_file's optional
# decode_pool. Acceptance is VALUE-IDENTITY with a serial read at every pool
# size, repeated.
add_executable(test_bolt_parquet_read_par test_bolt_parquet_read_par.cpp)
target_link_libraries(test_bolt_parquet_read_par
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_read_par)
add_test(NAME test_bolt_parquet_read_par COMMAND test_bolt_parquet_read_par)

# G2PQ-36: parquet_read_file on a genuinely wide (110-column) real-shaped
# file -- the ClickBench hits.parquet class of file that exhausted
# bolt::Arena's fixed block-table cap regardless of row count or block size.
add_executable(test_bolt_parquet_wide_schema test_bolt_parquet_wide_schema.cpp)
target_link_libraries(test_bolt_parquet_wide_schema
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_wide_schema)
add_test(NAME test_bolt_parquet_wide_schema COMMAND test_bolt_parquet_wide_schema)

# Page-level skipping end to end: write a page index, decode only the pages a
# predicate can match, prove the kept rows are right AND that pages really
# were skipped. Only possible now that bolt can write a page index.
add_executable(test_bolt_parquet_page_skip test_bolt_parquet_page_skip.cpp)
target_link_libraries(test_bolt_parquet_page_skip
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_page_skip)
add_test(NAME test_bolt_parquet_page_skip COMMAND test_bolt_parquet_page_skip)

# G2PQ-31: the library-level pruned-decode API (parquet_read_col_chunk_pruned_i64)
# that promotes the hand-rolled loop above into something a real caller can use.
add_executable(test_bolt_parquet_page_prune_api test_bolt_parquet_page_prune_api.cpp)
target_link_libraries(test_bolt_parquet_page_prune_api
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_page_prune_api)
add_test(NAME test_bolt_parquet_page_prune_api COMMAND test_bolt_parquet_page_prune_api)

# Reading LIST / MAP columns (Dremel record assembly). Fixtures written by
# pyarrow; the four cases that matter are a present element, a NULL element,
# an EMPTY list and a NULL list -- the last two differ only in a validity bit.
add_executable(test_bolt_parquet_list test_bolt_parquet_list.cpp)
target_link_libraries(test_bolt_parquet_list
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_parquet_list PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_parquet_list)
add_test(NAME test_bolt_parquet_list COMMAND test_bolt_parquet_list)

# G2PQ-15: nested repetition, max_rep >= 2 (list<list<T>>, map<K,list<V>>,
# three levels of nesting). Fixtures written by pyarrow via
# scripts/make_list_nested_fixtures.py.
add_executable(test_bolt_parquet_list_nested test_bolt_parquet_list_nested.cpp)
target_link_libraries(test_bolt_parquet_list_nested
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_parquet_list_nested PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_parquet_list_nested)
add_test(NAME test_bolt_parquet_list_nested COMMAND test_bolt_parquet_list_nested)

# Legacy 2-level LIST shapes (G2PQ-14): backward-compat rules from
# LogicalTypes.md. Fixtures are hand-constructed from the spec by
# scripts/make_legacy_list_fixtures.py (pyarrow cannot write them) and
# certified by a pyarrow read-back before bolt is tested against them.
add_executable(test_bolt_parquet_list_legacy test_bolt_parquet_list_legacy.cpp)
target_link_libraries(test_bolt_parquet_list_legacy
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_parquet_list_legacy PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_parquet_list_legacy)
add_test(NAME test_bolt_parquet_list_legacy COMMAND test_bolt_parquet_list_legacy)

# G2PQ-19: PageHeader.crc verification. Fixtures hand-constructed the same
# way (scripts/make_page_crc_fixture.py -- pyarrow has no way to opt into
# writing page CRCs either).
add_executable(test_bolt_parquet_page_crc test_bolt_parquet_page_crc.cpp)
target_link_libraries(test_bolt_parquet_page_crc
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_parquet_page_crc PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_parquet_page_crc)
add_test(NAME test_bolt_parquet_page_crc COMMAND test_bolt_parquet_page_crc)
# Emits test_bolt_parquet_list_written_{er,en}.parquet for
# scripts/parquet_list_interop.py, which reads them with pyarrow. bolt's own
# reader cannot establish that bolt's LIST WRITER emits correct Dremel
# levels -- a writer/reader pair sharing a misreading agree perfectly, and a
# level bug preserves row counts and values while moving list contents.

# G2PQ-27: NESTED LIST writing (LIST<LIST<...<T>>>) -- "B7" of the parquet
# spec-conformance epic. Generalizes the single-level writer above to a
# bounded chain of nesting levels. Same blind spot: bolt's own reader refuses
# max_rep >= 2 at value assembly, so scripts/parquet_nested_list_interop.py
# (pyarrow) is the real oracle for the fixtures this emits; this executable
# also asserts the SCHEMA shape via parquet_read_meta, whose DFS walk is
# depth-generic and succeeds independent of value assembly.
add_executable(test_bolt_parquet_nested_list_write test_bolt_parquet_nested_list_write.cpp)
target_link_libraries(test_bolt_parquet_nested_list_write
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_nested_list_write)
add_test(NAME test_bolt_parquet_nested_list_write COMMAND test_bolt_parquet_nested_list_write)

# G2ICE-310: a shredded VARIANT group read back in the variant encoding.
add_executable(test_bolt_parquet_variant test_bolt_parquet_variant.cpp)
target_link_libraries(test_bolt_parquet_variant
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_variant)
add_test(NAME test_bolt_parquet_variant COMMAND test_bolt_parquet_variant)

# Nested STRUCT / LIST / MAP writer (ParquetNestedNode). The executable writes
# the fixtures and their expected values; the pyarrow/DuckDB oracle re-reads
# them independently (SKIP_RETURN_CODE 2 when pyarrow is missing).
add_executable(test_bolt_parquet_nested_write test_bolt_parquet_nested_write.cpp)
target_link_libraries(test_bolt_parquet_nested_write
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_nested_write)
add_test(NAME test_bolt_parquet_nested_write COMMAND test_bolt_parquet_nested_write)
set_tests_properties(test_bolt_parquet_nested_write PROPERTIES
    FIXTURES_SETUP bolt_parquet_nested_write_files)
add_test(NAME test_bolt_parquet_nested_write_pyarrow
         COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/parquet_nested_write_interop.py
                 ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(test_bolt_parquet_nested_write_pyarrow PROPERTIES
    SKIP_RETURN_CODE 2 FIXTURES_REQUIRED bolt_parquet_nested_write_files)

# JSON / BSON / VARIANT logical refinements. JSON is an annotation over Utf8
# STORAGE (Arrow's own model), not a new physical type -- so the key property
# is that a JSON column still reads as an ordinary string column.
add_executable(test_bolt_parquet_json test_bolt_parquet_json.cpp)
target_link_libraries(test_bolt_parquet_json
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_parquet_json PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_parquet_json)
add_test(NAME test_bolt_parquet_json COMMAND test_bolt_parquet_json)

# ENUM / UNKNOWN logical types (G2PQ-17, A5 slice of the G2PQ-8 reader-
# conformance epic). ENUM fixture is hand-built (no Python library can write
# it); UNKNOWN fixture is real pyarrow output (`pa.null()`).
add_executable(test_bolt_parquet_enum_unknown test_bolt_parquet_enum_unknown.cpp)
target_link_libraries(test_bolt_parquet_enum_unknown
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_parquet_enum_unknown PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_parquet_enum_unknown)
add_test(NAME test_bolt_parquet_enum_unknown COMMAND test_bolt_parquet_enum_unknown)

# FLBA beyond DECIMAL (G2PQ-16): UUID, FLOAT16, the deprecated
# ConvertedType.INTERVAL, and raw/unannotated fixed-width binary. Fixtures
# written by DuckDB (UUID, INTERVAL -- pyarrow cannot write either) and
# pyarrow (FLOAT16, unannotated FixedSizeBinary) via
# scripts/make_flba_logical_fixtures.py.
add_executable(test_bolt_parquet_flba_logical test_bolt_parquet_flba_logical.cpp)
target_link_libraries(test_bolt_parquet_flba_logical
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_parquet_flba_logical PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_parquet_flba_logical)
add_test(NAME test_bolt_parquet_flba_logical COMMAND test_bolt_parquet_flba_logical)

# G2CHK-975: PqMeta::nanos_lane over embedded pyarrow NANOS / INT96 fixtures.
add_executable(test_bolt_parquet_nanos test_bolt_parquet_nanos.cpp)
target_link_libraries(test_bolt_parquet_nanos
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_nanos)
add_test(NAME test_bolt_parquet_nanos COMMAND test_bolt_parquet_nanos)

# Self-contained LZ4 block codec. bolt could not OPEN an LZ4_RAW parquet file
# on a default build (bolt_lz4.h is behind find_package(lz4)), so this closes
# a read gap as well as a write one. Checked against a naive reference decoder
# transcribed from the format, plus truncation/corruption sweeps.
add_executable(test_bolt_lz4_raw test_bolt_lz4_raw.cpp)
target_link_libraries(test_bolt_lz4_raw
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_lz4_raw PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_lz4_raw)
add_test(NAME test_bolt_lz4_raw COMMAND test_bolt_lz4_raw)

# Self-contained DEFLATE compressor + GZIP writer. bolt could READ gzip
# parquet (bolt_inflate.h) and never write it. The real interop gate is
# scripts/deflate_zlib_check.py, which hands bolt's output to python zlib.
add_executable(test_bolt_deflate test_bolt_deflate.cpp)
target_link_libraries(test_bolt_deflate
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_deflate)
add_test(NAME test_bolt_deflate COMMAND test_bolt_deflate)

# G2CHK-145 — heap-backed per-thread scratch (keeps big tables out of static TLS).
add_executable(test_bolt_tls_scratch test_bolt_tls_scratch.cpp)
target_link_libraries(test_bolt_tls_scratch
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_tls_scratch)
add_test(NAME test_bolt_tls_scratch COMMAND test_bolt_tls_scratch)
# Produces the streams scripts/deflate_zlib_check.py hands to python zlib --
# the check that an INDEPENDENT inflater accepts bolt's output, which bolt's
# own inflate cannot establish.
# Produces the blocks scripts/snappy_ref_check.py hands to pyarrow's snappy.
# bolt's own decoder cannot establish that bolt's compressor is snappy --
# an encoder/decoder pair sharing a misreading agree perfectly.
# Frames for scripts/zstd_ref_check.py -> the reference libzstd.
add_executable(test_bolt_zstd_enc_dump test_bolt_zstd_enc_dump.cpp)
target_link_libraries(test_bolt_zstd_enc_dump PRIVATE bolt::bolt)
target_include_directories(test_bolt_zstd_enc_dump PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src/ingest)
bolt_apply_hardening(test_bolt_zstd_enc_dump)

add_executable(test_bolt_snappy_dump test_bolt_snappy_dump.cpp)
target_link_libraries(test_bolt_snappy_dump PRIVATE bolt::bolt)
bolt_apply_hardening(test_bolt_snappy_dump)

add_executable(test_bolt_deflate_dump test_bolt_deflate_dump.cpp)
target_link_libraries(test_bolt_deflate_dump PRIVATE bolt::bolt)
bolt_apply_hardening(test_bolt_deflate_dump)

add_executable(test_bolt_parquet_write_mem test_bolt_parquet_write_mem.cpp)
target_link_libraries(test_bolt_parquet_write_mem
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_write_mem)
add_test(NAME test_bolt_parquet_write_mem COMMAND test_bolt_parquet_write_mem)

# G2FEAT-46 — Parquet type conformance: TIMESTAMP (millis/micros/nanos),
# TIME, INT96 legacy timestamp, INT32-DECIMAL, un/signed IntType mapping +
# a Timestamp writer->reader round-trip.
add_executable(test_bolt_parquet_types test_bolt_parquet_types.cpp)
target_link_libraries(test_bolt_parquet_types
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_types)
add_test(NAME test_bolt_parquet_types COMMAND test_bolt_parquet_types)

# bolt::net::TlsSocket — OpenSSL 3.x TLS 1.3 client wrapper (G2CLUS-128).
# Live connect test against cloudflare.com:443; skips on offline workers.
add_executable(test_bolt_tls test_bolt_tls.cpp)
target_link_libraries(test_bolt_tls
    PRIVATE bolt::net GTest::gtest GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_bolt_tls PRIVATE ws2_32)
endif()
bolt_apply_hardening(test_bolt_tls)
add_test(NAME test_bolt_tls COMMAND test_bolt_tls)

# ---------------------------------------------------------------------------
# Lakehouse W1 — Avro OCF, Roaring bitmap, codecs (zstd/gzip/lz4), SigV4,
# ObjectStore + Catalog. (G2CLUS-184)
# ---------------------------------------------------------------------------
foreach(_arrow_test IN ITEMS test_bolt_arrow_owner test_bolt_arrow_import)
    add_executable(${_arrow_test} ${_arrow_test}.cpp)
    target_link_libraries(${_arrow_test}
        PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(${_arrow_test})
    add_test(NAME ${_arrow_test} COMMAND ${_arrow_test})
endforeach()

if(BOLT_BUILD_INGEST)
    add_executable(test_bolt_avro test_bolt_avro.cpp)
    target_link_libraries(test_bolt_avro
        PRIVATE bolt::bolt bolt::ingest GTest::gtest GTest::gtest_main)
    # Iceberg-manifest-shaped goldens written by the stock Apache Avro JAVA
    # writer (data/golden_avro_manifest.avro, golden_avro_array_of_record.avro).
    target_compile_definitions(test_bolt_avro PRIVATE
        BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
    bolt_apply_hardening(test_bolt_avro)
    add_test(NAME test_bolt_avro COMMAND test_bolt_avro)

    # G2ARROW-10 — Arrow IPC stream writer. Structural gates here; the
    # value gate is scripts/arrow_ipc_check.py (pyarrow oracle) over the
    # fixture this test writes next to the data dir.
    add_executable(test_bolt_arrow_ipc test_bolt_arrow_ipc.cpp)
    target_link_libraries(test_bolt_arrow_ipc
        PRIVATE bolt::bolt bolt::ingest GTest::gtest GTest::gtest_main)
    target_compile_definitions(test_bolt_arrow_ipc PRIVATE
        BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
    bolt_apply_hardening(test_bolt_arrow_ipc)
    add_test(NAME test_bolt_arrow_ipc COMMAND test_bolt_arrow_ipc)

    add_executable(test_bolt_arrow_ipc_reader test_bolt_arrow_ipc_reader.cpp)
    target_link_libraries(test_bolt_arrow_ipc_reader
        PRIVATE bolt::bolt bolt::ingest bolt::file_read GTest::gtest GTest::gtest_main)
    target_compile_definitions(test_bolt_arrow_ipc_reader PRIVATE
        BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
    bolt_apply_hardening(test_bolt_arrow_ipc_reader)
    add_test(NAME test_bolt_arrow_ipc_reader COMMAND test_bolt_arrow_ipc_reader)


    foreach(_text_test IN ITEMS test_bolt_csv_split test_bolt_json_rows test_bolt_json_shape test_bolt_json_nested test_bolt_text_values test_bolt_round_printed)
        add_executable(${_text_test} ${_text_test}.cpp)
        target_link_libraries(${_text_test} PRIVATE bolt::bolt bolt::ingest GTest::gtest GTest::gtest_main)
        bolt_apply_hardening(${_text_test})
        add_test(NAME ${_text_test} COMMAND ${_text_test})
    endforeach()

    add_executable(test_bolt_protobuf test_bolt_protobuf.cpp)
    target_link_libraries(test_bolt_protobuf
        PRIVATE bolt::bolt bolt::ingest GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_protobuf)
    add_test(NAME test_bolt_protobuf COMMAND test_bolt_protobuf)

    add_executable(test_bolt_otlp test_bolt_otlp.cpp)
    target_link_libraries(test_bolt_otlp
        PRIVATE bolt::bolt bolt::ingest GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_otlp)
    add_test(NAME test_bolt_otlp COMMAND test_bolt_otlp)

    add_executable(test_bolt_otlp_metrics test_bolt_otlp_metrics.cpp)
    target_link_libraries(test_bolt_otlp_metrics
        PRIVATE bolt::bolt bolt::ingest GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_otlp_metrics)
    add_test(NAME test_bolt_otlp_metrics COMMAND test_bolt_otlp_metrics)

    add_executable(test_bolt_roaring test_bolt_roaring.cpp)
    target_link_libraries(test_bolt_roaring
        PRIVATE bolt::bolt bolt::ingest GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_roaring)
    add_test(NAME test_bolt_roaring COMMAND test_bolt_roaring)

    add_executable(test_bolt_zstd test_bolt_zstd.cpp)
    target_link_libraries(test_bolt_zstd
        PRIVATE bolt::bolt bolt::ingest GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_zstd)
    add_test(NAME test_bolt_zstd COMMAND test_bolt_zstd)

    # Both implementations of each direction in one build, whatever BOLT_ZSTD_* selects.
    add_executable(test_bolt_zstd_backends test_bolt_zstd_backends.cpp)
    target_link_libraries(test_bolt_zstd_backends
        PRIVATE bolt::bolt bolt::ingest GTest::gtest GTest::gtest_main)
    target_include_directories(test_bolt_zstd_backends PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src/ingest)
    bolt_apply_hardening(test_bolt_zstd_backends)
    add_test(NAME test_bolt_zstd_backends COMMAND test_bolt_zstd_backends)

    add_executable(test_bolt_gzip test_bolt_gzip.cpp)
    target_link_libraries(test_bolt_gzip
        PRIVATE bolt::bolt bolt::ingest GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_gzip)
    add_test(NAME test_bolt_gzip COMMAND test_bolt_gzip)

    add_executable(test_bolt_lz4 test_bolt_lz4.cpp)
    target_link_libraries(test_bolt_lz4
        PRIVATE bolt::bolt bolt::ingest GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_lz4)
    add_test(NAME test_bolt_lz4 COMMAND test_bolt_lz4)
endif()

add_executable(test_bolt_sigv4 test_bolt_sigv4.cpp)
target_link_libraries(test_bolt_sigv4
    PRIVATE bolt::crypto GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_sigv4)
add_test(NAME test_bolt_sigv4 COMMAND test_bolt_sigv4)

add_executable(test_bolt_sha256_stream test_bolt_sha256_stream.cpp)
target_link_libraries(test_bolt_sha256_stream
    PRIVATE bolt::crypto GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_sha256_stream)
add_test(NAME test_bolt_sha256_stream COMMAND test_bolt_sha256_stream)
set_tests_properties(test_bolt_sha256_stream PROPERTIES TIMEOUT 30)

add_executable(test_bolt_parquet_write_bounded test_bolt_parquet_write_bounded.cpp)
target_link_libraries(test_bolt_parquet_write_bounded
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_write_bounded)
add_test(NAME test_bolt_parquet_write_bounded COMMAND test_bolt_parquet_write_bounded)
set_tests_properties(test_bolt_parquet_write_bounded PROPERTIES TIMEOUT 30)

add_executable(test_bolt_iceberg_write_io test_bolt_iceberg_write_io.cpp)
target_link_libraries(test_bolt_iceberg_write_io
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_write_io)
add_test(NAME test_bolt_iceberg_write_io COMMAND test_bolt_iceberg_write_io)
set_tests_properties(test_bolt_iceberg_write_io PROPERTIES TIMEOUT 90)

add_executable(test_bolt_sha1 test_bolt_sha1.cpp)
target_link_libraries(test_bolt_sha1
    PRIVATE bolt::crypto GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_sha1)
add_test(NAME test_bolt_sha1 COMMAND test_bolt_sha1)

add_executable(test_bolt_lakehouse_catalog test_bolt_lakehouse_catalog.cpp)
target_link_libraries(test_bolt_lakehouse_catalog
    PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_lakehouse_catalog)
add_test(NAME test_bolt_lakehouse_catalog COMMAND test_bolt_lakehouse_catalog)

# W7 — Azure / GCS / prefetch.
add_executable(test_bolt_lakehouse_azure_sign test_bolt_lakehouse_azure_sign.cpp)
target_link_libraries(test_bolt_lakehouse_azure_sign
    PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_lakehouse_azure_sign)
add_test(NAME test_bolt_lakehouse_azure_sign COMMAND test_bolt_lakehouse_azure_sign)

# G2ICE-181 — cloud stores against emulators (skip unless endpoint env set).
add_executable(test_bolt_lakehouse_cloud_put_if_absent
    test_bolt_lakehouse_cloud_put_if_absent.cpp)
target_link_libraries(test_bolt_lakehouse_cloud_put_if_absent
    PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_lakehouse_cloud_put_if_absent)
add_test(NAME test_bolt_lakehouse_cloud_put_if_absent
    COMMAND test_bolt_lakehouse_cloud_put_if_absent)

add_executable(test_bolt_lakehouse_gcs_jwt test_bolt_lakehouse_gcs_jwt.cpp)
target_link_libraries(test_bolt_lakehouse_gcs_jwt
    PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
# Test exercises the same OpenSSL EVP path as the lakehouse impl when TLS is on.
find_package(OpenSSL 3.0 QUIET)
if(OpenSSL_FOUND)
    target_compile_definitions(test_bolt_lakehouse_gcs_jwt PRIVATE BOLT_WITH_TLS=1)
    target_link_libraries(test_bolt_lakehouse_gcs_jwt PRIVATE OpenSSL::Crypto)
endif()
bolt_apply_hardening(test_bolt_lakehouse_gcs_jwt)
add_test(NAME test_bolt_lakehouse_gcs_jwt COMMAND test_bolt_lakehouse_gcs_jwt)

# G2ICE-190 — GCS service-account token exchange against an in-process fake.
add_executable(test_bolt_lakehouse_gcs_oauth test_bolt_lakehouse_gcs_oauth.cpp)
target_link_libraries(test_bolt_lakehouse_gcs_oauth
    PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
if(OpenSSL_FOUND)
    target_compile_definitions(test_bolt_lakehouse_gcs_oauth PRIVATE BOLT_WITH_TLS=1)
    target_link_libraries(test_bolt_lakehouse_gcs_oauth PRIVATE OpenSSL::Crypto)
endif()
bolt_apply_hardening(test_bolt_lakehouse_gcs_oauth)
add_test(NAME test_bolt_lakehouse_gcs_oauth COMMAND test_bolt_lakehouse_gcs_oauth)

add_executable(test_bolt_lakehouse_prefetch test_bolt_lakehouse_prefetch.cpp)
target_link_libraries(test_bolt_lakehouse_prefetch
    PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_lakehouse_prefetch)
add_test(NAME test_bolt_lakehouse_prefetch COMMAND test_bolt_lakehouse_prefetch)

# W8 — scan optimisations (selection vectors, column prune, predicate
# pushdown, DV inline filter, partition prune, SIMD dispatch, parallel
# pool lifecycle).
add_executable(test_bolt_lakehouse_scan_optim test_bolt_lakehouse_scan_optim.cpp)
target_link_libraries(test_bolt_lakehouse_scan_optim
    PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_lakehouse_scan_optim)
add_test(NAME test_bolt_lakehouse_scan_optim COMMAND test_bolt_lakehouse_scan_optim)
add_executable(test_bolt_lakehouse_catalog_iceberg_rest
    test_bolt_lakehouse_catalog_iceberg_rest.cpp)
target_link_libraries(test_bolt_lakehouse_catalog_iceberg_rest
    PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_lakehouse_catalog_iceberg_rest)
add_test(NAME test_bolt_lakehouse_catalog_iceberg_rest
         COMMAND test_bolt_lakehouse_catalog_iceberg_rest)

add_executable(test_bolt_lakehouse_catalog_unity
    test_bolt_lakehouse_catalog_unity.cpp)
target_link_libraries(test_bolt_lakehouse_catalog_unity
    PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_lakehouse_catalog_unity)
add_test(NAME test_bolt_lakehouse_catalog_unity
         COMMAND test_bolt_lakehouse_catalog_unity)

add_executable(test_bolt_lakehouse_catalog_hive_thrift
    test_bolt_lakehouse_catalog_hive_thrift.cpp)
target_link_libraries(test_bolt_lakehouse_catalog_hive_thrift
    PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_lakehouse_catalog_hive_thrift)
add_test(NAME test_bolt_lakehouse_catalog_hive_thrift
         COMMAND test_bolt_lakehouse_catalog_hive_thrift)

add_executable(test_bolt_lakehouse_catalog_glue_sign
    test_bolt_lakehouse_catalog_glue_sign.cpp)
target_link_libraries(test_bolt_lakehouse_catalog_glue_sign
    PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_lakehouse_catalog_glue_sign)
add_test(NAME test_bolt_lakehouse_catalog_glue_sign
         COMMAND test_bolt_lakehouse_catalog_glue_sign)

# G2CLUS-178 — extended Glue surface (partitions / schema registry / LF grants).
add_executable(test_bolt_lakehouse_catalog_glue_ext
    test_bolt_lakehouse_catalog_glue_ext.cpp)
target_link_libraries(test_bolt_lakehouse_catalog_glue_ext
    PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_lakehouse_catalog_glue_ext)
add_test(NAME test_bolt_lakehouse_catalog_glue_ext
         COMMAND test_bolt_lakehouse_catalog_glue_ext)

# G2CLUS-180 — Polaris (Iceberg REST reuse + management API).
add_executable(test_bolt_lakehouse_catalog_polaris
    test_bolt_lakehouse_catalog_polaris.cpp)
target_link_libraries(test_bolt_lakehouse_catalog_polaris
    PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_lakehouse_catalog_polaris)
add_test(NAME test_bolt_lakehouse_catalog_polaris
         COMMAND test_bolt_lakehouse_catalog_polaris)

# G2CLUS-181 — Nessie (Iceberg REST reuse + native v2 tree API).
add_executable(test_bolt_lakehouse_catalog_nessie
    test_bolt_lakehouse_catalog_nessie.cpp)
target_link_libraries(test_bolt_lakehouse_catalog_nessie
    PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_lakehouse_catalog_nessie)
add_test(NAME test_bolt_lakehouse_catalog_nessie
         COMMAND test_bolt_lakehouse_catalog_nessie)

# G2CLUS-182 — Gravitino (metalake/catalog/schema/table CRUD).
add_executable(test_bolt_lakehouse_catalog_gravitino
    test_bolt_lakehouse_catalog_gravitino.cpp)
target_link_libraries(test_bolt_lakehouse_catalog_gravitino
    PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_lakehouse_catalog_gravitino)
add_test(NAME test_bolt_lakehouse_catalog_gravitino
         COMMAND test_bolt_lakehouse_catalog_gravitino)

# W4 — Iceberg read path.
add_executable(test_bolt_lakehouse_iceberg_read test_bolt_lakehouse_iceberg_read.cpp)
target_link_libraries(test_bolt_lakehouse_iceberg_read
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_lakehouse_iceberg_read)
add_test(NAME test_bolt_lakehouse_iceberg_read COMMAND test_bolt_lakehouse_iceberg_read)

# G2FEAT-76 — read a REAL Iceberg table's Avro manifests (pyiceberg-written
# fixtures, deflate-coded). Distinct from the JSON-manifest tests above.
add_executable(test_bolt_iceberg_real_avro test_bolt_iceberg_real_avro.cpp)
target_link_libraries(test_bolt_iceberg_real_avro
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_iceberg_real_avro PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_iceberg_real_avro)
add_test(NAME test_bolt_iceberg_real_avro COMMAND test_bolt_iceberg_real_avro)

# Phase 1 — the Avro manifest WRITE path, checked against bolt's own
# pyiceberg-verified reader (see the test's header for why that is a real
# oracle rather than a self-consistency check).
add_executable(test_bolt_iceberg_manifest_write test_bolt_iceberg_manifest_write.cpp)
target_link_libraries(test_bolt_iceberg_manifest_write
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_manifest_write)
add_test(NAME test_bolt_iceberg_manifest_write COMMAND test_bolt_iceberg_manifest_write)

# G2ICE-43: Iceberg data-file stats folded from a parquet footer.
add_executable(test_bolt_iceberg_parquet_stats test_bolt_iceberg_parquet_stats.cpp)
target_link_libraries(test_bolt_iceberg_parquet_stats
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_parquet_stats)
add_test(NAME test_bolt_iceberg_parquet_stats COMMAND test_bolt_iceberg_parquet_stats)

# G2ICE-296 — Iceberg data-file metrics (column sizes, value / null / NaN counts, truncated bounds, split offsets) from a
# parquet file, checked against the bytes Iceberg-Java writes; G2ICE-323 v2 referenced_data_file.
add_executable(test_bolt_iceberg_metrics test_bolt_iceberg_metrics.cpp)
target_link_libraries(test_bolt_iceberg_metrics
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_metrics)
add_test(NAME test_bolt_iceberg_metrics COMMAND test_bolt_iceberg_metrics)

# G2ICE-135 — end-to-end: a real BoltBatch WITH nulls through append_commit_ex
# (the exact TieringManager::upload_iceberg call), manifest bytes read back
# OFF DISK and decoded by the pyiceberg-verified reader above. Proves
# compute_file_stats (iceberg_writer.cpp) computes from the real data being
# written, not from an estimate or an upstream producer's claim.
add_executable(test_bolt_iceberg_column_stats_e2e
    test_bolt_iceberg_column_stats_e2e.cpp)
target_link_libraries(test_bolt_iceberg_column_stats_e2e
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_column_stats_e2e)
add_test(NAME test_bolt_iceberg_column_stats_e2e
         COMMAND test_bolt_iceberg_column_stats_e2e)

# G2ICE-50 — is bolt's metadata.json a table OTHER implementations will open?
# Writes a real table for scripts/iceberg_metadata_interop.py (pyiceberg +
# DuckDB) and asserts the spec's required-property set on the emitted bytes.
add_executable(test_bolt_iceberg_metadata_interop
    test_bolt_iceberg_metadata_interop.cpp)
target_link_libraries(test_bolt_iceberg_metadata_interop
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_metadata_interop)
add_test(NAME test_bolt_iceberg_metadata_interop
         COMMAND test_bolt_iceberg_metadata_interop)

add_executable(test_bolt_iceberg_nested_schema test_bolt_iceberg_nested_schema.cpp)
target_link_libraries(test_bolt_iceberg_nested_schema PRIVATE bolt::lakehouse bolt::ingest GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_nested_schema)
add_test(NAME test_bolt_iceberg_nested_schema COMMAND test_bolt_iceberg_nested_schema --gtest_filter=-IcebergNestedSchema.ExternalOracle)

# G2ICE-6 — metadata.json snapshot-log + metadata-log: emitted, reopened,
# bounded, pruned on expiry, withdrawn on a lost commit.
add_executable(test_bolt_iceberg_history_logs test_bolt_iceberg_history_logs.cpp)
target_link_libraries(test_bolt_iceberg_history_logs
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_history_logs)
add_test(NAME test_bolt_iceberg_history_logs COMMAND test_bolt_iceberg_history_logs)

# G2FEAT-125 — SCAN a real Iceberg table end to end (metadata -> manifests ->
# Parquet -> rows) over the complete pyiceberg warehouse in
# data/golden_iceberg_table. The test above only decodes manifests.
add_executable(test_bolt_iceberg_real_scan test_bolt_iceberg_real_scan.cpp)
target_link_libraries(test_bolt_iceberg_real_scan
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_iceberg_real_scan PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_iceberg_real_scan)
add_test(NAME test_bolt_iceberg_real_scan COMMAND test_bolt_iceberg_real_scan)

add_executable(test_bolt_iceberg_paths test_bolt_iceberg_paths.cpp)
target_link_libraries(test_bolt_iceberg_paths
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_iceberg_paths PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_iceberg_paths)
add_test(NAME test_bolt_iceberg_paths COMMAND test_bolt_iceberg_paths)

add_executable(test_bolt_iceberg_ranged_scan test_bolt_iceberg_ranged_scan.cpp)
target_link_libraries(test_bolt_iceberg_ranged_scan
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_iceberg_ranged_scan PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_iceberg_ranged_scan)
add_test(NAME test_bolt_iceberg_ranged_scan COMMAND test_bolt_iceberg_ranged_scan --gtest_filter=-IcebergRangedScan.ExternalNestedOracle)
set_tests_properties(test_bolt_iceberg_ranged_scan PROPERTIES TIMEOUT 120)

add_executable(test_bolt_iceberg_metadata_io test_bolt_iceberg_metadata_io.cpp)
target_link_libraries(test_bolt_iceberg_metadata_io
    PRIVATE bolt::lakehouse bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_metadata_io)
add_test(NAME test_bolt_iceberg_metadata_io COMMAND test_bolt_iceberg_metadata_io)

add_executable(test_bolt_object_store_s3_uri test_bolt_object_store_s3_uri.cpp)
target_link_libraries(test_bolt_object_store_s3_uri PRIVATE bolt_lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_object_store_s3_uri)
add_test(NAME test_bolt_object_store_s3_uri COMMAND test_bolt_object_store_s3_uri)

add_executable(test_bolt_object_store_pinned test_bolt_object_store_pinned.cpp)
target_link_libraries(test_bolt_object_store_pinned PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_object_store_pinned)
add_test(NAME test_bolt_object_store_pinned COMMAND test_bolt_object_store_pinned)
set_tests_properties(test_bolt_object_store_pinned PROPERTIES TIMEOUT 120)
add_executable(test_bolt_iceberg_pinned_read test_bolt_iceberg_pinned_read.cpp)
target_link_libraries(test_bolt_iceberg_pinned_read PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_pinned_read)
add_test(NAME test_bolt_iceberg_pinned_read COMMAND test_bolt_iceberg_pinned_read)
set_tests_properties(test_bolt_iceberg_pinned_read PROPERTIES TIMEOUT 120)
add_executable(test_bolt_iceberg_object_graph test_bolt_iceberg_object_graph.cpp)
target_link_libraries(test_bolt_iceberg_object_graph PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_iceberg_object_graph PRIVATE BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_iceberg_object_graph)
add_test(NAME test_bolt_iceberg_object_graph COMMAND test_bolt_iceberg_object_graph)
set_tests_properties(test_bolt_iceberg_object_graph PROPERTIES TIMEOUT 180)
set_tests_properties(test_bolt_iceberg_metadata_io PROPERTIES TIMEOUT 60)

# G2ICE-234 — manifest-list partition-summary pruning + the Avro union
# logical-type branch, over a pyiceberg-written day-partitioned table.
add_executable(test_bolt_iceberg_manifest_pruning test_bolt_iceberg_manifest_pruning.cpp)
target_link_libraries(test_bolt_iceberg_manifest_pruning
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_iceberg_manifest_pruning PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_iceberg_manifest_pruning)
add_test(NAME test_bolt_iceberg_manifest_pruning COMMAND test_bolt_iceberg_manifest_pruning)

# W5 — Iceberg write path.
add_executable(test_bolt_lakehouse_iceberg_write test_bolt_lakehouse_iceberg_write.cpp)
target_link_libraries(test_bolt_lakehouse_iceberg_write
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_lakehouse_iceberg_write)
add_test(NAME test_bolt_lakehouse_iceberg_write COMMAND test_bolt_lakehouse_iceberg_write)

add_executable(test_bolt_iceberg_uncertain_commit test_bolt_iceberg_uncertain_commit.cpp)
target_link_libraries(test_bolt_iceberg_uncertain_commit
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_uncertain_commit)
add_test(NAME test_bolt_iceberg_uncertain_commit COMMAND test_bolt_iceberg_uncertain_commit)
set_tests_properties(test_bolt_iceberg_uncertain_commit PROPERTIES TIMEOUT 30)

# G2ICE-245: current-metadata discovery lists once in constant memory; a version hint stays advisory.
add_executable(test_bolt_iceberg_open_listing test_bolt_iceberg_open_listing.cpp)
target_link_libraries(test_bolt_iceberg_open_listing
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_open_listing)
add_test(NAME test_bolt_iceberg_open_listing COMMAND test_bolt_iceberg_open_listing)
set_tests_properties(test_bolt_iceberg_open_listing PROPERTIES TIMEOUT 180)

# G2ICE-84 — write a table for pyiceberg to read. This executable only WRITES
# the fixture (and checks what it honestly can in-process); the value-level
# verdict is scripts/iceberg_pyiceberg_interop.py, because bolt's own reader
# rebases every recorded path and so cannot see a wrong one.
add_executable(test_bolt_iceberg_pyiceberg_interop
    test_bolt_iceberg_pyiceberg_interop.cpp)
target_link_libraries(test_bolt_iceberg_pyiceberg_interop
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_pyiceberg_interop)
add_test(NAME test_bolt_iceberg_pyiceberg_interop
         COMMAND test_bolt_iceberg_pyiceberg_interop)

# G2ICE-82 — the ORACLE half, registered so it actually runs. The C++ half only
# writes the fixture; the verdict that the positionally-deleted row is absent
# can only come from a reader that is not bolt. Exit 2 (pyiceberg not
# installed) is reported as SKIPPED rather than passed, so a missing oracle can
# never be mistaken for a green one.
# Deliberately PATH's python3 rather than find_package(Python3): the oracle
# needs the interpreter that has pyiceberg installed, and CMake's search
# routinely picks a different one, which would report SKIP forever.
set(BOLT_ORACLE_PYTHON python3)
add_test(NAME test_bolt_iceberg_pyiceberg_oracle
         COMMAND ${CMAKE_COMMAND} -E env
                 BOLT_ICEBERG_INTEROP_DIR=${CMAKE_CURRENT_BINARY_DIR}/pyice_fixture
                 ${BOLT_ORACLE_PYTHON}
                 ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/iceberg_pyiceberg_interop.py
                 ${CMAKE_CURRENT_BINARY_DIR}/pyice_fixture)
set_tests_properties(test_bolt_iceberg_pyiceberg_oracle PROPERTIES
    SKIP_RETURN_CODE 2
    FIXTURES_REQUIRED pyiceberg_fixture)
set_tests_properties(test_bolt_iceberg_pyiceberg_interop PROPERTIES
    FIXTURES_SETUP pyiceberg_fixture
    ENVIRONMENT BOLT_ICEBERG_INTEROP_DIR=${CMAKE_CURRENT_BINARY_DIR}/pyice_fixture)

# G2ICE-82 — the IN-PROCESS half of the delete-resurrection fix: bolt's own
# iceberg_scan.cpp now loads + applies the positional delete file
# table_delete_positions writes, rather than declining the whole scan
# (TODO(W5-delete-load)). Independent of the pyiceberg oracle above (which
# proves the file is spec-conformant, not that bolt's own reader honours it).
add_executable(test_bolt_iceberg_position_delete_read
    test_bolt_iceberg_position_delete_read.cpp)
target_link_libraries(test_bolt_iceberg_position_delete_read
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_position_delete_read)
add_test(NAME test_bolt_iceberg_position_delete_read
         COMMAND test_bolt_iceberg_position_delete_read)

# G2ICE-280 — table_delete(pred) / table_overwrite / table_compact: values, manifest state and summary counters
# in-process; the external verdict (pyiceberg StaticTable + DuckDB iceberg_scan, against a model the script computes
# itself, with negative controls) is scripts/iceberg_dml_interop.py, which runs this executable's fixture writer.
add_executable(test_bolt_iceberg_dml test_bolt_iceberg_dml.cpp)
target_link_libraries(test_bolt_iceberg_dml
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_dml)
add_test(NAME test_bolt_iceberg_dml COMMAND test_bolt_iceberg_dml)
set_tests_properties(test_bolt_iceberg_dml PROPERTIES TIMEOUT 120)
find_program(BOLT_UV uv)
if(BOLT_UV)
    set(BOLT_DML_ORACLE_CMD ${BOLT_UV} run --no-project --python 3.12 --with pyiceberg[pyiceberg-core]
        --with pyarrow --with duckdb==1.4.* python)
else()
    set(BOLT_DML_ORACLE_CMD python3)
endif()
add_test(NAME test_bolt_iceberg_dml_oracle
         COMMAND ${BOLT_DML_ORACLE_CMD} ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/iceberg_dml_interop.py
                 $<TARGET_FILE:test_bolt_iceberg_dml> ${CMAKE_CURRENT_BINARY_DIR}/iceberg_dml_fixture)
set_tests_properties(test_bolt_iceberg_dml_oracle PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)

# G2ICE-283 — equality-delete files (predicate, by key, scoped and global) and position deletes with the `row` column;
# the external verdict (DuckDB, pyiceberg, pyarrow) is scripts/iceberg_delete_writers_interop.py.
add_executable(test_bolt_iceberg_delete_writers test_bolt_iceberg_delete_writers.cpp)
target_link_libraries(test_bolt_iceberg_delete_writers
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_delete_writers)
add_test(NAME test_bolt_iceberg_delete_writers COMMAND test_bolt_iceberg_delete_writers)
set_tests_properties(test_bolt_iceberg_delete_writers PROPERTIES TIMEOUT 300)
# DuckDB 2.0: 1.4.5 fails with INTERNAL Error "Comparison on NULL values" on an equality delete whose partition value is null.
if(BOLT_UV)
    set(BOLT_DELETE_ORACLE_CMD ${BOLT_UV} run --no-project --python 3.12 --with pyiceberg[pyiceberg-core]
        --with pyarrow --with duckdb==2.0.* python)
else()
    set(BOLT_DELETE_ORACLE_CMD python3)
endif()
add_test(NAME test_bolt_iceberg_delete_writers_oracle
         COMMAND ${BOLT_DELETE_ORACLE_CMD} ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/iceberg_delete_writers_interop.py
                 $<TARGET_FILE:test_bolt_iceberg_delete_writers> ${CMAKE_CURRENT_BINARY_DIR}/iceberg_delete_writers_fixture)
set_tests_properties(test_bolt_iceberg_delete_writers_oracle PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

# G2ICE-292 — partition transform value kernels against the spec's Appendix B hash vectors and truncate examples.
add_executable(test_bolt_iceberg_transforms test_bolt_iceberg_transforms.cpp)
target_link_libraries(test_bolt_iceberg_transforms PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_transforms)
add_test(NAME test_bolt_iceberg_transforms COMMAND test_bolt_iceberg_transforms)

# G2ICE-292 — partitioned appends, delete / overwrite / compaction per partition, spec evolution and partition
# pruning, read back through bolt's own scan; the external verdict is scripts/iceberg_partition_interop.py.
add_executable(test_bolt_iceberg_single_value test_bolt_iceberg_single_value.cpp)
target_link_libraries(test_bolt_iceberg_single_value PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_single_value)
add_test(NAME test_bolt_iceberg_single_value COMMAND test_bolt_iceberg_single_value)
set_tests_properties(test_bolt_iceberg_single_value PROPERTIES TIMEOUT 120)

add_executable(test_bolt_iceberg_partitioned test_bolt_iceberg_partitioned.cpp)
target_link_libraries(test_bolt_iceberg_partitioned
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_partitioned)
add_test(NAME test_bolt_iceberg_partitioned COMMAND test_bolt_iceberg_partitioned)
set_tests_properties(test_bolt_iceberg_partitioned PROPERTIES TIMEOUT 300)
add_test(NAME test_bolt_iceberg_partition_oracle
         COMMAND ${BOLT_DML_ORACLE_CMD} ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/iceberg_partition_interop.py
                 $<TARGET_FILE:test_bolt_iceberg_partitioned> ${CMAKE_CURRENT_BINARY_DIR}/iceberg_partition_fixture)
set_tests_properties(test_bolt_iceberg_partition_oracle PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

# Oracle tool (not a test): scan a filesystem-catalog Iceberg table with bolt's reader; see scripts/oracles/verify_v3_external.py.
add_executable(bolt_iceberg_scan_dump bolt_iceberg_scan_dump.cpp)
target_link_libraries(bolt_iceberg_scan_dump PRIVATE bolt::lakehouse bolt::ingest bolt::parse)
bolt_apply_hardening(bolt_iceberg_scan_dump)

add_executable(test_bolt_iceberg_deletion_vector test_bolt_iceberg_deletion_vector.cpp)
target_link_libraries(test_bolt_iceberg_deletion_vector
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_deletion_vector)
add_test(NAME test_bolt_iceberg_deletion_vector COMMAND test_bolt_iceberg_deletion_vector)

# W2 — Delta read path.
add_executable(test_bolt_lakehouse_delta_read test_bolt_lakehouse_delta_read.cpp)
target_link_libraries(test_bolt_lakehouse_delta_read
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_lakehouse_delta_read)
add_test(NAME test_bolt_lakehouse_delta_read COMMAND test_bolt_lakehouse_delta_read)

# W3 — Delta write path.
add_executable(test_bolt_lakehouse_delta_write test_bolt_lakehouse_delta_write.cpp)
target_link_libraries(test_bolt_lakehouse_delta_write
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_lakehouse_delta_write)
add_test(NAME test_bolt_lakehouse_delta_write COMMAND test_bolt_lakehouse_delta_write)

# Plan E2 phase 2 — blocked parallel inclusive prefix scan (int64/float64):
# the single-partition cumulative-window substrate (SUM/COUNT/AVG OVER
# UNBOUNDED PRECEDING). Fixed-block determinism + exactness properties.
add_executable(test_bolt_prefix_scan test_bolt_prefix_scan.cpp)
target_link_libraries(test_bolt_prefix_scan
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_prefix_scan)
add_test(NAME test_bolt_prefix_scan COMMAND test_bolt_prefix_scan)

# RE2 common-subset anchored FULL-MATCH regex engine (bolt_regex.h re2_*).
# Thompson NFA: alternation / {m,n} / char-classes / (?i) inline flags —
# the subset PromQL =~/!~ matchers need, cross-checked against the exact
# PromQL corpus patterns (and reject-cleanly / ReDoS-safe cases).
# Word / phrase / unanchored regex search column kernels (G2CHK-1198).
add_executable(test_bolt_text_search test_bolt_text_search.cpp)
target_link_libraries(test_bolt_text_search
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_text_search)
add_test(NAME test_bolt_text_search COMMAND test_bolt_text_search)

# has_word / has_phrase (+ci) under a named word rule (G2CHK-1352).
add_executable(test_bolt_text_word_search test_bolt_text_word_search.cpp)
target_link_libraries(test_bolt_text_word_search
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_text_word_search)
add_test(NAME test_bolt_text_word_search COMMAND test_bolt_text_word_search)

# Per-page word filter: algorithm-tag dispatch, v1 never skips on a non-ASCII word (G2CHK-1353).
add_executable(test_bolt_text_bloom test_bolt_text_bloom.cpp)
target_link_libraries(test_bolt_text_bloom
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_text_bloom)
add_test(NAME test_bolt_text_bloom COMMAND test_bolt_text_bloom)

add_executable(test_bolt_regex_re2 test_bolt_regex_re2.cpp)
target_link_libraries(test_bolt_regex_re2
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_regex_re2)
add_test(NAME test_bolt_regex_re2 COMMAND test_bolt_regex_re2)

# G2CHK-341 / G2CHK-1487: the capture-group backtracking engine vs DuckDB (RE2)
# answers and random patterns vs Python, Go and Java.
add_executable(test_bolt_regex_backtrack test_bolt_regex_backtrack.cpp)
target_link_libraries(test_bolt_regex_backtrack
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_regex_backtrack PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_regex_backtrack)
add_test(NAME test_bolt_regex_backtrack COMMAND test_bolt_regex_backtrack)

# BLLM-12 (N0) — device-generic tensor primitive (bolt_tensor.h). Substrate
# boltllm::quant::QTensor generalizes into: proves the Tensor POD layout,
# arena/caller-owned (no-alloc) construction, and per-row-scale
# quantized row-stride formulas are exact matches for QuantTypes.h's
# existing convention (F32/Int8/Int4/Int2), not a fresh redesign.
add_executable(test_bolt_tensor test_bolt_tensor.cpp)
target_link_libraries(test_bolt_tensor
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_tensor)
add_test(NAME test_bolt_tensor COMMAND test_bolt_tensor)

# BLLM-13 — device-generic compute dispatch table (bolt_compute.h), layered
# on bolt_tensor.h's Tensor/Device (BLLM-12). CPU-tier matmul/rmsnorm/rope
# (both conventions)/softmax/swiglu ports + a net-new
# top-k/top-p/temperature sampler; Vulkan/CUDA slots reserved but hard-fail
# rather than silently no-op.
add_executable(test_bolt_compute test_bolt_compute.cpp)
target_link_libraries(test_bolt_compute
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_compute)
add_test(NAME test_bolt_compute COMMAND test_bolt_compute)

# BLLM-14 — int8-activation IDOT GEMV kernels (bolt::compute_idot). Consolidates
# boltllm's two IDOT test suites into one gtest TU: every available SIMD tier
# (AVX2/AVX-512VNNI) bit-exact vs scalar, dispatch == selected tier, tolerance
# vs a dequant-dot reference, determinism. Self-guards on BOLT_ARCH_X86 + the
# runtime CPUID probes so it is green on x86 (fast tiers exercised) and ARM
# (scalar-only). Only built when the lib is.
if(BOLT_BUILD_COMPUTE_IDOT)
    add_executable(test_bolt_idot test_bolt_idot.cpp)
    target_link_libraries(test_bolt_idot
        PRIVATE bolt::bolt bolt::compute_idot GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_idot)
    add_test(NAME test_bolt_idot COMMAND test_bolt_idot)
endif()

# json-functions lane — bounded JSON path kernel (json_extract / -> / ->>
# SQL surface). Plain main() test (no gtest dep needed): value-asserted
# fixtures incl. nested paths, missing keys, malformed docs, escape decode,
# and every documented cap.
add_executable(test_bolt_json_path test_bolt_json_path.cpp)
target_link_libraries(test_bolt_json_path PRIVATE bolt::bolt)
bolt_apply_hardening(test_bolt_json_path)
add_test(NAME test_bolt_json_path COMMAND test_bolt_json_path)

# Shared-arena concurrency lane — bolt::Arena::set_concurrent. An Arena is
# single-thread by design ("Arena per Slot"); chukonu's parallel driver shares
# ONE fragment arena across operators that run concurrently, so its allocate()
# bump raced and handed out overlapping blocks (the intermittent Q6 SF10 SIGSEGV
# at 12/18 workers). This pins the opt-in spinlock: 8 threads x 40k allocs on
# one shared arena return disjoint regions (0 corruption); the same stress
# lock-free corrupts ~250k blocks (discriminating power).
add_executable(test_bolt_arena_concurrent test_bolt_arena_concurrent.cpp)
target_link_libraries(test_bolt_arena_concurrent
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_arena_concurrent)
add_test(NAME test_bolt_arena_concurrent COMMAND test_bolt_arena_concurrent)

# G2CHK-1506: links gtest only, so the switch holds for the whole binary.
add_executable(test_bolt_arena_owner test_bolt_arena_owner.cpp)
target_include_directories(test_bolt_arena_owner PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_compile_definitions(test_bolt_arena_owner PRIVATE BOLT_ARENA_OWNER_CHECK=1)
target_link_libraries(test_bolt_arena_owner PRIVATE GTest::gtest_main)
bolt_apply_hardening(test_bolt_arena_owner)
add_test(NAME test_bolt_arena_owner COMMAND test_bolt_arena_owner)

add_executable(test_bolt_worker_arenas test_bolt_worker_arenas.cpp)
target_link_libraries(test_bolt_worker_arenas PRIVATE bolt::bolt GTest::gtest_main)
bolt_apply_hardening(test_bolt_worker_arenas)
add_test(NAME test_bolt_worker_arenas COMMAND test_bolt_worker_arenas)

add_executable(test_bolt_arena_frozen test_bolt_arena_frozen.cpp)
target_link_libraries(test_bolt_arena_frozen
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_arena_frozen)
add_test(NAME test_bolt_arena_frozen COMMAND test_bolt_arena_frozen)
add_executable(test_bolt_arena_ranges test_bolt_arena_ranges.cpp)
target_link_libraries(test_bolt_arena_ranges PRIVATE bolt::core GTest::gtest_main)
bolt_apply_hardening(test_bolt_arena_ranges)
add_test(NAME test_bolt_arena_ranges COMMAND test_bolt_arena_ranges)

add_executable(test_bolt_null_mask test_bolt_null_mask.cpp)
target_link_libraries(test_bolt_null_mask PRIVATE bolt::core GTest::gtest_main)
bolt_apply_hardening(test_bolt_null_mask)
add_test(NAME test_bolt_null_mask COMMAND test_bolt_null_mask)

add_executable(test_bolt_utf8_case_col test_bolt_utf8_case_col.cpp)
target_link_libraries(test_bolt_utf8_case_col PRIVATE bolt::core bolt::unicode GTest::gtest_main)
bolt_apply_hardening(test_bolt_utf8_case_col)
add_test(NAME test_bolt_utf8_case_col COMMAND test_bolt_utf8_case_col)

# G2LAUNCH-35: trimmed arena blocks return to the OS.
add_executable(test_bolt_arena_os_release test_bolt_arena_os_release.cpp)
target_link_libraries(test_bolt_arena_os_release
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_arena_os_release)
add_test(NAME test_bolt_arena_os_release COMMAND test_bolt_arena_os_release)

# R0: lazy small first block for default arenas + MemOwner accounting.
add_executable(test_bolt_arena_lazy_owner test_bolt_arena_lazy_owner.cpp)
target_link_libraries(test_bolt_arena_lazy_owner
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_arena_lazy_owner)
add_test(NAME test_bolt_arena_lazy_owner COMMAND test_bolt_arena_lazy_owner)

# TypedBatchPool / ArenaRing slot lifetime (G2CHK-148: eager per-slot Arena()
# at pool construction, dropped by acquire's placement-new -> 4 MiB leaks).
add_executable(test_bolt_pool_lifecycle test_bolt_pool_lifecycle.cpp)
target_link_libraries(test_bolt_pool_lifecycle
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_pool_lifecycle)
add_test(NAME test_bolt_pool_lifecycle COMMAND test_bolt_pool_lifecycle)

# SwissTableGrowable — growable/erasable SwissTable sibling (G2CHK-85 audit:
# the fd→handler registries in src/api/net event loops needed a live
# insert/erase table; std::unordered_map is banned on hot paths).
add_executable(test_bolt_swiss_growable test_bolt_swiss_growable.cpp)
target_link_libraries(test_bolt_swiss_growable
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_swiss_growable)
add_test(NAME test_bolt_swiss_growable COMMAND test_bolt_swiss_growable)

# bolt::reactor event loop over REAL sockets — first direct coverage of the
# kqueue/epoll loops; regression gate for the G2CHK-85 fd-registry swap
# (std::unordered_map → SwissTableGrowable FdRegistry). POSIX only.
if(NOT WIN32 AND TARGET bolt_reactor)
    add_executable(test_bolt_event_loop test_bolt_event_loop.cpp)
    target_link_libraries(test_bolt_event_loop
        PRIVATE
            bolt::reactor
            GTest::gtest_main
    )
    bolt_apply_hardening(test_bolt_event_loop)
    add_test(NAME test_bolt_event_loop COMMAND test_bolt_event_loop)
endif()

# CoroTcpListener refuses a port another listener already holds instead of
# joining its SO_REUSEPORT group (G2LAUNCH-64). POSIX only (forks).
if(NOT WIN32 AND TARGET bolt_reactor)
    add_executable(test_bolt_coro_listener_port_clash test_bolt_coro_listener_port_clash.cpp)
    target_link_libraries(test_bolt_coro_listener_port_clash
        PRIVATE
            bolt::reactor
            GTest::gtest
            GTest::gtest_main
    )
    bolt_apply_hardening(test_bolt_coro_listener_port_clash)
    add_test(NAME test_bolt_coro_listener_port_clash COMMAND test_bolt_coro_listener_port_clash)
endif()

# CoroTcpListener binds its configured host (127.0.0.1 is not reachable on
# other interfaces) and refuses an unparseable host instead of INADDR_ANY.
if(NOT WIN32 AND TARGET bolt_reactor)
    add_executable(test_bolt_coro_listener_bind_host test_bolt_coro_listener_bind_host.cpp)
    target_link_libraries(test_bolt_coro_listener_bind_host
        PRIVATE
            bolt::reactor
            GTest::gtest
            GTest::gtest_main
    )
    bolt_apply_hardening(test_bolt_coro_listener_bind_host)
    add_test(NAME test_bolt_coro_listener_bind_host COMMAND test_bolt_coro_listener_bind_host)
endif()

# Listener accept retirement keeps kernel/callback ownership until completion.
# The lifecycle controls run on every reactor backend, including IOCP.
if(TARGET bolt_reactor)
    add_executable(test_bolt_accept_retirement test_bolt_accept_retirement.cpp)
    target_link_libraries(test_bolt_accept_retirement
        PRIVATE bolt::reactor GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_accept_retirement)
    add_test(NAME test_bolt_accept_retirement COMMAND test_bolt_accept_retirement)
    set_tests_properties(test_bolt_accept_retirement PROPERTIES
        RUN_SERIAL TRUE TIMEOUT 180)
endif()

# G2PERF-99 — park/notify: exhaustive protocol model, pool stress, idle CPU.
add_executable(test_bolt_event_count test_bolt_event_count.cpp)
target_link_libraries(test_bolt_event_count PRIVATE bolt::bolt GTest::gtest_main)
bolt_apply_hardening(test_bolt_event_count)
add_test(NAME test_bolt_event_count COMMAND test_bolt_event_count)
set_tests_properties(test_bolt_event_count PROPERTIES TIMEOUT 300)
if(TARGET bolt_reactor)
    add_executable(test_bolt_worker_pool_park test_bolt_worker_pool_park.cpp)
    target_link_libraries(test_bolt_worker_pool_park PRIVATE bolt::reactor GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_worker_pool_park)
    add_test(NAME test_bolt_worker_pool_park COMMAND test_bolt_worker_pool_park)
    set_tests_properties(test_bolt_worker_pool_park PROPERTIES TIMEOUT 300)
endif()

# timer_queue — backend-agnostic reactor timer facility (STATION-82). Was not
# wired into the test build at all (found while doing the G2CHK-85 Part 4
# broader sweep); the file is self-contained (plain assert-based main(), no
# gtest) per its own top comment, so it only needs bolt::reactor for
# timer_queue.cpp's definitions. Also the regression gate for Part 4's swap of
# live_ids_ (std::unordered_set -> SwissTableGrowable), matching the fd
# registries' hot-path fix.
if(TARGET bolt_reactor)
    add_executable(test_timer_queue test_timer_queue.cpp)
    target_link_libraries(test_timer_queue PRIVATE bolt::reactor)
    bolt_apply_hardening(test_timer_queue)
    add_test(NAME test_timer_queue COMMAND test_timer_queue)
endif()

# G2ICE-163 — concurrent committers (threads + forked processes) on one
# Iceberg table: a loser gets a conflict, never clobbers; every reported
# commit survives. The oracle half reads the multi-process fixture with
# pyiceberg AND DuckDB (exit 2 = oracle not installed -> SKIPPED).
add_executable(test_bolt_iceberg_concurrent_commit
    test_bolt_iceberg_concurrent_commit.cpp)
target_link_libraries(test_bolt_iceberg_concurrent_commit
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_concurrent_commit)
add_test(NAME test_bolt_iceberg_concurrent_commit
         COMMAND test_bolt_iceberg_concurrent_commit)
set_tests_properties(test_bolt_iceberg_concurrent_commit PROPERTIES
    FIXTURES_SETUP iceberg_concurrent_fixture
    ENVIRONMENT BOLT_ICEBERG_CONCURRENT_DIR=${CMAKE_CURRENT_BINARY_DIR}/ice_concurrent_fixture)
# The multi-process case that writes the fixture is POSIX-only (fork), so on
# Windows there is nothing for the oracle to read.
if(NOT WIN32)
add_test(NAME test_bolt_iceberg_concurrent_commit_oracle
         COMMAND ${BOLT_ORACLE_PYTHON}
                 ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/iceberg_concurrent_commit_oracle.py
                 ${CMAKE_CURRENT_BINARY_DIR}/ice_concurrent_fixture/default/t)
set_tests_properties(test_bolt_iceberg_concurrent_commit_oracle PROPERTIES
    SKIP_RETURN_CODE 2
    FIXTURES_REQUIRED iceberg_concurrent_fixture)
endif()

# G2ICE-166: scheduler workers keep a real stack under a static-TLS block
# larger than RLIMIT_STACK (the chukonu-linked marbledb maint-worker SIGSEGV).
add_executable(test_bolt_scheduler_worker_stack
    test_bolt_scheduler_worker_stack.cpp)
target_link_libraries(test_bolt_scheduler_worker_stack PRIVATE bolt::bolt)
bolt_apply_hardening(test_bolt_scheduler_worker_stack)
add_test(NAME test_bolt_scheduler_worker_stack
         COMMAND test_bolt_scheduler_worker_stack)

# G2ICE-176: concurrent Delta committers — at most one winner per log version.
add_executable(test_bolt_delta_concurrent_commit
    test_bolt_delta_concurrent_commit.cpp)
target_link_libraries(test_bolt_delta_concurrent_commit
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_delta_concurrent_commit)
add_test(NAME test_bolt_delta_concurrent_commit
         COMMAND test_bolt_delta_concurrent_commit)

# IODispatcher inbox backpressure (G2ETL-54): a full post_to_io_thread inbox
# must neither hang a foreign poster nor deadlock the IO thread on itself.
if(NOT WIN32 AND TARGET bolt_reactor)
    add_executable(test_bolt_io_inbox test_bolt_io_inbox.cpp)
    target_link_libraries(test_bolt_io_inbox
        PRIVATE
            bolt::reactor
            GTest::gtest
            GTest::gtest_main
    )
    bolt_apply_hardening(test_bolt_io_inbox)
    add_test(NAME test_bolt_io_inbox COMMAND test_bolt_io_inbox)
endif()

# bolt::park (G2CHK-1293) + the reactor park protocol (G2CHK-1270), and the
# falsifier twins: each lever models a forbidden reordering and must make the
# lost-wake stress report LOST_WAKE.
if(TARGET bolt_reactor)
    add_executable(test_bolt_park test_bolt_park.cpp)
    target_link_libraries(test_bolt_park PRIVATE bolt::reactor GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_park)
    add_test(NAME test_bolt_park COMMAND test_bolt_park)
    add_executable(test_bolt_park_gate test_bolt_park_gate.cpp)
    target_link_libraries(test_bolt_park_gate PRIVATE bolt::core GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_park_gate)
    add_test(NAME test_bolt_park_gate COMMAND test_bolt_park_gate)
    add_executable(test_bolt_park_idle test_bolt_park_idle.cpp)
    target_link_libraries(test_bolt_park_idle PRIVATE bolt::core GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_park_idle)
    add_test(NAME test_bolt_park_idle COMMAND test_bolt_park_idle)
    foreach(lever 2 3)
        add_executable(test_bolt_park_falsify_${lever} test_bolt_park_falsify.cpp)
        target_link_libraries(test_bolt_park_falsify_${lever} PRIVATE bolt::core)
        target_compile_definitions(test_bolt_park_falsify_${lever} PRIVATE BOLT_PARK_FALSIFY=${lever})
        add_test(NAME test_bolt_park_falsify_${lever} COMMAND test_bolt_park_falsify_${lever})
        set_tests_properties(test_bolt_park_falsify_${lever} PROPERTIES
            PASS_REGULAR_EXPRESSION "LOST_WAKE [1-9]" TIMEOUT 120)
    endforeach()
endif()

# Reactor timers (G2CHK-1273).
if(NOT WIN32 AND TARGET bolt_reactor)
    add_executable(test_bolt_reactor_timers test_bolt_reactor_timers.cpp)
    target_link_libraries(test_bolt_reactor_timers PRIVATE bolt::reactor GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_reactor_timers)
    add_test(NAME test_bolt_reactor_timers COMMAND test_bolt_reactor_timers)
    add_executable(test_bolt_write_cork test_bolt_write_cork.cpp)
    target_link_libraries(test_bolt_write_cork PRIVATE bolt::reactor GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_write_cork)
    add_test(NAME test_bolt_write_cork COMMAND test_bolt_write_cork)
endif()

# Batched datagram I/O + reactor readiness (G2CHK-1271).
if(NOT WIN32 AND TARGET bolt_reactor AND TARGET bolt_net)
    add_executable(test_bolt_udp_batch test_bolt_udp_batch.cpp)
    target_link_libraries(test_bolt_udp_batch PRIVATE bolt::net bolt::reactor GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_udp_batch)
    add_test(NAME test_bolt_udp_batch COMMAND test_bolt_udp_batch)
endif()

# async_io readiness backends (G2ETL-56): pooled ops, close_async completes
# in-flight ops. kqueue/epoll only.
if(NOT WIN32 AND TARGET bolt_reactor)
    add_executable(test_bolt_async_io test_bolt_async_io.cpp)
    target_link_libraries(test_bolt_async_io
        PRIVATE
            bolt::reactor
            GTest::gtest
            GTest::gtest_main
    )
    bolt_apply_hardening(test_bolt_async_io)
    add_test(NAME test_bolt_async_io COMMAND test_bolt_async_io)
endif()

# G2CHK-200 — empty()/approx_size() peeked from a non-owner thread.
add_executable(test_bolt_channel_observer test_bolt_channel_observer.cpp)
target_link_libraries(test_bolt_channel_observer
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_channel_observer)
add_test(NAME test_bolt_channel_observer COMMAND test_bolt_channel_observer)

add_executable(test_bolt_channel_peek test_bolt_channel_peek.cpp)
target_link_libraries(test_bolt_channel_peek PRIVATE bolt::bolt GTest::gtest_main)
bolt_apply_hardening(test_bolt_channel_peek)
add_test(NAME test_bolt_channel_peek COMMAND test_bolt_channel_peek)
set_tests_properties(test_bolt_channel_peek PROPERTIES TIMEOUT 30)


# G2CHK-330 (limits L2): ArenaVec/ArenaRingBuffer growth policy, Budget
# accounting under contention, ResourceExhausted, BOLT_BOUND_CHECK and the
# Limits registry (parse / clamp / source).
add_executable(test_bolt_limits_primitives test_bolt_limits_primitives.cpp)
target_link_libraries(test_bolt_limits_primitives
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_limits_primitives)
add_test(NAME test_bolt_limits_primitives COMMAND test_bolt_limits_primitives)

# Build-time Limits defaults: bolt's own table compiled with a build override,
# as -DBOLT_LIMIT_LAKE_METADATA_BUDGET_MB=4096 would produce.
add_executable(test_bolt_limits_build_override test_bolt_limits_build_override.cpp)
target_compile_definitions(test_bolt_limits_build_override
    PRIVATE BOLT_LIMITS_BUILD="lake_metadata_budget_mb=4096")
target_link_libraries(test_bolt_limits_build_override
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_limits_build_override)
add_test(NAME test_bolt_limits_build_override COMMAND test_bolt_limits_build_override)

# G2CHK-65: operators claim shares of a query's memory limit (bolt_query_claim.h).
add_executable(test_bolt_query_claim test_bolt_query_claim.cpp)
target_link_libraries(test_bolt_query_claim PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_query_claim)
add_test(NAME test_bolt_query_claim COMMAND test_bolt_query_claim)

# G2LAUNCH-156/143: registry knobs as query options; off/on/auto mode words.
add_executable(test_bolt_query_knobs test_bolt_query_knobs.cpp)
target_link_libraries(test_bolt_query_knobs PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_query_knobs)
add_test(NAME test_bolt_query_knobs COMMAND test_bolt_query_knobs)

# G2CHK-330 (limits L2): stack-array lint (no function-scope array > 16 KiB)
# and the literal-cap ratchet (no new capacity literal outside *limits.h).
# Both compare against scripts/limits_lint_baseline/, which may only shrink.
# The self-test proves each check still detects what it is meant to.
add_test(NAME bolt_limits_lint
         COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/limits_lint.py
                 --root ${CMAKE_CURRENT_SOURCE_DIR}/.. --src include --src src
                 --baseline-dir scripts/limits_lint_baseline)
# One zstd interface: nothing outside it includes <zstd.h> or bolt's own encoder / decoder headers.
add_test(NAME bolt_zstd_iface_lint
         COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/zstd_iface_lint.py ${CMAKE_CURRENT_SOURCE_DIR}/..)
add_test(NAME bolt_zstd_iface_lint_selftest
         COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/zstd_iface_lint.py --self-test)
add_test(NAME bolt_limits_lint_selftest
         COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/limits_lint.py --self-test)

# ---------------------------------------------------------------------------
# bolt::unicode (G2CHK-1358; contract docs/research/unicode-core-contract.md §2, §11, §12).
# PATH python3, as bolt_limits_lint: a missing interpreter fails, never skips.
# The generator runs offline on the pinned THIRD_PARTY/unicode inputs.
add_test(NAME bolt_unicode_gen_check
         COMMAND python3 -I ${CMAKE_CURRENT_SOURCE_DIR}/../tools/gen_unicode.py --check)
add_test(NAME bolt_unicode_gen_selftest
         COMMAND python3 -I ${CMAKE_CURRENT_SOURCE_DIR}/../tests/gen_unicode_test.py)
set_tests_properties(bolt_unicode_gen_check bolt_unicode_gen_selftest PROPERTIES LABELS unicode TIMEOUT 600)

# Official UCD files are read at run time from the pinned, checked-in copies.
foreach(_bolt_ut IN ITEMS test_bolt_unicode_props test_bolt_unicode_segment test_bolt_unicode_normalize
                          test_bolt_unicode_case test_bolt_unicode_fuzz test_bolt_text_tokenize
                          test_bolt_text_tokenize_v2
                          test_bolt_pystr)
    add_executable(${_bolt_ut} ${_bolt_ut}.cpp)
    target_link_libraries(${_bolt_ut} PRIVATE bolt::kernels bolt::unicode GTest::gtest_main)
    target_compile_definitions(${_bolt_ut} PRIVATE
        BOLT_UNICODE_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../THIRD_PARTY/unicode/16.0.0")
    bolt_apply_hardening(${_bolt_ut})
    add_test(NAME ${_bolt_ut} COMMAND ${_bolt_ut})
    set_tests_properties(${_bolt_ut} PROPERTIES LABELS unicode)
endforeach()
# The 10^5 / 10^6-string ASCII sweep runs ~160 s under ASan/UBSan Debug before
# the debug scaling; give sanitizer runners on slower hosts room.
set_tests_properties(test_bolt_text_tokenize test_bolt_text_tokenize_v2 PROPERTIES TIMEOUT 1200)

# G2CHK-1362: DuckDB 1.5.5 is a test oracle only. The kernels' case mapping is
# compared with the checked-in dump under tests/oracle/ and must differ from it
# in exactly the reviewed expected-diff list.
add_executable(test_bolt_unicode_duckdb_oracle test_bolt_unicode_duckdb_oracle.cpp)
target_link_libraries(test_bolt_unicode_duckdb_oracle PRIVATE bolt::kernels bolt::unicode GTest::gtest_main)
target_compile_definitions(test_bolt_unicode_duckdb_oracle PRIVATE
    BOLT_ORACLE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/oracle")
bolt_apply_hardening(test_bolt_unicode_duckdb_oracle)
add_test(NAME test_bolt_unicode_duckdb_oracle COMMAND test_bolt_unicode_duckdb_oracle)
set_tests_properties(test_bolt_unicode_duckdb_oracle PROPERTIES LABELS unicode)

# G2CHK-1370: CPython 3.14 (Unicode 16.0.0) is the oracle for the Python str
# kernels (utf8_case_map_python, py_isspace), from the checked-in dump
# tools/gen_unicode_cpython_oracle.py writes. No expected-diff list: every
# answer must match.
add_executable(test_bolt_unicode_cpython_oracle test_bolt_unicode_cpython_oracle.cpp)
target_link_libraries(test_bolt_unicode_cpython_oracle PRIVATE bolt::kernels bolt::unicode GTest::gtest_main)
target_compile_definitions(test_bolt_unicode_cpython_oracle PRIVATE
    BOLT_ORACLE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/oracle")
bolt_apply_hardening(test_bolt_unicode_cpython_oracle)
add_test(NAME test_bolt_unicode_cpython_oracle COMMAND test_bolt_unicode_cpython_oracle)
set_tests_properties(test_bolt_unicode_cpython_oracle PROPERTIES LABELS unicode)

# Header check: every bolt/unicode header compiles on its own (one TU each,
# globbed, so headers added later are covered), plus both include orders of
# the umbrella against the listed kernel headers.
set(BOLT_UNICODE_ORDER_HEADERS bolt/kernels/bolt_utf8_cp.h)
file(GLOB _bolt_unicode_headers CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/../include/bolt/unicode/*.h)
set(_bolt_unicode_hc_dir ${CMAKE_CURRENT_BINARY_DIR}/unicode_header_check)
set(_bolt_unicode_hc_srcs "")
foreach(_h IN LISTS _bolt_unicode_headers)
    get_filename_component(_n ${_h} NAME_WE)
    file(CONFIGURE OUTPUT ${_bolt_unicode_hc_dir}/hc_${_n}.cpp
         CONTENT "#include \"bolt/unicode/${_n}.h\"\n" @ONLY)
    list(APPEND _bolt_unicode_hc_srcs ${_bolt_unicode_hc_dir}/hc_${_n}.cpp)
endforeach()
set(_bolt_unicode_order_i 0)
foreach(_h IN LISTS BOLT_UNICODE_ORDER_HEADERS)
    file(CONFIGURE OUTPUT ${_bolt_unicode_hc_dir}/order_${_bolt_unicode_order_i}_a.cpp
         CONTENT "#include \"${_h}\"\n#include \"bolt/unicode/bolt_unicode.h\"\n" @ONLY)
    file(CONFIGURE OUTPUT ${_bolt_unicode_hc_dir}/order_${_bolt_unicode_order_i}_b.cpp
         CONTENT "#include \"bolt/unicode/bolt_unicode.h\"\n#include \"${_h}\"\n" @ONLY)
    list(APPEND _bolt_unicode_hc_srcs ${_bolt_unicode_hc_dir}/order_${_bolt_unicode_order_i}_a.cpp
                                      ${_bolt_unicode_hc_dir}/order_${_bolt_unicode_order_i}_b.cpp)
    math(EXPR _bolt_unicode_order_i "${_bolt_unicode_order_i} + 1")
endforeach()
add_library(bolt_unicode_header_check OBJECT ${_bolt_unicode_hc_srcs})
target_link_libraries(bolt_unicode_header_check PRIVATE bolt::kernels bolt::unicode)
bolt_apply_hardening(bolt_unicode_header_check)

# G2CHK-1363: libFuzzer targets for bolt::unicode (contract §12). Off by
# default and Clang only. The core's sources are compiled again into
# bolt_unicode_fuzzlib with -fsanitize=fuzzer-no-link so libFuzzer sees
# coverage inside the kernels, not only in the harness; the targets link that
# copy plus bolt::core (the tokenizer is header-only), never bolt::unicode, so
# no symbol is defined twice. ASan + UBSan are on, recover is off.
# `ctest -L fuzz` runs each target for BOLT_FUZZ_SECONDS from a fixed seed
# with a corpus under the build dir; on shared hosts run it as
# `with-lock fuzz ctest -L fuzz`. The seeded GTest test_bolt_unicode_fuzz
# checks the same properties (tests/fuzz/unicode_fuzz_checks.h) in every build.
option(BOLT_BUILD_FUZZERS "Build the bolt::unicode libFuzzer targets (Clang only)" OFF)
set(BOLT_FUZZ_SECONDS 60 CACHE STRING "Seconds per libFuzzer target under ctest -L fuzz")
if(BOLT_BUILD_FUZZERS)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "BOLT_BUILD_FUZZERS needs Clang with libFuzzer (got ${CMAKE_CXX_COMPILER_ID})")
    endif()
    set(_bolt_fuzz_san -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g)
    file(GLOB _bolt_fuzz_core_srcs CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/../src/unicode/*.cpp)
    add_library(bolt_unicode_fuzzlib STATIC ${_bolt_fuzz_core_srcs})
    target_link_libraries(bolt_unicode_fuzzlib PUBLIC bolt::core)
    target_include_directories(bolt_unicode_fuzzlib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../include)
    # Same no-exceptions / no-RTTI / warning policy as the shipped bolt_unicode.
    bolt_apply_hardening(bolt_unicode_fuzzlib)
    target_compile_options(bolt_unicode_fuzzlib PRIVATE -fsanitize=fuzzer-no-link ${_bolt_fuzz_san})
    foreach(_bolt_fz IN ITEMS segment normalize case tokenize)
        set(_t fuzz_unicode_${_bolt_fz})
        add_executable(${_t} fuzz/${_t}.cpp)
        target_link_libraries(${_t} PRIVATE bolt_unicode_fuzzlib)
        bolt_apply_hardening(${_t})
        target_compile_options(${_t} PRIVATE -fsanitize=fuzzer ${_bolt_fuzz_san})
        target_link_options(${_t} PRIVATE -fsanitize=fuzzer ${_bolt_fuzz_san})
        # Writable corpus under the build dir (new finds land there), seeded
        # read-only from the checked-in tests/fuzz/corpus/<target> so CI does
        # not start cold.
        set(_corpus ${CMAKE_CURRENT_BINARY_DIR}/fuzz_corpus/${_bolt_fz})
        file(MAKE_DIRECTORY ${_corpus})
        add_test(NAME ${_t}
                 COMMAND ${_t} -max_total_time=${BOLT_FUZZ_SECONDS} -seed=1363 -max_len=4096 -timeout=30
                         -rss_limit_mb=4096 ${_corpus} ${CMAKE_CURRENT_SOURCE_DIR}/fuzz/corpus/${_bolt_fz})
        set_tests_properties(${_t} PROPERTIES LABELS fuzz TIMEOUT 1800)
    endforeach()

    # MAXX-102: the checkpoint and .boltw readers, instrumented the same way.
    add_library(bolt_torch_fuzzlib STATIC ../src/io/bolt_torch_zip.cpp ../src/io/bolt_torch_pickle.cpp
        ../src/io/bolt_weights.cpp ../src/io/bolt_file_io.cpp ../src/io/bolt_crc32c.cpp)
    target_link_libraries(bolt_torch_fuzzlib PUBLIC bolt::core bolt::kernels)
    bolt_apply_hardening(bolt_torch_fuzzlib)
    target_compile_options(bolt_torch_fuzzlib PRIVATE -fsanitize=fuzzer-no-link ${_bolt_fuzz_san})
    add_executable(fuzz_torch_zip fuzz/fuzz_torch_zip.cpp)
    target_link_libraries(fuzz_torch_zip PRIVATE bolt_torch_fuzzlib)
    bolt_apply_hardening(fuzz_torch_zip)
    target_compile_options(fuzz_torch_zip PRIVATE -fsanitize=fuzzer ${_bolt_fuzz_san})
    target_link_options(fuzz_torch_zip PRIVATE -fsanitize=fuzzer ${_bolt_fuzz_san})
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/fuzz_corpus/torch_zip)
    add_test(NAME fuzz_torch_zip
             COMMAND fuzz_torch_zip -max_total_time=${BOLT_FUZZ_SECONDS} -seed=102 -max_len=65536 -timeout=30
                     -rss_limit_mb=4096 ${CMAKE_CURRENT_BINARY_DIR}/fuzz_corpus/torch_zip
                     ${CMAKE_CURRENT_SOURCE_DIR}/fuzz/corpus/torch_zip)
    set_tests_properties(fuzz_torch_zip PROPERTIES LABELS fuzz TIMEOUT 1800)
endif()

# L1a loud sweep: one injection per cap that used to drop/clamp/overrun.
add_executable(test_bolt_loud_caps test_bolt_loud_caps.cpp)
target_link_libraries(test_bolt_loud_caps
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_loud_caps PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_loud_caps)
add_test(NAME test_bolt_loud_caps COMMAND test_bolt_loud_caps)

# WI-2: NULL rows decode to a defined payload slot, never arena garbage.
add_executable(test_bolt_parquet_null_slots test_bolt_parquet_null_slots.cpp)
target_link_libraries(test_bolt_parquet_null_slots
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_null_slots)
add_test(NAME test_bolt_parquet_null_slots COMMAND test_bolt_parquet_null_slots)

# LIMITS L5: Iceberg metadata growth, expiry/retention, metadata budget.
add_executable(test_bolt_lakehouse_growth test_bolt_lakehouse_growth.cpp)
target_link_libraries(test_bolt_lakehouse_growth
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_lakehouse_growth)
add_test(NAME test_bolt_lakehouse_growth COMMAND test_bolt_lakehouse_growth)
# G2ICE-235: ranged GET on the object-store trait (filesystem + S3 Range over
# a local HTTP server that honours or ignores it). POSIX sockets.
if(NOT WIN32)
    add_executable(test_bolt_object_store_range test_bolt_object_store_range.cpp)
    target_link_libraries(test_bolt_object_store_range
        PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_object_store_range)
    add_test(NAME test_bolt_object_store_range COMMAND test_bolt_object_store_range)
endif()
# G2ICE-249: bounded native S3 multipart, signing and uncertain completion.
add_executable(test_bolt_object_store_s3_upload test_bolt_object_store_s3_upload.cpp)
target_link_libraries(test_bolt_object_store_s3_upload
    PRIVATE bolt::lakehouse GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_bolt_object_store_s3_upload PRIVATE ws2_32)
endif()
bolt_apply_hardening(test_bolt_object_store_s3_upload)
add_test(NAME test_bolt_object_store_s3_upload COMMAND test_bolt_object_store_s3_upload)
set_tests_properties(test_bolt_object_store_s3_upload PROPERTIES TIMEOUT 120)

add_executable(test_bolt_object_store_prefix test_bolt_object_store_prefix.cpp)
target_link_libraries(test_bolt_object_store_prefix
    PRIVATE bolt::lakehouse GTest::gtest_main)
bolt_apply_hardening(test_bolt_object_store_prefix)
add_test(NAME test_bolt_object_store_prefix COMMAND test_bolt_object_store_prefix)
set_tests_properties(test_bolt_object_store_prefix PROPERTIES TIMEOUT 30)

add_executable(test_bolt_object_store_range_cache test_bolt_object_store_range_cache.cpp)
target_link_libraries(test_bolt_object_store_range_cache
    PRIVATE bolt::lakehouse bolt::net bolt::crypto GTest::gtest_main)
bolt_apply_hardening(test_bolt_object_store_range_cache)
add_test(NAME test_bolt_object_store_range_cache COMMAND test_bolt_object_store_range_cache)
set_tests_properties(test_bolt_object_store_range_cache PROPERTIES TIMEOUT 30)

add_executable(test_bolt_object_store_s3_versioned test_bolt_object_store_s3_versioned.cpp)
target_link_libraries(test_bolt_object_store_s3_versioned
    PRIVATE bolt::lakehouse bolt::net bolt::crypto GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_bolt_object_store_s3_versioned PRIVATE ws2_32)
endif()
bolt_apply_hardening(test_bolt_object_store_s3_versioned)
add_test(NAME test_bolt_object_store_s3_versioned COMMAND test_bolt_object_store_s3_versioned)
set_tests_properties(test_bolt_object_store_s3_versioned PROPERTIES TIMEOUT 60)
# Scale proof vs pyiceberg/DuckDB; skipped unless BOLT_L5_SCALE_DIR names the
# output of scripts/l5_iceberg_scale.py.
add_executable(test_bolt_lakehouse_scale test_bolt_lakehouse_scale.cpp)
target_link_libraries(test_bolt_lakehouse_scale
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_lakehouse_scale)
add_test(NAME test_bolt_lakehouse_scale COMMAND test_bolt_lakehouse_scale)

# L8: workers/topology as kind B (init-time arrays, refusal past the ceiling).
add_executable(test_bolt_workers_kind_b test_bolt_workers_kind_b.cpp)
target_link_libraries(test_bolt_workers_kind_b
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_workers_kind_b)
add_test(NAME test_bolt_workers_kind_b COMMAND test_bolt_workers_kind_b)

# G2GRAPH-343 — CSR algorithm kernels (pagerank, wcc, scc, dijkstra, degree,
# similarity) and Reach path semantics: pinned cases, then a seeded
# random-graph property fuzz against networkx and a brute-force path
# enumerator. The campaign form is `graph_algo_fuzz.py --cases 20000` under
# the fuzz lock; exit 2 (networkx missing) reports SKIPPED, never passed.
add_executable(test_bolt_csr_algo test_bolt_csr_algo.cpp test_bolt_csr_community.cpp
               test_bolt_csr_indexed_weights.cpp)
target_link_libraries(test_bolt_csr_algo
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_csr_algo)
add_test(NAME test_bolt_csr_algo COMMAND test_bolt_csr_algo)

add_executable(graph_algo_fuzz_harness graph_algo_fuzz_harness.cpp)
target_link_libraries(graph_algo_fuzz_harness PRIVATE bolt::bolt)
bolt_apply_hardening(graph_algo_fuzz_harness)
add_test(NAME test_bolt_graph_algo_fuzz
         COMMAND ${BOLT_ORACLE_PYTHON}
                 ${CMAKE_CURRENT_SOURCE_DIR}/graph_algo_fuzz.py
                 --harness $<TARGET_FILE:graph_algo_fuzz_harness>
                 --seed 20260928 --cases 300)
set_tests_properties(test_bolt_graph_algo_fuzz PROPERTIES SKIP_RETURN_CODE 2)

# L6 (limits review): every column surface takes any width up to
# bolt::kMaxColumns. scripts/l6_wide_columns_check.py adds the pyarrow oracle.
add_executable(test_bolt_l6_wide_columns test_bolt_l6_wide_columns.cpp)
target_link_libraries(test_bolt_l6_wide_columns
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_l6_wide_columns)
add_test(NAME test_bolt_l6_wide_columns COMMAND test_bolt_l6_wide_columns)
add_test(NAME test_bolt_l6_wide_columns_pyarrow
         COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/l6_wide_columns_check.py
                 ${CMAKE_CURRENT_BINARY_DIR} $<TARGET_FILE:test_bolt_l6_wide_columns>)
set_tests_properties(test_bolt_l6_wide_columns PROPERTIES FIXTURES_SETUP l6_wide_files)
set_tests_properties(test_bolt_l6_wide_columns_pyarrow PROPERTIES
    FIXTURES_REQUIRED l6_wide_files SKIP_RETURN_CODE 77)

# L8 (G2CHK-339): seeded fuzzer over the kind-B worker/topology surface —
# BOLT_WORKERS-style override validation, scheduler sizing + range coverage,
# EBR shard sizing + retire safety. --seed N replays a failure.
add_executable(fuzz_workers_kind_b fuzz_workers_kind_b.cpp)
target_link_libraries(fuzz_workers_kind_b PRIVATE bolt::bolt)
bolt_apply_hardening(fuzz_workers_kind_b)
add_test(NAME fuzz_workers_kind_b COMMAND fuzz_workers_kind_b --count 500)

# G2CHK-485 — replication frames carry u32 marbledb table ids.
add_executable(test_bolt_wal_frame_tid test_bolt_wal_frame_tid.cpp)
target_link_libraries(test_bolt_wal_frame_tid
    PRIVATE
        bolt::bolt
        GTest::gtest
        GTest::gtest_main
)
bolt_apply_hardening(test_bolt_wal_frame_tid)
add_test(NAME test_bolt_wal_frame_tid COMMAND test_bolt_wal_frame_tid)

# G2CHK-656: Disruptor publish stays in sequence order when waiting producers
# park on an off-CPU predecessor.
add_executable(test_bolt_disruptor test_bolt_disruptor.cpp)
target_link_libraries(test_bolt_disruptor
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_disruptor)
add_test(NAME test_bolt_disruptor COMMAND test_bolt_disruptor)

# Explicit nonblocking UDP startup mode; blocking open defaults stay compatible.
add_executable(test_bolt_udp_nonblocking test_bolt_udp_nonblocking.cpp)
target_link_libraries(test_bolt_udp_nonblocking PRIVATE bolt::net GTest::gtest_main)
bolt_apply_hardening(test_bolt_udp_nonblocking)
add_test(NAME test_bolt_udp_nonblocking COMMAND test_bolt_udp_nonblocking)

add_executable(test_bolt_wal_frag test_bolt_wal_frag.cpp)
target_link_libraries(test_bolt_wal_frag PRIVATE bolt::net GTest::gtest_main)
bolt_apply_hardening(test_bolt_wal_frag)
add_test(NAME test_bolt_wal_frag COMMAND test_bolt_wal_frag)

add_executable(test_bolt_http_response_head test_bolt_http_response_head.cpp)
target_link_libraries(test_bolt_http_response_head PRIVATE bolt::bolt GTest::gtest_main)
bolt_apply_hardening(test_bolt_http_response_head)
add_test(NAME test_bolt_http_response_head COMMAND test_bolt_http_response_head)

add_executable(test_bolt_http_client test_bolt_http_client.cpp)
target_link_libraries(test_bolt_http_client PRIVATE bolt::net GTest::gtest_main)
bolt_apply_hardening(test_bolt_http_client)
add_test(NAME test_bolt_http_client COMMAND test_bolt_http_client)
set_tests_properties(test_bolt_http_client PROPERTIES TIMEOUT 30)

# Versioned replica coverage transport; no query admission is inferred here.
add_executable(test_bolt_replica_proof_frame test_bolt_replica_proof_frame.cpp)
target_link_libraries(test_bolt_replica_proof_frame PRIVATE bolt::crypto GTest::gtest_main)
bolt_apply_hardening(test_bolt_replica_proof_frame)
add_test(NAME test_bolt_replica_proof_frame COMMAND test_bolt_replica_proof_frame)

# Explicit data-view/membership envelope; syntax/integrity does not authorize apply.
add_executable(test_bolt_replica_data_frame test_bolt_replica_data_frame.cpp)
target_link_libraries(test_bolt_replica_data_frame PRIVATE bolt::bolt GTest::gtest_main)
bolt_apply_hardening(test_bolt_replica_data_frame)
add_test(NAME test_bolt_replica_data_frame COMMAND test_bolt_replica_data_frame)
add_executable(test_bolt_mold_udp64 test_bolt_mold_udp64.cpp)
target_link_libraries(test_bolt_mold_udp64 PRIVATE bolt::core GTest::gtest_main)
bolt_apply_hardening(test_bolt_mold_udp64)
add_test(NAME test_bolt_mold_udp64 COMMAND test_bolt_mold_udp64)
add_executable(test_bolt_soup_bin_tcp test_bolt_soup_bin_tcp.cpp)
target_link_libraries(test_bolt_soup_bin_tcp PRIVATE bolt::core GTest::gtest_main)
bolt_apply_hardening(test_bolt_soup_bin_tcp)
add_test(NAME test_bolt_soup_bin_tcp COMMAND test_bolt_soup_bin_tcp)

add_executable(test_fast_wire test_fast_wire.cpp)
target_link_libraries(test_fast_wire PRIVATE bolt::core GTest::gtest_main)
bolt_apply_hardening(test_fast_wire)
add_test(NAME test_fast_wire COMMAND test_fast_wire)

add_executable(test_bolt_fixed_gather test_bolt_fixed_gather.cpp)
target_link_libraries(test_bolt_fixed_gather PRIVATE bolt::bolt GTest::gtest_main)
bolt_apply_hardening(test_bolt_fixed_gather)
add_test(NAME test_bolt_fixed_gather COMMAND test_bolt_fixed_gather)

add_executable(test_bolt_thread_affinity test_bolt_thread_affinity.cpp)
target_link_libraries(test_bolt_thread_affinity PRIVATE bolt::bolt GTest::gtest_main)
bolt_apply_hardening(test_bolt_thread_affinity)
add_test(NAME test_bolt_thread_affinity COMMAND test_bolt_thread_affinity)

add_executable(test_bolt_thread_qos test_bolt_thread_qos.cpp)
target_link_libraries(test_bolt_thread_qos PRIVATE bolt::thread GTest::gtest_main)
bolt_apply_hardening(test_bolt_thread_qos)
add_test(NAME test_bolt_thread_qos COMMAND test_bolt_thread_qos)

# MM-4: realtime thread policy, audio workgroup join, worker hooks, prefault.
add_executable(test_bolt_thread_realtime test_bolt_thread_realtime.cpp)
target_link_libraries(test_bolt_thread_realtime PRIVATE bolt::bolt GTest::gtest_main)
bolt_apply_hardening(test_bolt_thread_realtime)
add_test(NAME test_bolt_thread_realtime COMMAND test_bolt_thread_realtime)

# G2ICE-279 — a commit to a pyiceberg-made table keeps its refs, sort orders, properties and statistics; a v1 table
# is refused. The C++ half skips unless the oracle script drives it.
add_executable(test_bolt_iceberg_foreign_commit test_bolt_iceberg_foreign_commit.cpp)
target_link_libraries(test_bolt_iceberg_foreign_commit
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_foreign_commit)
add_test(NAME test_bolt_iceberg_foreign_commit_oracle
         COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/iceberg_foreign_commit.py
                 $<TARGET_FILE:test_bolt_iceberg_foreign_commit> ${CMAKE_CURRENT_BINARY_DIR}/foreign_commit_fixture)
set_tests_properties(test_bolt_iceberg_foreign_commit_oracle PROPERTIES SKIP_RETURN_CODE 2 TIMEOUT 120)

# Nested STRUCT / LIST / MAP record assembly (parquet_read_nested_column)
# against pyarrow: fixtures + expected dumps from
# scripts/make_nested_read_fixtures.py, both produced by pyarrow.
add_executable(test_bolt_parquet_read_nested test_bolt_parquet_read_nested.cpp)
target_link_libraries(test_bolt_parquet_read_nested
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_parquet_read_nested PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_parquet_read_nested)
add_test(NAME test_bolt_parquet_read_nested COMMAND test_bolt_parquet_read_nested)

# G2ICE-276: v3 manifest / manifest-list writers and Puffin deletion-vector files.
add_executable(test_bolt_iceberg_v3_write test_bolt_iceberg_v3_write.cpp)
target_link_libraries(test_bolt_iceberg_v3_write
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_v3_write)
add_test(NAME test_bolt_iceberg_v3_write COMMAND test_bolt_iceberg_v3_write)

# G2ICE-327 — WKB bounds (Iceberg-Java GeometryBoundsBuilder rules), Parquet GEOMETRY / GEOGRAPHY logical types with no
# min / max and GeospatialStatistics, the geo type grammar, and geo data-file metrics (geometry box, geography counts).
add_executable(test_bolt_parquet_geo test_bolt_parquet_geo.cpp)
target_link_libraries(test_bolt_parquet_geo
    PRIVATE bolt::lakehouse bolt::ingest bolt::parse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_geo)
add_test(NAME test_bolt_parquet_geo COMMAND test_bolt_parquet_geo)

add_executable(test_bolt_iceberg_json_value test_bolt_iceberg_json_value.cpp)
target_link_libraries(test_bolt_iceberg_json_value PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_json_value)
add_test(NAME test_bolt_iceberg_json_value COMMAND test_bolt_iceberg_json_value)
set_tests_properties(test_bolt_iceberg_json_value PROPERTIES TIMEOUT 120)

add_executable(test_bolt_iceberg_write_defaults test_bolt_iceberg_write_defaults.cpp)
target_link_libraries(test_bolt_iceberg_write_defaults PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_write_defaults)
add_test(NAME test_bolt_iceberg_write_defaults COMMAND test_bolt_iceberg_write_defaults)
set_tests_properties(test_bolt_iceberg_write_defaults PROPERTIES TIMEOUT 120)

add_executable(test_bolt_iceberg_defaults test_bolt_iceberg_defaults.cpp)
target_link_libraries(test_bolt_iceberg_defaults PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_defaults)
add_test(NAME test_bolt_iceberg_defaults COMMAND test_bolt_iceberg_defaults)
set_tests_properties(test_bolt_iceberg_defaults PROPERTIES TIMEOUT 120)

add_executable(test_bolt_iceberg_manifest_bounds test_bolt_iceberg_manifest_bounds.cpp)
target_link_libraries(test_bolt_iceberg_manifest_bounds PRIVATE bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_manifest_bounds)
add_test(NAME test_bolt_iceberg_manifest_bounds COMMAND test_bolt_iceberg_manifest_bounds)
set_tests_properties(test_bolt_iceberg_manifest_bounds PROPERTIES TIMEOUT 120)

add_executable(test_bolt_iceberg_metadata_legacy test_bolt_iceberg_metadata_legacy.cpp)
target_link_libraries(test_bolt_iceberg_metadata_legacy PRIVATE bolt::bolt bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_metadata_legacy)
add_test(NAME test_bolt_iceberg_metadata_legacy COMMAND test_bolt_iceberg_metadata_legacy)
# Spark string-core kernels: trim sets, overlay, mask, translate, levenshtein, UTF-8 repair,
# format_number, to_char / to_number, url_encode / url_decode / parse_url.
# Header-only kernels: link bolt::kernels, not bolt::bolt, so this unicode-labelled
# test builds without the compiled libraries (MSVC ctest -L unicode, G2CHK-1363).
add_executable(test_bolt_text_spark test_bolt_text_spark.cpp)
target_link_libraries(test_bolt_text_spark
    PRIVATE bolt::kernels bolt::unicode GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_text_spark)
add_test(NAME test_bolt_text_spark COMMAND test_bolt_text_spark)
# The same tests with -DNDEBUG: the release-mode guards (mask() writes U+FFFD for a
# replacement that is not a scalar value) are only reachable with asserts off (G2CHK-1362).
add_executable(test_bolt_text_spark_ndebug test_bolt_text_spark.cpp)
target_link_libraries(test_bolt_text_spark_ndebug
    PRIVATE bolt::kernels bolt::unicode GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_text_spark_ndebug PRIVATE NDEBUG)
bolt_apply_hardening(test_bolt_text_spark_ndebug)
add_test(NAME test_bolt_text_spark_ndebug COMMAND test_bolt_text_spark_ndebug)
set_tests_properties(test_bolt_text_spark test_bolt_text_spark_ndebug PROPERTIES LABELS unicode)
# Text kernels (pad / initcap / format_string) + one-value nested navigation (G2LAUNCH-73/78).
add_executable(test_bolt_text_fn test_bolt_text_fn.cpp)
target_link_libraries(test_bolt_text_fn
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_text_fn)
add_test(NAME test_bolt_text_fn COMMAND test_bolt_text_fn)

# perf pass — f32/f16 float-activation SIMD GEMV (rides in bolt::compute_idot).
# Every available SIMD tier (AVX2/AVX-512F) agrees with the scalar f64
# reference to a derived tolerance (NOT bit-exact, the f32 reduction is
# reassociated), dispatch == selected tier, f16 vs dequant-dot, determinism.
# Self-guards on BOLT_ARCH_X86 + runtime CPUID probes (green on x86 + ARM).
if(BOLT_BUILD_COMPUTE_IDOT)
    add_executable(test_bolt_gemv test_bolt_gemv.cpp)
    target_link_libraries(test_bolt_gemv
        PRIVATE bolt::bolt bolt::compute_idot GTest::gtest GTest::gtest_main)
    bolt_apply_hardening(test_bolt_gemv)
    add_test(NAME test_bolt_gemv COMMAND test_bolt_gemv)
endif()

add_executable(test_bolt_stat_agg test_bolt_stat_agg.cpp)
target_link_libraries(test_bolt_stat_agg
    PRIVATE bolt::bolt)
bolt_apply_hardening(test_bolt_stat_agg)
add_test(NAME test_bolt_stat_agg COMMAND test_bolt_stat_agg)
# Spark hash / digest / encode / AES kernels: sha2 family, crc32, murmur3, xxh64, hex, base64, conv,
# charsets, AES ECB / CBC / GCM.
add_executable(test_bolt_hash_encode test_bolt_hash_encode.cpp)
target_link_libraries(test_bolt_hash_encode
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_hash_encode)
add_test(NAME test_bolt_hash_encode COMMAND test_bolt_hash_encode)
# G2CHK-963: Spark parse_json / to_json over the variant encoding, against Spark 4.0.4 vectors.
add_executable(test_bolt_variant_spark test_bolt_variant_spark.cpp)
target_link_libraries(test_bolt_variant_spark
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
target_compile_definitions(test_bolt_variant_spark PRIVATE
    BOLT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
bolt_apply_hardening(test_bolt_variant_spark)
add_test(NAME test_bolt_variant_spark COMMAND test_bolt_variant_spark)

# G2CHK-990: portable 128-bit helpers and the kernels ported onto them.
add_executable(test_bolt_u128 test_bolt_u128.cpp)
target_link_libraries(test_bolt_u128
    PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_u128)
add_test(NAME test_bolt_u128 COMMAND test_bolt_u128)

# Columnar JSON path extraction with validity (G2CHK-1198).
add_executable(test_bolt_json_column test_bolt_json_column.cpp)
target_link_libraries(test_bolt_json_column PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_json_column)
add_test(NAME test_bolt_json_column COMMAND test_bolt_json_column)
# G2ICE-450: Iceberg table statistics, Puffin footers, theta-sketch NDV.
add_executable(test_bolt_iceberg_statistics test_bolt_iceberg_statistics.cpp)
target_link_libraries(test_bolt_iceberg_statistics PRIVATE bolt::bolt bolt::lakehouse GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_iceberg_statistics)
add_test(NAME test_bolt_iceberg_statistics COMMAND test_bolt_iceberg_statistics)

# G2CHK-1363: `cmake --build <dir> --target bolt_unicode_tests` builds every
# executable a `unicode`-labelled test runs plus the header check. The list is
# derived from the labels: each unicode-labelled test must be named after the
# target it runs, or be one of the Python-only tests below, and configuration
# fails otherwise, so a new unicode test cannot be left out of CI's build step.
# Keep this at the end of the file so every test is already declared.
set(_bolt_unicode_script_tests bolt_unicode_gen_check bolt_unicode_gen_selftest)
add_custom_target(bolt_unicode_tests)
add_dependencies(bolt_unicode_tests bolt_unicode_header_check)
get_property(_bolt_dir_tests DIRECTORY PROPERTY TESTS)
foreach(_bolt_t IN LISTS _bolt_dir_tests)
    get_test_property(${_bolt_t} LABELS _bolt_t_labels)
    if(_bolt_t_labels AND "unicode" IN_LIST _bolt_t_labels)
        if(TARGET ${_bolt_t})
            add_dependencies(bolt_unicode_tests ${_bolt_t})
        elseif(NOT _bolt_t IN_LIST _bolt_unicode_script_tests)
            message(FATAL_ERROR "bolt_unicode_tests: unicode-labelled test '${_bolt_t}' has no target of the same "
                                "name; name the test after its executable or add it to _bolt_unicode_script_tests")
        endif()
    endif()
endforeach()

add_executable(test_bolt_int_math test_bolt_int_math.cpp)
target_link_libraries(test_bolt_int_math PRIVATE bolt::core GTest::gtest_main)
bolt_apply_hardening(test_bolt_int_math)
add_test(NAME test_bolt_int_math COMMAND test_bolt_int_math)

add_executable(test_bolt_column_append test_bolt_column_append.cpp)
target_link_libraries(test_bolt_column_append PRIVATE bolt::core GTest::gtest_main)
bolt_apply_hardening(test_bolt_column_append)
add_test(NAME test_bolt_column_append COMMAND test_bolt_column_append)

add_executable(test_bolt_parquet_write_uint64 test_bolt_parquet_write_uint64.cpp)
target_link_libraries(test_bolt_parquet_write_uint64 PRIVATE bolt::bolt GTest::gtest GTest::gtest_main)
bolt_apply_hardening(test_bolt_parquet_write_uint64)
add_test(NAME test_bolt_parquet_write_uint64 COMMAND test_bolt_parquet_write_uint64)
