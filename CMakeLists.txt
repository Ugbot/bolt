cmake_minimum_required(VERSION 3.20)

project(bolt
    VERSION     0.1.0
    DESCRIPTION "Zero-dependency columnar execution core"
    LANGUAGES   CXX
)

# ---------------------------------------------------------------------------
# Top-level detection + options
# ---------------------------------------------------------------------------
if(PROJECT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    set(BOLT_IS_TOPLEVEL ON)
else()
    set(BOLT_IS_TOPLEVEL OFF)
endif()

option(BOLT_BUILD_TESTS        "Build bolt unit tests"     ${BOLT_IS_TOPLEVEL})
option(BOLT_BUILD_BENCHMARKS   "Build bolt benchmarks"     ${BOLT_IS_TOPLEVEL})
option(BOLT_WARNINGS_AS_ERRORS "Treat warnings as errors"  OFF)
option(BOLT_ENABLE_NATIVE      "Compile benches with -march=native / /arch:AVX2" OFF)

# Declared HERE, with the other options, not next to the install block at the
# bottom. ybolt/CMakeLists.txt gates its header install on this, and ybolt is
# added ~400 lines before that block — so a late declaration left BOLT_INSTALL
# undefined at the point ybolt read it, and bolt::ybolt shipped WITHOUT its
# header while the target itself exported fine. A package that exports a target
# whose only header is missing fails in the consumer, not here.
option(BOLT_INSTALL "Generate install/export rules for bolt" ${BOLT_IS_TOPLEVEL})
if(SKBUILD)
    # scikit-build packages whatever cmake-install produces; static archives
    # have no business inside a Python wheel.
    set(BOLT_INSTALL OFF)
endif()

# SIMD tier for bolt::core (propagates to every consumer).
#   NATIVE   — MSVC /arch:AVX2, GCC/Clang -march=native (best on build host)
#   AVX2     — MSVC /arch:AVX2, GCC/Clang -mavx2 -mfma -mf16c -msse4.2 (portable modern x86)
#   SSE42    — GCC/Clang -msse4.2; MSVC no flag (baseline = SSE2, scalar path)
#   PORTABLE — no SIMD flag; reproducible cross-machine builds (scalar on MSVC)
# `BOLT_ENABLE_NATIVE` remains for back-compat and only affects benchmark
# tuning (see bolt_apply_bench_tuning). `BOLT_SIMD_TIER` is the authoritative
# knob for core ISA selection.
set(BOLT_SIMD_TIER "NATIVE" CACHE STRING
    "SIMD ISA tier for bolt::core: NATIVE|AVX512|AVX2|SSE42|PORTABLE")
set_property(CACHE BOLT_SIMD_TIER PROPERTY STRINGS NATIVE AVX512 AVX2 SSE42 PORTABLE)

# ---------------------------------------------------------------------------
# Perf-punchlist feature toggles (docs/BOLT_PERF_PUNCHLIST.md).
# Each is a compile-time switch per the multiple-impls-one-default rule:
# one default implementation ships active, alternatives live behind these
# toggles with zero runtime branch cost.
# ---------------------------------------------------------------------------

# Huge pages (2 MB) for arenas ≥16 MB.  See D1.
#   Linux: default ON — `mmap(MAP_HUGETLB)` + `madvise(MADV_HUGEPAGE)`.
#   Windows: default OFF — `VirtualAlloc(MEM_LARGE_PAGES)` needs
#            `SeLockMemoryPrivilege` which isn't granted by default.
if(WIN32)
    option(BOLT_ENABLE_HUGE_PAGES "Opt-in 2MB huge pages for large arenas" OFF)
else()
    option(BOLT_ENABLE_HUGE_PAGES "Opt-in 2MB huge pages for large arenas" ON)
endif()

# NUMA-aware per-socket channels + worker affinity.  See E1.
option(BOLT_ENABLE_NUMA
    "Enable NUMA-aware per-socket channel pools and worker affinity" OFF)

# SwissTable layout alternative.  See C3.
#   FLAT         — single flat 16-slot SIMD groups (default; current code)
#   INTERLEAVED  — row-major groups+keys; wins on >L3 tables (TLB-friendly)
set(BOLT_SWISS_LAYOUT "FLAT" CACHE STRING
    "SwissTable physical layout: FLAT|INTERLEAVED")
set_property(CACHE BOLT_SWISS_LAYOUT PROPERTY STRINGS FLAT INTERLEAVED)

# Hash mixer tier.  See A3 + docs/research/hash-functions.md.
# All three variants are always compiled into the binary as named
# functions in bolt_hash.h (keep-code-paths-for-JIT-later policy); this
# switch only selects which one the default `swiss_mix` symbol resolves
# to.
#   WYHASH3 — wyhash-family 3-op mix (xor-shift / multiply / xor-shift).
#             Current ship-default; wins on 1BRC-class workloads.
#   MURMUR3 — Murmur3 finalizer (6 ops). Slower but stronger avalanche.
#   XXH3    — xxh3-64 finalizer shape. Stronger distribution than
#             WYHASH3 at similar op count.
set(BOLT_HASH_TIER "WYHASH3" CACHE STRING
    "Hash mixer for SwissTable/hashjoin: WYHASH3|XXH3|MURMUR3")
set_property(CACHE BOLT_HASH_TIER PROPERTY STRINGS WYHASH3 XXH3 MURMUR3)

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
include(BoltCompileOptions)

set(CMAKE_CXX_STANDARD          20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS        OFF)

# ---------------------------------------------------------------------------
# Modules — each is a header-only INTERFACE library, namespaced under bolt::
# ---------------------------------------------------------------------------
# Core: types, arena, channel, column, branchless, scheduler, port.
add_library(bolt_core INTERFACE)
add_library(bolt::core ALIAS bolt_core)
include(BoltAlignment)
target_include_directories(bolt_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(bolt_core INTERFACE cxx_std_20)
# bolt_park.h waits with WaitOnAddress / WakeByAddressSingle on Windows.
if(WIN32)
    target_link_libraries(bolt_core INTERFACE synchronization)
endif()
# bolt_scheduler.h spawns std::thread, and bolt_port.h:361 calls
# pthread_setaffinity_np directly on Linux. Neither implies a link to the
# threading library on its own. glibc only folded libpthread into libc in
# 2.34, so on any older platform (manylinux_2_28 is glibc 2.28) every
# consumer's executables failed with `undefined symbol: pthread_create /
# pthread_join / pthread_setaffinity_np`. Invisible on macOS (pthread lives
# in libSystem, always linked) and on new-glibc Linux, which is why nothing
# caught it until a manylinux build. Attached here, on the target every other
# bolt module links, so it propagates to all consumers exactly once.
find_package(Threads REQUIRED)
target_link_libraries(bolt_core INTERFACE Threads::Threads)
bolt_apply_hardening(bolt_core)
bolt_apply_simd(bolt_core ${BOLT_SIMD_TIER})
bolt_apply_feature_toggles(bolt_core)
# Build-time Limits defaults: -DBOLT_LIMIT_<NAME>=<value> (cmake/BoltLimits.cmake).
include(BoltLimits)
set(BOLT_LIMITS_CMAKE "${CMAKE_CURRENT_SOURCE_DIR}/cmake/BoltLimits.cmake"
    CACHE INTERNAL "bolt_limits_build_overrides() for every repo's Limits table")
bolt_limits_build_overrides(bolt_core BOLT bolt_limits_build.h BOLT_LIMITS_BUILD)

# Placeholder sibling modules. Populated as phases land.
foreach(mod IN ITEMS kernels join wire arrow)
    add_library(bolt_${mod} INTERFACE)
    add_library(bolt::${mod} ALIAS bolt_${mod})
    target_link_libraries(bolt_${mod} INTERFACE bolt::core)
endforeach()

# DSP kernels (include/bolt/kernels/dsp/, MAXX-5) are header-only and need
# nothing beyond bolt::core. The optional Apple vDSP FFT backend
# (kernels/dsp/fft_vdsp.h) links the Accelerate system framework, so it is
# OFF by default and lives in its own target: the default build stays
# dependency-free (Decision-7) and Bolt's own FFT stays the default.
option(BOLT_DSP_WITH_VDSP "Build bolt::dsp_vdsp, the optional Apple vDSP FFT backend" OFF)
if(BOLT_DSP_WITH_VDSP AND APPLE)
    add_library(bolt_dsp_vdsp INTERFACE)
    add_library(bolt::dsp_vdsp ALIAS bolt_dsp_vdsp)
    target_link_libraries(bolt_dsp_vdsp INTERFACE bolt::core "-framework Accelerate")
    target_compile_definitions(bolt_dsp_vdsp INTERFACE BOLT_DSP_HAS_VDSP=1)
elseif(BOLT_DSP_WITH_VDSP)
    message(WARNING "BOLT_DSP_WITH_VDSP needs Apple Accelerate; ignored on this platform")
endif()

# Neural-net CPU kernels (include/bolt/nn/, MAXX-104/105): packed NEON GEMM,
# conv via im2col, norms, activations, softmax, attention, positional
# embeddings. Header-only; needs nothing beyond bolt::core and the DSP ISA
# tags in bolt::kernels. Used by bolt::models (htdemucs) and the compute
# device layer's CPU backend.
add_library(bolt_nn INTERFACE)
add_library(bolt::nn ALIAS bolt_nn)
target_link_libraries(bolt_nn INTERFACE bolt::core bolt::kernels)

# Owned Arrow C Data snapshots and bounded copy ingress. This target has no
# dependency on libarrow, Python or the IPC/file readers.
add_library(bolt_interop STATIC
    src/interop/arrow_owner.cpp
    src/interop/bolt_arrow_import.cpp)
add_library(bolt::interop ALIAS bolt_interop)
target_link_libraries(bolt_interop PUBLIC bolt::core)
bolt_apply_hardening(bolt_interop)
target_link_libraries(bolt_arrow INTERFACE bolt::interop)

# Umbrella — pulls core + every sibling. Most consumers link this.
add_library(bolt INTERFACE)
add_library(bolt::bolt ALIAS bolt)

# Small always-built OS entropy primitive, independent of TLS/bolt::crypto.
add_library(bolt_entropy STATIC src/crypto/random.cpp)
add_library(bolt::entropy ALIAS bolt_entropy)
set_target_properties(bolt_entropy PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(bolt_entropy PUBLIC bolt::core)
if(WIN32)
    target_link_libraries(bolt_entropy PRIVATE bcrypt)
endif()
bolt_apply_hardening(bolt_entropy)
target_link_libraries(bolt INTERFACE bolt::entropy)

# Cold per-thread policy configuration; public headers carry no platform SDKs.
add_library(bolt_thread STATIC src/thread/bolt_thread_qos.cpp src/thread/bolt_thread_realtime.cpp)
add_library(bolt::thread ALIAS bolt_thread)
set_target_properties(bolt_thread PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(bolt_thread PUBLIC bolt::core)
target_include_directories(bolt_thread PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
if(WIN32)
    # MMCSS (AvSetMmThreadCharacteristicsW) for realtime threads: a system library.
    target_link_libraries(bolt_thread PRIVATE avrt)
endif()
bolt_apply_hardening(bolt_thread)
target_link_libraries(bolt INTERFACE bolt::thread)

# Calendar, IANA time-zone rules (embedded tzdb, scripts/gen_tzdb.py) and
# Spark/java.time datetime patterns. Cold tables, no platform dependency.
add_library(bolt_datetime STATIC
    src/datetime/bolt_tz.cpp
    src/datetime/bolt_datetime_fmt.cpp
    src/datetime/bolt_datetime_parse.cpp
    src/datetime/bolt_datetime_kernels.cpp)
add_library(bolt::datetime ALIAS bolt_datetime)
set_target_properties(bolt_datetime PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(bolt_datetime PUBLIC bolt::core)
target_include_directories(bolt_datetime PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
bolt_apply_hardening(bolt_datetime)
target_link_libraries(bolt INTERFACE bolt::datetime)

# bolt::unicode — one Unicode core generated from the pinned Unicode Character
# Database 16.0.0 (THIRD_PARTY/unicode, tools/gen_unicode.py; G2CHK-1358). Cold
# tables live in one TU, as bolt_datetime's do. The core depends only on
# bolt::core and never includes bolt/kernels; kernels forward into it.
add_library(bolt_unicode STATIC
    src/unicode/bolt_unicode_data.cpp
    src/unicode/bolt_unicode_segment.cpp
    src/unicode/bolt_unicode_normalize.cpp
    src/unicode/bolt_unicode_case.cpp)
add_library(bolt::unicode ALIAS bolt_unicode)
set_target_properties(bolt_unicode PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(bolt_unicode PUBLIC bolt::core)
target_include_directories(bolt_unicode PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
bolt_apply_hardening(bolt_unicode)
target_link_libraries(bolt_kernels INTERFACE bolt::unicode)
target_link_libraries(bolt INTERFACE bolt::unicode)
target_link_libraries(bolt INTERFACE
    bolt::core bolt::kernels bolt::join bolt::wire bolt::arrow
)

# bolt::obs — logging, metrics, tracing, crash reports and the sampling profiler.
# Each is optional: off, its call sites compile to nothing. The switches live in
# a generated header, so toggling one rebuilds only the sources that include it.
option(BOLT_OBS_LOG      "Compile structured logging"   ON)
option(BOLT_OBS_METRICS  "Compile metrics"              ON)
option(BOLT_OBS_TRACE    "Compile tracing spans"        ON)
option(BOLT_OBS_PROFILE  "Compile the sampling profiler" ON)
option(BOLT_OBS_CRASH    "Compile the crash reporter"   ON)
set(BOLT_OBS_LOG_MIN 1 CACHE STRING "Lowest compiled log level: 0 trace .. 5 fatal, 6 none")
foreach(feature LOG METRICS TRACE PROFILE CRASH)
    if(BOLT_OBS_${feature})
        set(BOLT_OBS_${feature}_V 1)
    else()
        set(BOLT_OBS_${feature}_V 0)
    endif()
endforeach()
set(BOLT_OBS_GENERATED ${CMAKE_CURRENT_BINARY_DIR}/generated)
configure_file(include/bolt/obs/obs_config.h.in ${BOLT_OBS_GENERATED}/bolt/obs/obs_config.h @ONLY)
add_library(bolt_obs STATIC src/obs/log.cpp src/obs/log_format.cpp src/obs/metrics.cpp src/obs/trace.cpp src/obs/diag.cpp
    src/obs/crash.cpp src/obs/prof.cpp)
add_library(bolt::obs ALIAS bolt_obs)
set_target_properties(bolt_obs PROPERTIES POSITION_INDEPENDENT_CODE ON)
find_package(Threads REQUIRED)
target_link_libraries(bolt_obs PUBLIC bolt::core Threads::Threads)
target_include_directories(bolt_obs PUBLIC
    $<BUILD_INTERFACE:${BOLT_OBS_GENERATED}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
bolt_apply_hardening(bolt_obs)
target_link_libraries(bolt INTERFACE bolt::obs)

# ---------------------------------------------------------------------------
# bolt::io — compiled static library (I/O-adjacent pure-compute primitives:
# CRC32C software fallback, varints). No actual I/O — keeps Bolt's no-IO
# invariant intact. The .cpp hosts the 8 KB slicing-by-8 CRC32C tables so
# they link once per binary.
# ---------------------------------------------------------------------------
# Default ON (not ${BOLT_IS_TOPLEVEL}), same reasoning as BOLT_BUILD_RIBBON
# below: this library is not optional garnish, it is the ONLY definition of
# `crc32c_software`, which `bolt/io/bolt_crc32c.h` declares unconditionally and
# CALLS from `crc32c()` whenever neither hardware path is compiled in
# (BOLT_CRC32C_HW_X86 == 0 && BOLT_CRC32C_HW_ARM == 0). Gating it on "is bolt
# the top-level project" made a correctness-critical fallback depend on how the
# consumer happened to vendor us: every submodule consumer (marbledb -> chukonu
# -> Gestalt2) got BOLT_BUILD_IO=OFF and therefore no definition at all.
# That was invisible on macOS/arm64 (Apple clang defines __ARM_FEATURE_CRC32 by
# default, so the header inlines the hardware path and never names the symbol)
# and on x86_64 built with SSE4.2 — and it is a hard link failure on Linux
# aarch64 at the default -march=armv8-a, i.e. exactly a manylinux wheel.
option(BOLT_BUILD_IO "Build bolt::io compiled library" ON)

# bolt::file_read — B6 file reads (pread, mmap, batched reads, range_coalesce).
# Core-only and always built: bolt::lakehouse needs it even where a consumer
# turns BOLT_BUILD_IO off (boltapi's vendored build does).
add_library(bolt_file_read STATIC src/io/bolt_file_io.cpp src/io/bolt_read_batch.cpp
    src/io/bolt_vmem.cpp)
add_library(bolt::file_read ALIAS bolt_file_read)
target_link_libraries(bolt_file_read PUBLIC bolt::core)
target_include_directories(bolt_file_read PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
bolt_apply_hardening(bolt_file_read)
target_link_libraries(bolt INTERFACE bolt::file_read)

if(BOLT_BUILD_IO)
    add_library(bolt_io STATIC src/io/bolt_crc32c.cpp src/io/bolt_crc64nvme.cpp)
    add_library(bolt::io ALIAS bolt_io)
    target_link_libraries(bolt_io PUBLIC bolt::core)
    target_include_directories(bolt_io PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
    bolt_apply_hardening(bolt_io)
    bolt_apply_simd(bolt_io ${BOLT_SIMD_TIER})
    target_link_libraries(bolt INTERFACE bolt::io)

    # bolt::io_file — the part of bolt::io that does file I/O: the aligned
    # (direct-I/O) page writer of MSEG K9, plus the B6 reads. Kept out of
    # bolt_io so that library stays pure compute.
    add_library(bolt_io_file STATIC src/io/bolt_aligned_writer.cpp src/io/bolt_mapped_ring.cpp)
    add_library(bolt::io_file ALIAS bolt_io_file)
    target_link_libraries(bolt_io_file PUBLIC bolt::core bolt::io bolt::file_read)
    target_include_directories(bolt_io_file PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
    bolt_apply_hardening(bolt_io_file)
    bolt_apply_simd(bolt_io_file ${BOLT_SIMD_TIER})
    target_link_libraries(bolt INTERFACE bolt::io_file)

    # bolt::weights — .boltw, the memory-mapped weight file models load at run
    # time (MAXX-102). bolt::torch_zip — the offline side: a PyTorch
    # checkpoint reader (STORED zip + restricted pickle, nothing executed) and
    # its conversion to .boltw. Separate targets so a runtime that loads
    # .boltw never links the checkpoint parser.
    add_library(bolt_weights STATIC src/io/bolt_weights.cpp)
    add_library(bolt::weights ALIAS bolt_weights)
    target_link_libraries(bolt_weights PUBLIC bolt::core bolt::io bolt::file_read)
    bolt_apply_hardening(bolt_weights)
    add_library(bolt_torch_zip STATIC
        src/io/bolt_torch_zip.cpp src/io/bolt_torch_pickle.cpp src/io/bolt_torch_convert.cpp)
    add_library(bolt::torch_zip ALIAS bolt_torch_zip)
    target_link_libraries(bolt_torch_zip PUBLIC bolt::weights bolt::kernels)
    bolt_apply_hardening(bolt_torch_zip)

    add_executable(bench_obs EXCLUDE_FROM_ALL benchmarks/bench_obs.cpp)
    target_link_libraries(bench_obs PRIVATE bolt::obs)
    add_executable(bench_mapped_ring EXCLUDE_FROM_ALL benchmarks/bench_mapped_ring.cpp)
    target_link_libraries(bench_mapped_ring PRIVATE bolt::io_file)
    bolt_apply_hardening(bench_mapped_ring)
endif()

# ---------------------------------------------------------------------------
# bolt::ribbon — Wave 20D.4 banded GF(2) Ribbon filter (Dillinger 2021).
# Pure-compute (no I/O); we promote the body to a single TU so callers
# don't have to redefine the construction kernel inline at every consumer.
# Header `bolt/bolt_ribbon.h` declares the API; this static lib carries
# `build` + `might_contain`.
# ---------------------------------------------------------------------------
# Default ON (not ${BOLT_IS_TOPLEVEL}): this target was unconditional before the
# switch existed, so ON keeps every consumer building exactly as it did. The
# switch is here so a consumer that only wants bolt::core can decline the cost.
option(BOLT_BUILD_RIBBON "Build bolt::ribbon banded GF(2) Ribbon filter" ON)

if(BOLT_BUILD_RIBBON)
    add_library(bolt_ribbon STATIC src/bolt_ribbon.cpp)
    add_library(bolt::ribbon ALIAS bolt_ribbon)
    target_link_libraries(bolt_ribbon PUBLIC bolt::core)
    target_include_directories(bolt_ribbon PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
    bolt_apply_hardening(bolt_ribbon)
    bolt_apply_simd(bolt_ribbon ${BOLT_SIMD_TIER})
    target_link_libraries(bolt INTERFACE bolt::ribbon)
endif()

# ---------------------------------------------------------------------------
# bolt::parse — compiled static library (ASCII numeric parsers).
# Header-only rules don't apply here: we want the magic-multiplier code
# in a single TU so it links once, not per consumer.
# ---------------------------------------------------------------------------
option(BOLT_BUILD_PARSE "Build bolt::parse compiled library" ${BOLT_IS_TOPLEVEL})

if(BOLT_BUILD_PARSE)
    add_library(bolt_parse STATIC src/parse/bolt_ascii.cpp src/parse/bolt_json.cpp src/parse/bolt_json_writer.cpp src/parse/bolt_json_canonical.cpp src/parse/bolt_yaml.cpp src/parse/bolt_jinja.cpp src/parse/bolt_jinja_ast.cpp src/parse/bolt_jinja_stmt.cpp src/parse/bolt_jinja_value.cpp src/parse/bolt_jinja_eval.cpp)
    add_library(bolt::parse ALIAS bolt_parse)
    target_link_libraries(bolt_parse PUBLIC bolt::core)
    target_include_directories(bolt_parse PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
    bolt_apply_hardening(bolt_parse)
    bolt_apply_simd(bolt_parse ${BOLT_SIMD_TIER})
    target_link_libraries(bolt INTERFACE bolt::parse)
endif()

# ---------------------------------------------------------------------------
# bolt::reactor — compiled static library: the native cross-platform async
# reactor (event loop + async I/O), hoisted from boltapi (STATION-78).
# A coroutine-based callback engine (bolt::api::core::async_io) with per-OS
# backends — IOCP (Windows), epoll + io_uring (Linux), kqueue (macOS) — plus a
# coroutine dispatcher (bolt::api::net::IODispatcher), a readiness event loop,
# and a turnkey TCP listener. Namespace stays bolt::api::* so boltapi consumes
# it unchanged. bolt's FIRST real-I/O target, hence opt-in and kept OUT of the
# bolt::bolt umbrella: consumers link bolt::reactor explicitly so pure-compute
# bolt users don't drag in ws2_32/mswsock.
# ---------------------------------------------------------------------------
option(BOLT_BUILD_REACTOR "Build bolt::reactor native async event loop / I/O" ${BOLT_IS_TOPLEVEL})

if(BOLT_BUILD_REACTOR)
    set(_bolt_reactor_sources
        src/api/core/async_io.cpp
        src/api/core/timer_queue.cpp
        src/api/core/logger.cpp
        src/api/core/worker_pool.cpp
        src/api/net/event_loop.cpp
        src/api/net/io_dispatcher.cpp
        src/api/net/io_cork.cpp
        src/api/net/coro_tcp_listener.cpp
        src/api/net/tcp_socket.cpp
        src/api/io/file.cpp
        src/api/io/io_scheduler.cpp)
    if(WIN32)
        list(APPEND _bolt_reactor_sources
            src/api/core/async_io_iocp.cpp
            src/api/net/event_loop_iocp.cpp)
    elseif(APPLE)
        list(APPEND _bolt_reactor_sources
            src/api/core/async_io_kqueue.cpp
            src/api/net/event_loop_kqueue.cpp)
    elseif(UNIX)
        list(APPEND _bolt_reactor_sources
            src/api/core/async_io_epoll.cpp
            src/api/core/async_io_uring.cpp
            src/api/net/event_loop_epoll.cpp)
    endif()

    add_library(bolt_reactor STATIC ${_bolt_reactor_sources})
    add_library(bolt::reactor ALIAS bolt_reactor)
    target_link_libraries(bolt_reactor PUBLIC bolt::core)
    target_include_directories(bolt_reactor PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
    target_compile_features(bolt_reactor PUBLIC cxx_std_20)
    if(WIN32)
        target_link_libraries(bolt_reactor PUBLIC ws2_32 mswsock)
    endif()
    bolt_apply_hardening(bolt_reactor)
endif()

# ---------------------------------------------------------------------------
# bolt::compute_idot — compiled static library: int8-ACTIVATION quantized
# GEMV (BLLM-14). Unlike the rest of bolt::compute (compile-time SIMD tier,
# header-only), this carries AVX2/AVX-512VNNI intrinsics + bolt's FIRST
# runtime CPUID probe + a one-time-init function-pointer table -- exactly the
# reasons bolt_compute.h's own banner gives for why IdotDispatch needs a .cpp
# and it does not. So it lives in a compiled TU set, modeled on bolt::parse.
#
# PER-SOURCE ISA flags (not a whole-target tier): scalar + dispatch compile at
# BASELINE so the runtime fallback + CPUID probe are SAFE on any CPU (a
# whole-target /arch:AVX512 would let the compiler emit AVX-512 into the
# "scalar" fallback and SIGILL on a non-AVX512 CPU -- a latent hazard in the
# boltllm source this ports from, deliberately fixed here). Only idot_avx2.cpp
# gets AVX2 and only idot_avx512vnni.cpp gets AVX512+VNNI. Note bolt's own
# AVX512 SIMD tier OMITS -mavx512vnni/-mfma on GCC/Clang (BoltCompileOptions),
# so the VNNI flags are spelled out explicitly per-source below.
#
# x86-ONLY target: the SIMD .cpp files are #if BOLT_ARCH_X86 (empty TUs on
# ARM) and the AVX flags are only applied on x86, so macos-arm / any ARM
# consumer builds a scalar-only path with no unsupported compiler flags.
# ---------------------------------------------------------------------------
option(BOLT_BUILD_COMPUTE_IDOT "Build bolt::compute_idot int8-activation GEMV kernels" ${BOLT_IS_TOPLEVEL})

if(BOLT_BUILD_COMPUTE_IDOT)
    add_library(bolt_compute_idot STATIC
        src/compute/idot_scalar.cpp
        src/compute/idot_avx2.cpp
        src/compute/idot_avx512vnni.cpp
        src/compute/idot_dispatch.cpp
        # f32/f16 float-activation SIMD GEMV (perf pass) -- same per-source-ISA
        # + runtime-CPUID-dispatch pattern as the IDOT kernels above, so it
        # rides in this same compiled library (compute_gemv.h is the public
        # surface).
        src/compute/gemv_scalar.cpp
        src/compute/gemv_avx2.cpp
        src/compute/gemv_avx512.cpp
        src/compute/gemv_dispatch.cpp)
    add_library(bolt::compute_idot ALIAS bolt_compute_idot)
    # Consumers retain core's configured ISA. These dispatchable translation
    # units must not inherit it: scalar/dispatch are baseline, and each SIMD
    # source receives only its explicit ISA below. Preserve shared layout and
    # feature definitions without importing core's native compiler options.
    target_link_libraries(bolt_compute_idot
        PRIVATE Threads::Threads
        INTERFACE bolt::core)
    target_compile_definitions(bolt_compute_idot PRIVATE
        $<TARGET_PROPERTY:bolt_core,INTERFACE_COMPILE_DEFINITIONS>)
    target_include_directories(bolt_compute_idot PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
    bolt_apply_hardening(bolt_compute_idot)

    # Derive an x86 flag from the target processor (bolt has no CMake arch
    # var; bolt_port.h's BOLT_ARCH_X86 is a C++ macro, not visible to CMake).
    # x86-64: "x86_64" (Linux/mac-intel), "AMD64" (Windows), "x86"/"i686"/
    # "i386" (32-bit). Everything else (arm64/aarch64/...) is non-x86.
    string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _bolt_proc_lower)
    if(_bolt_proc_lower MATCHES "^(x86_64|amd64|x86|i[3-6]86)$")
        set(BOLT_ARCH_IS_X86 TRUE)
    else()
        set(BOLT_ARCH_IS_X86 FALSE)
    endif()

    # Per-source ISA flags, x86 only. scalar/dispatch stay at baseline.
    if(BOLT_ARCH_IS_X86)
        if(MSVC)
            set_source_files_properties(src/compute/idot_avx2.cpp
                PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
            set_source_files_properties(src/compute/idot_avx512vnni.cpp
                PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
            # MSVC /arch:AVX2 enables AVX2+FMA+F16C intrinsics together;
            # /arch:AVX512 additionally enables the 512-bit + cvtph path.
            set_source_files_properties(src/compute/gemv_avx2.cpp
                PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
            set_source_files_properties(src/compute/gemv_avx512.cpp
                PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
        else()
            set_source_files_properties(src/compute/idot_avx2.cpp
                PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
            set_source_files_properties(src/compute/idot_avx512vnni.cpp
                PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mavx512f;-mavx512bw;-mavx512vnni")
            # -mf16c for the _mm256_cvtph_ps / _cvtsh_ss f16 upcasts.
            set_source_files_properties(src/compute/gemv_avx2.cpp
                PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
            set_source_files_properties(src/compute/gemv_avx512.cpp
                PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mavx512f")
        endif()
    endif()

    target_link_libraries(bolt INTERFACE bolt::compute_idot)
endif()

# ---------------------------------------------------------------------------
# bolt::vulkan — device/queue/memory scaffolding behind bolt::compute's
# reserved Vulkan device slot (BLLM-46). Compiled (not header-only) for the
# same reason as bolt::parse: Vulkan's C API + loader linkage doesn't suit
# a header-only inline function. Gated on CMake actually finding a Vulkan
# SDK (via find_package's standard FindVulkan module, which consults the
# VULKAN_SDK env var the LunarG installer sets) -- if none is found, this
# target is simply not built, and bolt::compute's Vulkan slot stays a
# hard-failing stub exactly as it is today. Never required for a build to
# succeed; every other consumer keeps working CPU-only regardless.
# ---------------------------------------------------------------------------
find_package(Vulkan QUIET)

# Default follows the same rule as every other optional compiled target
# (bolt::io / bolt::parse / bolt::ingest): ON only when bolt is the TOP-LEVEL
# project -- i.e. someone is building/testing bolt itself -- and the SDK is
# actually present. Availability is NOT need: a consumer that links bolt::bolt
# for bolt::core must never silently compile bolt::vulkan + a SPIR-V shader
# pipeline just because the dev box happens to have the LunarG SDK installed.
# Consumers that DO want it opt in explicitly with -DBOLT_BUILD_VULKAN=ON.
if(BOLT_IS_TOPLEVEL AND Vulkan_FOUND)
    set(BOLT_VULKAN_DEFAULT ON)
else()
    set(BOLT_VULKAN_DEFAULT OFF)
endif()
option(BOLT_BUILD_VULKAN "Build bolt::vulkan device/queue/memory scaffolding"
       ${BOLT_VULKAN_DEFAULT})

if(BOLT_BUILD_VULKAN AND NOT Vulkan_FOUND)
    message(WARNING "BOLT_BUILD_VULKAN requested but no Vulkan SDK found (set VULKAN_SDK) -- skipping bolt::vulkan")
    set(BOLT_BUILD_VULKAN OFF)
endif()

if(BOLT_BUILD_VULKAN)
    add_library(bolt_vulkan STATIC src/bolt_vulkan.cpp)
    add_library(bolt::vulkan ALIAS bolt_vulkan)
    target_link_libraries(bolt_vulkan PUBLIC bolt::core Vulkan::Vulkan)
    target_include_directories(bolt_vulkan PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
    bolt_apply_hardening(bolt_vulkan)
    target_link_libraries(bolt INTERFACE bolt::vulkan)

    # -------------------------------------------------------------------
    # BLLM-47: matmul+dequant compute shaders (F32/Int8/Int4/Int2), written
    # from scratch for OUR exact quant layout (low-nibble-first Int4,
    # separate per-row scale array) after reading llama.cpp's real
    # ggml-vulkan mul_mat_vec.comp design for transferable technique facts
    # (MIT-licensed; see the repo-root NOTICE file for the full
    # attribution) -- see each .comp file's own header comment for the
    # byte-packing details. Compiled to SPIR-V via glslc
    # at build time, then embedded as a C++ uint32_t array (glslc
    # -mfmt=c) so bolt::vulkan needs no runtime filesystem access to load
    # a shader -- CompileShaderToHeader.cmake does the wrapping.
    # -------------------------------------------------------------------
    find_program(Vulkan_GLSLC_EXECUTABLE glslc
                 HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
    # G2CHK-1309: glslangValidator is the fallback compiler (Homebrew and most
    # Linux distros ship it without glslc).
    find_program(Vulkan_GLSLANG_VALIDATOR_EXECUTABLE glslangValidator
                 HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
    if(NOT Vulkan_GLSLC_EXECUTABLE AND NOT Vulkan_GLSLANG_VALIDATOR_EXECUTABLE)
        message(WARNING "BOLT_BUILD_VULKAN is ON but neither glslc nor glslangValidator was found -- BLLM-47 shaders will not be embedded")
    else()
        set(BOLT_VULKAN_SHADERS_FOUND ON)
        set(_bolt_vulkan_shader_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/bolt/vulkan_shaders")
        file(MAKE_DIRECTORY "${_bolt_vulkan_shader_gen_dir}")
        # bolt_vulkan_embed_shader(<out-list-var> <src.comp> <name> <target-env> [included files])
        # Adds a build step compiling <src.comp> into
        # generated/bolt/vulkan_shaders/<name>.h (array k<name>_spv).
        function(bolt_vulkan_embed_shader out_var src name target_env)
            set(_out "${_bolt_vulkan_shader_gen_dir}/${name}.h")
            add_custom_command(
                OUTPUT "${_out}"
                COMMAND ${CMAKE_COMMAND}
                        "-DGLSLC=${Vulkan_GLSLC_EXECUTABLE}"
                        "-DGLSLANG=${Vulkan_GLSLANG_VALIDATOR_EXECUTABLE}"
                        -DTARGET_ENV=${target_env}
                        -DSRC=${src}
                        -DOUT=${_out}
                        -DVAR_NAME=k${name}_spv
                        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CompileShaderToHeader.cmake"
                DEPENDS "${src}" ${ARGN} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CompileShaderToHeader.cmake"
                COMMENT "Compiling ${name}.comp -> embedded SPIR-V header"
                VERBATIM
            )
            set(${out_var} ${${out_var}} "${_out}" PARENT_SCOPE)
        endfunction()
        set(_bolt_vulkan_shader_names matmul_dequant_f32 matmul_dequant_int8 matmul_dequant_int4 matmul_dequant_int2
                                       matmul_dequant_int8act_int8 matmul_dequant_int8act_int4
                                       matmul_dequant_int8act_int8_batched matmul_dequant_int8act_int4_batched
                                       rmsnorm       # BLLM-176 on-device RMSNorm
                                       elementwise   # BLLM-179 add/SwiGLU/GeGLU
                                       rope          # BLLM-177 rotate_half RoPE
                                       attention)    # BLLM-178 flash-style decode attention
        set(_bolt_vulkan_shader_headers "")
        foreach(_shader_name ${_bolt_vulkan_shader_names})
            bolt_vulkan_embed_shader(_bolt_vulkan_shader_headers
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${_shader_name}.comp" ${_shader_name} vulkan1.2)
        endforeach()
        add_custom_target(bolt_vulkan_shaders DEPENDS ${_bolt_vulkan_shader_headers})
        add_dependencies(bolt_vulkan bolt_vulkan_shaders)
        target_include_directories(bolt_vulkan PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>)
    endif()
endif()

# ---------------------------------------------------------------------------
# bolt::device -- the bolt::compute device layer (MAXX-106): Buf / Stream /
# op table per Device, with a CPU backend always and optional Metal and
# Vulkan backends (include/bolt/compute/device.h). Compiled (not header-only)
# because the GPU backends need Objective-C++ / the Vulkan loader; the CPU
# kernels themselves are inline in compute/cpu_backend.h.
#
# BOLT_BUILD_METAL (Apple only) puts the Metal backend into bolt::device and
# defines BOLT_WITH_METAL=1. Its MSL kernels are embedded as a source string
# and compiled at device_open with MTLMathModeSafe. Default ON only when bolt
# is the top-level project on Apple, the same rule as BOLT_BUILD_VULKAN.
# The Vulkan backend comes in with BOLT_BUILD_VULKAN (and a shader compiler)
# and defines BOLT_WITH_VULKAN=1. Neither is ever required.
# ---------------------------------------------------------------------------
option(BOLT_BUILD_DEVICE "Build bolt::device, the bolt::compute device layer" ${BOLT_IS_TOPLEVEL})
if(APPLE AND BOLT_IS_TOPLEVEL)
    set(BOLT_METAL_DEFAULT ON)
else()
    set(BOLT_METAL_DEFAULT OFF)
endif()
option(BOLT_BUILD_METAL "Build the Metal backend of bolt::device (Apple only)" ${BOLT_METAL_DEFAULT})
if(BOLT_BUILD_METAL AND NOT APPLE)
    message(WARNING "BOLT_BUILD_METAL needs Apple Metal; ignored on this platform")
    set(BOLT_BUILD_METAL OFF)
endif()

if(BOLT_BUILD_DEVICE)
    add_library(bolt_device STATIC
        src/compute/device/device.cpp
        src/compute/device/ops.cpp
        src/compute/device/nn_ops.cpp
        src/compute/device/cpu_backend.cpp
        src/compute/device/cpu_nn_ops.cpp
        src/compute/device/gpu_nn_plan.cpp)
    add_library(bolt::device ALIAS bolt_device)
    target_link_libraries(bolt_device PUBLIC bolt::core bolt::nn)
    target_include_directories(bolt_device PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
    set(_bolt_with_metal 0)
    set(_bolt_with_vulkan 0)

    if(BOLT_BUILD_METAL)
        enable_language(OBJCXX)
        # The .mm compiles with exactly the C++ flags of each configuration,
        # so a build that keeps asserts live in Release (the Gestalt land
        # gate, G2CHK-1313) keeps them live here too; CMake's OBJCXX
        # defaults would add -DNDEBUG on their own.
        foreach(_cfg IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
            set(CMAKE_OBJCXX_FLAGS_${_cfg} "${CMAKE_CXX_FLAGS_${_cfg}}")
        endforeach()
        set(_bolt_msl_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/metal")
        # <src>.metal -> bolt/metal_kernels/<src>_msl.h, a string named <var>.
        function(bolt_metal_embed_source src var)
            set(_path "${CMAKE_CURRENT_SOURCE_DIR}/src/compute/metal/${src}.metal")
            file(READ "${_path}" _bolt_msl_text)
            file(CONFIGURE OUTPUT "${_bolt_msl_dir}/bolt/metal_kernels/${src}_msl.h"
                 CONTENT "// Generated from src/compute/metal/@src@.metal; do not edit.\n#pragma once\nnamespace bolt::compute {\ninline constexpr const char @var@[] = R\"BOLTMSL(@_bolt_msl_text@)BOLTMSL\";\n}\n"
                 @ONLY)
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_path}")
        endfunction()
        bolt_metal_embed_source(device_basic kDeviceBasicMsl)
        bolt_metal_embed_source(nn_ops kNnOpsMsl)
        target_sources(bolt_device PRIVATE src/compute/metal/bolt_metal.mm src/compute/metal/metal_nn_ops.mm)
        set_source_files_properties(src/compute/metal/bolt_metal.mm src/compute/metal/metal_nn_ops.mm
                                    PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
        target_include_directories(bolt_device PRIVATE $<BUILD_INTERFACE:${_bolt_msl_dir}>)
        target_link_libraries(bolt_device PUBLIC "-framework Metal" "-framework Foundation")
        set(_bolt_with_metal 1)
    endif()

    if(BOLT_BUILD_VULKAN AND BOLT_VULKAN_SHADERS_FOUND)
        set(_bolt_device_vk_headers "")
        bolt_vulkan_embed_shader(_bolt_device_vk_headers
            "${CMAKE_CURRENT_SOURCE_DIR}/shaders/device/device_basic.comp" device_basic vulkan1.0)
        set(_bolt_nn_dir "${CMAKE_CURRENT_SOURCE_DIR}/shaders/nn")
        file(GLOB _bolt_nn_includes CONFIGURE_DEPENDS "${_bolt_nn_dir}/*.glsl")
        foreach(_kernel IN ITEMS gemm conv_pack conv norm_part norm_stats norm_apply layer_norm unary glu rows
                                 softmax attention copy permute)
            bolt_vulkan_embed_shader(_bolt_device_vk_headers
                "${_bolt_nn_dir}/nn_${_kernel}.comp" nn_${_kernel} vulkan1.0 ${_bolt_nn_includes})
        endforeach()
        add_custom_target(bolt_device_vulkan_shaders DEPENDS ${_bolt_device_vk_headers})
        add_dependencies(bolt_device bolt_device_vulkan_shaders)
        target_sources(bolt_device PRIVATE src/compute/vulkan/bolt_vk_backend.cpp)
        target_link_libraries(bolt_device PUBLIC bolt::vulkan)
        set(_bolt_with_vulkan 1)
    endif()

    target_compile_definitions(bolt_device PUBLIC
        BOLT_WITH_METAL=${_bolt_with_metal} BOLT_WITH_VULKAN=${_bolt_with_vulkan})
    bolt_apply_hardening(bolt_device)
    message(STATUS "bolt: device layer -- cpu=ON metal=${_bolt_with_metal} vulkan=${_bolt_with_vulkan}")
endif()

# ---------------------------------------------------------------------------
# bolt::models -- networks on bolt::device, weights from .boltw (MAXX-107:
# HTDemucs source separation).
option(BOLT_BUILD_MODELS "Build bolt::models, neural networks on bolt::device" ${BOLT_IS_TOPLEVEL})
if(BOLT_BUILD_MODELS AND TARGET bolt_device AND TARGET bolt_weights)
    add_library(bolt_models STATIC
        src/models/separation/htdemucs_config.cpp
        src/models/separation/htdemucs.cpp
        src/models/separation/separate.cpp)
    add_library(bolt::models ALIAS bolt_models)
    target_link_libraries(bolt_models PUBLIC bolt::device bolt::weights bolt::kernels)
    bolt_apply_hardening(bolt_models)
endif()

# ---------------------------------------------------------------------------
# bolt::rocm -- ROCm/HIP matmul+dequant kernel core behind bolt::compute's
# reserved ROCm device slot (BLLM-78).
#
# Checked 2026-07-16: no HIP_PATH, no hipcc, no ROCm install dir found on
# this dev box (AMD Ryzen AI Max+ 395 / Radeon 8060S, gfx1151) -- BLLM-90
# then found AMD's Windows HIP SDK officially lists gfx1151 as supported
# (reversing that finding); HIP SDK 7.1 installed 2026-07-17. bolt::rocm's
# kernel WAS validated for real against this box's actual GPU
# (F32/Int8/Int4/Int2, including the multi-row misaligned-stride
# regression case -- 50/50 checks pass) by invoking hipcc directly.
#
# UNLIKE bolt::vulkan above, this option DOES NOT auto-enable just because
# hipcc/clang++ are found (BLLM-92 finding): CMake's enable_language(HIP)
# does not currently link cleanly on Windows against this HIP SDK -- the
# HIP-language link step inherits an MSVC-style linker flag (/machine:x64)
# that plain clang++ (CMAKE_HIP_COMPILER) rejects, even with
# CMAKE_HIP_ARCHITECTURES/CMAKE_HIP_COMPILER_ROCM_ROOT/--rocm-path all
# supplied correctly (the COMPILE step succeeds; only the final link
# fails). enable_language(HIP) has no graceful-failure mode -- it hard-
# errors the ENTIRE configure, not just this target -- so auto-enabling
# here would break bolt's default `cmake -S . -B build` for anyone on a
# machine with HIP_PATH set (which the AMD installer sets as a PERSISTENT
# SYSTEM environment variable, confirmed on this exact box: every future
# shell has it, not just the one that ran the installer). Requires
# EXPLICIT `-DBOLT_BUILD_ROCM=ON` until the Windows CMake+HIP linking gap
# is resolved (a newer CMake/ROCm release, or a working
# CMAKE_HIP_LINK_EXECUTABLE override) -- passing it today will still fail
# the configure with the /machine:x64 error, this flag is a placeholder
# for whoever picks up that fix, not a currently-working opt-in.
# ---------------------------------------------------------------------------
find_program(BOLT_HIPCC_EXECUTABLE NAMES hipcc
             HINTS "$ENV{HIP_PATH}/bin" "$ENV{ROCM_PATH}/bin" /opt/rocm/bin)
# CMake's HIP language support rejects the hipcc WRAPPER script as
# CMAKE_HIP_COMPILER ("Use Clang directly, or let CMake pick a default" --
# found 2026-07-17 getting this working for real against this box's newly
# installed HIP SDK 7.1). The real compiler is clang++ in that same bin/
# directory (ROCm's HIP toolchain bundles its own Clang) -- hipcc itself is
# just a driver script around it. Probe for hipcc (a reliable "is a HIP SDK
# here at all" signal, matching how a human would check) but point CMake at
# clang++ directly for the actual compiler.
find_program(BOLT_HIP_CLANGXX_EXECUTABLE NAMES clang++
             HINTS "$ENV{HIP_PATH}/bin" "$ENV{ROCM_PATH}/bin" /opt/rocm/bin)

# Deliberately ALWAYS OFF by default, even when BOLT_IS_TOPLEVEL and both
# hipcc/clang++ are found (stronger than BOLT_BUILD_VULKAN's
# "top-level AND SDK found" rule above): confirmed 2026-07-17 on this exact
# box that enable_language(HIP) does not currently link cleanly on Windows
# against HIP SDK 7.1 even for a top-level bolt build with a real hipcc +
# clang++ present -- the HIP-language link step inherits an MSVC-style
# linker flag (/machine:x64) that plain clang++ rejects (the COMPILE step
# succeeds; only the final link fails; see the header comment above for the
# full diagnosis). enable_language(HIP) has no graceful-failure mode -- it
# hard-errors the ENTIRE configure, not just this target -- so any
# auto-enable rule here (even a narrower "top-level only" one) risks
# breaking bolt's own default `cmake -S . -B build` for whoever next builds
# it standalone on a box with a HIP SDK installed (which the AMD installer
# sets up via a PERSISTENT SYSTEM HIP_PATH env var, so this isn't a
# one-time-shell concern). Requires explicit `-DBOLT_BUILD_ROCM=ON` --
# which today will still fail the configure with the /machine:x64 error;
# this option is a placeholder for whoever fixes that Windows CMake+HIP
# linking gap (a newer CMake/ROCm release, or a working
# CMAKE_HIP_LINK_EXECUTABLE override), not a currently-working opt-in.
# Also note: a bare `set(BOLT_BUILD_ROCM ON)` after option() would silently
# override an explicit -DBOLT_BUILD_ROCM=OFF (set() beats the cache) --
# never do that; this block only ever narrows via the warning-guard below,
# never widens.
option(BOLT_BUILD_ROCM "Build bolt::rocm ROCm/HIP matmul+dequant kernel core (see the known Windows linking gap above before enabling)" OFF)

if(BOLT_BUILD_ROCM AND NOT (BOLT_HIPCC_EXECUTABLE AND BOLT_HIP_CLANGXX_EXECUTABLE))
    message(WARNING "BOLT_BUILD_ROCM requested but no hipcc/clang++ found (set HIP_PATH/ROCM_PATH) -- skipping bolt::rocm")
    set(BOLT_BUILD_ROCM OFF)
endif()

if(BOLT_BUILD_ROCM)
    # BLLM-99 FIX (2026-07-17): bypass CMake's native enable_language(HIP)
    # entirely, rather than fight it further -- confirmed with a minimal
    # isolated repro that CMake's own HIP-language integration is what's
    # broken here, not cross-toolchain linking itself:
    #   - Ninja generator: CMake's Windows-Clang-HIP.cmake platform file
    #     hard-refuses outright ("The current configuration mixes Clang and
    #     MSVC ... This is not supported") the moment CXX=MSVC and HIP=Clang
    #     coexist in one project -- a deliberate CMake-side same-toolchain-
    #     family check, not a bug to work around via flags.
    #   - VS generator: gets further (compile succeeds) before the HIP-
    #     language LINK step inherits an MSVC-style /machine:x64 flag plain
    #     clang++ rejects (the original symptom this ticket was filed for).
    #   - Proven separately (isolated repro, this box, 2026-07-17): a HIP
    #     kernel compiled DIRECTLY via clang++ (no enable_language(HIP) at
    #     all) produces a plain COFF .obj that MSVC's own link.exe links
    #     cleanly against MSVC-compiled host code -- ran for real on this
    #     box's GPU (hipMalloc/hipMemcpy/kernel dispatch/hipDeviceSynchronize,
    #     correct result). The object files and toolchains are NOT
    #     incompatible; only CMake's own HIP-language machinery's assumptions
    #     are.
    #
    # Fix: an add_custom_command invokes clang++ directly (same flags
    # BLLM-92's proven-working hipcc-direct validation used), producing a
    # plain .obj, archived into a .lib via MSVC's own lib.exe (already on
    # PATH -- bolt's build already requires it for cl.exe/link.exe), exposed
    # as an IMPORTED STATIC library the rest of the (MSVC-built) project
    # links against normally. No enable_language(HIP) call anywhere.
    if(DEFINED ENV{ROCM_PATH})
        set(_bolt_rocm_root "$ENV{ROCM_PATH}")
    else()
        set(_bolt_rocm_root "$ENV{HIP_PATH}")
    endif()
    # clang++ mishandles a space-containing --rocm-path on Windows
    # (confirmed BLLM-90/92) -- resolve the 8.3 short path so
    # "Program Files" never appears in the flag's value.
    if(WIN32)
        execute_process(
            COMMAND powershell -NoProfile -Command
                "(New-Object -ComObject Scripting.FileSystemObject).GetFolder('${_bolt_rocm_root}').ShortPath"
            OUTPUT_VARIABLE _bolt_rocm_root_short
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE _bolt_rocm_short_result)
        if(_bolt_rocm_short_result EQUAL 0 AND _bolt_rocm_root_short)
            set(_bolt_rocm_root "${_bolt_rocm_root_short}")
        endif()
    endif()

    set(_bolt_rocm_obj "${CMAKE_CURRENT_BINARY_DIR}/bolt_rocm_hip.obj")
    set(_bolt_rocm_lib "${CMAKE_CURRENT_BINARY_DIR}/bolt_rocm_hip.lib")

    find_program(BOLT_LIB_EXE_EXECUTABLE NAMES lib lib.exe)
    if(NOT BOLT_LIB_EXE_EXECUTABLE)
        message(WARNING "BOLT_BUILD_ROCM: lib.exe not found on PATH (needed to archive the "
                         "clang++-compiled bolt_rocm.cpp into a linkable .lib) -- skipping bolt::rocm. "
                         "Run from a Developer/VS environment (vcvarsall.bat) so lib.exe is on PATH.")
        set(BOLT_BUILD_ROCM OFF)
    endif()
endif()

if(BOLT_BUILD_ROCM)
    add_custom_command(
        OUTPUT "${_bolt_rocm_obj}"
        COMMAND "${BOLT_HIP_CLANGXX_EXECUTABLE}" -x hip -c
                "${CMAKE_CURRENT_SOURCE_DIR}/src/bolt_rocm.cpp"
                -o "${_bolt_rocm_obj}"
                --offload-arch=gfx1151
                "--rocm-path=${_bolt_rocm_root}"
                -O2 -DNDEBUG -std=c++20
                # BLLM-189: flush f32 denormals to zero. Coarse Int4 quant can
                # produce subnormal intermediates that hit the GPU's slow FP
                # path (measured ~6x decode slowdown on a real Int4 model);
                # FTZ is standard for inference kernels and never hurts.
                -fgpu-flush-denormals-to-zero
                -fms-runtime-lib=dll
                -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/bolt_rocm.cpp"
        COMMENT "BLLM-99: compiling bolt_rocm.cpp via clang++ HIP directly (bypassing enable_language(HIP))"
        VERBATIM)
    add_custom_command(
        OUTPUT "${_bolt_rocm_lib}"
        COMMAND "${BOLT_LIB_EXE_EXECUTABLE}" /nologo "/OUT:${_bolt_rocm_lib}" "${_bolt_rocm_obj}"
        DEPENDS "${_bolt_rocm_obj}"
        COMMENT "BLLM-99: archiving bolt_rocm_hip.obj into bolt_rocm_hip.lib"
        VERBATIM)
    add_custom_target(bolt_rocm_hip_build DEPENDS "${_bolt_rocm_lib}")

    add_library(bolt_rocm STATIC IMPORTED GLOBAL)
    set_target_properties(bolt_rocm PROPERTIES IMPORTED_LOCATION "${_bolt_rocm_lib}")
    add_dependencies(bolt_rocm bolt_rocm_hip_build)
    add_library(bolt::rocm ALIAS bolt_rocm)

    target_include_directories(bolt_rocm INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
    # amdhip64.lib -- the HIP runtime import library every bolt::rocm
    # consumer needs (hipMalloc/hipMemcpy/kernel-launch symbols).
    target_link_libraries(bolt_rocm INTERFACE "$ENV{HIP_PATH}/lib/amdhip64.lib")
    target_link_libraries(bolt INTERFACE bolt::rocm)
endif()

# ---------------------------------------------------------------------------
# bolt::cuda — NVIDIA/CUDA compute backend (BLLM-182). A near-1:1 mirror of
# bolt::rocm (CUDA and HIP are source-compatible). Unlike the ROCm block above
# (which needs a Windows clang++-direct workaround for the enable_language(HIP)
# /machine:x64 link gap), CUDA has first-class CMake support, so this uses the
# standard enable_language(CUDA) + CUDAToolkit path -- compiling bolt_cuda.cpp
# as a CUDA TU (LANGUAGE CUDA). OFF by default; requires an explicit
# -DBOLT_BUILD_CUDA=ON AND a real nvcc / CMAKE_CUDA_COMPILER. This dev box has
# no NVIDIA GPU / no CUDA toolkit, so it stays inert here (BLLM-182 open until
# validated on real hardware -- see bolt_cuda.h's status note).
# ---------------------------------------------------------------------------
option(BOLT_BUILD_CUDA "Build bolt::cuda CUDA/NVIDIA matmul+dequant + on-device-forward kernel core (needs nvcc; unvalidated -- see bolt_cuda.h)" OFF)

if(BOLT_BUILD_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(NOT CMAKE_CUDA_COMPILER)
        message(WARNING "BOLT_BUILD_CUDA requested but no CUDA compiler (nvcc) found -- skipping bolt::cuda")
        set(BOLT_BUILD_CUDA OFF)
    endif()
endif()

if(BOLT_BUILD_CUDA)
    enable_language(CUDA)
    add_library(bolt_cuda STATIC "${CMAKE_CURRENT_SOURCE_DIR}/src/bolt_cuda.cpp")
    # nvcc compiles bolt_cuda.cpp as CUDA (it uses <<<>>> launch syntax + __global__).
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/src/bolt_cuda.cpp"
                                PROPERTIES LANGUAGE CUDA)
    set_target_properties(bolt_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    add_library(bolt::cuda ALIAS bolt_cuda)
    target_include_directories(bolt_cuda PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
    # cudart -- the CUDA runtime (cudaMalloc/cudaMemcpy/kernel-launch symbols).
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        target_link_libraries(bolt_cuda PUBLIC CUDA::cudart)
    endif()
    target_link_libraries(bolt INTERFACE bolt::cuda)
endif()

# ---------------------------------------------------------------------------
# bolt::ingest — compiled static library (CSV loader).
# Delegates numeric parsing to bolt::parse; ships as a TU so the parser
# tables link once per binary instead of per consumer.
# ---------------------------------------------------------------------------
option(BOLT_BUILD_INGEST "Build bolt::ingest compiled library" ${BOLT_IS_TOPLEVEL})

# ---------------------------------------------------------------------------
# Optional codec libraries (lakehouse W1). Each is opt-in via find_package;
# default ON when found, OFF otherwise. When unavailable the codec .cpp still
# compiles (stubbed) and tests GTEST_SKIP. BOLT_HAS_* compile defs gate the
# library include + calls inside the .cpp.
# ---------------------------------------------------------------------------
find_package(zstd QUIET)
if(NOT zstd_FOUND)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(ZSTD_PC QUIET libzstd)
    endif()
endif()
if(zstd_FOUND OR ZSTD_PC_FOUND)
    option(BOLT_WITH_ZSTD "Build bolt codecs with libzstd" ON)
else()
    option(BOLT_WITH_ZSTD "Build bolt codecs with libzstd" OFF)
endif()

# Zstandard: ONE interface (bolt/ingest/bolt_zstd.h), implementation chosen here per direction.
# `reference` = libzstd, `bolt` = bolt's own (src/ingest/bolt_zstd_{enc,dec}.cpp). Decision
# 2026-11-17: the reference library everywhere until bolt's own is better. Every consumer of
# the one bolt::ingest target (marbledb, chukonu, boltapi, Gestalt2) gets this same choice.
set(BOLT_ZSTD_ENCODER "reference" CACHE STRING "zstd encoder behind bolt_zstd.h: reference | bolt")
set(BOLT_ZSTD_DECODER "reference" CACHE STRING "zstd decoder behind bolt_zstd.h: reference | bolt")
set_property(CACHE BOLT_ZSTD_ENCODER PROPERTY STRINGS reference bolt)
set_property(CACHE BOLT_ZSTD_DECODER PROPERTY STRINGS reference bolt)
# Windows has no system libzstd (vcpkg `zstd` is the route to the reference there), so the
# fallback defaults ON for it: an MSVC build without libzstd configures and uses bolt's own.
# Everywhere else a missing libzstd is a configure error.
if(WIN32)
    set(_bolt_zstd_fallback_default ON)
else()
    set(_bolt_zstd_fallback_default OFF)
endif()
option(BOLT_ZSTD_ALLOW_FALLBACK
       "Use bolt's own zstd where `reference` is selected but libzstd is not available"
       ${_bolt_zstd_fallback_default})
foreach(_dir ENCODER DECODER)
    if(NOT BOLT_ZSTD_${_dir} STREQUAL "reference" AND NOT BOLT_ZSTD_${_dir} STREQUAL "bolt")
        message(FATAL_ERROR "BOLT_ZSTD_${_dir}='${BOLT_ZSTD_${_dir}}': must be reference or bolt")
    endif()
    set(BOLT_ZSTD_${_dir}_EFFECTIVE "${BOLT_ZSTD_${_dir}}")
    if(BOLT_ZSTD_${_dir} STREQUAL "reference" AND NOT BOLT_WITH_ZSTD AND BOLT_BUILD_INGEST)
        if(BOLT_ZSTD_ALLOW_FALLBACK)
            message(WARNING "BOLT_ZSTD_${_dir}=reference but libzstd is not available "
                            "(not found, or BOLT_WITH_ZSTD=OFF): falling back to bolt's own "
                            "(BOLT_ZSTD_ALLOW_FALLBACK=ON)")
            set(BOLT_ZSTD_${_dir}_EFFECTIVE "bolt")
        else()
            message(FATAL_ERROR "BOLT_ZSTD_${_dir}=reference needs libzstd, which is not available "
                                "(not found by find_package / pkg-config, or BOLT_WITH_ZSTD=OFF). "
                                "Install libzstd, or set -DBOLT_ZSTD_${_dir}=bolt, or allow the "
                                "fallback with -DBOLT_ZSTD_ALLOW_FALLBACK=ON.")
        endif()
    endif()
endforeach()
message(STATUS "bolt zstd: encoder=${BOLT_ZSTD_ENCODER_EFFECTIVE} decoder=${BOLT_ZSTD_DECODER_EFFECTIVE} "
               "stream-decoder=bolt libzstd=${BOLT_WITH_ZSTD}")

# Prefer static archives for third-party codecs/crypto when both forms exist.
# OFF for developer builds (system shared libs, security updates); ON for
# redistributable artifacts, where a shared dependency either has to be
# vendored in by auditwheel/delocate or is simply missing on the user's box.
option(BOLT_PREFER_STATIC_DEPS
       "Link third-party deps (zstd/lz4/zlib) statically where possible" OFF)

find_package(ZLIB QUIET)
if(ZLIB_FOUND)
    option(BOLT_WITH_ZLIB "Build bolt codecs with zlib" ON)
else()
    option(BOLT_WITH_ZLIB "Build bolt codecs with zlib" OFF)
endif()

find_package(lz4 QUIET)
if(NOT lz4_FOUND)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(LZ4_PC QUIET liblz4)
    endif()
endif()
if(lz4_FOUND OR LZ4_PC_FOUND)
    option(BOLT_WITH_LZ4 "Build bolt codecs with liblz4" ON)
else()
    option(BOLT_WITH_LZ4 "Build bolt codecs with liblz4" OFF)
endif()

if(BOLT_BUILD_INGEST)
    if(NOT BOLT_BUILD_PARSE)
        message(FATAL_ERROR "BOLT_BUILD_INGEST requires BOLT_BUILD_PARSE=ON")
    endif()
    add_library(bolt_ingest STATIC
        src/ingest/bolt_csv.cpp
        src/ingest/bolt_csv_split.cpp
        src/ingest/bolt_json_rows.cpp
        src/ingest/bolt_text_values.cpp
        src/ingest/bolt_lz4_raw.cpp
        src/ingest/bolt_deflate.cpp
        src/ingest/bolt_zstd_enc.cpp
        src/ingest/bolt_parquet_meta.cpp
        src/ingest/bolt_parquet_pageindex.cpp
        src/ingest/bolt_parquet_bloom.cpp
        src/ingest/bolt_parquet_read.cpp
        src/ingest/bolt_parquet_read_nested.cpp
        src/ingest/bolt_parquet_variant.cpp
        src/ingest/bolt_parquet_schema_tree.cpp
        src/ingest/bolt_parquet_source.cpp
        src/ingest/bolt_parquet_write.cpp
        src/ingest/bolt_arrow_ipc.cpp
        src/ingest/bolt_arrow_ipc_reader.cpp
        src/ingest/bolt_arrow_ipc_reader_schema.cpp
        src/ingest/bolt_arrow_ipc_reader_batch.cpp
        src/ingest/bolt_avro.cpp
        src/ingest/bolt_inflate.cpp
        src/ingest/bolt_protobuf.cpp
        src/ingest/bolt_otlp_common.cpp
        src/ingest/bolt_otlp_logs.cpp
        src/ingest/bolt_otlp_spans.cpp
        src/ingest/bolt_otlp_batch.cpp
        src/ingest/bolt_otlp_metrics.cpp
        src/ingest/bolt_otlp_metric_names.cpp
        src/ingest/bolt_roaring.cpp
        src/ingest/bolt_zstd.cpp
        src/ingest/bolt_zstd_dec.cpp
        src/ingest/bolt_zstd_stream.cpp
        src/ingest/bolt_gzip.cpp
        src/ingest/bolt_lz4.cpp)
    add_library(bolt::ingest ALIAS bolt_ingest)
    target_link_libraries(bolt_ingest PUBLIC bolt::core bolt::parse PRIVATE bolt::file_read)
    target_include_directories(bolt_ingest PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
    bolt_apply_hardening(bolt_ingest)
    bolt_apply_simd(bolt_ingest ${BOLT_SIMD_TIER})

    foreach(_dir ENCODER DECODER)
        if(BOLT_ZSTD_${_dir}_EFFECTIVE STREQUAL "reference")
            target_compile_definitions(bolt_ingest PRIVATE BOLT_ZSTD_${_dir}_REFERENCE=1)
        else()
            target_compile_definitions(bolt_ingest PRIVATE BOLT_ZSTD_${_dir}_REFERENCE=0)
        endif()
    endforeach()
    if(BOLT_WITH_ZSTD)
        target_compile_definitions(bolt_ingest PRIVATE BOLT_HAS_ZSTD=1)
        # BOLT_PREFER_STATIC_DEPS: link the STATIC archive when one exists, so
        # the codec is baked into the consumer binary and there is no external
        # .so/.dylib at runtime. This is what makes a redistributable artifact
        # (a Python wheel, a tarballed CLI) genuinely standalone WITHOUT
        # dropping the feature: auditwheel/delocate then have nothing to vendor
        # because there is no shared dependency left to find.
        # Default OFF so ordinary developer builds keep the system's shared
        # library and its security updates.
        if(BOLT_PREFER_STATIC_DEPS AND TARGET zstd::libzstd_static)
            target_link_libraries(bolt_ingest PRIVATE zstd::libzstd_static)
        elseif(TARGET zstd::libzstd_shared)
            target_link_libraries(bolt_ingest PRIVATE zstd::libzstd_shared)
        elseif(TARGET zstd::libzstd_static)
            target_link_libraries(bolt_ingest PRIVATE zstd::libzstd_static)
        elseif(TARGET zstd::libzstd)
            target_link_libraries(bolt_ingest PRIVATE zstd::libzstd)
        elseif(ZSTD_PC_FOUND)
            target_include_directories(bolt_ingest PRIVATE ${ZSTD_PC_INCLUDE_DIRS})
            # Absolute-path form (…_LINK_LIBRARIES), not bare "-lzstd": a keg-only
            # Homebrew zstd is not on clang's default link path (same fix as LZ4 below).
            if(ZSTD_PC_LINK_LIBRARIES)
                target_link_libraries(bolt_ingest PRIVATE ${ZSTD_PC_LINK_LIBRARIES})
            else()
                target_link_libraries(bolt_ingest PRIVATE ${ZSTD_PC_LIBRARIES})
                target_link_directories(bolt_ingest PRIVATE ${ZSTD_PC_LIBRARY_DIRS})
            endif()
        endif()
    endif()
    if(BOLT_WITH_ZLIB)
        target_compile_definitions(bolt_ingest PRIVATE BOLT_HAS_ZLIB=1)
        target_link_libraries(bolt_ingest PRIVATE ZLIB::ZLIB)
    endif()
    if(BOLT_WITH_LZ4)
        target_compile_definitions(bolt_ingest PRIVATE BOLT_HAS_LZ4=1)
        # Static first when BOLT_PREFER_STATIC_DEPS — see the zstd block above.
        if(BOLT_PREFER_STATIC_DEPS AND TARGET LZ4::lz4_static)
            target_link_libraries(bolt_ingest PRIVATE LZ4::lz4_static)
        elseif(TARGET lz4::lz4)
            target_link_libraries(bolt_ingest PRIVATE lz4::lz4)
        elseif(TARGET LZ4::lz4_shared)
            target_link_libraries(bolt_ingest PRIVATE LZ4::lz4_shared)
        elseif(LZ4_PC_FOUND)
            target_include_directories(bolt_ingest PRIVATE ${LZ4_PC_INCLUDE_DIRS})
            # Static preference for the PKG-CONFIG path too. Homebrew's lz4
            # ships no CMake config at all, so the LZ4::lz4_static branch above
            # can never fire there and pkg-config hands back the .dylib by
            # absolute path — which is how a "static" build still ended up with
            # an external liblz4 dependency. Look for the sibling archive in
            # pkg-config's own library dirs and link that instead when present.
            if(BOLT_PREFER_STATIC_DEPS)
                find_library(BOLT_LZ4_STATIC_LIB
                    NAMES liblz4.a lz4_static
                    PATHS ${LZ4_PC_LIBRARY_DIRS}
                    NO_DEFAULT_PATH)
            endif()
            if(BOLT_PREFER_STATIC_DEPS AND BOLT_LZ4_STATIC_LIB)
                message(STATUS "bolt: lz4 STATIC ${BOLT_LZ4_STATIC_LIB}")
                target_link_libraries(bolt_ingest PRIVATE ${BOLT_LZ4_STATIC_LIB})
            else()
            # Use the absolute-path form (…_LINK_LIBRARIES), not the bare
            # names (…_LIBRARIES → "-llz4"): for a keg-only lz4 (Homebrew) the
            # bare name propagates to consumers with no -L search dir and the
            # final link fails. Fall back to bare names + link dirs if the
            # absolute-path var is empty on this CMake/pkg-config.
            # PRIVATE, not PUBLIC. bolt_ingest is a STATIC library, so CMake
            # records its PRIVATE link deps as $<LINK_ONLY:...> in
            # INTERFACE_LINK_LIBRARIES — they still reach a consumer's final
            # link line, which is the behaviour the note above wanted. PUBLIC
            # additionally put them in the consumer's *usage* interface for no
            # benefit.
            #
            # HONEST LIMITATION for a SHIPPED bolt: this branch only runs when
            # lz4 was found by pkg-config and NOT as a CMake config package, and
            # in that case the path baked into bolt-targets.cmake is an absolute
            # build-machine path (e.g. /opt/homebrew/...). That is fine for an
            # in-tree build and wrong for a binary handed to someone else. A
            # distributable bolt should be configured against a CMake-config lz4
            # (giving the lz4::lz4 branch above) or with -DBOLT_WITH_LZ4=OFF.
            # The check further down warns when this combination is about to be
            # installed rather than letting it ship silently.
            set(BOLT_LZ4_VIA_PKGCONFIG_ABSPATH ON)
            if(LZ4_PC_LINK_LIBRARIES)
                target_link_libraries(bolt_ingest PRIVATE ${LZ4_PC_LINK_LIBRARIES})
            else()
                target_link_libraries(bolt_ingest PRIVATE ${LZ4_PC_LIBRARIES})
                target_link_directories(bolt_ingest PRIVATE ${LZ4_PC_LIBRARY_DIRS})
            endif()
            endif()
        endif()
    endif()

    target_link_libraries(bolt INTERFACE bolt::ingest)
endif()

# ---------------------------------------------------------------------------
# bolt::crypto — compiled static library (lakehouse W1). Self-contained
# SHA-256 + HMAC-SHA256 + AWS SigV4 signing (zero external dependency), plus
# the Noise XX handshake + ChaCha20-Poly1305 AEAD (noise.cpp), whose X25519 /
# AEAD math is OpenSSL 3.x EVP — gated on OpenSSL being found below.
# ---------------------------------------------------------------------------
# All three default ON: they were unconditional before these switches existed,
# so ON preserves every consumer's build exactly. See the consistency check
# below -- bolt::lakehouse genuinely cannot link without crypto/net/parse.
option(BOLT_BUILD_CRYPTO    "Build bolt::crypto (SigV4 + Noise XX + Ed25519)" ON)
option(BOLT_BUILD_NET       "Build bolt::net (TLS + HTTP client)"             ON)
# DEFAULT follows BOLT_BUILD_PARSE rather than being a flat ON. lakehouse
# requires crypto + net + parse (enforced below). crypto and net also default
# ON, but parse defaults to ${BOLT_IS_TOPLEVEL} — so with plain defaults a
# `add_subdirectory(bolt)` embedder got LAKEHOUSE=ON and PARSE=OFF and the
# configure died on an impossible combination it never asked for. Every
# embedder in this family had to know to force PARSE=ON first, which is exactly
# the kind of undocumented handshake that makes a library hard to consume.
# An EXPLICIT -DBOLT_BUILD_LAKEHOUSE=ON with parse off still errors below: that
# request really is impossible, and silently flipping a switch the caller set
# is worse than saying so.
option(BOLT_BUILD_LAKEHOUSE "Build bolt::lakehouse (Delta + Iceberg + catalogs + object stores)" ${BOLT_BUILD_PARSE})

# bolt::lakehouse links bolt::crypto (SigV4), bolt::net (HTTP/TLS for the REST
# catalogs) and bolt::parse (fionn JSON). Fail loudly on an impossible combo
# rather than silently flipping a switch the caller explicitly set -- an
# unbuildable request is a programmer error, and a confusing "target bolt::net
# not found" 300 lines later is worse than saying so here.
if(BOLT_BUILD_LAKEHOUSE)
    set(_bolt_lh_missing "")
    if(NOT BOLT_BUILD_CRYPTO)
        list(APPEND _bolt_lh_missing "BOLT_BUILD_CRYPTO")
    endif()
    if(NOT BOLT_BUILD_NET)
        list(APPEND _bolt_lh_missing "BOLT_BUILD_NET")
    endif()
    if(NOT BOLT_BUILD_PARSE)
        list(APPEND _bolt_lh_missing "BOLT_BUILD_PARSE")
    endif()
    if(_bolt_lh_missing)
        string(REPLACE ";" ", " _bolt_lh_missing_str "${_bolt_lh_missing}")
        message(FATAL_ERROR
            "BOLT_BUILD_LAKEHOUSE=ON requires: ${_bolt_lh_missing_str}. "
            "Either enable them, or pass -DBOLT_BUILD_LAKEHOUSE=OFF if you "
            "don't need Delta/Iceberg.")
    endif()
endif()

if(BOLT_BUILD_CRYPTO)
    add_library(bolt_crypto STATIC src/crypto/sigv4.cpp src/crypto/noise.cpp
                src/crypto/ed25519.cpp src/crypto/sha1.cpp)
    add_library(bolt::crypto ALIAS bolt_crypto)
    target_link_libraries(bolt_crypto PUBLIC bolt::core)
    target_include_directories(bolt_crypto PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
    bolt_apply_hardening(bolt_crypto)
    target_link_libraries(bolt INTERFACE bolt::crypto)
endif()

# .th -> .boltw converter (MAXX-102); offline tool, needs sha256.
if(BOLT_IS_TOPLEVEL AND TARGET bolt_torch_zip AND TARGET bolt_crypto)
    add_executable(bolt_weights_convert tools/bolt_weights_convert.cpp)
    target_link_libraries(bolt_weights_convert PRIVATE bolt::torch_zip bolt::crypto)
    bolt_apply_hardening(bolt_weights_convert)
endif()

# ---------------------------------------------------------------------------
# bolt::lakehouse — compiled static library (lakehouse W1 foundations):
# ObjectStore (filesystem + S3-stub) + Catalog (filesystem). Depends on
# bolt::crypto for SigV4. Delta/Iceberg read/write land in later waves.
# ---------------------------------------------------------------------------
# bolt::lakehouse declaration moved below bolt::net (W6 catalogs link bolt::net).

# ---------------------------------------------------------------------------
# bolt::net — TLS client (OpenSSL 3.x, TLS 1.3 only).
# Static lib so the OpenSSL link lives in one TU; consumers (boltapi,
# MQTT, S3) link bolt::net to get bolt::net::TlsSocket. Toggle off if
# OpenSSL is unavailable; the header still compiles via stubs.
# ---------------------------------------------------------------------------
# Static-first for OpenSSL as well (BOLT_PREFER_STATIC_DEPS). FindOpenSSL
# reads OPENSSL_USE_STATIC_LIBS at find time, so it MUST be set before the
# find_package below — setting it afterwards silently does nothing and you get
# libssl/libcrypto as shared dependencies of a supposedly standalone artifact.
#
# Static crypto is a deliberate trade for a redistributable build: the binary
# stops depending on the user having OpenSSL 3.x (it frequently does not, or
# has 1.1), at the cost of owning CVE patching — a vendored libcrypto does not
# receive the OS's security updates, so an OpenSSL advisory means re-releasing.
if(BOLT_PREFER_STATIC_DEPS)
    set(OPENSSL_USE_STATIC_LIBS TRUE)
endif()
# A build tree outlives the OpenSSL it was configured against: Homebrew keeps
# only the newest keg, so an upgrade (openssl@4 4.0.3 -> 4.1.0) deletes the
# Cellar path FindOpenSSL cached. FindOpenSSL trusts its cached variables, so
# OpenSSL_FOUND stays TRUE, but it creates OpenSSL::SSL / OpenSSL::Crypto only
# when the library file EXISTS, and every link site below then fails with
# "target was not found". That refused the G2CHK-1350 marbledb pin bump on a
# landing clone. Drop a cached path that is gone so the search runs again.
foreach(_bolt_ossl_var OPENSSL_INCLUDE_DIR OPENSSL_CRYPTO_LIBRARY OPENSSL_SSL_LIBRARY)
    if(DEFINED CACHE{${_bolt_ossl_var}} AND NOT "$CACHE{${_bolt_ossl_var}}" STREQUAL ""
       AND NOT "$CACHE{${_bolt_ossl_var}}" MATCHES "-NOTFOUND$"
       AND NOT EXISTS "$CACHE{${_bolt_ossl_var}}")
        message(STATUS "bolt: cached ${_bolt_ossl_var}=$CACHE{${_bolt_ossl_var}} "
                       "no longer exists; searching for OpenSSL again")
        unset(${_bolt_ossl_var} CACHE)
    endif()
endforeach()
unset(_bolt_ossl_var)
find_package(OpenSSL 3.0 QUIET)
# Report what was RESOLVED, not what was requested. Saying "STATIC" merely
# because the preference is on is a lie whenever only a .so exists (EPEL's
# openssl3 on manylinux is exactly that case), and a build log that misreports
# its own linkage is worse than a silent one.
if(OpenSSL_FOUND)
    if(OPENSSL_CRYPTO_LIBRARY MATCHES "\\.a$")
        message(STATUS "bolt: OpenSSL static  ${OPENSSL_CRYPTO_LIBRARY}")
    elseif(BOLT_PREFER_STATIC_DEPS)
        message(STATUS "bolt: OpenSSL SHARED (no static archive found) "
                       "${OPENSSL_CRYPTO_LIBRARY} -- the artifact will need it "
                       "vendored in by auditwheel/delocate")
    endif()
endif()

# If the caller ASKED for TLS and OpenSSL 3.x is not here, fail — do not
# silently build a TLS-less artifact. Every OpenSSL link site is guarded by
# `BOLT_WITH_TLS AND OpenSSL_FOUND`, so an explicit -DBOLT_WITH_TLS=ON with no
# OpenSSL used to produce a binary WITHOUT TLS and no diagnostic at all.
#
# That is how the wheels came to differ by platform: macOS runners have
# Homebrew OpenSSL 3.x, while manylinux_2_28 ships only 1.1.1k (3.x lives in
# EPEL as openssl3-devel), so the same -DBOLT_WITH_TLS=ON produced a
# TLS-capable macOS wheel and a TLS-less Linux one. Two different products from
# one flag, discovered only by dumping symbols out of the built artifact.
if(BOLT_WITH_TLS AND NOT OpenSSL_FOUND)
    message(FATAL_ERROR
        "BOLT_WITH_TLS=ON but OpenSSL >= 3.0 was not found. Install it (on "
        "manylinux_2_28: yum install -y epel-release openssl3-devel, then pass "
        "-DOPENSSL_ROOT_DIR=/usr/lib64/openssl3), or pass -DBOLT_WITH_TLS=OFF "
        "to build without TLS deliberately.")
endif()
if(OpenSSL_FOUND)
    option(BOLT_WITH_TLS "Build bolt::net with OpenSSL 3.x TLS client" ON)
else()
    option(BOLT_WITH_TLS "Build bolt::net with OpenSSL 3.x TLS client" OFF)
endif()

# bolt::crypto's Noise XX (X25519 + ChaCha20-Poly1305) needs OpenSSL EVP.
# Without it, noise.cpp compiles to explicit-failure stubs (returns false)
# so the link still succeeds; SigV4 stays dependency-free either way.
# Guarded on BOLT_BUILD_CRYPTO: the target only exists when it's enabled.
if(BOLT_BUILD_CRYPTO AND BOLT_WITH_TLS AND OpenSSL_FOUND)
    target_compile_definitions(bolt_crypto PUBLIC BOLT_WITH_TLS=1)
    target_link_libraries(bolt_crypto PUBLIC OpenSSL::Crypto)
endif()

if(BOLT_BUILD_NET)
add_library(bolt_net STATIC src/net/bolt_tls.cpp src/net/bolt_http_client.cpp src/net/bolt_udp.cpp
            src/net/bolt_udp_batch.cpp)
add_library(bolt::net ALIAS bolt_net)
target_link_libraries(bolt_net PUBLIC bolt::core)
target_include_directories(bolt_net PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
bolt_apply_hardening(bolt_net)
if(BOLT_WITH_TLS AND OpenSSL_FOUND)
    target_compile_definitions(bolt_net PUBLIC BOLT_WITH_TLS=1)
    target_link_libraries(bolt_net PUBLIC OpenSSL::SSL OpenSSL::Crypto)
endif()
if(WIN32)
    target_link_libraries(bolt_net PUBLIC ws2_32)
endif()
target_link_libraries(bolt INTERFACE bolt::net)
endif()  # BOLT_BUILD_NET

# ---------------------------------------------------------------------------
# bolt::lakehouse (W1 foundations + W6 catalogs). Depends on bolt::net for
# the HTTP client + TLS used by the Iceberg REST / Unity / Glue / Polaris /
# Nessie / Gravitino catalogs, and bolt::parse for fionn JSON.
# ---------------------------------------------------------------------------
if(BOLT_BUILD_LAKEHOUSE)
add_library(bolt_lakehouse STATIC
    src/lakehouse/object_store_filesystem.cpp
    src/lakehouse/object_store_s3.cpp
    src/lakehouse/object_store_range_cache.cpp
    src/lakehouse/object_store_prefix.cpp
    src/lakehouse/object_store_s3_uri.cpp
    src/lakehouse/object_store_pinned.cpp
    src/lakehouse/object_store_azure.cpp
    src/lakehouse/object_store_gcs.cpp
    src/lakehouse/object_store_compat.cpp
    src/lakehouse/object_store_prefetch.cpp
    src/lakehouse/catalog_filesystem.cpp
    src/lakehouse/catalog_iceberg_rest.cpp
    src/lakehouse/catalog_hive_metastore.cpp
    src/lakehouse/catalog_unity.cpp
    src/lakehouse/catalog_unity_rest.cpp
    src/lakehouse/catalog_glue.cpp
    src/lakehouse/catalog_glue_ext.cpp
    src/lakehouse/catalog_polaris.cpp
    src/lakehouse/catalog_nessie.cpp
    src/lakehouse/catalog_gravitino.cpp
    src/lakehouse/iceberg_transform.cpp
    src/lakehouse/iceberg_transform_values.cpp
    src/lakehouse/iceberg_metadata.cpp
    src/lakehouse/iceberg_schema.cpp
    src/lakehouse/iceberg_schema_match.cpp
    src/lakehouse/iceberg_metadata_io.cpp
    src/lakehouse/iceberg_snapshot.cpp
    src/lakehouse/iceberg_manifest.cpp
    src/lakehouse/iceberg_object_graph.cpp
    src/lakehouse/iceberg_manifest_avro.cpp
    src/lakehouse/iceberg_partition.cpp
    src/lakehouse/iceberg_write_batch.cpp
    src/lakehouse/iceberg_json_value.cpp
    src/lakehouse/iceberg_partition_values.cpp
    src/lakehouse/iceberg_statistics.cpp
    src/lakehouse/iceberg_stats_store.cpp
    src/lakehouse/iceberg_parquet_stats.cpp
    src/lakehouse/iceberg_delete_file.cpp
    src/lakehouse/iceberg_deletion_vector.cpp
    src/lakehouse/iceberg_scan.cpp
    src/lakehouse/iceberg_writer.cpp
    src/lakehouse/iceberg_metadata_writer.cpp
    src/lakehouse/iceberg_manifest_writer.cpp
    src/lakehouse/iceberg_data_file_writer.cpp
    src/lakehouse/iceberg_compaction.cpp
    src/lakehouse/iceberg_dml_read.cpp
    src/lakehouse/iceberg_expire.cpp
    src/lakehouse/iceberg_branches_tags.cpp
    src/lakehouse/iceberg_view.cpp
    src/lakehouse/iceberg_delete_writer.cpp
    src/lakehouse/delta_log.cpp
    src/lakehouse/delta_snapshot.cpp
    src/lakehouse/delta_deletion_vector.cpp
    src/lakehouse/delta_column_mapping.cpp
    src/lakehouse/delta_generated_column.cpp
    src/lakehouse/delta_cdf.cpp
    src/lakehouse/delta_checkpoint.cpp
    src/lakehouse/delta_scan.cpp
    src/lakehouse/delta_writer.cpp
    src/lakehouse/delta_update.cpp
    src/lakehouse/delta_delete.cpp
    src/lakehouse/delta_dv_writer.cpp
    src/lakehouse/delta_merge.cpp
    src/lakehouse/delta_restore.cpp
    src/lakehouse/delta_optimize.cpp
    src/lakehouse/delta_vacuum.cpp
    src/lakehouse/delta_checkpoint_write.cpp
    src/lakehouse/scan_optimizer.cpp
    src/lakehouse/column_pruning.cpp
    src/lakehouse/predicate_pushdown.cpp
    src/lakehouse/dv_inline_filter.cpp
    src/lakehouse/simd_scan.cpp
    src/lakehouse/parallel_scan.cpp)
add_library(bolt::lakehouse ALIAS bolt_lakehouse)
target_link_libraries(bolt_lakehouse PUBLIC bolt::core bolt::crypto bolt::net)
target_link_libraries(bolt_lakehouse PUBLIC bolt::file_read)
if(TARGET bolt::parse)
    target_link_libraries(bolt_lakehouse PUBLIC bolt::parse)
endif()
if(TARGET bolt::ingest)
    target_link_libraries(bolt_lakehouse PUBLIC bolt::ingest)
endif()
target_include_directories(bolt_lakehouse PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
bolt_apply_hardening(bolt_lakehouse)
# W7: GCS RS256 signing uses OpenSSL EVP.
#
# Gated on BOLT_WITH_TLS as well as OpenSSL_FOUND — the other two OpenSSL
# link sites (bolt_crypto, bolt_net) already are, and this one being the odd
# one out made BOLT_WITH_TLS=OFF a lie: with OpenSSL merely PRESENT on the
# build machine, lakehouse still linked libcrypto and still defined
# BOLT_WITH_TLS=1 while the option said OFF. Consumers that turn TLS off to
# keep OpenSSL out of a redistributable artifact got it anyway, decided by
# what happened to be installed on the builder.
#
# Concretely: chukonu's wheels set BOLT_WITH_TLS=OFF precisely so
# auditwheel/delocate has no libssl/libcrypto to vendor, and
# THIRD-PARTY-NOTICES lists OpenSSL under "Components NOT in this build".
# On a macOS runner with Homebrew OpenSSL this shipped libcrypto inside the
# wheel while documenting its absence. The manylinux container has no
# OpenSSL, so Linux wheels were clean and the divergence stayed invisible.
#
# object_store_gcs.cpp already guards every OpenSSL use with
# `#if defined(BOLT_WITH_TLS)` and gcs.h documents "Returns 0 if
# BOLT_WITH_TLS is OFF", so the signer degrades to an explicit runtime
# failure exactly as designed — this only stops the CMake from contradicting
# the option.
if(BOLT_WITH_TLS AND OpenSSL_FOUND)
    target_compile_definitions(bolt_lakehouse PRIVATE BOLT_WITH_TLS=1)
    target_link_libraries(bolt_lakehouse PRIVATE OpenSSL::Crypto)
endif()
target_link_libraries(bolt INTERFACE bolt::lakehouse)
endif()  # BOLT_BUILD_LAKEHOUSE

# ---------------------------------------------------------------------------
# bolt::ybolt — Y CRDT runtime adapter (ycpp + bolt::Arena).
# Header-only; builds only when ycpp::headers is present. Provides
# `bolt::ybolt::BoltArenaAllocator` (satisfies ycpp::Allocator), type
# aliases (DeleteSet / StructStore / DecodedUpdate over the bolt arena),
# and a `make_doc(arena, client_id)` helper once ycpp W3 ships. The seam
# is policy-based templates — every alloc inlines through bolt::Arena.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
add_executable(test_bolt_sbe_codegen EXCLUDE_FROM_ALL tests/test_bolt_sbe_codegen.cpp)
target_link_libraries(test_bolt_sbe_codegen PRIVATE bolt::core)
bolt_apply_hardening(test_bolt_sbe_codegen)
add_executable(test_bolt_exact_depth EXCLUDE_FROM_ALL tests/test_bolt_exact_depth.cpp)
target_link_libraries(test_bolt_exact_depth PRIVATE bolt::bolt)
bolt_apply_hardening(test_bolt_exact_depth)
add_executable(test_bolt_exact_ioc EXCLUDE_FROM_ALL tests/test_bolt_exact_ioc.cpp)
target_link_libraries(test_bolt_exact_ioc PRIVATE bolt::bolt)
bolt_apply_hardening(test_bolt_exact_ioc)
add_executable(test_bolt_book EXCLUDE_FROM_ALL tests/test_bolt_book.cpp)
target_link_libraries(test_bolt_book PRIVATE bolt::core)
bolt_apply_hardening(test_bolt_book)
add_executable(test_bolt_byte_reader EXCLUDE_FROM_ALL tests/test_bolt_byte_reader.cpp)
target_link_libraries(test_bolt_byte_reader PRIVATE bolt::bolt)
bolt_apply_hardening(test_bolt_byte_reader)
add_executable(test_bolt_sbe EXCLUDE_FROM_ALL tests/test_bolt_sbe.cpp)
target_link_libraries(test_bolt_sbe PRIVATE bolt::core)
bolt_apply_hardening(test_bolt_sbe)

if(BOLT_BUILD_TESTS)
    # Every registered CTest executable must exist after the default test build.
    set_target_properties(test_bolt_sbe_codegen test_bolt_exact_depth
        test_bolt_exact_ioc test_bolt_book test_bolt_byte_reader test_bolt_sbe
        PROPERTIES EXCLUDE_FROM_ALL FALSE)
    add_test(NAME test_bolt_sbe_codegen COMMAND test_bolt_sbe_codegen)
    add_test(NAME test_bolt_exact_depth COMMAND test_bolt_exact_depth)
    add_test(NAME test_bolt_exact_ioc COMMAND test_bolt_exact_ioc)
    add_test(NAME test_bolt_book COMMAND test_bolt_book)
    add_test(NAME test_bolt_byte_reader COMMAND test_bolt_byte_reader)
    add_test(NAME test_bolt_sbe COMMAND test_bolt_sbe)
    enable_testing()
    include(BoltGTest)
    add_subdirectory(tests)
endif()

# ybolt is added AFTER the tests block on purpose. ybolt/tests links
# GTest::gtest / GTest::gtest_main, and those targets are defined by
# include(BoltGTest) above — with ybolt added first, a build with
# BOLT_BUILD_TESTS=ON and ycpp present referenced GTest before it existed.
# That never fired in practice (bolt standalone has no ycpp, and Gestalt2
# forces BOLT_BUILD_TESTS=OFF), which is exactly why it survived; it would
# have fired the moment someone built bolt's tests inside a superproject that
# supplies ycpp. Still before the install block, so `if(TARGET bolt_ybolt)`
# there still sees it.
# Dual-mode ycpp resolution. Previously this ONLY tested for an
# already-defined target, so ybolt could be built exclusively inside a
# superproject that had already added ycpp — a standalone bolt could not
# produce bolt::ybolt even with ycpp fully installed and on
# CMAKE_PREFIX_PATH (measured: the target was simply absent). That matters
# more than it looks, because bolt::ybolt is the binding consumers actually
# link; the parent-supplied case was the only one that worked.
#
# bolt vendors nothing — it has no .gitmodules — so there is no third
# "vendored submodule" branch here as there is in marbledb/boltapi/chukonu.
# ycpp is either supplied by a parent or found as an installed package.
if(NOT TARGET ycpp::headers AND NOT TARGET ycpp::ycpp)
    find_package(ycpp QUIET)
    if(ycpp_FOUND)
        message(STATUS "bolt: ycpp found as an installed package -- building bolt::ybolt")
    endif()
else()
    message(STATUS "bolt: ycpp supplied by the enclosing project -- building bolt::ybolt")
endif()

# G2GRAPH-42: ybolt/CMakeLists.txt's own `install(DIRECTORY ...)` (gated on
# BOLT_INSTALL) reads CMAKE_INSTALL_INCLUDEDIR, which GNUInstallDirs defines --
# but that include used to happen 23 lines below, in the "Install + export"
# section, AFTER add_subdirectory(ybolt) already ran. The variable was empty
# for ybolt's own install() call, which CMake rejects outright: "install
# DIRECTORY given no DESTINATION!" -- a hard configure-time error, not a
# missing-header footgun, but only when BOLT_INSTALL=ON and ycpp is present
# together (the "standalone bolt built for export, with ybolt" case), which is
# exactly why it survived: no existing build exercised that combination.
# GNUInstallDirs only sets cache variables and has no other ordering
# dependency in this file, so it is safe to include this early.
include(GNUInstallDirs)

if(TARGET ycpp::headers OR TARGET ycpp::ycpp)
    add_subdirectory(ybolt)
else()
    message(STATUS
        "bolt: ycpp not present -- bolt::ybolt will NOT be built. Install ycpp "
        "and set CMAKE_PREFIX_PATH, or add it before bolt in a superproject.")
endif()

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
if(BOLT_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# ---------------------------------------------------------------------------
# Install + export
# ---------------------------------------------------------------------------
# Gated. These rules used to be unconditional, which is wrong in two ways for
# an embedded build: a superproject acquires install rules it never asked for,
# and — under scikit-build's cmake-install packaging — the static archives land
# inside the Python wheel. It also matters for correctness here: bolt_ybolt is
# only exportable once ycpp is an exported package, so a superproject that
# supplies ycpp via add_subdirectory must not try to export it.
# (GNUInstallDirs is included earlier, above add_subdirectory(ybolt) -- see
# the G2GRAPH-42 comment there. include() is idempotent, but there is nothing
# left here that needs a second copy.)
include(CMakePackageConfigHelpers)

if(BOLT_INSTALL)

# `.inc` as well as `.h`. bolt has two .inc files and they are #include'd BY
# headers (bolt_groupby.h pulls bolt_groupby_twopass.inc), so a *.h-only filter
# produced an installed bolt that looked complete — 248 of 250 files — and then
# failed in any consumer that reached the groupby path:
#   fatal error: 'bolt/join/bolt_groupby_twopass.inc' file not found
# Found by chukonu, not by bolt's own consumer test, because that test only
# touched bolt_arena.h. A partial header install is worse than none: it passes
# every check that counts files or asks whether install succeeded.
install(FILES ${BOLT_OBS_GENERATED}/bolt/obs/obs_config.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/bolt/obs)
install(DIRECTORY include/bolt
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.h" PATTERN "*.inc"
)

# Every optional target is included only if it was actually CREATED, tested by
# `if(TARGET ...)` rather than by re-deriving its option. The previous list
# named bolt_ribbon / bolt_net / bolt_crypto / bolt_lakehouse unconditionally
# even though each is option-gated, so `-DBOLT_BUILD_NET=OFF` made
# install(TARGETS) hard-error at configure on a target that does not exist.
# Re-deriving the option is what caused that; asking whether the target exists
# cannot drift from the code that creates it.
#
# bolt_reactor was missing from this list entirely, with no comment. That is
# not cosmetic: boltapi links bolt::reactor, so an INSTALLED bolt could never
# satisfy boltapi. bolt_ybolt was likewise absent — its own CMakeLists claims
# "its install set is independent", but no such install set exists anywhere.
set(_bolt_exportable
    bolt_core bolt_kernels bolt_join bolt_wire bolt_arrow bolt_interop bolt_thread bolt_datetime bolt_unicode bolt_obs bolt bolt_nn
    bolt_entropy bolt_ribbon bolt_net bolt_crypto bolt_lakehouse
    bolt_io bolt_io_file bolt_weights bolt_torch_zip bolt_file_read bolt_parse bolt_reactor bolt_vulkan bolt_device bolt_models bolt_ingest bolt_compute_idot
    bolt_ybolt)
## BLLM-99: bolt_rocm is an IMPORTED target (built via a direct clang++
## invocation, not enable_language(HIP) -- see that block's own comment) --
## install(TARGETS) does not support imported targets ("given target
## bolt_rocm which does not exist"), so it is deliberately NOT added to
## the install list. A consumer wanting to install bolt::rocm's own
## artifact would need to install "${_bolt_rocm_lib}" as a FILE, not a
## TARGET -- not needed for this repo's own build+test use, so not added.
set(_bolt_install_targets "")
foreach(_bolt_t IN LISTS _bolt_exportable)
    if(TARGET ${_bolt_t})
        list(APPEND _bolt_install_targets ${_bolt_t})
    endif()
endforeach()
# The five header-only targets always exist; if one is missing the list above
# has a typo and a consumer would discover it as a missing target much later.
foreach(_bolt_t IN ITEMS bolt_core bolt_kernels bolt_join bolt_wire bolt_arrow bolt)
    if(NOT TARGET ${_bolt_t})
        message(FATAL_ERROR "bolt: core target ${_bolt_t} missing from the build")
    endif()
endforeach()

# ONE VOCABULARY. Without EXPORT_NAME, `install(EXPORT ... NAMESPACE bolt::)`
# exports bolt::bolt_core / bolt::bolt_net / bolt::bolt_ingest, while
# add_subdirectory gives bolt::core / bolt::net / bolt::ingest. Only bolt::bolt
# coincided. A consumer written against one resolution mode then fails to
# configure against the other, which is a silent trap for anyone linking an
# installed bolt. Every alias in this file is `bolt::` + the target name with
# its `bolt_` prefix stripped (verified for all of them), so deriving EXPORT_NAME the
# same way keeps the two spellings identical by construction.
foreach(_bolt_t IN LISTS _bolt_install_targets)
    string(REGEX REPLACE "^bolt_" "" _bolt_export_name "${_bolt_t}")
    set_target_properties(${_bolt_t} PROPERTIES EXPORT_NAME ${_bolt_export_name})
endforeach()

install(TARGETS ${_bolt_install_targets}
    EXPORT bolt-targets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(EXPORT bolt-targets
    FILE      bolt-targets.cmake
    NAMESPACE bolt::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/bolt
)

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/bolt-config-version.cmake
    VERSION       ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

# ---------------------------------------------------------------------------
# Feature summary. bolt::core + kernels/join/wire/arrow are header-only and
# always available; everything below is a compiled target you can decline with
# -DBOLT_BUILD_<X>=OFF. Printed so a consumer can SEE what they're paying for
# rather than discovering it in a link line.
# ---------------------------------------------------------------------------
message(STATUS "bolt: compiled targets -- "
               "io=${BOLT_BUILD_IO} ribbon=${BOLT_BUILD_RIBBON} "
               "parse=${BOLT_BUILD_PARSE} ingest=${BOLT_BUILD_INGEST} "
               "crypto=${BOLT_BUILD_CRYPTO} net=${BOLT_BUILD_NET} "
               "lakehouse=${BOLT_BUILD_LAKEHOUSE} "
               "vulkan=${BOLT_BUILD_VULKAN} rocm=${BOLT_BUILD_ROCM} "
               "compute_idot=${BOLT_BUILD_COMPUTE_IDOT}")

# Whether ybolt actually got built — bolt-config.cmake.in find_dependency's
# ycpp only in that case.
if(TARGET bolt_ybolt)
    set(BOLT_HAS_YBOLT ON)
else()
    set(BOLT_HAS_YBOLT OFF)
endif()

configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/bolt-config.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/bolt-config.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/bolt
)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/bolt-config.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/bolt-config-version.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/bolt
)

# An lz4 resolved only via pkg-config bakes an absolute build-machine path into
# bolt-targets.cmake (see the BOLT_WITH_LZ4 block). That is invisible until
# someone unpacks the package on a different machine, so say it out loud at the
# moment the package is about to be produced.
if(BOLT_LZ4_VIA_PKGCONFIG_ABSPATH)
    message(WARNING
        "bolt: lz4 was found only via pkg-config, so bolt-targets.cmake will "
        "carry an absolute path from THIS machine. Fine for a local build; for "
        "a distributable package configure against a CMake-config lz4 or use "
        "-DBOLT_WITH_LZ4=OFF.")
endif()

endif()  # BOLT_INSTALL
