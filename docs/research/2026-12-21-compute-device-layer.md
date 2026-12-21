# bolt::compute device layer: CPU, Metal and Vulkan behind one op table (MAXX-106)

2026-12-21. Ticket MAXX-106 (epic MAXX-101, Bolt-native stem separation). Groundwork for MAXX-108 (Metal)
and MAXX-109 (Vulkan). Plan: music-maxxing `docs/research/2026-12-21-stems-pure-cpp.md`.

## KB check

`kb_ask` "Bolt compute device layer GPU backends Metal Vulkan decisions" (text leg only; the vector leg was
down): no Bolt decision on compute devices exists. Related, not binding: bolt
`docs/research/perf-pass-gpu-simd-findings.md`, chukonu `docs/research/46-gpu-compute-tier.md`, the Gestalt2
pin commit c35db3df2814 that pins the GPU back-ends OFF in consumers. Venus decision 160 (Metal is the native
Mac path, no MoltenVK features) is the house precedent followed here. G2CHK-1309 (Bolt's Vulkan tests run
nowhere because glslc is missing) is addressed in part: see "Vulkan" below.

## What landed

| File | What |
|---|---|
| `include/bolt/compute/device.h` | `DeviceCtx`, `Buf`, `Stream`, `OpRecord`, `DeviceOps`, discovery, buffers, streams, determinism contract |
| `include/bolt/compute/device_limits.h` | every cap: 512 ops per stream, 6 buffers / 12 ints / 4 floats per op, 2^31 elements per op, 4 MiB staging, 120 s wait |
| `include/bolt/compute/ops.h` + `src/compute/device/ops.cpp` | `stream_record` (all validation) and the recorders `op_fill_f32`, `op_axpy_f32`, `op_add_f32`, `op_mul_f32` |
| `include/bolt/compute/cpu_backend.h` + `src/compute/device/cpu_backend.cpp` | CPU backend; kernels inline; morsels on the `Scheduler` |
| `include/bolt/compute/metal_backend.h` + `src/compute/metal/bolt_metal.mm` + `device_basic.metal` | Metal backend (Objective-C++, ARC, no metal-cpp) |
| `include/bolt/compute/vulkan_backend.h` + `src/compute/vulkan/bolt_vk_backend.cpp` + `shaders/device/device_basic.comp` | Vulkan backend on `bolt::vulkan::Context` |
| `bolt_tensor.h` | `Device::Metal = 4`, appended (CPU..ROCm keep 0..3) |
| `bolt_vulkan.h/.cpp` | native-handle accessors; `VK_KHR_portability_enumeration` / `VK_KHR_portability_subset` when offered |
| `cmake/CompileShaderToHeader.cmake` | glslangValidator fallback when glslc is missing; per-shader target env |
| `tests/test_compute_device.cpp` | every compiled backend against the CPU |

CMake: target `bolt::device` (option `BOLT_BUILD_DEVICE`, default on when Bolt is top level). The Metal
backend is inside it when `BOLT_BUILD_METAL` (Apple only, default on when top level), defining
`BOLT_WITH_METAL=1`; the Vulkan backend when `BOLT_BUILD_VULKAN` and a shader compiler are found, defining
`BOLT_WITH_VULKAN=1`. Consumers that add Bolt as a subdirectory get neither unless they ask, the same rule
`BOLT_BUILD_VULKAN` already follows.

## Shape

Same pattern as `bolt_compute.h`: no virtuals. `device_open` fills `DeviceCtx::ops`, a table of function
pointers (buffer calls, stream calls, and `op[OpKind]`), once. A null `op[kind]` means the backend has no
kernel; the recorder returns `Unsupported` at record time. Nothing falls back to another device inside a call;
the caller picks the device, `device_probe` says what is compiled and present.

A `Stream` is a fixed array of `OpRecord`s (heap-allocated once by `stream_create`, ~115 KiB). Recording only
validates and copies a record. `stream_submit` hands the list to the backend in order:

- CPU: runs each op during submit; ops of at least 2 x 65536 elements split into 65536-element morsels on the
  `Scheduler` given at open; with no scheduler or one worker they run inline on the caller (the 1-worker rule).
  Submit must not be called from one of that scheduler's own workers.
- Metal: one `MTLCommandBuffer`, one serial compute encoder (Metal orders dispatches and tracks the hazards),
  a completion handler signalling a per-stream dispatch semaphore; `stream_wait` waits on it with the timeout.
- Vulkan: one `VkCommandBuffer` per stream: a leading barrier (host / transfer / earlier compute writes made
  visible), per op a descriptor set from the stream's pool, push constants, a dispatch and a compute->compute
  barrier, then a barrier to host reads; one fence per submit.

Buffers are bound whole on both GPUs, and element offsets travel in push constants / `setBytes`, so neither
Metal's offset alignment nor Vulkan's `minStorageBufferOffsetAlignment` applies to any op.

`BufMode::Shared` is host-visible and read in place by the device (Metal `StorageModeShared`; Vulkan
`HOST_VISIBLE|HOST_COHERENT`, persistently mapped). `BufMode::DeviceLocal` may be GPU-only (Metal
`StorageModePrivate`; Vulkan device-local), and `buf_write`/`buf_read` then copy through a 4 MiB staging buffer
owned by the context, chunk by chunk, synchronously. `buf_wrap_host` wraps caller memory without a copy on the
CPU and on Metal (`newBufferWithBytesNoCopy`; pointer page-aligned, page-rounded length must be mapped, as an
mmap'd `.boltw` file is). Vulkan returns `Unsupported`: zero-copy import needs
`VK_EXT_external_memory_host`, which MoltenVK and many drivers lack.

A `DeviceCtx` and its streams are used from one thread at a time.

## Determinism

- Same device + same build + same inputs gives the same bits, at any CPU worker count. Kernels keep a fixed
  reduction order and tile order, never reduce with atomics, and never let threadgroup, subgroup or worker
  count change a result: GPU kernels walk their range grid-stride, so the group count (capped at 65535)
  changes only who computes an element.
- Metal compiles its kernels at open with `MTLMathModeSafe` (`fastMathEnabled = NO` before macOS 15).
  Vulkan kernels use no subgroup operations and `precise` on their results.
- Across devices only a tolerance is promised, op by op. For the four ops here: fill, add and mul are exactly
  rounded on every backend (Vulkan spec: `OpFAdd`/`OpFMul` correctly rounded; MSL safe math: correctly
  rounded) and are tested bit-equal to the CPU. axpy is `fma(a, x, y)`: one rounding on the CPU (`std::fma`)
  and on Metal (`fma`, correctly rounded), tested bit-equal; Vulkan's precision table lets `fma` round twice,
  so it is tested to 1 ulp (MoltenVK gives the fused result in practice).
- GPUs may flush denormals; the tests use normal-range data, and the contract says so.

## Vulkan on macOS, and G2CHK-1309

The Homebrew Vulkan loader (1.4.357 here) enumerates MoltenVK only when the instance sets
`VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR`. Before this change `bolt::vulkan::available()` was false on
every Mac and all 24 `test_bolt_vulkan` cases skipped. `create_instance` now enables
`VK_KHR_portability_enumeration` when the loader lists it, and device creation enables
`VK_KHR_portability_subset` when the device lists it (the spec requires that). Nothing changes on drivers
that do not offer them. With that, `test_bolt_vulkan` runs and passes 24/24 on the M5 Max through MoltenVK.

The shader build had a hard dependency on `glslc`; Homebrew and most distros ship `glslangValidator` alone.
`CompileShaderToHeader.cmake` now uses `glslangValidator -V -x` when `glslc` is absent and wraps the words in
braces, and takes a target env per shader (the device-layer shader is SPIR-V 1.0 / `vulkan1.0`, matching
`Context`'s API version). The Gestalt land gate still configures Bolt with `-DBOLT_BUILD_VULKAN=OFF`
(`scripts/land_gate.py`); turning it on there is a Gestalt2 change and is left for G2CHK-1309 itself.

MoltenVK is for tests only. The production Mac path is Metal (Venus decision 160); the Vulkan target is
Linux and Windows GPUs.

## Adding an op (for the NN kernels, MAXX-104/105/107)

1. Append an `OpKind` in `device.h` (values are append-only) before `Count`.
2. Add a recorder in `ops.h` built on `stream_record`; put shape/stride integers in `OpRecord::i`, scalars
   in `OpRecord::f`, up to 6 buffers in `bufs`. `stream_record` already checks device, bounds (`n` elements
   from each buffer's offset) and support; ops whose buffers are not all `n` long set `n` to the work count
   and check their own extents.
3. CPU: implement in `cpu_backend` and set `ops.op[kind]`; split work into fixed tiles so the result does not
   depend on the worker count.
4. Metal: add the kernel to a `.metal` file, its name to the kernel table in `bolt_metal.mm`, an encode
   function, and set `ops.op[kind]`.
5. Vulkan: add a `.comp` under `shaders/device/` (or `shaders/nn/`), embed it with
   `bolt_vulkan_embed_shader`, add a kernel id and an encode function. The descriptor layout already has 6
   storage-buffer bindings and a 128-byte push-constant range.
6. Add the op to `test_compute_device.cpp` against a double-precision reference.

## Measured (M5 Max, RelWithDebInfo, `test_compute_device`)

These are test timings, not benchmarks: a 16.8M-element fill + add (two 67 MB buffers) runs end to end,
including upload and checking, in ~0.2 s on each backend; two runs of the 4-op chained program on 70k
elements, uploads and read-backs included, take 2 ms (CPU), 11 ms (Metal), 31 ms (Vulkan via MoltenVK). No
GPU throughput claim is made here; MAXX-108/109 add `bench_*` for the real kernels.

## Not done here

- NN ops (gemm, conv, norms, attention): MAXX-104/105 on the CPU, MAXX-108/109 on the GPUs.
- F16 buffers in kernels (`DeviceCaps::fp16` is reported; no op uses it yet).
- A low-priority Metal queue: Metal has no queue priority API; the submitting thread's QoS applies.
- Wiring Metal/Vulkan into the old `bolt_compute.h` GEMV table: unchanged, as the ticket asks.
