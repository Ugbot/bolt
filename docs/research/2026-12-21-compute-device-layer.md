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

A `Stream` is a fixed array of `OpRecord`s (heap-allocated once by `stream_create`, ~160 KiB). Recording only
validates and copies a record. `stream_submit` hands the list to the backend in order:

- CPU: runs each op during submit; ops of at least 2 x 65536 elements split into 65536-element morsels on the
  `Scheduler` given at open; with no scheduler or one worker they run inline on the caller (the 1-worker rule).
  Submit must not be called from one of that scheduler's own workers.
- Metal: one `MTLCommandBuffer`, one serial compute encoder (Metal orders dispatches and tracks the hazards),
  a completion handler signalling a per-stream dispatch semaphore; `stream_wait` waits on it with the timeout.
- Vulkan: one `VkCommandBuffer` per stream: a leading barrier (host / transfer / earlier compute writes made
  visible), per op a descriptor set from the stream's pool, push constants, a dispatch and a compute->compute
  barrier, then a barrier to host reads; one fence per submit.

Metal binds buffers whole and passes element offsets in `setBytes`. Vulkan (MAXX-112) binds each argument as
the sub-range the op touches, its start aligned down to `minStorageBufferOffsetAlignment`, and passes element
offsets from that start: binding whole with `VK_WHOLE_SIZE` is invalid once a buffer passes
`maxStorageBufferRange` (spec minimum 128 MiB, 4 GiB on MoltenVK), and the stems plan keeps all weights in one
blob. `caps.max_binding_bytes` (that limit less the alignment slack; 0 on CPU and Metal) caps the bytes one op
addresses in one buffer, and the recorder refuses a larger range with `Unsupported`.
`DeviceOpenOptions::max_binding_bytes` lowers the cap to stand in for a stricter driver.

`BufMode::Shared` is host-visible and read in place by the device (Metal `StorageModeShared`; Vulkan
`HOST_VISIBLE|HOST_COHERENT`, persistently mapped). `BufMode::DeviceLocal` may be GPU-only (Metal
`StorageModePrivate`; Vulkan device-local), and `buf_write`/`buf_read` then copy through a 4 MiB staging buffer
owned by the context, chunk by chunk, synchronously. `buf_wrap_host` wraps caller memory without a copy on the
CPU and on Metal (`newBufferWithBytesNoCopy`; pointer page-aligned, page-rounded length must be mapped, as an
mmap'd `.boltw` file is). Vulkan returns `Unsupported`: zero-copy import needs
`VK_EXT_external_memory_host`, which MoltenVK and many drivers lack.

A `DeviceCtx` and its streams are used from one thread at a time (device.h, "Threads"). Threads may take turns,
but calls must not overlap: the backends share one queue, one staging buffer and `ctx->error`. Every call that
touches the context takes an atomic busy flag; an overlapping call returns `BadState` and does nothing
(MAXX-112). A caller that shares a device across threads (the stems worker beside anything else) serialises
around it or opens a context per thread.

Timeouts (MAXX-112): `stream_wait` waits at most `ctx->wait_timeout_ns` (`DeviceOpenOptions::wait_timeout_ns`,
`device_set_wait_timeout`, default 120 s). A wait that times out leaves the stream `Submitted`, since the
device still owns its command buffer, descriptor pool and fence: it cannot be recorded into or resubmitted,
and `stream_reset` waits again and returns `Timeout` rather than handing back a busy stream. `stream_destroy`
waits once more and leaks the device objects if the device still has them. Vulkan staging copies follow the
same rule: a timed-out copy is waited out before the staging buffer or its command buffer is touched.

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
  and on Metal (`fma`, correctly rounded), tested bit-equal. Vulkan's precision table lets GLSL `fma` round
  twice (an `OpFMul` then an `OpFAdd`), which is thousands of ulp off where `a*x` nearly cancels `y` (14043
  ulp on the original test data). So the Vulkan kernel does not call `fma`: it computes the correctly rounded
  result from adds and multiplies (Dekker two-product, Knuth two-sum, rounding to odd; Boldo and Melquiond,
  "Emulation of FMA and correctly rounded sums: proved algorithms using rounding to odd", IEEE TC 2008), valid
  while the low half of `a*x` is a normal float (`|a*x| >= 2^-102`). It is tested bit-equal on every backend,
  including on cancelling data, and the host mirror of the algorithm is checked against `std::fma` on 2.2
  million cases (MAXX-112; an earlier 200 million case scratch run found no difference). MoltenVK maps GLSL
  `fma` to Metal's fused `fma`, so tests there could never have caught the double rounding.
- GPUs may flush denormals; the tests use normal-range data, and the contract says so.

## Vulkan on macOS, and G2CHK-1309

The Homebrew Vulkan loader (1.4.357 here) enumerates MoltenVK only when the instance sets
`VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR`. Before this change `bolt::vulkan::available()` was false on
every Mac and all 24 `test_bolt_vulkan` cases skipped. `create_instance` now enables
`VK_KHR_portability_enumeration` when the loader lists it, and device creation enables
`VK_KHR_portability_subset` when the device lists it (the spec requires that). On a Vulkan 1.0 instance that
extension needs the instance extension `VK_KHR_get_physical_device_properties2`, which the instance now enables
when offered (MAXX-112; a portability device without it is refused). Nothing changes on drivers that do not
offer them. `bolt::vulkan::set_validation(true)` turns on `VK_LAYER_KHRONOS_validation` with an error counter
when installed; `test_compute_device` runs every Vulkan case under it and fails on any error, since MoltenVK
tolerates invalid usage that other drivers do not. With that, `test_bolt_vulkan` runs and passes 24/24 on the M5 Max through MoltenVK.

The shader build had a hard dependency on `glslc`; Homebrew and most distros ship `glslangValidator` alone.
`CompileShaderToHeader.cmake` now uses `glslangValidator -V -x` when `glslc` is absent and wraps the words in
braces, and takes a target env per shader (the device-layer shader is SPIR-V 1.0 / `vulkan1.0`, matching
`Context`'s API version). The Gestalt land gate still configures Bolt with `-DBOLT_BUILD_VULKAN=OFF`
(`scripts/land_gate.py`); turning it on there is a Gestalt2 change and is left for G2CHK-1309 itself.

MoltenVK is for tests only. The production Mac path is Metal (Venus decision 160); the Vulkan target is
Linux and Windows GPUs.

## NN ops (added 2026-12-23)

`nn_ops.h` adds 18 kinds: Gemm, Conv2d, ConvTranspose2d, GroupNorm, LayerNorm, Gelu, Sigmoid, Tanh, Glu, Scale,
ScaleRows, ScaleCols, AddRows, AddCols, Softmax, Attention, Copy, Permute. The CPU backend implements all of them on
`bolt::nn` (`cpu_nn_ops.cpp`), Metal too since MAXX-108 (`2026-12-24-nn-ops-gpu.md`); Vulkan leaves the slots null, so recording
one there returns `Unsupported` until MAXX-109. (`eng_kb` was down, HTTP 502, when this was written.)

- `OpRecord::i` holds the op's POD shape struct (96 bytes at most, checked at compile time); `nn_shape<T>()` reads it.
- `BufArg` gained `dtype` (weights and Copy sources may be F16) and `elems`, the exact range the op touches.
  `stream_record` computes it, so a Vulkan kernel can bind sub-ranges without knowing the shape rules.
- All validation is in `nn_ops.cpp` and is a function of the record, so a hand-made record gets the same checks.
- Scratch is a caller's buffer sized by `gemm_scratch` / `conv2d_scratch` / ... for the open context
  (`DeviceOps::scratch_floats`). Attention's grows with the worker count. A backend that needs none returns 0.
- The CPU's forward conv works in tiles of 12288 output positions, so its scratch is one tile of im2col columns.
  `nn::conv2d` materialises them all: about 600 MB with packing for HTDemucs' last 3x3 decoder conv.
- GroupNorm has a `height`: height = H normalises H items held as [C][H][L] without the permutes a [H*C][L]
  layout would need, which is what HTDemucs' frequency branch does around every DConv.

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

- NN ops on Vulkan: MAXX-109. Metal has them: `2026-12-24-nn-ops-gpu.md`.
- F16 outputs and activations; only weights and Copy sources are F16.
- A low-priority Metal queue: Metal has no queue priority API; the submitting thread's QoS applies.
- Wiring Metal/Vulkan into the old `bolt_compute.h` GEMV table: unchanged, as the ticket asks.
