# bolt::nn CPU kernels and the STFT (MAXX-103, MAXX-104, MAXX-105)

Date: 2026-12-21. Epic: music-maxxing MAXX-101 (Bolt-native stem separation; plan in music-maxxing
`docs/research/2026-12-21-stems-pure-cpp.md`). KB: `kb_ask` on "Bolt NEON GEMM, neural net kernels,
conv, attention, STFT" returned no decision record for compute devices or NN kernels (text index only;
the vector leg was down). The nearest records are the MAXX-5 FFT and MAXX-39 stretch landings, which
these kernels build on.

## What landed

Header-only, target `bolt::nn` (INTERFACE, links `bolt::core` + `bolt::kernels`):

| Header | What | torch equivalent |
|---|---|---|
| `nn/gemm.h` | packed, tiled, threaded GEMM; f32 or f16 storage; transposes; batch strides; bias; accumulate; prepacking | `matmul`, `Linear` |
| `nn/gemm_ukernel.h` | 8x12 micro-kernel: NEON (`vfmaq_laneq_f32`, 24 accumulators) and scalar | - |
| `nn/gemm_ref.h` | naive triple loop | - |
| `nn/conv.h` | conv1d/2d, conv_transpose1d/2d via im2col/col2im + GEMM; groups, stride, padding, dilation, output_padding | `Conv1d/2d`, `ConvTranspose1d/2d` |
| `nn/norm.h` | GroupNorm, LayerNorm (double stats, two-pass) | `GroupNorm`, `LayerNorm` |
| `nn/activation.h` | exp, erf, tanh, sigmoid (branch-free float), exact GELU, GLU, LayerScale, add/mul/scale | `GELU()`, `GLU(1)` |
| `nn/softmax.h` | row softmax with pre-scale | `softmax(-1)` |
| `nn/attention.h` | non-causal multi-head SDPA, self and cross, strided q/k/v | MHA core |
| `nn/posenc.h` | `create_sin_embedding`, `create_2d_sin_embedding` (Demucs) | - |
| `nn/nn_parallel.h`, `nn_parallel_scheduler.h` | the POD fan-out hook, and its `bolt::Scheduler` adapter | - |
| `kernels/dsp/stft.h` | `torch.stft` / `torch.istft` (center, reflect, periodic Hann, normalized), and HTDemucs `_spec` / `_ispec` | `stft`, `istft` |

## Rules the kernels keep

- **No allocation.** Every call takes a caller workspace sized by a `*_workspace_floats()` helper; STFT
  plans come from an Arena at build time.
- **Deterministic for any worker count.** A kernel cuts its work into a task list that depends only on
  the shapes; slot `s` runs tasks `s, s+S, s+2S, ...`; every output element is written by one task with
  a fixed reduction order; no atomics. Tests run every kernel with 1, 2, 3, 5, 16, 64 slots in reverse
  slot order and through a real `Scheduler`, and compare bytes.
- **1 worker runs inline.** A null hook, or a Scheduler with one worker, calls the slot function on the
  caller: no thread, no hop. With N workers the caller runs slot 0 and N-1 workers the rest.
- **Same build, same bits.** Paths differ only in FMA contraction. The scalar path is the MSVC/x86 path;
  the NEON path is the AArch64 default. Transcendentals are polynomial (no libm) so they vectorise and
  agree across platforms for a given ISA path; the positional embeddings use Bolt's fdlibm.

## Accuracy (tests compute a double reference in-test; no fixtures)

- GEMM, conv, conv-transpose: max |c - ref| / sum|a_ik b_kj| < 1e-5 over 10 GEMM shapes (edges, KC
  crossings, all transposes) and the Demucs conv shapes; f16-stored weights equal the f32 path on the
  rounded weights.
- Attention: < 1e-5 relative to sum|p v| (layer level). Measured worst 7.3e-7 (512-wide, 8 heads).
- GroupNorm/LayerNorm: < 1e-5 absolute on O(1) outputs, with inputs offset by 100 to defeat a one-pass
  variance. Measured worst 6.5e-6 (GroupNorm, offset inputs) and 2.7e-7 (LayerNorm).
- exp_f32 rel < 3e-7; erf_f32 abs < 5e-7; GELU rel 1e-5 plus |x| * 5e-7 (the 1 + erf cancellation for
  x << 0 is the same in torch's float GELU).
- STFT within 2e-5 of a direct double DFT at n_fft 4096 / hop 1024; istft matches a double OLA reference
  on arbitrary (inconsistent) spectra; round trip is identity to 1e-6 (measured worst 2.4e-7). `demucs_spec` matches a double
  re-statement of `pad1d` + `spectro` + crop, including the short-signal zero-extend rule;
  `demucs_ispec` equals `istft` with the padding spelled out, bit for bit.
- The three "measured worst" figures are the maximum over four builds: arm64 -O3 and -O1, x86-64 -O2 and
  x86-64 -O3 -mavx2 -mfma (the x86 ones under Rosetta 2), 2026-12-23. MSVC was not measured locally.
- One torch detail worth knowing: a C2R inverse ignores the imaginary parts of the DC and Nyquist bins;
  Bolt's `rfft_inverse` does not, so `stft_inverse` clears them.
- Also: Demucs' `_ispec(_spec(x))` is not an identity at the edges (two zeroed frames each side still
  count in the window envelope). That is upstream behaviour, kept.

## GEMM throughput (M5 Max, 6P + 12E, release, `bench_nn_gemm 18 3`)

| shape (m x n x k) | 1 worker | 8 workers | 16-18 workers |
|---|---|---|---|
| 1024^3 | 98-106 GFLOP/s | 600-680 | 650-810 |
| 2048^3 | 95-101 | 560-600 | 640-840 |
| 2688 x 2048 x 512 (FFN) | 97-103 | 680-705 | 730-920 |
| 384 x 1344 x 1536 (encoder conv) | 80-105 | 520-620 | 510-840 |
| naive triple loop 256^3 | 1.4 | - | - |

One P-core reaches ~100 GFLOP/s (~70% of a 4-pipe FMA peak). The plan's target of 0.5 TFLOP/s fp32 is
met from 8 workers. The machine was shared during these runs; the 16-18 worker numbers are noisy because
E-cores join and slots are striped evenly (a slow core holds its share). Not tried yet: an E-core-aware
split, SME/AMX (Accelerate's path; would need its own decision), fp16 FMLA, a larger NR on M5.

## Trade-offs recorded in design-log.md

- Pack both operands per call (or prepack weights once) rather than a no-pack kernel: packing is
  O(mk + kn) and makes one micro-kernel serve every transpose and dtype.
- f16 weights are widened at pack time, not in the micro-kernel: prepacked weights are f32 in memory
  (htdemucs: ~170 MB), the inner loop stays one instruction mix. An f16-in-kernel variant would halve
  weight memory for per-call packing; not needed while weights are prepacked. MAXX-104 asked for an fp16
  FMLA switch; it is dropped for this reason, not deferred: FMLA on f16 lanes would also break the 1e-5
  bound (f16 has an 11-bit significand).
- Attention keeps only QB = 64 query rows of scores per slot: workspace O(slots * 64 * tk) instead of
  O(tq * tk) per head.
