# DSP kernels v0: own FFT, windows, biquad, SVF (MAXX-5)

Date: 2026-12-17. Ticket: MAXX-5 (music-maxxing). Code: `include/bolt/kernels/dsp/`, tests
`tests/test_bolt_dsp.cpp`, bench `benchmarks/bench_dsp.cpp`.

## Why

music-maxxing (a live musician + DJ engine on Bolt) needs FFT, DSP windows and filters on the audio
thread with a zero-beat-slip rule: kernels never allocate, lock, log, block or syscall, and output is
deterministic. Bolt had no FFT or DSP kernel; `kernels/bolt_window.h` is SQL window functions, hence the
`dsp/` directory and the `dsp_window.h` name. Placement and backend choices come from music-maxxing
`docs/decisions/0001-foundations.md` (D3: DSP lives in `bolt/kernels/dsp/`; D4: own FFT is the reference,
vDSP an optional backend benchmarked against it) and its `docs/research/2026-12-17-chukonu-audit.md` §4
(follow the `kernels/fintech/` Tier 1/Tier 2 shape).

KB (text leg only; vector leg and `kb_decisions` were unreachable, gestaltd timeout):
- Bolt Decision-7, zero external dependencies (status decided, `docs/BOLT_DECISION_LOG.md`,
  https://github.com/Ugbot/bolt/blob/58127bbf52e7a3a5271c3750f2b1e8deb572f839/docs/BOLT_DECISION_LOG.md).
  The vDSP backend is therefore opt-in, in its own CMake target, and never in the default build.
- `docs/research/gestalt-kernel-adapter.md` (the fintech Tier 2 template) and `docs/research/cglm.md`
  (compile-time SIMD dispatch) shaped the API and the ISA tags.
- No KB record on FFT, DSP or audio kernels existed before this note.

## API

All `namespace bolt::dsp`, header-only, `noexcept`, C-style POD + free functions.

| Header | Contents |
|---|---|
| `dsp_limits.h` | caps: FFT 8..65536 points (real 16..65536), 64 filter channels, window <= 2^20, denormal flush threshold 1e-30 |
| `dsp_isa.h` | `IsaScalar`, `IsaNeon`, `IsaAvx2` (reserved), `DefaultIsa` chosen at compile time |
| `fft.h` | `FftPlan`, `RealFftPlan`; `make_fft_plan(Arena*, n)`, `make_real_fft_plan(Arena*, n)`; `fft_forward/inverse(plan, in_re, in_im, out_re, out_im)`; `rfft_forward(plan, x, out_re, out_im)`, `rfft_inverse(plan, in_re, in_im, x)`; `*_isa<Isa>` variants |
| `fft_stages_scalar.h`, `fft_stages_neon.h` | `FftStageOps<Isa>` pass kernels (radix-4, radix-2, real split/merge, (de)interleave, scale) |
| `fft_vdsp.h` | only with `BOLT_DSP_HAS_VDSP`: `VdspFftPlan`, `VdspRealFftPlan`, `make_vdsp_fft_plan`, `make_vdsp_real_fft_plan`, `destroy_vdsp_plan`, and the same four execute functions as overloads |
| `dsp_window.h` | `WindowKind {Hann, Hamming, BlackmanHarris}`, `WindowSymmetry {Periodic, Symmetric}`, `make_window(kind, sym, out, n)`, `window_value(...)` (double reference), `apply_window(w, in, out, n)` |
| `biquad.h` | `BiquadType {LowPass, HighPass, BandPass, Notch, Peak, LowShelf, HighShelf, AllPass}`, `BiquadCoefs`, `biquad_design(type, fs, f0, q, gain_db, &coefs)`, `biquad_magnitude(coefs, f, fs)`, `BiquadState`, `make_biquad_state(Arena*, channels, coefs)`, `biquad_set_coefs`, `biquad_reset`, `biquad_process(state, ch, in, out, n)` |
| `svf.h` | `SvfMode {LowPass, BandPass, HighPass, Notch, Peak, AllPass}`, `SvfState`, `make_svf_state(Arena*, channels, mode, fc, fs, q)`, `svf_set`, `svf_reset`, `svf_g(fc, fs)`, `svf_g_block`, `svf_process`, `svf_process_mod(state, ch, in, g[], out, n)` |
| `denormal.h` | `flush_denormal(z)`, `dsp_ftz_enter()` / `dsp_ftz_exit(saved)` |

Plans and filter states are built once from a `bolt::Arena` (Tier 2). Execute and process calls never
allocate. A plan owns its two work buffers, so one plan serves one thread at a time (per-voice or
per-worker state). In-place FFT calls (`in == out`) are allowed: every plan has at least two passes, and
pass 0 writes a work buffer, never the output.

### Scaling convention

- forward: `X[k] = sum_n x[n] exp(-2 pi i k n / N)` (unscaled)
- inverse: `x[n] = (1/N) sum_k X[k] exp(+2 pi i k n / N)` (scaled by 1/N)

So `inverse(forward(x)) == x` to rounding, and Parseval is `sum |x|^2 == (1/N) sum |X|^2`. The real FFT
uses the same convention with N real samples and returns N/2 + 1 bins (`im[0] = im[N/2] = 0`). The vDSP
backend is converted to this convention (vDSP's real forward returns 2X packed with the Nyquist bin in
`imagp[0]`; the wrapper unpacks and halves it).

## Algorithm

Stockham autosort (OTFFT formulation): radix-4 passes, plus one final radix-2 pass when log2(N) is odd.
No bit-reversal pass. Split complex data. The inverse uses the swap identity
`IDFT(z) = swap(DFT(swap(z))) / N`, which costs nothing in split layout. The real FFT packs N real samples
as N/2 complex (`z[k] = x[2k] + i x[2k+1]`), runs the N/2 complex FFT and applies the standard split step
`X[k] = (Z[k] + conj Z[N/2-k])/2 - i W^k (Z[k] - conj Z[N/2-k])/2`.

NEON path: the first radix-4 pass (stride 1) is vectorised over butterflies and writes with `vst4q` (an
in-register 4x4 transpose); later passes are vectorised over the contiguous stride; the real split step
loads the mirrored operand with one vector load plus a lane reversal. Shapes too small for 4 lanes (N = 8)
fall back to the scalar kernel.

Determinism: twiddles and windows are computed in double with Bolt's fdlibm (`bolt_fdlibm_trig.h`) and
rounded once to float, so tables are identical across platforms. Results are bit-identical run to run
and plan to plan for a given binary (tested). Results differ between ISA paths in the last bits (NEON uses
FMA), and the scalar path may differ between compilers that do and do not contract `a*b+c` (clang
contracts by default; MSVC does not). An offline render that must match a live render bit for bit must
use the same binary and the same FTZ state.

### Filters

- Biquad: RBJ Audio EQ Cookbook coefficients, designed in double (fdlibm sin/cos/exp), normalised to
  a0 = 1, stored as float; transposed direct form II in float; one (z1, z2) pair per channel.
  `biquad_design` is allocation-free, so coefficient modulation can run on the audio thread. Float TDF-II
  loses precision for f0 below about fs/2000 (e.g. under 20 Hz at 96 kHz); a double-state variant is a
  follow-up if a consumer needs it.
- SVF: Zavalishin's TPT state-variable filter in the Simper trapezoidal form. Output mode is a branchless
  mix `m0 v0 + m1 v1 + m2 v2`. `svf_process_mod` takes a per-sample `g = tan(pi fc / fs)` array, so
  cutoff can change every sample; `svf_g_block` converts Hz to g with fdlibm tan (about 20-40 ns per
  sample: use it per block or at control rate for wide fan-out).

### Denormals

1. Always on: biquad and SVF flush any state word with `|z| < 1e-30` (about -600 dBFS) to exactly 0 at the
   end of every block, branchlessly. A silent tail never stays subnormal across blocks (tested: a biquad
   fed zeros ends with z1 = z2 = 0.0f exactly).
2. Opt-in per thread: `dsp_ftz_enter()` / `dsp_ftz_exit()` set MXCSR FTZ|DAZ on x86 and FPCR.FZ on
   AArch64 (clang/gcc). It is a no-op under MSVC on ARM64, where layer 1 is the only guard.

## vDSP and the dependency rule

`-DBOLT_DSP_WITH_VDSP=ON` (default OFF; warned and ignored off Apple) creates the INTERFACE target
`bolt::dsp_vdsp`, which defines `BOLT_DSP_HAS_VDSP=1` and links `-framework Accelerate`. Nothing in
`bolt::bolt` links it; a consumer opts in by linking the target. Accelerate is an OS framework, which
the music-maxxing rules allow at OS boundaries, but Decision-7 keeps it out of Bolt's default build. The
own FFT stays the default (design-log entry 2026-12-17). `vDSP_create_fftsetup` allocates outside the
arena when the plan is built, so vDSP plans need `destroy_vdsp_plan`. Execute uses the caller-temp entry
points (`vDSP_fft_zopt`, `vDSP_fft_zript`) with arena temp buffers.

## Tests (`test_bolt_dsp`, 18 tests)

| Test | Checks |
|---|---|
| `DspFft.RejectsBadSizes` | non-power-of-two, too small and too large sizes return nullptr |
| `DspFft.ScalarMatchesNaiveDft`, `DefaultIsaMatchesNaiveDft` | relative RMS error vs a double DFT below `eps * log2(N) / 2`, N = 8..16384 (all bins up to 4096, 64 bins above) |
| `DspFft.RoundTripIdentity` | `inverse(forward(x))` within `1e-6 * log2 N`, N = 8..65536 |
| `DspFft.InPlaceMatchesOutOfPlace` | in-place output is bit-identical to out-of-place |
| `DspFft.Parseval` | energy ratio within 1e-5, N = 8..65536 |
| `DspFft.RealMatchesComplexAndRoundTrips` | rfft bins vs complex FFT of the same real input, plus real round trip, N = 16..65536 |
| `DspFft.NeonAgreesWithScalar` | relative RMS gap below `2e-7 * log2 N`, complex and real, both directions (AArch64 only) |
| `DspFft.VdspAgreesWithOwn` | vDSP vs own, complex and real, forward and inverse (only with `BOLT_DSP_WITH_VDSP`) |
| `DspFft.BitIdenticalAcrossRunsAndPlans` | three fresh arenas and plans give memcmp-identical output |
| `DspWindow.MatchesClosedForm` | all 3 kinds x 2 symmetries x 6 lengths within 2e-7 of the closed form; symmetric windows are exactly mirrored |
| `DspWindow.PeriodicHannIsCola` | periodic Hann sums to 1 at 50% overlap |
| `DspBiquad.AnalyticCookbookPoints` | DC, f0 and Nyquist gains for all 8 types (LP/HP at f0 = Q, peak and shelf = A^2, notch = 0, all-pass = 1) |
| `DspBiquad.ProcessMatchesTransferFunction` | steady-state sine gain from `biquad_process` matches \|H\| within 0.5% |
| `DspBiquad.ChannelsIndependentAndDenormalsFlushed` | channels do not interact; a silent tail ends at exactly 0 |
| `DspSvf.LowPassGainAtCutoffIsQ` | measured LP gain at fc equals Q (0.5, 0.707, 4) |
| `DspSvf.StableUnderPerSampleModulation` | 6 modes x 3 Qs (up to 20), white noise, cutoff jumping anywhere in 20 Hz..22 kHz every sample for 21 s: output finite and bounded |
| `DspRealtime.ExecuteAndProcessDoNotAllocate` | a counting global `operator new` sees zero calls across FFT, rFFT, biquad, coefficient redesign, SVF and window calls |

Bolt has no RealtimeSanitizer hook yet; the allocation test counts `operator new` only (not raw `malloc`).
RTSan coverage belongs in music-maxxing CI (its D2).

Measured accuracy (M5 Max, Release): relative RMS error vs the double DFT is 3.1e-8 at N = 8 rising to
1.2e-7 at N = 16384, the same for scalar and NEON, 7-15x under the asserted bound.

Runs: Release (clang, `-O3 -march=native`, vDSP on) 18/18 pass; Debug with ASan + UBSan and asserts live
18/18 pass. x86_64 cross-compile (`-target x86_64-apple-macos13`, with and without `-mavx2`) of the test
and bench is warning-free under `-Wall -Wextra -Wconversion -Wshadow`. MSVC is covered by the Windows CI
leg, not run locally.

## Benchmarks

Machine: Apple M5 Max (18 cores; 1 thread used), macOS (Darwin 25.6). Apple clang 21.0.0, CMake 4.4,
Ninja 1.13. Build: `-DCMAKE_BUILD_TYPE=Release -DBOLT_DSP_WITH_VDSP=ON -DBOLT_BUILD_VULKAN=OFF`
(default `BOLT_SIMD_TIER=NATIVE`), giving `-O3 -march=native -std=c++20`. `bench_dsp 15`: best of 15
repeats, each repeat 2000..16384 calls, forward transforms, ns per transform. Two full runs agreed
within 5%; the first run's numbers:

| N | complex scalar | complex NEON | complex vDSP | real scalar | real NEON | real vDSP |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 300 | 155 | 120 | 203 | 126 | 100 |
| 512 | 641 | 340 | 250 | 400 | 258 | 620 |
| 1024 | 1344 | 724 | 356 | 831 | 556 | 773 |
| 2048 | 2780 | 1577 | 721 | 1788 | 1131 | 1206 |
| 4096 | 6183 | 4180 | 1303 | 3609 | 2430 | 2166 |
| 8192 | 14573 | 10545 | 4589 | 8406 | 6305 | 3947 |

Filters, one channel, 512-sample blocks: biquad 3.2 ns/sample (about 313 M samples/s), SVF fixed cutoff
2.8 ns/sample (358 M/s), SVF with per-sample g 2.8 ns/sample (355 M/s). Both are latency-bound by the
recursion (one channel); several channels interleaved would fill the vector units, which is follow-up
work.

Reading:
- NEON is 1.3-1.9x faster than the scalar path.
- vDSP is 1.3-3.2x faster than our NEON path on complex transforms. On real transforms our NEON path is
  faster than vDSP at 512-2048 and within 12% at 4096. vDSP's real FFT at 512 and 1024 was consistently
  slower than at 256 and 2048 across runs (not investigated).
- Budget check: a 4096-point real FFT at 2.4 us is 0.09% of a 128-sample block at 48 kHz (2.67 ms).
  The own FFT is not a bottleneck for v0 use.

## Deferred / follow-ups

- Speed: radix-8 or split-radix passes, fusing the last two passes, and a cache-blocked path for N >= 4096
  are where the vDSP gap is. All are `FftStageOps<Isa>` changes; the API stays.
- AVX2 stage kernels (`IsaAvx2` is reserved; x86 currently runs the scalar path, partly auto-vectorised).
- Multi-channel (SoA) biquad and SVF that vectorise across channels.
- Double-state biquad for very low cutoffs.
- STFT framing, overlap-add, one-pole, delay line, resampler, meters, onset functions (the rest of the
  chukonu-audit §4.3 list).
