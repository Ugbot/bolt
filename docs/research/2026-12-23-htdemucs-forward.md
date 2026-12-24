# HTDemucs forward pass and chunked separation on bolt::compute (MAXX-107)

2026-12-23. Ticket MAXX-107 (epic MAXX-101). Plan: music-maxxing `docs/research/2026-12-21-stems-pure-cpp.md`.
KB: `eng_kb` was down (HTTP 502); nothing cited. Architecture read from `adefossez/demucs` (MIT) at `main`:
`htdemucs.py`, `hdemucs.py`, `demucs.py` (DConv), `transformer.py`, `apply.py`. No code was copied and nothing of it
runs here.

## What landed

Target `bolt::models` (`BOLT_BUILD_MODELS`, on when Bolt is top level): `models/separation/htdemucs_config.h`,
`htdemucs_limits.h`, `htdemucs.h`, `separate.h`; sources `src/models/separation/`.

- The configuration comes from the `.boltw` file. Variants with another graph (Wiener masking, band-split layers,
  norms in the encoder, sparse attention, ...) are refused, and so is a file with a tensor the graph does not read.
- One device buffer holds everything that is not a weight matrix. Its layout comes from running the graph function
  once without a stream, so sizing and execution cannot drift apart. A chunk makes no `operator new` call (tested).
- Weight matrices are read in place from the mapped file as F16; vectors are widened once at load.
- A frequency-branch DConv runs as 1x3 convolutions with per-row group norm, without Demucs' two permutes. The padded
  transposed convolution replaces Demucs' transpose-then-cut.
- `separate()` is demucs' `apply_model(split=True, shifts=0, overlap=0.25)` with the command line's track
  normalisation. Finished samples are divided as soon as no later chunk reaches them, so no weight array is kept.
- Research-only weights are refused without `allow_research_weights`.

## Checked

| Check | Result |
|---|---|
| Two small random networks (depth 2 stereo, depth 3 mono) against an independent double-precision port of the Python | SNR above the 100 dB bound; 128 dB on the last one, same for F16 and F32 files |
| Chunking against a direct loop, tracks longer than, equal to and shorter than a segment | within 1e-4 |
| Same bits on repeat and at 0, 1, 3 and 4 workers | yes |
| Published weights, 12 s synthetic drums + bass: stems summed against the mix | 32.0 dB |
| Same: `drums` and `bass` stems against their sources | 19.1 dB and 22.3 dB |
| Same: arena | 311 MiB |

The reference shares the STFT with the library, so an STFT error would not show there; `test_bolt_dsp*` covers it.

## Not met or not measured

- **Parity with the PyTorch output (at least 60 dB SNR) and SDR within 0.1 dB: not run.** No reference output exists
  and PyTorch is not installed. The synthetic-mix numbers above are a sanity check, not parity.
- **20 s per 4-minute track: not met on the CPU as measured.** 12 s of audio (3 chunks) took 14.3 s and 15.8 s with 12
  workers, on a machine with a load average above 110 on 18 cores and with asserts on. That is not a clean benchmark.
  Total cost was about 11 CPU-seconds per chunk, about 440 for the 41 chunks of a 4-minute track, so the CPU would
  need more than 18 perfectly scaled cores. The target rests on the Metal ops (MAXX-108; `2026-12-24-nn-ops-gpu.md`).
- GEMM dominates the profile; weight packing is the next item. Packing weights once at load would remove most of it
  for about 170 MB.

Run the published-weights test with `-DBOLT_ALLOW_RESEARCH_WEIGHTS=ON -DBOLT_HTDEMUCS_TH=<955717e8-8726e21a.th>` and
`ctest -L research_weights`.
