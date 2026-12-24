# HTDemucs: an independent reference, parity, and CPU speed (MAXX-110, MAXX-107)

2026-12-24. Follows [the forward pass](2026-12-23-htdemucs-forward.md). KB records used:
`documents/music-maxxing/docs/research/2026-12-21-stems-pure-cpp`, `decisions/bolt/docs/BOLT_DECISION_LOG/decision-7`,
`decisions/music-maxxing/docs/decisions/0001-foundations/d3`.

## The reference

`tools/htdemucs_oracle/` builds demucs.cpp (MIT, commit 4edae49, Eigen) outside the repo. `boltw2ggml` writes its
weight file from our verified `.boltw`, so no PyTorch and no unpickling are involved. `oracle` writes the stems and
every layer of the first chunk for three clips of 8.5 to 10 s: `house`, `voice` and `metal`. The clips are ours; the
vocal samples in `voice` are CC0. Clips, outputs and weights stay outside git; `tests/data/htdemucs_oracle.sha256`
pins them.

The reference shares the weights with Bolt, through our own checkpoint reader. An error in that reader would not
show here.

### Where demucs.cpp departs from the published network

The patch corrects three things. SNR of the unpatched stems against the patched ones, clip `voice`, in dB:

| demucs.cpp does | Published network | drums | bass | other | vocals |
|---|---|---|---|---|---|
| n-1 variance in the norms | PyTorch norms use the biased estimator | 49.0 | 44.3 | 50.9 | 65.7 |
| repeats the edge sample when padding | `pad1d(mode="reflect")` | 60.5 | 56.4 | 56.8 | 61.0 |
| pads the last chunk with zeros | `TensorChunk.padded` takes the neighbouring audio | 16.2 | 13.3 | 13.7 | 19.0 |
| all three | | 16.3 | 13.3 | 13.7 | 19.0 |

The driver also avoids its random shift, and adds the 1e-8 that demucs adds to the track's deviation.

## Parity

`tests/test_htdemucs_oracle.cpp`, label `research_weights`. SNR of Bolt's stems against the reference, in dB:

| Clip | drums | bass | other | vocals |
|---|---|---|---|---|
| house | 103.3 | 90.8 | 93.0 | 101.1 |
| voice | 86.7 | 82.9 | 90.3 | 104.3 |
| metal | 111.0 | 85.5 | 95.6 | 82.0 |

The bar is 60 dB. SDR against the true sources equals the reference's to three decimals for every stem that has a
source (house and metal have no vocals). The lowest layer is `dec3` of `house`, at 96.9 dB. Repeats are bit-identical,
also with 5 workers and with chunks in flight. A chunk makes no call to `malloc`, aligned allocation or `operator new`.
Nothing in the network had to be corrected.

## Speed

Target: 20 s for a 4-minute track on the CPU of an M5 Max (18 cores). **Reached in some runs, not reliably.**
The machine was never quiet, so these are measurements under load, not the speed of an idle machine.

`bench_htdemucs <file> 240 18 1 18`, Release, 18 workers, 18 chunks in flight, final code, 20 runs at load averages
from 45 to 118: 16.9 s best, 21.5 s median, 46.4 s worst; 6 of 20 at or under 20 s. CPU time was 85 to 112 s. A few of
the runs shared the machine with this work's own builds and tests.

At review, at load averages from 117 to 153, four more such runs took 29.5 to 53.6 s (106 to 113 CPU-s) and one with
`separate` 59.5 s: none reached 20 s.

| Stage | Audio | Wall | CPU | Load |
|---|---|---|---|---|
| Before | 30 s | 27.5 s | 54.2 s | 66 |
| SME2, blocked convolution, dynamic tasks; `separate` | 240 s | 47.2 to 106.8 s | 139 to 145 s | 64 to 77 |
| plus in-place loops; `separate` | 240 s | 60.5 s | 108.4 s | 97 |
| Final, `separate` | 240 s | 33.4 and 81.3 s | 112.1 and 106.4 s | 65 and 62 |
| Final, `separate_lanes`, NEON only | 240 s | 67.8 s | 229.8 s | 62 |

What the profile showed, and what changed:

- **GEMM.** An SME2 micro-kernel (Apple, detected at run time) replaces NEON where present. It uses the same slices and
  order of fused operations, so it gives the same bits; the NEON-only build gives the same stems.
- **Convolution** wrote out the whole im2col matrix. It now packs straight from the input.
- **Fixed splits** waited for the slowest core. Tasks are now claimed as threads get free.
- **In-place loops** ran scalar, because the compiler's overlap check fails when output is input.
  `BOLT_LOOP_IN_PLACE` states that there is no dependence.
- **Softmax** was the largest item after GEMM. It now works in powers of two.
- **Meeting in every op** cost most of the wall time under load. `separate_lanes` runs whole chunks side by side and
  adds them up in track order, for the bits of `separate`. It costs 289 MiB per lane, 5.1 GiB with 18.

## Checked

Release: the `bolt::nn`, device, separation and `research_weights` tests. Debug with asserts, once under ASan + UBSan and
once under TSan: the same without the published weights. NEON-only: `test_nn_no_sme2`.

## Open

- A quiet-machine measurement, and 20 s on every run.
- Not built or run on Linux, Windows or x86. SME2 detection exists for Apple only.
- Memory: fewer lanes cost speed. 12 lanes on 18 workers took 30.0 and 38.4 s before the softmax change.
