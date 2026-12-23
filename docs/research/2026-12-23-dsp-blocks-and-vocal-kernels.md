# DSP blocks, vocal kernels and fingerprint kernels (MAXX-63, MAXX-81, MAXX-35)

Date: 2026-12-23. For music-maxxing (its decisions 0001 D3 and 0003 V2-15: DSP kernels live in
`bolt/kernels/dsp`). The engineering KB was down (HTTP 502), so this builds on the repo's own records:
the MAXX-5 FFT note, the MAXX-39 stretch note and music-maxxing `docs/design/studio-v2.md`.

## Vocal kernels (MAXX-63)

| Header | What | Realtime |
|---|---|---|
| `crossover.h` | LR4 split, its matching allpass, block form | yes |
| `pyin.h` | pYIN: `pyin_frame` (candidates), `pyin_track` (Viterbi over a whole signal) | `pyin_frame`; the track is offline |
| `psola.h` | TD-PSOLA: `psola_mark`, `psola_synth` (pitch, time, formant ratio, per-frame ratio track) | offline shape, no allocation |
| `cepstral_envelope.h` | true envelope (iterated cepstral smoothing) | bounded: at most 64 refinements |

Written from the papers named in each header. Measured on synthetic vowels (three fixed formants), by
`tests/test_bolt_dsp_voice.cpp` and `tests/test_bolt_dsp_blocks.cpp`:

- **pYIN**: steady vowels 82-880 Hz within 0.11 cents; a glide with vibrato (5.5 Hz, half a semitone)
  within 11.4 cents; no voicing error away from the boundaries of voice / noise / silence.
- **PSOLA**: pitch within 0.15 cents of the target at -7, -4, +3 and +7 semitones. Mean envelope distance
  from the input 0.5-0.8 dB, against 2.8-4.0 dB for a resampler at the same shift. Ratios of 1 return the
  input within 1e-5.
- **Cepstral envelope**: within 3.2 dB of the synthesis formant curve at every harmonic up to 4 kHz.
- **LR4**: -6.02 dB at the cutoff on both sides; 2- and 3-band sums flat within 0.01 dB.

`psola_synth` refuses marks that do not increase, and reads a NaN in the ratio track as 1; before the review a
NaN there made it loop for ever in a release build.

Not measured: real voices, and nobody has listened to a PSOLA render yet.

Speed, M5 Max, one thread, shared machine (load average about 35), `bench_dsp 9`:

| Kernel | Cost |
|---|---|
| LR4 split | 11.6 ns/sample |
| pYIN, frame 2048, hop 256 | 6.2 us per frame for candidates, 36 us per frame with the track |
| PSOLA, 200 Hz voice at 48 kHz | 60 ns/sample for marks, 9.6 ns/sample for synthesis |
| Cepstral envelope, 2048 points | 73 us (23 refinements) |

### Findings worth keeping

- The true envelope overshot the first two harmonics by 7-8 dB: the spectrum mirrors at DC, so the smoother
  spans an empty gap of two harmonics there. A Hann or Hamming lifter did not fix it (5 dB) and lost detail
  elsewhere. Holding the first harmonic's level down to DC did (about 2 dB).
- Two choices made by reasoning, not by a comparison run: PSOLA marks are fractional (whole samples would
  jitter a 480 Hz voice at 48 kHz by up to 1%), and the YIN frame starts 3/8 of a frame before the time it
  describes, not half, because the difference function only looks at `W + tau` samples.

## Fingerprint kernels (MAXX-81)

`peaks2d.h`, `pair_hash.h`, `quad_hash.h`: the front end and the two hashes of music-maxxing
`docs/research/2026-12-18-listen-and-reimagine.md` (section on identification: 16 kHz, 1024-point FFT, hop
128, about 150 Hz to 5 kHz, 20-30 peaks per second, relative thresholds). Written from Wang (ISMIR 2003) and
Sonnleitner and Widmer (DAFx 2014). That research note says the quad work may be patented and that nobody
has checked; still true.

Measured on synthetic signals by `tests/test_bolt_dsp_fingerprint.cpp`:

- Peaks equal a brute-force neighbourhood search on rows full of ties, for time radius 1-11 and random
  frequency radius. 181 of 183 tone bursts found at 25 peaks/s. The density settles at 0.199-0.200 per frame
  for a target of 0.2, on white and on low-passed noise.
- `peaks2d_push_db` clamps its input to [-200, 1000] dB, NaN to the floor. One -inf (a plain log of an empty
  bin) used to make the band mean NaN and end detection in that band until a reset.
- Pairs: an 8 s excerpt at half level with added noise gives 122 matching hashes, 120 of them on the right
  offset.
- Quads: with time and frequency scaled by (1.08, 1.00), (0.92, 1.06) and (1.30, 0.94), 100%, 99% and 93% of
  the quads are in the reference with the right scale factors. This scales the peak positions, not audio, so
  it says nothing about how well peaks survive a real tempo change.

Speed, M5 Max, one thread, load average about 90-110, best of 25 over three runs, `bench_dsp 25`:

| Kernel | scalar | NEON |
|---|---|---|
| peaks2d, per frame, with the FFT | 2.2-3.4 us | 1.8-2.5 us |
| peaks2d, per frame, without it | 0.97-1.4 us | 0.86-1.1 us |
| pair_hash, per peak | 12-17 ns | 10-14 ns |
| quad_hash, per root, 32 quads each | 139-200 ns | 160-240 ns |

The scalar columns are what clang makes of the scalar source, vectorised where it can. `quad_hash` therefore
defaults to the scalar path everywhere: it won or tied at every density tried (2000 random peaks, 1-5 frames
apart on average, 32 and 1500 quads per root). The NEON path stays selectable and gives the same bits.

## The SVF

`SvfMode` gains `Bell`, `LowShelf` and `HighShelf`. `SvfCoefs` / `svf_coefs` / `SvfCell` are music-maxxing's
inline cell, moved with its arithmetic unchanged. `SvfMode` numbers the types differently from
music-maxxing's `SvfType` (`AllPass` comes before `Bell`), so convert by name, not by value.

## The per-sample blocks (MAXX-35)

`delay_line.h`, `lfo.h`, `envelope.h`, `hilbert.h`, `oversample.h`, `pitch_shifter.h` and `fdn8.h` are moved
from music-maxxing (`src/core/dsp/`, and `Fdn8` from `src/core/fx_space.cpp`) with the arithmetic unchanged, so
its renders should not change when it switches over. Compared directly with the originals, with random input
and parameters: 30,951,896 float values per build, none different, for Apple clang and Homebrew clang at -O0,
`-O2 -DNDEBUG`, `-O3 -march=native` and `-O3 -DNDEBUG` on arm64. That is block by block; music-maxxing's own
golden renders were not run against this branch. The bits depend on the C library's `exp2`, `exp`, `tan` and
`log2`, as they did before.

`Fdn8::init` takes memory from the caller (`Fdn8::floats(rate)` floats) in place of the original's private
carver; the line lengths and order are the same. It also resets the network, so a second `init` at
another sample rate does not keep the old line lengths (the review found it did). `lfo_shape_from` checks its
range before the integer cast; every finite input that was in range gives the same shape.

Measured by `tests/test_bolt_dsp_blocks.cpp`:

- Hilbert: at most 1.65 degrees from quadrature at eight frequencies from 20 Hz to 20 kHz (48 kHz).
- Oversampling, tanh with a drive of 4 on a 9 kHz tone, product at 3 kHz relative to the tone: -19.2 dB with
  none, -40.5 dB at 2x, -76.7 dB at 4x. The 2x figure is the 11th harmonic (99 kHz, itself -40.4 dB) folding
  at 96 kHz, not a filter leak: hard drive on high notes needs 4x.
- FDN: decay time within 10% of the request, for 0.8 and 2.5 s at sizes 0.4 and 1.

M5 Max, one thread, best of 25, three runs at a load average of about 110-130, ns per input sample: Hilbert
3.5-5.5, 2x with tanh 9.6-15.1, 4x with tanh 34-54, pitch shifter 8.2-13.5, FDN 23-37.
