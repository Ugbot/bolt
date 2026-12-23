# DSP blocks and vocal kernels (MAXX-63, MAXX-35)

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
- PSOLA marks have to be fractional. The YIN frame has to start 3/8 of a frame before the time it
  describes, not half: the difference function only looks at `W + tau` samples.

## The SVF

`SvfMode` gains `Bell`, `LowShelf` and `HighShelf`. `SvfCoefs` / `svf_coefs` / `SvfCell` are music-maxxing's
inline cell, moved with its arithmetic unchanged. `SvfMode` numbers the types differently from
music-maxxing's `SvfType` (`AllPass` comes before `Bell`), so convert by name, not by value.
