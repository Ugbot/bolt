# Time-stretch, key-lock and pitch-shift in kernels/dsp (MAXX-39)

`include/bolt/kernels/dsp/stretch.h`, with `dsp_approx.h` (deterministic atan2 / sincos) and the
limits in `dsp_limits.h`. Built on MAXX-5 (`fft.h`, `dsp_window.h`). Consumer: music-maxxing deck
key-lock (MAXX-38) and sample `beat_stretch`, through the bolt pin.

KB context (eng_kb.context, 2026-12-18): music-maxxing decision 0001 (decided): D1 own libraries
first, D2 nothing on the audio thread allocates, locks, logs or blocks, D3 DSP kernels live in
`bolt/kernels/dsp`, D6 offline render bit-identical to live. No earlier Bolt record on
time-stretching. Open DJ's proposal to reuse Signalsmith Stretch is reference material only, not a
constraint.

## In plain words

One engine changes the length of audio and its pitch independently. Time ratio 0.5 to 2.0 (output
duration over input duration), pitch ratio 0.5 to 2.0 (plus or minus 12 semitones). A DJ deck at +8%
tempo with key-lock is time ratio 1/1.08 and pitch 1. It is a phase vocoder with peak phase locking,
a drum-hit detector that copies hits instead of smearing them, and a high-quality resampler for the
pitch part. It is allocation-free after setup, gives the same bits however the audio is chopped into
calls, and runs at about 780x realtime for a stereo 48 kHz deck on one M5 Max core (220x with a pitch
shift).

## API

```cpp
StretchState* make_stretch_state(Arena*, StretchConfig{channels, sample_rate, frame_log2, 0});
bool      stretch_set_ratios(StretchState*, float time_ratio, float pitch_ratio);  // clamps, false if out of range
void      stretch_reset(StretchState*);                                            // seek
uint32_t  stretch_input_needed(const StretchState*, uint32_t out_frames);          // feed this much
StretchIo stretch_process(StretchState*, const float* const* in, uint32_t in_frames,
                          float* const* out, uint32_t out_frames);                 // planar, no allocation
uint32_t  stretch_latency(const StretchState*);                                    // input lookahead in frames
```

- Everything is carved from the caller's `bolt::Arena` at make time: rings, spectra, FFT plan,
  windows, resampler table. `stretch_process`, `stretch_set_ratios`, `stretch_reset` and
  `stretch_input_needed` never allocate, lock, log or make a syscall (RTSan-checked, see Tests).
- Time map: output sample n holds input time n / time_ratio since the last reset, at constant
  ratios. There is no output delay. The cost is input lookahead: the engine must have read
  `stretch_latency()` frames past the input position that maps to the next output sample
  (lookahead - N/2 + (N/2 + w)/s + 1, with lookahead = 2.5 N + 128 and w the resampler half-width:
  5249 frames, ~109 ms at 48 kHz at ratio 1; 4737 at time 2, 6273 at time 0.5, 8373 at time and
  pitch 0.5). A deck reads ahead from its file; a live input would see this as latency.
  Test `LatencyCoversEveryOutputFrame` checks the figure against the input each output frame
  really waited for, feeding one frame at a time (it is within 3 frames of the worst case).
- The ratios may be set before or after `stretch_reset()`; until the first frame runs, setting
  them also places the stream's start on the time map (test `RatioOrderDoesNotMoveTimeMap`).
- Frame size: auto picks the power of two closest to 43 ms (2048 at 44.1/48 kHz, 4096 at 88.2/96 kHz);
  9..13 (512..8192) can be forced. Synthesis hop is always N/4.
- Ratios change between calls; time applies from the next frame and pitch from the next output
  sample, and the time map stays continuous (no jump). Ratio sweeps every 512 frames stay click-free
  (test `RatioSweepIsSmooth`).

## Design

1. **Phase vocoder at a fixed synthesis hop.** Hs = N/4 with a Hann analysis window and a
   Hann/1.5 synthesis window (perfect reconstruction at overlap 4). The analysis hop is an integer
   that tracks an ideal fractional position P (P advances by Hs / s per frame, s = time_ratio *
   pitch_ratio), correcting by at most 50% of a hop per frame. Integer hops keep the input reads
   exact and deterministic; the rounding never accumulates because P is the reference.
2. **Identity phase locking** (Laroche and Dolson, 1999). Peaks are local maxima over +-2 bins of
   the channel-summed magnitude. Each peak's instantaneous frequency is the parabolic-interpolated
   bin refined by the measured phase advance; its phase rotation advances by w (Hs - Ha). Every bin
   in a peak's region (midpoint to midpoint) takes the peak's rotation. This removes most of the
   classic phase-vocoder "phasiness" on tonal material.
3. **Stereo coherence by construction.** One rotation per bin, applied to both channels
   (Y_c = X_c e^{iR}). Inter-channel phase and level differences of the input survive exactly;
   identical channels in give bit-identical channels out. The rotation's frequency estimate comes
   from whichever channel is louder in that bin.
4. **Transients: lock frames.** A time-domain detector looks at high-frequency energy (squared first
   difference, summed over channels) in fixed 64-sample blocks aligned to absolute input position, so
   detection never depends on how calls are split. A block more than 8x (~9 dB) the mean of the last
   8 blocks, above an absolute floor and at least N/4 after the last onset, is an onset at its
   sharpest sample. When the next frame would contain an onset, the engine switches to lock frames:
   local ratio 1, phase rotation reset to 0, so the frames around the hit are copied rather than
   re-phased. The lock's starting offset is chosen so the onset lands exactly where the ideal time
   map puts it (click position error <= 1 sample unpitched). The time spent at ratio 1 is repaid by
   the normal frames after the lock. A lock spans at most 16 hops. No frame may sit more than
   N/2 ahead of its ideal position (more at PV ratios < 1, where a lock's first frame is placed
   ahead on purpose, capped at lookahead - N): at PV ratios >= 1 a lock that would cross that is
   cut, and an onset that cannot be locked within it plays through the plain vocoder. Without the
   cap, onsets closer than a lock can repay (every ~2500 frames or less at N = 2048) chained locks
   at ratio 1, the analysis ran ahead of the map without bound, and a deck feeding
   `stretch_input_needed()` stalled for good (test `DenseOnsetsNeverStallOrDrift`). The input
   ring keeps everything back to the furthest frame's history, so a lock that jumps back never
   reads input that a full ring has overwritten.
5. **Pitch by resampling.** The PV runs at ratio s = time * pitch, then a windowed-sinc resampler
   (Blackman-windowed, +-12 zero crossings, 512-step table with linear interpolation, cutoff 0.95
   Nyquist scaled down for upward shifts) reads the PV output at speed pitch_ratio. Pitch 1 on an
   integer read position is a straight copy. Formants move with the pitch (no formant correction in
   v0); key-lock (pitch 1) is formant-neutral.
6. **Deterministic maths.** Per-bin atan2 and sin/cos use fixed polynomials (`dsp_approx.h`,
   |err| < 2e-5 rad and 1e-6) rather than libm, so a given binary gives the same bits on every run and
   all platforms agree to within those bounds; table set-up uses fdlibm like the FFT twiddles.
   Output bits depend only on the input samples and the ratio sequence. NEON and scalar FFT paths
   agree to 1e-3 relative RMS (they are different binaries, not different bits per run).

### Signalsmith Stretch, Bungee, Rubber Band

Signalsmith Stretch (MIT) and Bungee (MPL-2.0) were read as reference designs only; no code is taken
from either. Both are spectral (STFT) stretchers that treat pitch and time as separate controls and
keep phases coherent across peaks, which is the shape chosen here. Rubber Band is GPL and was not
used. What this v0 does not have that the mature engines offer in some form: multi-resolution or
adaptive analysis, formant preservation, and finer-grained transient handling than whole-frame locks.

## Results (M5 Max, Apple clang, release, 48 kHz stereo, N = 2048)

`bench_dsp_stretch` quality table (sine at 440 Hz for pitch and SNR; clicks every 250 ms for timing
and smear; decaying noise bursts for pre-echo):

| time | pitch | pitch err % | SNR dB | click err (samples) | smear ms | pre-echo dB |
|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 1 | 0.005 | 94 | 1 | 0.02 | -33 |
| 0.67 | 1 | 0.005 | 100 | 0 | 0.02 | -55 |
| 0.80 | 1 | 0.005 | 98 | 0 | 0.02 | -77 |
| 0.90 | 1 | 0.005 | 101 | 0 | 0.02 | -148 |
| 1.00 | 1 | 0.005 | 140 | 0 | 0.02 | -148 |
| 1.10 | 1 | 0.005 | 99 | 0 | 0.02 | -148 |
| 1.25 | 1 | 0.005 | 99 | 0 | 0.02 | -148 |
| 1.50 | 1 | 0.005 | 103 | 1 | 0.02 | -148 |
| 2.00 | 1 | 0.005 | 91 | 1 | 0.02 | -148 |
| 0.80 | -4 st | 0.005 | 101 | 1 | 0.23 | -40 |
| 1.00 | -4 st | 0.005 | 100 | 1 | 0.23 | -80 |
| 1.25 | -4 st | 0.005 | 101 | 0 | 0.19 | -147 |
| 0.80 | +4 st | 0.002 | 105 | 0 | 0.15 | -148 |
| 1.00 | +4 st | 0.002 | 100 | 0 | 0.17 | -148 |
| 1.25 | +4 st | 0.002 | 93 | 1 | 0.15 | -148 |
| 0.80 | -12 st | 0.009 | 99 | 2 | 0.35 | -24 |
| 1.00 | -12 st | 0.009 | 99 | 2 | 0.35 | -30 |
| 1.25 | -12 st | 0.009 | 104 | 0 | 0.35 | -51 |
| 0.80 | +12 st | 0.003 | 103 | 0 | 0.15 | -149 |
| 1.00 | +12 st | 0.003 | 86 | 0 | 0.15 | -148 |
| 1.25 | +12 st | 0.003 | 88 | 1 | 0.15 | -148 |

The 0.005% pitch figure is the bias of the measuring estimator (the same at ratio 1); the gate is
0.5%. Pre-echo is worst when the PV compresses hard (time * pitch near 0.4): the lock frames copy the
hit, but the frames before it still overlap the hit's leading edge. -12 st combined with a speed-up
is the weak corner; at DJ ratios (0.9..1.1, pitch 1) pre-echo is below the noise floor.

Speed, ns per output frame, stereo, 512-frame blocks:

| time | pitch 1 | x realtime | pitch +4 st | x realtime |
|---:|---:|---:|---:|---:|
| 0.50 | 28.6 | 729 | 98.7 | 211 |
| 0.80 | 24.7 | 843 | 95.2 | 219 |
| 1.00 | 27.0 | 772 | 95.7 | 218 |
| 1.25 | 26.5 | 785 | 95.3 | 219 |
| 2.00 | 26.3 | 791 | 93.8 | 222 |

The pitch-shifted rows are dominated by the 32-64-tap sinc (two channels, scalar). A NEON dot
product or a polyphase table would roughly halve them; not needed for the budget (0.5% of a core).

## Tests

`tests/test_bolt_dsp_stretch.cpp` (17 tests): approximation accuracy; config and frame size;
pitch within 0.5% at time ratios 0.5..2.0 (sine at two registers, harmonic tone); pitch-shift lands on
+-1, 7, 12 semitones alone and combined with a stretch; clicks land on the ideal time map within 1
sample (2 with pitch) with onset spread <= 0.1 ms (2 ms with pitch) and the output length is exact;
burst pre-echo < -30 dB at 0.8..1.25; stereo inter-channel phase held within 0.02 rad and identical
channels give identical output; unity ratios are transparent (< 1e-5 relative error); process() does
no heap allocation across ratio changes and a reset; output bit-identical across runs, across call
block sizes (512 vs a 1..4096 mix) and after a reset; NEON within 1e-3 of scalar; ratio sweeps every
block stay click-free; latency reported and a short feed stalls without garbage; the reported
latency covers every output frame and is not padded; dense onsets (every 1100..3000 frames at
N = 2048, 7919 at N = 8192, PV ratios 0.8..2.5) never stall a deck fed `stretch_input_needed()`
or one fed more, and no frame runs more than 0.75 N ahead of the map; ratios set before or after a
reset give a bit-identical stream.

Also checked once by hand: a `[[clang::nonblocking]]` harness built with `-fsanitize=realtime`
(Homebrew LLVM) runs 2000 blocks of `stretch_process` with ratio changes and a reset with no RTSan
report; the test also passes under ASan + UBSan in Debug.

## Listening

`benchmarks/stretch_render` renders WAV in, WAV out at 0.5, 0.8, 0.9, 1, 1.1, 1.25, 2 (pitch 1),
-4 st, +4 st, and 1.25 with +2 st. Synthetic drum loop, pad and vowel-like voice (`synth:drums`,
`synth:pad`, `synth:vocal`), plus Citizen DJ (Library of Congress, public domain) excerpts:
ragtime piano, opera vocal, blues. Durations are exact and RMS stays within 0.6 dB of the source.

What to listen for: the drum loop at 0.5 and 2.0 (hit sharpness, flamming), the pad at 2.0
(phasiness, chorus-like smear), the voice at 0.8 and +-4 st (metallic tone, formant shift with
pitch, which is expected in v0).

## Not done yet / next

- Formant preservation for pitch shifts (spectral envelope from cepstrum, re-apply after shift).
- Multi-resolution or adaptive frame size (short frames on drums, long on pads).
- Per-frame transient/tonal split instead of whole-frame locks (helps dense mixes where a hit sits on
  a sustained chord).
- NEON resampler inner loop.
