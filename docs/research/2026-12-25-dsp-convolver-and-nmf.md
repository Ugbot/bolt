# Partitioned convolution and partially fixed NMF (MAXX-65)

Date: 2026-12-25. `include/bolt/kernels/dsp/convolver.h` and `nmf.h`, tests `tests/test_bolt_dsp_convolver.cpp`, bench
`bench_dsp`. Prior records: the MAXX-5 FFT note ([dsp-kernels-fft](2026-12-17-dsp-kernels-fft.md)), which the convolver is
built on. The engineering KB has none on convolution with long responses or on NMF.

## The convolver

For impulse responses (cabinets, rooms) on an audio thread. Uniform partitions of B samples, overlap-save with a
frequency-domain delay line, and the first B taps summed directly, so nothing is late (Gardner, JAES 43(3), 1995).

What makes the work even: for the next block only the first tail partition needs the block that has just ended. The products
of all the others are done during the block before, a share with each sample. The step at a block boundary is one real FFT pair of
2B points and one partition's products, however long the response is. A call of whole blocks does the same work every
time, which a test reads off the convolver's own counters.

A change of response crossfades between two sets of products over one ring of input spectra, and starts at a block boundary so
that its products are spread like any others.

Checked against direct convolution in double: 50 pairs of block (8-1024) and response length (1-4801 taps), scalar and NEON,
all more than 120 dB below the output. The bits do not depend on how the input is cut into calls, a change of response
in the middle of a block included. Passes under `-fsanitize=realtime` (clang 23) and under address and undefined-behaviour
sanitizers.

Speed, M5 Max, one thread, best of 25 at a load average of about 50, blocks of 64, ns per sample:

| Response | scalar | NEON |
|---|---|---|
| 1024 taps | 13.7 | 9.2 |
| 4096 taps | 23.5 | 18.4 |
| 48000 taps | 214 | 197 |

At 48 kHz a sample lasts 20,833 ns.

## NMF

Partially fixed NMF: some spectra are given (drums), the rest are learnt from the signal. Lee and Seung's updates for the
Kullback-Leibler divergence, with H and W updated from the same model, so a round is one pass over the frames. It is checked
against a plain version in double built from whole matrices (1, 5 and 40 rounds, strengths within 1e-3) and on parts whose
strengths are known. 23 ns per frame, part and round at 64 bands; the sum over the bands is in order, for the bits, and
not vectorised.

## Marks

`dsp_rt.h` has `BOLT_DSP_NONBLOCKING`, clang's `nonblocking` attribute where there is one. These two headers are the first
to carry it.
