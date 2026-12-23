# .boltw weight files and the PyTorch checkpoint reader (MAXX-102)

2026-12-23. Ticket MAXX-102 (epic MAXX-101, Bolt-native stem separation). Plan: music-maxxing
`docs/research/2026-12-21-stems-pure-cpp.md` section 3.3. KB: `eng_kb` was down (HTTP 502), so nothing was cited
from it; the repo's decision log and design log hold no record on weight files.

## What landed

| Piece | Where | Links into |
|---|---|---|
| `.boltw` reader and writer | `io/bolt_weights.h`, target `bolt::weights` | the runtime that loads a model |
| STORED zip + restricted pickle + conversion | `io/bolt_torch_zip.h`, target `bolt::torch_zip` | offline tools only |
| Converter and `--info` | `tools/bolt_weights_convert.cpp` | - |
| Caps | `io/bolt_weights_limits.h` | - |
| Tests, fuzz target | `test_bolt_weights`, `test_bolt_torch_unpickle`, `fuzz_torch_zip` | - |

    bolt_weights_convert in.th out.boltw --model htdemucs --licence research_only --expect-sha256 8726e21a

## Format

Fixed 256-byte header, config table (128-byte typed records, no JSON), tensor table (160-byte records), then
tensor bytes from a 16 KiB boundary, file length a multiple of 16 KiB. Tables are sorted by name and tensors are
laid out in table order on 64-byte boundaries, so a model has exactly one encoding. The reader recomputes each
offset and compares for equality; overlaps and holes cannot be expressed. The metadata CRC-32C is always checked;
per-tensor CRCs only by `weights_verify()`, because that reads the whole file. The licence tag is mandatory.

The whole mapping can go to `buf_wrap_host` as one buffer on the CPU and on Metal (tested on both), and each
tensor is an element offset into it.

## What the checkpoint reader accepts

29 protocol-2 opcodes and 19 globals. A GLOBAL off the list is refused where it stands, before any argument is
read. REDUCE makes an inert node after checking argument shapes; there is no call. Published Demucs packages also
carry a training log with numpy scalars, so `numpy.core.multiarray.scalar`, `numpy.dtype` and `_codecs.encode` are
on the list as opaque markers whose results hold nothing.

Refused, on purpose: compressed or encrypted entries, archive comments, central extra fields, zip64 sizes (4 GiB
and more), big-endian checkpoints, tensors that are not dense C order, dtypes outside F32 / F16 / BF16 / I8, rank
over 4, integers wider than 32 bits. A bare state dict with an I64 `num_batches_tracked` is refused too rather than
converted without it; no model we plan to run has one.

Weights keep their stored dtype: htdemucs is published in f16 and stays f16 (GEMM widens while packing).

## Checked

- The published htdemucs checkpoint (sha256 `8726e21a...`): 533 tensors, 70 config records, 84,082,688 bytes. Every
  tensor was compared byte for byte with its raw zip storage by a separate script that only lists opcodes
  (`pickletools.genops`; it does not unpickle).
- `fuzz_torch_zip` (ASan + UBSan, Homebrew clang): 1,933,588 runs in 121 s from the four checked-in seeds, no finding.
- Both test binaries under ASan + UBSan.

The real-file test is registered only when `-DBOLT_HTDEMUCS_TH=<path>` is given (ctest label `research_weights`);
CI has no such file.
