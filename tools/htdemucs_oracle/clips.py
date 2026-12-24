"""clips.py <wav dir> <out dir>: <clip>_<stem>.wav (float32 stereo) to planar <clip>/source/<stem>.f32 and mix.f32.

Each source is halved so that the mix stays below full scale; the mix is their sum, rounded once.
"""
import array
import os
import struct
import sys

CLIPS = {
    "house": ["drums", "bass", "other"],
    "voice": ["drums", "bass", "other", "vocals"],
    "metal": ["drums", "bass", "other"],
}


def read(path):
    data = open(path, "rb").read()
    assert data[:4] == b"RIFF" and data[36:40] == b"data", path
    size = struct.unpack("<I", data[40:44])[0]
    samples = array.array("f")
    samples.frombytes(data[44:44 + size])
    return samples


def write(path, samples):
    with open(path, "wb") as f:
        samples.tofile(f)


src, out = sys.argv[1:3]
for clip, stems in CLIPS.items():
    os.makedirs(f"{out}/{clip}/source", exist_ok=True)
    audio = {s: read(f"{src}/{clip}_{s}.wav") for s in stems}
    n = min(len(a) for a in audio.values()) // 2
    total = [0.0] * (2 * n)
    for stem, a in audio.items():
        planar = array.array("f", [0.5 * x for x in a[0:2 * n:2]] + [0.5 * x for x in a[1:2 * n:2]])
        write(f"{out}/{clip}/source/{stem}.f32", planar)
        for i in range(2 * n):
            total[i] += planar[i]
    write(f"{out}/{clip}/mix.f32", array.array("f", total))
