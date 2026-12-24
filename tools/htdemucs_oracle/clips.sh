#!/bin/sh
# clips.sh <mm_render> <dir of ooh_{a4,d4,g3}.wav> <work dir> <fixtures/stems dir>
# Renders the per-stem sources of the three oracle clips with music-maxxing and mixes them (clips.py).
set -eu
render=$1 voice=$2 work=$3 out=$4
here=$(cd "$(dirname "$0")" && pwd)
one() { "$render" "$here/clips/$1.lua" -o "$work/$1.wav" --seconds "$2" --seed "$3" --rate 44100 --format f32 $4 ${5+"$5"}; }
mkdir -p "$work"
for s in drums bass other; do one house_$s 10 107 --no-samples; done
for s in drums bass other vocals; do one voice_$s 9 110 --samples "$voice"; done
for s in drums bass other; do one metal_$s 8.5 113 --no-samples; done
python3 -I "$here/clips.py" "$work" "$out"
