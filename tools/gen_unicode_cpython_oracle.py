#!/usr/bin/env python3
"""gen_unicode_cpython_oracle.py: dump CPython str.upper/lower/isspace as test data (G2CHK-1370).

    python3.14 -I tools/gen_unicode_cpython_oracle.py   # needs CPython 3.14, unicodedata 16.0.0

Run by hand only. CMake, ctest and tools/gen_unicode.py never call it. bolt's Python string
kernels (utf8_case_map_python, py_isspace) read the UCD 16.0.0 core; this dump records what a
real CPython whose unicodedata.unidata_version equals bolt::unicode::kUnicodeVersion answers,
so test_bolt_unicode_cpython_oracle catches any drift from the interpreter, not only from the
core it is built on.

Output (deterministic, LF): tests/oracle/cpython-3.14-unicode-16.0.0-str.tsv
    case<TAB>cp<TAB>upper<TAB>lower
        hex scalar values, a multi-code-point result space-separated; one row for every scalar
        value whose str.upper() or str.lower() is not itself. No row: maps to itself under both.
    space<TAB>cp
        every code point whose chr(cp).isspace() is true.
    sigma<TAB>ctx<TAB>lo<TAB>hi<TAB>positions
        Final_Sigma (CPython's handle_capital_sigma) over every scalar value X in the contexts
        ctx = AXS ('A'+X+'\\u03A3'), ASX ('A'+'\\u03A3'+X) and XAS (X+'A'+'\\u03A3'). positions
        is the comma-separated list of input positions (0..2) holding U+03A3 that lower() maps
        to U+03C2; every other U+03A3 maps to U+03C3 and every other code point to its own
        case row. One row per maximal run lo..hi of X with the same non-empty position list.
"""

import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_VERSION = (3, 14)
UNIDATA = "16.0.0"
ORACLE = ROOT / "tests/oracle/cpython-3.14-unicode-16.0.0-str.tsv"
LAST_CP = 0x10FFFF
SIGMA, SMALL, FINAL = "Σ", "σ", "ς"
CONTEXTS = (("AXS", lambda x: "A" + x + SIGMA), ("ASX", lambda x: "A" + SIGMA + x),
            ("XAS", lambda x: x + "A" + SIGMA))


def scalar_values():
    return [cp for cp in range(LAST_CP + 1) if not 0xD800 <= cp <= 0xDFFF]


def seq(s):
    return " ".join("%04X" % ord(c) for c in s)


def final_positions(s):
    """Positions of U+03A3 in s that s.lower() maps to U+03C2.

    CPython's lower() is context free except for U+03A3, so the output is the concatenation of
    each input code point's own lower(); walking that concatenation checks the model as well.
    """
    out = s.lower()
    at, pos = 0, []
    for i, c in enumerate(s):
        if c == SIGMA:
            if out[at] not in (SMALL, FINAL):
                sys.exit("unexpected lower() of U+03A3 in %s" % seq(s))
            if out[at] == FINAL:
                pos.append(i)
            at += 1
            continue
        lc = c.lower()
        if out[at:at + len(lc)] != lc:
            sys.exit("lower() of %s is not per code point outside U+03A3" % seq(s))
        at += len(lc)
    if at != len(out):
        sys.exit("lower() of %s has trailing output" % seq(s))
    return ",".join(str(p) for p in pos)


def main():
    if sys.version_info[:2] != PY_VERSION or unicodedata.unidata_version != UNIDATA:
        sys.exit("need CPython %d.%d with unicodedata %s, found %s with %s" % (
            PY_VERSION + (UNIDATA, sys.version.split()[0], unicodedata.unidata_version)))
    lines = []
    cps = scalar_values()
    for cp in cps:
        c = chr(cp)
        up, low = c.upper(), c.lower()
        if up != c or low != c:
            lines.append("case\t%04X\t%s\t%s" % (cp, seq(up), seq(low)))
    for cp in range(LAST_CP + 1):
        if chr(cp).isspace():
            lines.append("space\t%04X" % cp)
    for name, build in CONTEXTS:
        run = None   # [lo, hi, positions]
        for cp in cps:
            p = final_positions(build(chr(cp)))
            if run is not None and p == run[2] and cp == run[1] + 1:
                run[1] = cp
                continue
            if run is not None and run[2]:
                lines.append("sigma\t%s\t%04X\t%04X\t%s" % (name, run[0], run[1], run[2]))
            run = [cp, cp, p]
        if run is not None and run[2]:
            lines.append("sigma\t%s\t%04X\t%04X\t%s" % (name, run[0], run[1], run[2]))
    header = [
        "CPython %s (unicodedata %s) str.upper / str.lower / str.isspace, dumped by" % (
            sys.version.split()[0], unicodedata.unidata_version),
        "tools/gen_unicode_cpython_oracle.py (G2CHK-1370). Produced by CPython (PSF licence).",
        "Test data only: bolt does not ship it. Format: see the generator's docstring.",
    ]
    with open(ORACLE, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("".join("# %s\n" % h for h in header))
        fh.write("".join(line + "\n" for line in lines))
    print("wrote %s (%d rows)" % (ORACLE.relative_to(ROOT), len(lines)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
