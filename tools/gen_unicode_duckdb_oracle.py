#!/usr/bin/env python3
"""gen_unicode_duckdb_oracle.py: dump DuckDB 1.5.5 upper()/lower() as test data (G2CHK-1362).

    python3 -I tools/gen_unicode_duckdb_oracle.py          # needs duckdb==1.5.5 importable
    python3 -I tools/gen_unicode_duckdb_oracle.py --diff   # also rewrite the expected-diff file
                                                           # (review every changed row before committing)

Run by hand only. CMake, ctest and tools/gen_unicode.py never call it, and gen_unicode.py --check
stays offline and duckdb-free. Gestalt2 never runs DuckDB: bolt's case mapping is the UCD 16.0.0
core (bolt::unicode), and DuckDB survives only as a differential test oracle
(test_bolt_unicode_duckdb_oracle, contract docs/research/unicode-core-contract.md rev 3, section 9).

Outputs (deterministic, LF):
    tests/oracle/duckdb-1.5.5-case.tsv
        cp<TAB>upper<TAB>lower, hex scalar values (a multi-code-point result is space-separated),
        one row for every scalar value where upper(chr(cp)) or lower(chr(cp)) is not chr(cp).
        A scalar value with no row maps to itself under both functions.
    tests/oracle/duckdb-1.5.5-case-expected-diff.tsv   (--diff only)
        cp<TAB>fn<TAB>duckdb<TAB>bolt for every scalar value and function where bolt's kernel
        answer (UCD 16.0.0 simple mapping, computed here from the pinned UnicodeData.txt) differs
        from DuckDB's. The C++ test recomputes bolt's side from the kernels and must match exactly.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DUCKDB_VERSION = "1.5.5"
ORACLE = ROOT / "tests/oracle/duckdb-1.5.5-case.tsv"
EXPECTED = ROOT / "tests/oracle/duckdb-1.5.5-case-expected-diff.tsv"
UNICODE_DATA = ROOT / "THIRD_PARTY/unicode/16.0.0/UnicodeData.txt"
LAST_CP = 0x10FFFF
CHUNK = 0x10000


def scalar_values():
    return [cp for cp in range(LAST_CP + 1) if not 0xD800 <= cp <= 0xDFFF]


def seq(s):
    return " ".join("%04X" % ord(c) for c in s)


def dump_duckdb():
    import duckdb   # imported here so --help works without it

    if duckdb.__version__ != DUCKDB_VERSION:
        sys.exit("need duckdb==%s, found %s" % (DUCKDB_VERSION, duckdb.__version__))
    con = duckdb.connect()
    rows = {}
    for lo in range(0, LAST_CP + 1, CHUNK):
        cps = [cp for cp in range(lo, min(lo + CHUNK, LAST_CP + 1)) if not 0xD800 <= cp <= 0xDFFF]
        if not cps:
            continue
        got = con.execute("SELECT cp, upper(chr(cp)), lower(chr(cp)) FROM unnest(?) t(cp) ORDER BY cp",
                          [cps]).fetchall()
        if len(got) != len(cps):
            sys.exit("duckdb returned %d rows for %d code points at %X" % (len(got), len(cps), lo))
        for cp, up, low in got:
            me = chr(cp)
            if up != me or low != me:
                rows[cp] = (seq(up), seq(low))
    return rows


def write(path, header, lines):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("".join("# %s\n" % h for h in header))
        fh.write("".join(line + "\n" for line in lines))


def ucd_simple():
    """UnicodeData.txt fields 12/13 (simple upper/lower); ranges carry no mappings."""
    upper, lower = {}, {}
    with open(UNICODE_DATA, encoding="utf-8") as fh:
        for line in fh:
            f = line.rstrip("\n").split(";")
            if len(f) != 15:
                continue
            cp = int(f[0], 16)
            if f[12]:
                upper[cp] = int(f[12], 16)
            if f[13]:
                lower[cp] = int(f[13], 16)
    return upper, lower


def read_oracle():
    rows = {}
    with open(ORACLE, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            cp, up, low = line.rstrip("\n").split("\t")
            rows[int(cp, 16)] = (up, low)
    return rows


def expected_diff(rows):
    upper, lower = ucd_simple()
    out = []
    for cp in scalar_values():
        me = "%04X" % cp
        duck = rows.get(cp, (me, me))
        bolt = ("%04X" % upper.get(cp, cp), "%04X" % lower.get(cp, cp))
        for fn, d, b in (("upper", duck[0], bolt[0]), ("lower", duck[1], bolt[1])):
            if d != b:
                out.append("%s\t%s\t%s\t%s" % (me, fn, d, b))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--diff", action="store_true", help="also rewrite the expected-diff file")
    ap.add_argument("--diff-only", action="store_true", help="rewrite the expected-diff file from the "
                    "checked-in oracle TSV without running DuckDB")
    a = ap.parse_args(argv)
    if not a.diff_only:
        rows = dump_duckdb()
        write(ORACLE, [
            "DuckDB %s upper()/lower() of every Unicode scalar value, dumped by "
            "tools/gen_unicode_duckdb_oracle.py (G2CHK-1362)." % DUCKDB_VERSION,
            "Produced by DuckDB (MIT licence, (c) DuckDB Foundation). Test data only: bolt does not ship it.",
            "cp<TAB>upper<TAB>lower in hex; a scalar value with no row maps to itself under both.",
        ], ["%04X\t%s\t%s" % (cp, rows[cp][0], rows[cp][1]) for cp in sorted(rows)])
        print("wrote %s (%d rows)" % (ORACLE.relative_to(ROOT), len(rows)))
    if a.diff or a.diff_only:
        diff = expected_diff(read_oracle())
        write(EXPECTED, [
            "Reviewed list of (code point, function) pairs where bolt's kernel case mapping (UCD 16.0.0",
            "simple mapping, bolt::unicode core) differs from DuckDB %s. test_bolt_unicode_duckdb_oracle" % DUCKDB_VERSION,
            "fails on any difference from this list. The core is the authority, not DuckDB.",
            "cp<TAB>fn<TAB>duckdb<TAB>bolt in hex.",
        ], diff)
        print("wrote %s (%d rows)" % (EXPECTED.relative_to(ROOT), len(diff)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
