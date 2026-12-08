#!/usr/bin/env python3
"""gen_unicode.py: bolt::unicode property tables from the pinned UCD 16.0.0 (G2CHK-1350).

    python3 -I tools/gen_unicode.py            # regenerate the checked-in outputs
    python3 -I tools/gen_unicode.py --check    # verify inputs and licence, fail on stale output

Inputs are the 21 Unicode Character Database files under THIRD_PARTY/unicode/16.0.0,
pinned by THIRD_PARTY/unicode/manifest.json (official source URL + sha256 per file)
and the Unicode License V3 at THIRD_PARTY/unicode-LICENSE. They are read as data
only. Python 3.9 stdlib only; the stdlib `unicodedata` module is never consulted.
Builds compile the checked-in outputs and never run this script.

Outputs (deterministic, LF, no timestamps):
    include/bolt/unicode/bolt_unicode_data.h   constants, enums, records, extern tables
    src/unicode/bolt_unicode_data.cpp          table definitions

The contract is docs/research/unicode-core-contract.md rev 3 (G2CHK-1358), sections 2, 4 and 9.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "16.0.0"
VERSION_PARTS = (16, 0, 0)
TABLE_VERSION = 3   # bump when the generated layout or a derivation changes
UCD_BASE = "https://www.unicode.org/Public/16.0.0/ucd/"
ARCHIVE_SOURCE = UCD_BASE + "UCD.zip"
ARCHIVE_SHA256 = "c86dd81f2b14a43b0cc064aa5f89aa7241386801e35c59c7984e579832634eb2"
LICENSE_FILE = "THIRD_PARTY/unicode-LICENSE"
LICENSE_SOURCE = "https://www.unicode.org/license.txt"
LICENSE_SHA256 = "e7a93b009565cfce55919a381437ac4db883e9da2126fa28b91d12732bc53d96"
LICENSE_SPDX = "Unicode-3.0"
SPECIFICATIONS = [
    {"name": "UAX #29", "title": "Unicode Text Segmentation", "revision": 45,
     "url": "https://www.unicode.org/reports/tr29/tr29-45.html"},
    {"name": "UAX #15", "title": "Unicode Normalization Forms", "revision": 56,
     "url": "https://www.unicode.org/reports/tr15/tr15-56.html"},
    {"name": "UAX #44", "title": "Unicode Character Database", "revision": 34,
     "url": "https://www.unicode.org/reports/tr44/tr44-34.html"},
]
REQUIRED = (
    "CaseFolding.txt",
    "CompositionExclusions.txt",
    "DerivedAge.txt",
    "DerivedCoreProperties.txt",
    "DerivedNormalizationProps.txt",
    "EastAsianWidth.txt",
    "NormalizationTest.txt",
    "PropList.txt",
    "PropertyValueAliases.txt",
    "ScriptExtensions.txt",
    "Scripts.txt",
    "SpecialCasing.txt",
    "UnicodeData.txt",
    "auxiliary/GraphemeBreakProperty.txt",
    "auxiliary/GraphemeBreakTest.txt",
    "auxiliary/SentenceBreakProperty.txt",
    "auxiliary/SentenceBreakTest.txt",
    "auxiliary/WordBreakProperty.txt",
    "auxiliary/WordBreakTest.txt",
    "emoji/emoji-data.txt",
    "emoji/emoji-variation-sequences.txt",
)
OUT_HEADER = "include/bolt/unicode/bolt_unicode_data.h"
OUT_SOURCE = "src/unicode/bolt_unicode_data.cpp"
LIMITS_HEADER = "include/bolt/unicode/bolt_unicode_limits.h"

LAST_CP = 0x10FFFF
NCP = LAST_CP + 1
BLOCK = 256                     # code points per stage-2 block
STAGE1 = NCP // BLOCK           # 0x1100
PART_SHIFT = 7                  # stage-2 blocks per initializer part = 128 (32,768 elements)
PART_ROWS = 1 << PART_SHIFT
INIT_ELEMS = 65535              # MSVC: no initializer above this many elements
STRING_BYTES = 16 * 1024        # MSVC: no string literal above this size

# Hangul (Unicode ch. 3 §3.12)
S_BASE, L_BASE, V_BASE, T_BASE = 0xAC00, 0x1100, 0x1161, 0x11A7
L_COUNT, V_COUNT, T_COUNT = 19, 21, 28
N_COUNT = V_COUNT * T_COUNT
S_COUNT = L_COUNT * N_COUNT
CGJ = 0x034F
REPLACEMENT = 0xFFFD

# Fixed enum orders (contract §4). Members are PropertyValueAliases names of the property.
ENUMS = {
    "GeneralCategory": ("gc", "Lu Ll Lt Lm Lo Mn Mc Me Nd Nl No Pc Pd Ps Pe Pi Pf Po Sm Sc Sk So "
                              "Zs Zl Zp Cc Cf Cs Co Cn".split()),
    "GraphemeBreak": ("GCB", "Other CR LF Control Extend ZWJ Regional_Indicator Prepend SpacingMark "
                             "L V T LV LVT".split()),
    "IndicConjunctBreak": ("InCB", "None Consonant Extend Linker".split()),
    "WordBreak": ("WB", "Other CR LF Newline Extend ZWJ Regional_Indicator Format Katakana "
                        "Hebrew_Letter ALetter Single_Quote Double_Quote MidNumLet MidLetter MidNum "
                        "Numeric ExtendNumLet WSegSpace".split()),
    "SentenceBreak": ("SB", "Other CR LF Extend Sep Format Sp Lower Upper OLetter Numeric ATerm "
                            "SContinue STerm Close".split()),
    "EastAsianWidth": ("ea", "N A H F Na W".split()),
    "QcValue": ("NFC_QC", "Yes No Maybe".split()),
}
GC_GROUPS = (
    ("kGcL", "Lu Ll Lt Lm Lo"), ("kGcLC", "Lu Ll Lt"), ("kGcM", "Mn Mc Me"), ("kGcN", "Nd Nl No"),
    ("kGcP", "Pc Pd Ps Pe Pi Pf Po"), ("kGcS", "Sm Sc Sk So"), ("kGcZ", "Zs Zl Zp"),
    ("kGcC", "Cc Cf Cs Co Cn"),
)
# BinProp bit order: append only, never reorder (contract §4).
BIN_PROPS = (
    "Alphabetic", "Lowercase", "Uppercase", "Cased", "Case_Ignorable", "Default_Ignorable_Code_Point",
    "White_Space", "Math", "Hex_Digit", "ASCII_Hex_Digit", "Dash", "Quotation_Mark",
    "Terminal_Punctuation", "Sentence_Terminal", "Diacritic", "Extender", "Ideographic",
    "Noncharacter_Code_Point", "ID_Start", "ID_Continue", "XID_Start", "XID_Continue",
    "Changes_When_Lowercased", "Changes_When_Uppercased", "Changes_When_Titlecased",
    "Changes_When_Casefolded", "Changes_When_Casemapped", "Full_Composition_Exclusion",
    "Extended_Pictographic", "Emoji", "Emoji_Presentation", "Emoji_Modifier", "Emoji_Modifier_Base",
    "Emoji_Component", "Regional_Indicator", "Emoji_Variation_Base",
)
BIN_SOURCES = {
    "DerivedCoreProperties.txt": (
        "Alphabetic", "Lowercase", "Uppercase", "Cased", "Case_Ignorable",
        "Default_Ignorable_Code_Point", "Math", "ID_Start", "ID_Continue", "XID_Start", "XID_Continue",
        "Changes_When_Lowercased", "Changes_When_Uppercased", "Changes_When_Titlecased",
        "Changes_When_Casefolded", "Changes_When_Casemapped"),
    "PropList.txt": (
        "White_Space", "Hex_Digit", "ASCII_Hex_Digit", "Dash", "Quotation_Mark", "Terminal_Punctuation",
        "Sentence_Terminal", "Diacritic", "Extender", "Ideographic", "Noncharacter_Code_Point",
        "Regional_Indicator"),
    "DerivedNormalizationProps.txt": ("Full_Composition_Exclusion",),
    "emoji/emoji-data.txt": (
        "Extended_Pictographic", "Emoji", "Emoji_Presentation", "Emoji_Modifier", "Emoji_Modifier_Base",
        "Emoji_Component"),
}
# @missing lines of properties this generator does not derive; declared so that an
# unknown @missing line still fails (contract §2).
UNUSED_MISSING = {
    "DerivedNormalizationProps.txt": ("NFKC_SCF",),
}
# PropertyValueAliases.txt documents defaults; the ones for properties derived here
# must agree with the built-in defaults. Others document properties not derived here.
PVA_DEFAULTS = {
    "General_Category": "Unassigned", "Decomposition_Mapping": "<code point>",
    "Simple_Lowercase_Mapping": "<code point>", "Simple_Uppercase_Mapping": "<code point>",
    "Simple_Titlecase_Mapping": "<code point>", "Simple_Case_Folding": "<code point>",
    "Case_Folding": "<code point>", "Lowercase_Mapping": "<code point>",
    "Uppercase_Mapping": "<code point>", "Titlecase_Mapping": "<code point>",
}
CAPS = ("kCaseFullCp", "kCaseExpansion", "kNfDecompCp", "kNfStreamSafeRun", "kNfReorderCp",
        "kNfExpansionCanon", "kNfExpansionCompat", "kCaselessSegCp", "kScriptExtCap", "kNfkcCfExpansion")
HEX = set("0123456789ABCDEFabcdef")


class GenError(ValueError):
    """Any input, licence, derivation or staleness failure."""


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Verification (boggart genwidth.verify pattern)
# ---------------------------------------------------------------------------

def verify(data_dir):
    """Check manifest, file set, per-file hashes and licence. Returns the manifest."""
    data_dir = Path(data_dir)
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise GenError("missing manifest " + str(manifest_path))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("version") != VERSION:
        raise GenError("manifest version must be " + VERSION)
    expected = [VERSION + "/" + rel for rel in REQUIRED]
    files = manifest.get("files")
    if not isinstance(files, list):
        raise GenError("manifest files must be a list")
    paths = [item.get("path") for item in files]
    if len(paths) != len(set(paths)):
        raise GenError("manifest lists a file twice")
    if sorted(paths) != sorted(expected):
        missing = sorted(set(expected) - set(paths))
        extra = sorted(set(paths) - set(expected))
        raise GenError("manifest file set differs: missing %s extra %s" % (missing, extra))
    on_disk = sorted(p.relative_to(data_dir).as_posix() for p in (data_dir / VERSION).rglob("*")
                     if p.is_file())
    if on_disk != sorted(expected):
        raise GenError("pinned directory differs from the manifest: %s" %
                       sorted(set(on_disk) ^ set(expected)))
    for item in files:
        rel = item["path"][len(VERSION) + 1:]
        if item.get("source") != UCD_BASE + rel:
            raise GenError("wrong source for " + item["path"])
        if sha256(data_dir / item["path"]) != item.get("sha256"):
            raise GenError("sha256 mismatch for " + item["path"])
    if manifest.get("license_file") != LICENSE_FILE or manifest.get("license_sha256") != LICENSE_SHA256:
        raise GenError("manifest licence entry must be %s with sha256 %s" % (LICENSE_FILE, LICENSE_SHA256))
    if manifest.get("license_source") != LICENSE_SOURCE or manifest.get("license_spdx") != LICENSE_SPDX:
        raise GenError("manifest licence source/SPDX mismatch")
    license_path = data_dir.parent.parent / LICENSE_FILE
    if not license_path.is_file() or sha256(license_path) != LICENSE_SHA256:
        raise GenError("licence file missing or sha256 mismatch: " + str(license_path))
    if manifest.get("archive_source") != ARCHIVE_SOURCE or manifest.get("archive_sha256") != ARCHIVE_SHA256:
        raise GenError("manifest archive provenance mismatch")
    if manifest.get("specifications") != SPECIFICATIONS:
        raise GenError("manifest specifications must list UAX #29 rev 45, UAX #15 rev 56, UAX #44 rev 34")
    return manifest


def make_manifest(data_dir):
    """The manifest for the files currently on disk (used once to pin, and by tests)."""
    data_dir = Path(data_dir)
    return {
        "version": VERSION,
        "archive_source": ARCHIVE_SOURCE,
        "archive_sha256": ARCHIVE_SHA256,
        "license_file": LICENSE_FILE,
        "license_source": LICENSE_SOURCE,
        "license_sha256": LICENSE_SHA256,
        "license_spdx": LICENSE_SPDX,
        "specifications": SPECIFICATIONS,
        "files": [{"path": VERSION + "/" + rel, "source": UCD_BASE + rel,
                   "sha256": sha256(data_dir / VERSION / rel)} for rel in REQUIRED],
    }


# ---------------------------------------------------------------------------
# UCD parsing (contract §2 rules; the C++ test reader follows the same rules)
# ---------------------------------------------------------------------------

def hex_cp(text):
    text = text.strip()
    if not text or len(text) > 6 or any(c not in HEX for c in text):
        raise GenError("bad code point %r" % text)
    cp = int(text, 16)
    if cp > LAST_CP:
        raise GenError("code point out of range %r" % text)
    return cp


def span(field):
    """'XXXX' or 'XXXX..YYYY' -> range; anything else raises."""
    parts = field.strip().split("..")
    if len(parts) not in (1, 2):
        raise GenError("bad range %r" % field)
    lo, hi = hex_cp(parts[0]), hex_cp(parts[-1])
    if lo > hi:
        raise GenError("reversed range %r" % field)
    return range(lo, hi + 1)


def cps(field):
    return [hex_cp(x) for x in field.split()]


class UcdFile:
    """One semicolon-separated UCD property file: @missing lines and entries, in file order."""

    def __init__(self, path, name):
        self.name = name
        self.missing = []       # (lineno, range, fields)
        self.entries = []       # (lineno, range, fields)
        self.handled = set()    # indices into missing that were applied or declared unused
        for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if line.startswith("# @missing:"):
                body = line[len("# @missing:"):].split("#", 1)[0]
                f = [x.strip() for x in body.split(";")]
                if len(f) < 2:
                    raise GenError("%s:%d: malformed @missing line" % (name, n))
                self.missing.append((n, span(f[0]), f[1:]))
                continue
            data = line.split("#", 1)[0].strip()
            if not data:
                continue
            f = [x.strip() for x in data.split(";")]
            self.entries.append((n, span(f[0]), f[1:]))

    def enum(self, prop, canon, default):
        """Per-cp values of one enumerated property. prop None = single-property file.
        @missing lines are applied first, in file order; then explicit entries."""
        vals = [default] * NCP
        for i, (n, r, f) in enumerate(self.missing):
            if prop is None and len(f) == 1:
                value = f[0]
            elif prop is not None and len(f) == 2 and f[0] == prop:
                value = f[1]
            else:
                continue
            value = canon(value, "%s:%d" % (self.name, n))
            vals[r.start:r.stop] = [value] * len(r)
            self.handled.add(i)
        for n, r, f in self.entries:
            if prop is None:
                value = f[0]
            elif len(f) >= 2 and f[0] == prop:
                value = f[1]
            else:
                continue
            value = canon(value, "%s:%d" % (self.name, n))
            vals[r.start:r.stop] = [value] * len(r)
        return vals

    def binary(self, prop):
        out = bytearray(NCP)
        seen = False
        for n, r, f in self.entries:
            if f[0] == prop:
                if len(f) != 1:
                    raise GenError("%s:%d: binary property %s with a value" % (self.name, n, prop))
                out[r.start:r.stop] = b"\x01" * len(r)
                seen = True
        if not seen:
            raise GenError("%s: binary property %s not found" % (self.name, prop))
        return out

    def declare_unused(self, prop):
        for i, (n, r, f) in enumerate(self.missing):
            if len(f) >= 2 and f[0] == prop:
                self.handled.add(i)

    def check_missing_handled(self):
        for i, (n, r, f) in enumerate(self.missing):
            if i not in self.handled:
                raise GenError("%s:%d: @missing line not applied: %s" % (self.name, n, "; ".join(f)))


def property_aliases(path):
    """PropertyValueAliases.txt -> {prop: [(short, long, aliases...)] in file order}."""
    props = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith("# @missing:"):
            f = [x.strip() for x in line[len("# @missing:"):].split("#", 1)[0].split(";")]
            if len(f) != 3:
                raise GenError("PropertyValueAliases.txt:%d: malformed @missing line" % n)
            span(f[0])
            want = PVA_DEFAULTS.get(f[1])
            if want is not None and f[2] != want:
                raise GenError("PropertyValueAliases.txt:%d: default for %s is %s, generator assumes %s"
                               % (n, f[1], f[2], want))
            continue
        data = line.split("#", 1)[0].strip()
        if not data:
            continue
        f = [x.strip() for x in data.split(";")]
        if f[0] == "ccc":
            f = f[1:]       # ccc; number; short; long
        props.setdefault(f[0], []).append(tuple(f[1:]))
    return props


class EnumSpec:
    """A fixed generator enum cross-checked against PropertyValueAliases."""

    def __init__(self, cpp, members, rows):
        self.cpp = cpp
        self.members = members
        self.index = {}
        alias_row = {}
        for row in rows:
            for a in row:
                alias_row.setdefault(a, row)
        self.alias_row = alias_row
        for i, m in enumerate(members):
            row = alias_row.get(m)
            if row is None:
                raise GenError("%s member %s is not a PropertyValueAliases value" % (cpp, m))
            for a in row:
                self.index.setdefault(a, i)

    def canon(self, value, where):
        i = self.index.get(value)
        if i is None:
            raise GenError("%s: unknown %s value %r" % (where, self.cpp, value))
        return i


def unicode_data(path):
    """UnicodeData.txt with <..., First>/<..., Last> ranges expanded.

    bidi holds field 4 (Bidi_Class short name) for listed code points and "" for the rest.
    """
    gc = ["Cn"] * NCP
    bidi = [""] * NCP
    ccc = bytearray(NCP)
    digit = [-1] * NCP
    decomp = {}             # cp -> (is_compat, [cps]) single level
    upper, lower, title = {}, {}, {}
    first = None
    prev = -1
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        f = line.split(";")
        if len(f) != 15:
            raise GenError("UnicodeData.txt:%d: expected 15 fields" % n)
        cp = hex_cp(f[0])
        if cp <= prev:
            raise GenError("UnicodeData.txt:%d: code points out of order" % n)
        prev = cp
        name = f[1]
        if name.endswith(", First>"):
            if first is not None:
                raise GenError("UnicodeData.txt:%d: First without Last" % n)
            first = (cp, f)
            continue
        if name.endswith(", Last>"):
            if first is None or first[1][1][:-len("First>")] != name[:-len("Last>")] \
                    or first[1][2:] != f[2:]:
                raise GenError("UnicodeData.txt:%d: unpaired Last" % n)
            if f[5] or f[6] or f[12] or f[13] or f[14]:
                raise GenError("UnicodeData.txt:%d: range with per-cp data" % n)
            lo = first[0]
            gc[lo:cp + 1] = [f[2]] * (cp + 1 - lo)
            bidi[lo:cp + 1] = [f[4]] * (cp + 1 - lo)
            ccc[lo:cp + 1] = bytes([int(f[3])]) * (cp + 1 - lo)
            first = None
            continue
        if first is not None:
            raise GenError("UnicodeData.txt:%d: First without Last" % n)
        gc[cp] = f[2]
        bidi[cp] = f[4]
        c = int(f[3])
        if not 0 <= c <= 254:
            raise GenError("UnicodeData.txt:%d: bad ccc" % n)
        ccc[cp] = c
        if f[6]:
            d = int(f[6])
            if not 0 <= d <= 9:
                raise GenError("UnicodeData.txt:%d: bad decimal digit" % n)
            digit[cp] = d
        if f[5]:
            parts = f[5].split()
            compat = parts[0].startswith("<")
            decomp[cp] = (compat, cps(" ".join(parts[1:] if compat else parts)))
        if f[12]:
            upper[cp] = hex_cp(f[12])
        if f[13]:
            lower[cp] = hex_cp(f[13])
        if f[14]:
            title[cp] = hex_cp(f[14])
    if first is not None:
        raise GenError("UnicodeData.txt: First without Last at end of file")
    return gc, ccc, digit, decomp, upper, lower, title, bidi


# ---------------------------------------------------------------------------
# Derivations
# ---------------------------------------------------------------------------

def is_hangul(cp):
    return S_BASE <= cp < S_BASE + S_COUNT


def hangul_decompose(cp):
    s = cp - S_BASE
    out = [L_BASE + s // N_COUNT, V_BASE + (s % N_COUNT) // T_COUNT]
    if s % T_COUNT:
        out.append(T_BASE + s % T_COUNT)
    return out


class Ucd:
    """Everything the generator derives from the pinned files."""

    def __init__(self, data_dir):
        d = Path(data_dir) / VERSION
        self.files = []
        pva = property_aliases(d / "PropertyValueAliases.txt")
        self.enums = {cpp: EnumSpec(cpp, members, pva[prop]) for cpp, (prop, members) in ENUMS.items()}
        # NFC_QC has all three values (Y N M); NFD_QC/NFKD_QC use a subset of them.
        self.qc_specs = {qc: self.enums["QcValue"] for qc in ("NFC_QC", "NFD_QC", "NFKC_QC", "NFKD_QC")}
        sc_rows = pva["sc"]
        self.script_names = [row[1] for row in sc_rows]
        self.script_codes = [row[0] for row in sc_rows]
        self.enums["Script"] = EnumSpec("Script", self.script_names, sc_rows)
        if len(self.script_names) > 255:
            raise GenError("Script does not fit uint8_t")
        gc_spec = self.enums["GeneralCategory"]

        (gc, self.ccc, self.digit, self.dm, self.upper, self.lower,
         self.title, self.bidi) = unicode_data(d / "UnicodeData.txt")
        self.gc = [gc_spec.canon(v, "UnicodeData.txt") for v in gc]

        def load(rel):
            f = UcdFile(d / rel, rel)
            self.files.append(f)
            return f

        self.script = load("Scripts.txt").enum(None, self.enums["Script"].canon,
                                               self.enums["Script"].canon("Unknown", "default"))
        scx = load("ScriptExtensions.txt")
        self.scx = self._script_extensions(scx)
        self.gcb = load("auxiliary/GraphemeBreakProperty.txt").enum(None, self.enums["GraphemeBreak"].canon, 0)
        self.wb = load("auxiliary/WordBreakProperty.txt").enum(None, self.enums["WordBreak"].canon, 0)
        self.sb = load("auxiliary/SentenceBreakProperty.txt").enum(None, self.enums["SentenceBreak"].canon, 0)
        self.eaw = load("EastAsianWidth.txt").enum(None, self.enums["EastAsianWidth"].canon, 0)
        dcp = load("DerivedCoreProperties.txt")
        self.incb = dcp.enum("InCB", self.enums["IndicConjunctBreak"].canon, 0)
        dnp = load("DerivedNormalizationProps.txt")
        self.qc = {qc: dnp.enum(qc, spec.canon, 0) for qc, spec in self.qc_specs.items()}
        for prop in UNUSED_MISSING["DerivedNormalizationProps.txt"]:
            dnp.declare_unused(prop)
        self.nfkc_cf = self._nfkc_cf_map(dnp)
        age = load("DerivedAge.txt").enum(None, lambda v, w: v, None)
        proplist = load("PropList.txt")
        emoji = load("emoji/emoji-data.txt")
        by_name = {"DerivedCoreProperties.txt": dcp, "PropList.txt": proplist,
                   "DerivedNormalizationProps.txt": dnp, "emoji/emoji-data.txt": emoji}
        self.bin = {}
        for rel, names in BIN_SOURCES.items():
            for name in names:
                self.bin[name] = by_name[rel].binary(name)
        self.bin["Emoji_Variation_Base"] = self._variation_bases(d / "emoji/emoji-variation-sequences.txt")
        if sorted(self.bin) != sorted(BIN_PROPS):
            raise GenError("binary property sources do not cover BIN_PROPS")
        self.casefold = self._case_folding(load("CaseFolding.txt"))
        self.special = self._special_casing(load("SpecialCasing.txt"))
        self.exclusions = self._exclusions(load("CompositionExclusions.txt"))
        for f in self.files:
            f.check_missing_handled()
        self._check_age(age)

    def _script_extensions(self, f):
        sc = self.enums["Script"]
        out = {}
        for i, (n, r, fl) in enumerate(f.missing):
            if fl != ["<script>"]:
                raise GenError("ScriptExtensions.txt:%d: unexpected @missing value" % n)
            f.handled.add(i)        # default: Script_Extensions = {Script}; applied in code
        for n, r, fl in f.entries:
            vals = sorted(set(sc.canon(x, "ScriptExtensions.txt:%d" % n) for x in fl[0].split()))
            if not vals:
                raise GenError("ScriptExtensions.txt:%d: empty set" % n)
            for cp in r:
                out[cp] = tuple(vals)
        return out

    def _nfkc_cf_map(self, f):
        """NFKC_Casefold (G2CHK-1393): {cp: mapping} for every listed code point; an empty
        list is a code point the mapping removes. @missing <code point> (identity) is the default."""
        applied = False
        for i, (n, r, fl) in enumerate(f.missing):
            if len(fl) == 2 and fl[0] == "NFKC_CF":
                if fl[1] != "<code point>" or r != range(0, NCP):
                    raise GenError("DerivedNormalizationProps.txt:%d: unexpected NFKC_CF @missing" % n)
                f.handled.add(i)
                applied = True
        if not applied:
            raise GenError("DerivedNormalizationProps.txt: no NFKC_CF @missing line")
        out = {}
        for n, r, fl in f.entries:
            if fl[0] != "NFKC_CF":
                continue
            if len(fl) != 2:
                raise GenError("DerivedNormalizationProps.txt:%d: NFKC_CF entry without one mapping field" % n)
            m = cps(fl[1])
            for cp in r:
                if cp in out:
                    raise GenError("DerivedNormalizationProps.txt:%d: duplicate NFKC_CF entry" % n)
                out[cp] = m
        if len(out) < 1000 or out.get(0x41) != [0x61] or out.get(0xAD) != []:
            raise GenError("DerivedNormalizationProps.txt: NFKC_CF section changed shape")
        return out

    def _variation_bases(self, path):
        out = bytearray(NCP)
        for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            data = line.split("#", 1)[0].strip()
            if line.startswith("# @missing"):
                raise GenError("emoji-variation-sequences.txt:%d: unexpected @missing" % n)
            if not data:
                continue
            seq = cps(data.split(";")[0])
            if len(seq) != 2 or seq[1] not in (0xFE0E, 0xFE0F):
                raise GenError("emoji-variation-sequences.txt:%d: bad sequence" % n)
            out[seq[0]] = 1
        return out

    def _case_folding(self, f):
        out = {"C": {}, "S": {}, "F": {}, "T": {}}
        for n, r, fl in f.entries:
            if len(r) != 1 or len(fl) < 2 or fl[0] not in out:
                raise GenError("CaseFolding.txt:%d: bad entry" % n)
            cp = r.start
            if cp in out[fl[0]]:
                raise GenError("CaseFolding.txt:%d: duplicate" % n)
            m = cps(fl[1])
            if fl[0] != "F" and len(m) != 1:
                raise GenError("CaseFolding.txt:%d: simple folding with %d cps" % (n, len(m)))
            out[fl[0]][cp] = m
        if sorted(out["T"]) != [0x49, 0x130]:
            raise GenError("CaseFolding.txt: T entries must be exactly U+0049 and U+0130")
        return out

    def _special_casing(self, f):
        out = {}
        for n, r, fl in f.entries:
            # fields after the code point: lower; title; upper; [condition_list;]
            if len(r) != 1 or len(fl) < 3:
                raise GenError("SpecialCasing.txt:%d: bad entry" % n)
            if len(fl) >= 4 and fl[3]:
                continue    # language- or context-conditional: Final_Sigma is in code, lt/tr/az never
            if r.start in out:
                raise GenError("SpecialCasing.txt:%d: duplicate unconditional entry" % n)
            out[r.start] = (cps(fl[0]), cps(fl[1]), cps(fl[2]))   # lower, title, upper
        return out

    def _exclusions(self, f):
        ex = set()
        for n, r, fl in f.entries:
            if fl:
                raise GenError("CompositionExclusions.txt:%d: unexpected field" % n)
            ex.update(r)
        return ex

    def _check_age(self, age):
        nonchar = self.bin["Noncharacter_Code_Point"]
        cn = self.enums["GeneralCategory"].canon("Cn", "")
        for cp in range(NCP):
            assigned = age[cp] != "Unassigned"
            if (self.gc[cp] != cn) and not assigned:
                raise GenError("U+%04X has a category but DerivedAge says Unassigned" % cp)
            if self.gc[cp] == cn and assigned and not nonchar[cp]:
                raise GenError("U+%04X is Cn but DerivedAge assigns it" % cp)

    # -- decomposition -----------------------------------------------------
    def full_decomp(self, cp, compat, memo):
        key = (cp, compat)
        hit = memo.get(key)
        if hit is not None:
            return hit
        if is_hangul(cp):
            out = hangul_decompose(cp)
        else:
            d = self.dm.get(cp)
            if d is None or (d[0] and not compat):
                out = [cp]
            else:
                out = []
                for x in d[1]:
                    out.extend(self.full_decomp(x, compat, memo))
        memo[key] = out
        return out

    def reorder(self, seq):
        seq = list(seq)
        i = 0
        while i < len(seq):
            if self.ccc[seq[i]] == 0:
                i += 1
                continue
            j = i
            while j < len(seq) and self.ccc[seq[j]] != 0:
                j += 1
            seq[i:j] = sorted(seq[i:j], key=lambda c: self.ccc[c])   # stable
            i = j
        return seq

    def nfd(self, seq, memo):
        out = []
        for c in seq:
            out.extend(self.full_decomp(c, False, memo))
        return self.reorder(out)

    def nfkd(self, seq, memo):
        out = []
        for c in seq:
            out.extend(self.full_decomp(c, True, memo))
        return self.reorder(out)

    # -- case ----------------------------------------------------------------
    def simple_upper(self, cp):
        return self.upper.get(cp, cp)

    def simple_lower(self, cp):
        return self.lower.get(cp, cp)

    def simple_title(self, cp):
        return self.title.get(cp, self.upper.get(cp, cp))

    def simple_fold(self, cp):
        cf = self.casefold
        return (cf["S"].get(cp) or cf["C"].get(cp) or [cp])[0]

    def full_fold(self, cp):
        cf = self.casefold
        return cf["F"].get(cp) or cf["C"].get(cp) or [cp]

    def full_case(self, cp, which):
        sp = self.special.get(cp)
        if sp is not None:
            return sp[{"lower": 0, "title": 1, "upper": 2}[which]]
        return [{"lower": self.simple_lower, "title": self.simple_title, "upper": self.simple_upper}[which](cp)]

    def fold_seq(self, seq):
        out = []
        for c in seq:
            out.extend(self.full_fold(c))
        return out


# ---------------------------------------------------------------------------
# Table construction
# ---------------------------------------------------------------------------

def utf8_len(cp):
    return 1 if cp < 0x80 else 2 if cp < 0x800 else 3 if cp < 0x10000 else 4


def seq_bytes(seq):
    return sum(utf8_len(c) for c in seq)


def two_stage(values, what):
    """values[NCP] small ints -> (stage1[STAGE1], unique blocks). Exhaustively reconstructed."""
    index = {}
    blocks = []
    stage1 = []
    for b in range(STAGE1):
        blk = tuple(values[b * BLOCK:(b + 1) * BLOCK])
        i = index.get(blk)
        if i is None:
            i = len(blocks)
            index[blk] = i
            blocks.append(blk)
        stage1.append(i)
    if len(blocks) > 0xFFFF:
        raise GenError("%s: too many stage-2 blocks" % what)
    for cp in range(NCP):
        if blocks[stage1[cp >> 8]][cp & 0xFF] != values[cp]:
            raise GenError("%s: two-stage reconstruction failed at U+%04X" % (what, cp))
    return stage1, blocks


def read_caps(path):
    text = Path(path).read_text(encoding="utf-8")
    caps = {}
    for m in re.finditer(r"inline\s+constexpr\s+uint32_t\s+(k\w+)\s*=\s*(\d+)\s*;", text):
        caps[m.group(1)] = int(m.group(2))
    for name in CAPS:
        if name not in caps:
            raise GenError("%s does not define %s" % (path, name))
    return caps


class Tables:
    """All generated tables plus the data-derived maxima."""

    def __init__(self, ucd, caps):
        self.ucd = ucd
        self.caps = caps
        self.consts = {}        # kLongest* / kWorst* name -> value
        self.memo = {}
        self._decomposition()
        self._nonstarters()
        self._case()
        self._kernel_case()
        self._py_space()
        self._caseless()
        self._composition()
        self._nfkc_cf()
        self._expansion()
        self._props()
        self._scx()
        self._check_caps()

    def _decomposition(self):
        u, memo = self.ucd, self.memo
        pool = [0]          # offset 0 is never a real sequence
        seen = {}
        recs = [(0, 0, 0, 0)]
        rec_index = {}
        idx = [0] * NCP
        longest = 0

        def put(seq):
            key = tuple(seq)
            off = seen.get(key)
            if off is None:
                off = len(pool)
                seen[key] = off
                pool.extend(seq)
            return off

        for cp in sorted(u.dm):
            canon = u.full_decomp(cp, False, memo) if not u.dm[cp][0] else []
            compat = u.full_decomp(cp, True, memo)
            longest = max(longest, len(compat), len(canon))
            rec = (put(canon) if canon else 0, len(canon), put(compat), len(compat))
            r = rec_index.get(rec)
            if r is None:
                r = len(recs)
                rec_index[rec] = r
                recs.append(rec)
            idx[cp] = r
        for cp in range(S_BASE, S_BASE + S_COUNT):
            longest = max(longest, len(hangul_decompose(cp)))
        if len(pool) > INIT_ELEMS or len(recs) > INIT_ELEMS:
            raise GenError("decomposition pool too large for one initializer")
        self.decomp_pool, self.decomp_recs = pool, recs
        self.decomp_stage1, self.decomp_blocks = two_stage(idx, "decomposition")
        self.consts["kLongestDecompositionCp"] = longest

    def nfkd1(self, cp):
        return self.ucd.nfkd([cp], self.memo)

    def _nonstarters(self):
        u = self.ucd
        lead = bytearray(NCP)
        trail = bytearray(NCP)
        for cp in range(NCP):
            if cp in u.dm:
                seq = self.nfkd1(cp)
            elif u.ccc[cp]:
                seq = [cp]
            else:
                continue
            a = 0
            while a < len(seq) and u.ccc[seq[a]]:
                a += 1
            b = 0
            while b < len(seq) and u.ccc[seq[len(seq) - 1 - b]]:
                b += 1
            if a > 3 or b > 3:
                raise GenError("U+%04X: NFKD non-starter run does not fit 2 bits" % cp)
            lead[cp], trail[cp] = a, b
        self.lead, self.trail = lead, trail
        self.consts["kLongestLeadingNonStarters"] = max(lead)
        self.consts["kLongestTrailingNonStarters"] = max(trail)

    def _case(self):
        u = self.ucd
        pool = [0]
        seen = {}

        def put(seq):
            key = tuple(seq)
            off = seen.get(key)
            if off is None:
                off = len(pool)
                seen[key] = off
                pool.append(len(seq))
                pool.extend(seq)
            return off

        recs = [(0, 0, 0, 0, 0, 0, 0, 0)]
        rec_index = {}
        idx = [0] * NCP
        longest = 1
        cf = u.casefold
        for cp in range(NCP):
            su, sl, st, sf = u.simple_upper(cp), u.simple_lower(cp), u.simple_title(cp), u.simple_fold(cp)
            fulls = []
            for which, simple in (("upper", su), ("lower", sl), ("title", st)):
                seq = u.full_case(cp, which)
                longest = max(longest, len(seq))
                fulls.append(0 if seq == [simple] else put(seq))
            ff = u.full_fold(cp)
            longest = max(longest, len(ff))
            fulls.append(0 if ff == [sf] else put(ff))
            rec = (su - cp, sl - cp, st - cp, sf - cp) + tuple(fulls)
            if rec == recs[0]:
                continue
            r = rec_index.get(rec)
            if r is None:
                r = len(recs)
                rec_index[rec] = r
                recs.append(rec)
            idx[cp] = r
        for cp, m in cf["T"].items():
            if len(m) != 1:
                raise GenError("Turkic fold of U+%04X is not one code point" % cp)
        if len(pool) > 0xFFFF or len(recs) > 0xFFFF:
            raise GenError("case tables exceed uint16 offsets")
        self.case_pool, self.case_recs = pool, recs
        self.case_stage1, self.case_blocks = two_stage(idx, "case")
        self.turkic = sorted((cp, m[0]) for cp, m in cf["T"].items())
        self.consts["kLongestCaseMappingCp"] = longest

    def _kernel_case(self):
        """G2CHK-1362 (contract rev 3, section 9): the kernel case-map proof and has_special_casing.

        bolt_utf8_cp.h's utf8_case_map applies the simple upper/lower mappings and promises
        utf8_case_map_bound(len) = len + len/2, which holds only if no mapping grows a code
        point's UTF-8 length except 2 -> 3. If a UCD version breaks that, generation stops:
        the bound is the owner's decision, not the generator's.
        """
        u = self.ucd
        special = []
        for cp in range(NCP):
            if 0xD800 <= cp <= 0xDFFF:
                continue
            n = utf8_len(cp)
            su, sl = u.simple_upper(cp), u.simple_lower(cp)
            for m in (su, sl):
                k = utf8_len(m)
                if not (k <= n or (n == 2 and k == 3)):
                    raise GenError("U+%04X -> U+%04X: simple case mapping grows UTF-8 %d -> %d bytes, "
                                   "breaking utf8_case_map_bound = len + len/2 (stop and ask the owner)"
                                   % (cp, m, n, k))
            if u.full_case(cp, "upper") != [su] or u.full_case(cp, "lower") != [sl] or cp == 0x03A3:
                special.append(cp)
        self.special_casing = special

    def _py_space(self):
        """G2CHK-1370: the code points for which Python's str.isspace() is true.

        CPython's rule (Tools/unicode/makeunicodedata.py) applied to the pinned UnicodeData.txt:
        Bidi_Class (field 4) is WS, B or S, or General_Category (field 2) is Zs. Only listed code
        points count, as in CPython; the DerivedBidiClass @missing defaults (L, R, AL, ET, BN) are
        never WS, B or S anyway. Used by bolt_pystr.h py_isspace / py_strip.
        """
        u = self.ucd
        zs = u.enums["GeneralCategory"].canon("Zs", "py_space")
        space = [cp for cp in range(NCP) if u.bidi[cp] in ("WS", "B", "S") or u.gc[cp] == zs]
        for cp in space:
            if 0xD800 <= cp <= 0xDFFF or u.bidi[cp] == "":
                raise GenError("U+%04X: Python whitespace must be a listed scalar value" % cp)
        if not space or space[0] != 0x0009 or 0x0020 not in space:
            raise GenError("Python whitespace set lost TAB or SPACE: UnicodeData.txt changed shape")
        self.py_space = space

    def _caseless(self):
        """caseless_boundary bit and the segment-size proof (contract §8)."""
        u, memo = self.ucd, self.memo
        boundary = bytearray(NCP)
        longest_starter = 0
        longest_nonstarter = 0
        for cp in range(NCP):
            s1 = u.nfd([cp], memo)
            s2 = u.fold_seq(s1)
            d145 = (s1, s2, u.nfd(s2, memo))
            s3 = u.nfkd(s2, memo)
            s4 = u.fold_seq(s3)
            d146 = (s1, s2, s3, s4, u.nfkd(s4, memo))
            stages = d145 + d146
            longest = max(len(s) for s in stages)
            if all(u.ccc[s[0]] == 0 for s in stages):
                boundary[cp] = 1
                longest_starter = max(longest_starter, longest)
            else:
                nfkd = self.nfkd1(cp)
                if self.lead[cp] == 0 or self.lead[cp] != len(nfkd):
                    raise GenError("U+%04X: no caseless boundary but not a stream-safe counted non-starter" % cp)
                longest_nonstarter = max(longest_nonstarter, longest)
        for cp in (REPLACEMENT, CGJ):
            if not boundary[cp]:
                raise GenError("U+%04X must be a caseless boundary" % cp)
        self.caseless_boundary = boundary
        self.consts["kLongestCaselessStarterCp"] = longest_starter
        self.consts["kLongestCaselessNonStarterCp"] = longest_nonstarter

    def _composition(self):
        u = self.ucd
        fce = set()
        for cp, (compat, seq) in u.dm.items():
            if compat:
                continue
            if len(seq) == 1 or u.ccc[cp] != 0 or u.ccc[seq[0]] != 0:
                fce.add(cp)
        fce |= u.exclusions
        derived = {cp for cp in range(NCP) if u.bin["Full_Composition_Exclusion"][cp]}
        if fce != derived:
            raise GenError("Full_Composition_Exclusion derivation differs from DerivedNormalizationProps: %s"
                           % sorted("%04X" % c for c in fce ^ derived)[:10])
        pairs = []
        for cp, (compat, seq) in sorted(u.dm.items()):
            if compat or len(seq) != 2 or cp in fce:
                continue
            if seq[0] > LAST_CP or seq[1] > LAST_CP:
                raise GenError("composition pair out of range")
            if utf8_len(cp) > seq_bytes(seq):
                raise GenError("U+%04X: composite longer than its pair in UTF-8" % cp)
            pairs.append(((seq[0] << 21) | seq[1], cp))
        pairs.sort()
        if len(set(k for k, _ in pairs)) != len(pairs):
            raise GenError("duplicate composition key")
        if len(pairs) > INIT_ELEMS:
            raise GenError("composition table too large for one initializer")
        self.comp = pairs

    def _nfkc_cf(self):
        """toNFKC_Casefold tables (G2CHK-1393; UAX #44 5.7.5: map each code point of NFD(X) by
        NFKC_CF, then NFC). At run time stage A takes the input to NFD, stage B maps each NFD code
        point x to E(x) = NFD(NFKC_CF(x)) and composes. One record per distinct
        (pool offset, length, flags); index 0 is never used for a code point, so a record is
        always read. flags:
          bit 0     mapped: E(x) is kNfkcCfPool[off .. off+len) (len 0 = removed); else E(x) = x
          bit 1     restart: the input may be cut before this code point (see bolt_unicode_normalize.h)
          bits 2-3  leading non-starters of E(x)
          bits 4-5  trailing non-starters of E(x)
          bit 6     E(x) is non-empty and all non-starters (stream-safe counting, stage B)"""
        u, memo = self.ucd, self.memo
        cf = u.nfkc_cf
        seconds = set(k & 0x1FFFFF for k, _ in self.comp)
        seconds.update(range(V_BASE, V_BASE + V_COUNT))
        seconds.update(range(T_BASE + 1, T_BASE + T_COUNT))
        ccc = u.ccc

        def mapped(x):
            m = cf.get(x)
            return [x] if m is None else u.nfd(m, memo)

        pool = []
        seen = {}
        recs = [(0, 0, 0)]
        rec_index = {}
        idx = [0] * NCP
        longest = 0
        lead_max = 0
        worst = 3           # an invalid subpart becomes U+FFFD (3 bytes)
        e_memo = {}
        for cp in range(NCP):
            e = mapped(cp)
            e_memo[cp] = e
        for cp in range(NCP):
            e = e_memo[cp]
            longest = max(longest, len(e))
            a = 0
            while a < len(e) and ccc[e[a]]:
                a += 1
            b = 0
            while b < len(e) and ccc[e[len(e) - 1 - b]]:
                b += 1
            if a > 3 or b > 3:
                raise GenError("U+%04X: NFKC_CF non-starter run does not fit 2 bits" % cp)
            lead_max = max(lead_max, a)
            all_ns = 1 if e and a == len(e) else 0
            restart = 0
            if not (0xD800 <= cp <= 0xDFFF):
                s = u.nfd([cp], memo)
                nfkd = self.nfkd1(cp)
                nfkd_all_ns = self.lead[cp] != 0 and self.lead[cp] == len(nfkd)
                e0 = e_memo[s[0]]
                if (ccc[s[0]] == 0 and not nfkd_all_ns and e0 and ccc[e0[0]] == 0 and
                        e0[0] not in seconds):
                    restart = 1
                f = []
                for x in s:
                    f.extend(e_memo[x])
                n = utf8_len(cp)
                worst = max(worst, -(-seq_bytes(f) // n))
                if sum(1 for x in f if ccc[x]) > n:
                    raise GenError("U+%04X: NFKC_CF gives more non-starters than UTF-8 bytes" % cp)
            flags = restart << 1 | a << 2 | b << 4 | all_ns << 6
            if e != [cp]:
                key = tuple(e)
                off = seen.get(key)
                if off is None:
                    off = len(pool)
                    seen[key] = off
                    pool.extend(e)
                rec = (off if e else 0, len(e), flags | 1)
            else:
                rec = (0, 0, flags)
            r = rec_index.get(rec)
            if r is None:
                r = len(recs)
                rec_index[rec] = r
                recs.append(rec)
            idx[cp] = r
        for cp in (0x41, 0x61, REPLACEMENT, L_BASE, S_BASE):
            if not recs[idx[cp]][2] & 2:
                raise GenError("U+%04X must be an NFKC_CF restart point" % cp)
        for cp in (0xAD, 0x200D, 0x0301, V_BASE, CGJ):
            if recs[idx[cp]][2] & 2:
                raise GenError("U+%04X must not be an NFKC_CF restart point" % cp)
        for cp in range(NCP):
            off, ln, fl = recs[idx[cp]]
            if (pool[off:off + ln] if fl & 1 else [cp]) != e_memo[cp]:
                raise GenError("NFKC_CF record reconstruction failed at U+%04X" % cp)
        for cp in range(0x80):
            low = cp + 32 if 0x41 <= cp <= 0x5A else cp
            if e_memo[cp] != [low] or not recs[idx[cp]][2] & 2:
                raise GenError("U+%04X: NFKC_CF of ASCII must be ASCII lowercase at a restart point" % cp)
        if len(pool) > 0xFFFF or len(recs) > 0xFFFF:
            raise GenError("NFKC_CF tables exceed uint16 offsets")
        if len(pool) > INIT_ELEMS:
            raise GenError("NFKC_CF pool too large for one initializer")
        self.cf_pool, self.cf_recs = pool or [0], recs
        self.cf_stage1, self.cf_blocks = two_stage(idx, "nfkc_cf")
        self.consts["kLongestNfkcCfCp"] = longest
        self.consts["kLongestNfkcCfLeadingNonStarters"] = lead_max
        self.consts["kWorstNfkcCfExpansion"] = worst

    def _expansion(self):
        """UTF-8 byte expansion proofs (contract §7, §8). An invalid byte becomes EF BF BD."""
        u, memo = self.ucd, self.memo
        invalid = 3
        canon, compat, case = invalid, invalid, invalid
        for cp in range(NCP):
            if 0xD800 <= cp <= 0xDFFF:
                continue
            n = utf8_len(cp)
            if cp in u.dm or is_hangul(cp):
                canon = max(canon, -(-seq_bytes(u.full_decomp(cp, False, memo)) // n))
                compat = max(compat, -(-seq_bytes(u.full_decomp(cp, True, memo)) // n))
            outs = [u.full_case(cp, w) for w in ("upper", "lower", "title")]
            outs += [[u.simple_upper(cp)], [u.simple_lower(cp)], [u.simple_title(cp)],
                     [u.simple_fold(cp)], u.full_fold(cp)]
            for seq in outs:
                case = max(case, -(-seq_bytes(seq) // n))
        for cp, m in self.turkic:
            case = max(case, -(-utf8_len(m) // utf8_len(cp)))
        # Final_Sigma: U+03A3 -> U+03C2, both 2 bytes.
        self.consts["kWorstCaseExpansion"] = case
        self.consts["kWorstNfExpansionCanon"] = canon
        self.consts["kWorstNfExpansionCompat"] = compat

    def _props(self):
        u = self.ucd
        bits = {name: i for i, name in enumerate(BIN_PROPS)}
        if len(BIN_PROPS) > 64:
            raise GenError("BinProp does not fit uint64_t")
        bin_word = [0] * NCP
        for name, arr in u.bin.items():
            bit = 1 << bits[name]
            for cp in range(NCP):
                if arr[cp]:
                    bin_word[cp] |= bit
        qc = u.qc
        default = None
        records = []
        rec_index = {}
        idx = [0] * NCP
        for cp in range(NCP):
            d = u.digit[cp]
            rec = (bin_word[cp],
                   u.gc[cp] | (self.caseless_boundary[cp] << 7),
                   u.script[cp],
                   u.ccc[cp],
                   u.gcb[cp] | (u.incb[cp] << 4),
                   u.wb[cp],
                   u.sb[cp] | (u.eaw[cp] << 4),
                   qc["NFC_QC"][cp] | (qc["NFD_QC"][cp] << 2) | (qc["NFKC_QC"][cp] << 4) | (qc["NFKD_QC"][cp] << 6),
                   (0xF if d < 0 else d) | (self.lead[cp] << 4) | (self.trail[cp] << 6))
            if cp == 0x0378:
                default = rec
            r = rec_index.get(rec)
            if r is None:
                r = len(records)
                rec_index[rec] = r
                records.append(rec)
            idx[cp] = r
        gc = self.ucd.enums["GeneralCategory"]
        want = (0, gc.canon("Cn", "") | 0x80, u.enums["Script"].canon("Unknown", ""), 0, 0, 0, 0, 0, 0x0F)
        if default != want:
            raise GenError("U+0378 does not carry the default (Cn) record: %r" % (default,))
        # Record 0 is the default record: out-of-range input is clamped to it.
        order = [rec_index[default]] + [i for i in range(len(records)) if i != rec_index[default]]
        remap = {old: new for new, old in enumerate(order)}
        self.prop_records = [records[i] for i in order]
        idx = [remap[i] for i in idx]
        if len(self.prop_records) > 0xFFFF:
            raise GenError("more than 65535 property records")
        self.prop_stage1, self.prop_blocks = two_stage(idx, "properties")
        self._check_props(bin_word)

    def _check_props(self, bin_word):
        """Decode every code point's record back into its fields and compare."""
        u = self.ucd
        for cp in range(NCP):
            rec = self.prop_records[self.prop_blocks[self.prop_stage1[cp >> 8]][cp & 0xFF]]
            d = rec[8] & 0xF
            got = (rec[0], rec[1] & 0x1F, rec[1] >> 7, rec[2], rec[3], rec[4] & 0xF, rec[4] >> 4, rec[5],
                   rec[6] & 0xF, rec[6] >> 4, rec[7] & 3, (rec[7] >> 2) & 3, (rec[7] >> 4) & 3, rec[7] >> 6,
                   -1 if d == 0xF else d, (rec[8] >> 4) & 3, rec[8] >> 6)
            want = (bin_word[cp], u.gc[cp], self.caseless_boundary[cp], u.script[cp], u.ccc[cp], u.gcb[cp],
                    u.incb[cp], u.wb[cp], u.sb[cp], u.eaw[cp], u.qc["NFC_QC"][cp], u.qc["NFD_QC"][cp],
                    u.qc["NFKC_QC"][cp], u.qc["NFKD_QC"][cp], u.digit[cp], self.lead[cp], self.trail[cp])
            if got != want:
                raise GenError("property record reconstruction failed at U+%04X" % cp)

    def _scx(self):
        u = self.ucd
        ranges = []
        pool = []
        seen = {}
        longest = 1
        for cp in sorted(u.scx):
            s = u.scx[cp]
            longest = max(longest, len(s))
            if ranges and ranges[-1][1] == cp - 1 and ranges[-1][2] == s:
                ranges[-1][1] = cp
            else:
                ranges.append([cp, cp, s])
        out = []
        for lo, hi, s in ranges:
            off = seen.get(s)
            if off is None:
                off = len(pool)
                seen[s] = off
                pool.extend(s)
            out.append((lo, hi, off, len(s)))
        if len(pool) > 0xFFFF:
            raise GenError("Script_Extensions pool exceeds uint16 offsets")
        self.scx_ranges, self.scx_pool = out, pool
        self.consts["kLongestScriptExtensions"] = longest

    def proofs(self):
        """(lhs expression, rhs cap, lhs value, rhs value) for every data-derived bound."""
        c, k = self.consts, self.caps
        return [
            ("kLongestDecompositionCp", "kNfDecompCp", c["kLongestDecompositionCp"], k["kNfDecompCp"]),
            ("kLongestCaseMappingCp", "kCaseFullCp", c["kLongestCaseMappingCp"], k["kCaseFullCp"]),
            ("kLongestScriptExtensions", "kScriptExtCap", c["kLongestScriptExtensions"], k["kScriptExtCap"]),
            ("kLongestLeadingNonStarters + kNfStreamSafeRun + kLongestDecompositionCp + 1", "kNfReorderCp",
             c["kLongestLeadingNonStarters"] + k["kNfStreamSafeRun"] + c["kLongestDecompositionCp"] + 1,
             k["kNfReorderCp"]),
            ("kLongestCaselessStarterCp + kNfStreamSafeRun * kLongestCaselessNonStarterCp", "kCaselessSegCp",
             c["kLongestCaselessStarterCp"] + k["kNfStreamSafeRun"] * c["kLongestCaselessNonStarterCp"],
             k["kCaselessSegCp"]),
            ("kWorstCaseExpansion", "kCaseExpansion", c["kWorstCaseExpansion"], k["kCaseExpansion"]),
            ("kWorstNfExpansionCanon", "kNfExpansionCanon", c["kWorstNfExpansionCanon"], k["kNfExpansionCanon"]),
            ("kWorstNfExpansionCompat", "kNfExpansionCompat", c["kWorstNfExpansionCompat"],
             k["kNfExpansionCompat"]),
            ("kLongestNfkcCfCp", "kNfDecompCp", c["kLongestNfkcCfCp"], k["kNfDecompCp"]),
            ("kLongestNfkcCfLeadingNonStarters + kNfStreamSafeRun + kLongestNfkcCfCp + 1", "kNfReorderCp",
             c["kLongestNfkcCfLeadingNonStarters"] + k["kNfStreamSafeRun"] + c["kLongestNfkcCfCp"] + 1,
             k["kNfReorderCp"]),
            ("kWorstNfkcCfExpansion", "kNfkcCfExpansion", c["kWorstNfkcCfExpansion"], k["kNfkcCfExpansion"]),
        ]

    def _check_caps(self):
        for lhs, rhs, a, b in self.proofs():
            if a > b:
                raise GenError("bound failed: %s = %d > %s = %d; raise the cap in %s" % (lhs, a, rhs, b,
                                                                                          LIMITS_HEADER))


# ---------------------------------------------------------------------------
# Emission
# ---------------------------------------------------------------------------

def emit_list(values, per_line, fmt="%d"):
    rows = []
    for i in range(0, len(values), per_line):
        rows.append("    " + ", ".join(fmt % v for v in values[i:i + per_line]) + ",")
    return rows


def emit_stage2(name, blocks):
    """Stage-2 blocks split into parts of PART_ROWS rows (MSVC initializer limit)."""
    lines = []
    parts = []
    for p in range(0, len(blocks), PART_ROWS):
        chunk = blocks[p:p + PART_ROWS]
        pname = "%sPart%d" % (name, p // PART_ROWS)
        parts.append(pname)
        if len(chunk) * BLOCK > INIT_ELEMS:
            raise GenError("stage-2 part too large")
        lines.append("static const uint16_t %s[%d][%d] = {" % (pname, len(chunk), BLOCK))
        for blk in chunk:
            lines.append("    {" + ",".join(str(v) for v in blk) + "},")
        lines.append("};")
    lines.append("const uint16_t (*const %s[%d])[%d] = {%s};" % (name, len(parts), BLOCK, ", ".join(parts)))
    return lines, len(parts)


def cpp_string(s):
    if len(s) > STRING_BYTES:
        raise GenError("string literal too long")
    return '"' + s + '"'


class Emitter:
    def __init__(self, ucd, tables, manifest_sha):
        self.u = ucd
        self.t = tables
        self.manifest_sha = manifest_sha
        t = tables
        self.sizes = {
            "kPropStage1": 2 * STAGE1, "kPropStage2": 2 * BLOCK * len(t.prop_blocks),
            "kPropRecords": 16 * len(t.prop_records),
            "kCaseStage1": 2 * STAGE1, "kCaseStage2": 2 * BLOCK * len(t.case_blocks),
            "kCaseRecords": 24 * len(t.case_recs), "kCasePool": 4 * len(t.case_pool),
            "kFoldTurkic": 8 * len(t.turkic),
            "kDecompStage1": 2 * STAGE1, "kDecompStage2": 2 * BLOCK * len(t.decomp_blocks),
            "kDecompRecords": 8 * len(t.decomp_recs), "kDecompPool": 4 * len(t.decomp_pool),
            "kCompKeys": 8 * len(t.comp), "kCompValues": 4 * len(t.comp),
            "kScxRanges": 12 * len(t.scx_ranges), "kScxPool": len(t.scx_pool),
            "kNfkcCfStage1": 2 * STAGE1, "kNfkcCfStage2": 2 * BLOCK * len(t.cf_blocks),
            "kNfkcCfRecords": 4 * len(t.cf_recs), "kNfkcCfPool": 4 * len(t.cf_pool),
        }
        self.table_bytes = sum(self.sizes.values())

    def banner(self, spdx):
        return [
            "// GENERATED by tools/gen_unicode.py; do not edit.",
            "// Unicode " + VERSION,
            "// SPDX-License-Identifier: " + spdx,
            "// Manifest SHA-256: " + self.manifest_sha,
            "// Table bytes: %d" % self.table_bytes,
            "//",
            "// Derived from the Unicode Character Database (c) Unicode, Inc., under the Unicode",
            "// License V3; see THIRD_PARTY/unicode-LICENSE and THIRD_PARTY/unicode/manifest.json.",
            "// Regenerate: python3 -I tools/gen_unicode.py   Verify: python3 -I tools/gen_unicode.py --check",
        ]

    def header(self):
        u, t = self.u, self.t
        n_parts = lambda blocks: (len(blocks) + PART_ROWS - 1) // PART_ROWS
        L = self.banner(LICENSE_SPDX) + [
            "",
            "#pragma once",
            "",
            "#include <cstdint>",
            "",
            '#include "bolt/unicode/bolt_unicode_limits.h"',
            "",
            "namespace bolt::unicode {",
            "",
            "inline constexpr char     kUnicodeVersion[] = %s;" % cpp_string(VERSION),
            "inline constexpr uint32_t kUnicodeVersionMajor = %d;" % VERSION_PARTS[0],
            "inline constexpr uint32_t kUnicodeVersionMinor = %d;" % VERSION_PARTS[1],
            "inline constexpr uint32_t kUnicodeVersionUpdate = %d;" % VERSION_PARTS[2],
            "inline constexpr uint32_t kUnicodeTableVersion = %d;   // bumped on layout/derivation change" % TABLE_VERSION,
            "inline constexpr char     kUnicodeManifestSha256[] = %s;" % cpp_string(self.manifest_sha),
            "inline constexpr uint32_t kLastCodePoint = 0x10FFFF;",
            "inline constexpr uint32_t kReplacementChar = 0xFFFD;",
            "inline constexpr uint32_t kNoComposite = 0xFFFFFFFF;",
            "",
            "// Data-derived maxima for Unicode %s (each static_asserted against its cap below)." % VERSION,
        ]
        for name in sorted(t.consts):
            L.append("inline constexpr uint32_t %s = %d;" % (name, t.consts[name]))
        L += ["", "// ---- enums (numeric values are not an on-disk format; persist names) ----", ""]
        for cpp in ("GeneralCategory", "Script", "GraphemeBreak", "IndicConjunctBreak", "WordBreak",
                    "SentenceBreak", "EastAsianWidth", "QcValue"):
            members = u.enums[cpp].members
            L.append("enum class %s : uint8_t {" % cpp)
            L += ["    %s," % m for m in members]
            L.append("};")
            L.append("inline constexpr uint32_t k%sCount = %d;" % (cpp, len(members)))
            L.append("")
        L.append("enum class BinProp : uint8_t {")
        L += ["    %s," % m for m in BIN_PROPS]
        L += ["};", "inline constexpr uint32_t kBinPropCount = %d;" % len(BIN_PROPS), ""]
        L += [
            "using GcMask = uint32_t;",
            "constexpr GcMask gc_bit(GeneralCategory g) noexcept { return 1u << static_cast<uint32_t>(g); }",
        ]
        for name, members in GC_GROUPS:
            L.append("inline constexpr GcMask %s = %s;" % (
                name, " | ".join("gc_bit(GeneralCategory::%s)" % m for m in members.split())))
        L += [
            "",
            "// ---- records ----",
            "",
            "// One per distinct property combination. Field packing:",
            "//   gc_flags  bits 0-4 GeneralCategory, bit 7 caseless_boundary",
            "//   gcb_incb  bits 0-3 GraphemeBreak, bits 4-5 IndicConjunctBreak",
            "//   sb_eaw    bits 0-3 SentenceBreak, bits 4-6 EastAsianWidth",
            "//   qc        bits 0-1 NFC_QC, 2-3 NFD_QC, 4-5 NFKC_QC, 6-7 NFKD_QC (QcValue)",
            "//   digit_ns  bits 0-3 decimal digit (0xF none), 4-5 NFKD leading, 6-7 trailing non-starters",
            "struct CharProps {",
            "    uint64_t bin;   // bit i = BinProp(i)",
            "    uint8_t  gc_flags;",
            "    uint8_t  script;",
            "    uint8_t  ccc;",
            "    uint8_t  gcb_incb;",
            "    uint8_t  wb;",
            "    uint8_t  sb_eaw;",
            "    uint8_t  qc;",
            "    uint8_t  digit_ns;",
            "};",
            'static_assert(sizeof(CharProps) == 16, "CharProps is 16 bytes");',
            "",
            "// Deltas from UnicodeData / CaseFolding C+S. full_* index kCasePool (len, cps...); 0 = same as simple.",
            "struct CaseRec {",
            "    int32_t  d_upper, d_lower, d_title, d_fold_simple;",
            "    uint16_t full_upper, full_lower, full_title, full_fold;",
            "};",
            'static_assert(sizeof(CaseRec) == 24, "CaseRec is 24 bytes");',
            "",
            "// Fully recursive decompositions in kDecompPool; canon_len 0 = no canonical decomposition.",
            "struct DecompRec {",
            "    uint16_t canon_off;",
            "    uint8_t  canon_len;",
            "    uint16_t compat_off;",
            "    uint8_t  compat_len;",
            "};",
            'static_assert(sizeof(DecompRec) == 8, "DecompRec is 8 bytes");',
            "",
            "struct ScxRange {",
            "    uint32_t lo, hi;   // inclusive",
            "    uint16_t off;      // into kScxPool (Script values)",
            "    uint8_t  len;",
            "};",
            'static_assert(sizeof(ScxRange) == 12, "ScxRange is 12 bytes");',
            "",
            "struct TurkicFold {",
            "    uint32_t cp, fold;",
            "};",
            "",
            "// toNFKC_Casefold, stage B (G2CHK-1393): E(x) = NFD(NFKC_CF(x)) for an NFD code point x.",
            "// flags: bit 0 mapped (E(x) = kNfkcCfPool[off..off+len), len 0 = removed; else E(x) = x),",
            "// bit 1 restart point (input may be cut before x), bits 2-3 / 4-5 leading / trailing",
            "// non-starters of E(x), bit 6 E(x) is non-empty and all non-starters.",
            "struct NfkcCfRec {",
            "    uint16_t off;",
            "    uint8_t  len;",
            "    uint8_t  flags;",
            "};",
            'static_assert(sizeof(NfkcCfRec) == 4, "NfkcCfRec is 4 bytes");',
            "",
            "// ---- table geometry ----",
            "inline constexpr uint32_t kStage1Shift = 8;          // 256-cp blocks",
            "inline constexpr uint32_t kStage1Entries = 0x1100;",
            "inline constexpr uint32_t kStage2PartShift = %d;      // blocks per stage-2 part = %d" % (PART_SHIFT, PART_ROWS),
            "inline constexpr uint32_t kStage2PartMask = %d;" % (PART_ROWS - 1),
            "inline constexpr uint32_t kPropStage2Parts = %d;" % n_parts(t.prop_blocks),
            "inline constexpr uint32_t kPropRecordCount = %d;" % len(t.prop_records),
            "inline constexpr uint32_t kCaseStage2Parts = %d;" % n_parts(t.case_blocks),
            "inline constexpr uint32_t kCaseRecordCount = %d;" % len(t.case_recs),
            "inline constexpr uint32_t kCasePoolSize = %d;" % len(t.case_pool),
            "inline constexpr uint32_t kFoldTurkicCount = %d;" % len(t.turkic),
            "inline constexpr uint32_t kSpecialCasingCount = %d;   // code points has_special_casing() accepts"
            % len(t.special_casing),
            "inline constexpr uint32_t kPySpaceCount = %d;   // Python str.isspace() code points" % len(t.py_space),
            "inline constexpr uint32_t kDecompStage2Parts = %d;" % n_parts(t.decomp_blocks),
            "inline constexpr uint32_t kDecompRecordCount = %d;" % len(t.decomp_recs),
            "inline constexpr uint32_t kDecompPoolSize = %d;" % len(t.decomp_pool),
            "inline constexpr uint32_t kCompCount = %d;" % len(t.comp),
            "inline constexpr uint32_t kScxRangeCount = %d;" % len(t.scx_ranges),
            "inline constexpr uint32_t kScxPoolSize = %d;" % len(t.scx_pool),
            "inline constexpr uint32_t kNfkcCfStage2Parts = %d;" % n_parts(t.cf_blocks),
            "inline constexpr uint32_t kNfkcCfRecordCount = %d;" % len(t.cf_recs),
            "inline constexpr uint32_t kNfkcCfPoolSize = %d;" % len(t.cf_pool),
            "inline constexpr uint32_t kUnicodeTableBytes = %d;" % self.table_bytes,
            "",
            "// ---- tables (src/unicode/bolt_unicode_data.cpp) ----",
            "// Lookup: blk = kXStage1[cp >> 8]; idx = kXStage2[blk >> kStage2PartShift][blk & kStage2PartMask][cp & 0xFF].",
            "// Property record 0 is the default (unassigned, Cn) record; case and decomposition index 0 = identity.",
            "extern const uint16_t kPropStage1[kStage1Entries];",
            "extern const uint16_t (*const kPropStage2[kPropStage2Parts])[256];",
            "extern const CharProps kPropRecords[kPropRecordCount];",
            "extern const uint16_t kCaseStage1[kStage1Entries];",
            "extern const uint16_t (*const kCaseStage2[kCaseStage2Parts])[256];",
            "extern const CaseRec kCaseRecords[kCaseRecordCount];",
            "extern const uint32_t kCasePool[kCasePoolSize];",
            "extern const TurkicFold kFoldTurkic[kFoldTurkicCount];",
            "extern const uint16_t kDecompStage1[kStage1Entries];",
            "extern const uint16_t (*const kDecompStage2[kDecompStage2Parts])[256];",
            "extern const DecompRec kDecompRecords[kDecompRecordCount];",
            "extern const uint32_t kDecompPool[kDecompPoolSize];",
            "extern const uint64_t kCompKeys[kCompCount];     // first << 21 | second, sorted",
            "extern const uint32_t kCompValues[kCompCount];",
            "extern const ScxRange kScxRanges[kScxRangeCount];",
            "extern const uint8_t kScxPool[kScxPoolSize];",
            "extern const uint16_t kNfkcCfStage1[kStage1Entries];",
            "extern const uint16_t (*const kNfkcCfStage2[kNfkcCfStage2Parts])[256];",
            "extern const NfkcCfRec kNfkcCfRecords[kNfkcCfRecordCount];",
            "extern const uint32_t kNfkcCfPool[kNfkcCfPoolSize];",
            "extern const char* const kScriptNames[kScriptCount];   // PropertyValueAliases long names",
            "extern const char* const kScriptCodes[kScriptCount];   // ISO 15924 codes",
            "",
            "// Python str.isspace(), ascending (G2CHK-1370): UnicodeData Bidi_Class WS/B/S or gc Zs,",
            "// CPython's makeunicodedata rule over this UCD version. bolt_pystr.h py_isspace reads it.",
            "inline constexpr uint32_t kPySpace[kPySpaceCount] = {",
        ] + emit_list(t.py_space, 8, "0x%04X") + [
            "};",
            "",
            "// ---- proofs: every data-derived bound against its cap (bolt_unicode_limits.h) ----",
        ]
        for lhs, rhs, _, _ in t.proofs():
            L.append('static_assert(%s <= %s, "%s <= %s");' % (lhs, rhs, lhs, rhs))
        L += [
            'static_assert(kGeneralCategoryCount <= 32, "GeneralCategory fits 5 bits and GcMask");',
            'static_assert(kGraphemeBreakCount <= 16 && kIndicConjunctBreakCount <= 4, "gcb_incb packing");',
            'static_assert(kSentenceBreakCount <= 16 && kEastAsianWidthCount <= 8, "sb_eaw packing");',
            'static_assert(kWordBreakCount <= 32, "WordBreak fits a uint32_t mask");',
            'static_assert(kBinPropCount <= 64, "BinProp fits uint64_t");',
            'static_assert(kLongestLeadingNonStarters <= 3 && kLongestTrailingNonStarters <= 3, "2-bit counts");',
            'static_assert(kLongestNfkcCfLeadingNonStarters <= 3, "NfkcCfRec 2-bit counts");',
            "",
            "}  // namespace bolt::unicode",
            "",
        ]
        return "\n".join(L)

    def source(self):
        t = self.t
        L = self.banner(LICENSE_SPDX) + [
            "",
            '#include "bolt/unicode/bolt_unicode_data.h"',
            "",
            "namespace bolt::unicode {",
            "",
            "const uint16_t kPropStage1[kStage1Entries] = {",
        ]
        L += emit_list(t.prop_stage1, 32)
        L.append("};")
        lines, _ = emit_stage2("kPropStage2", t.prop_blocks)
        L += lines
        L.append("const CharProps kPropRecords[kPropRecordCount] = {")
        for r in t.prop_records:
            L.append("    {0x%016Xull, %d, %d, %d, %d, %d, %d, %d, %d}," % r)
        L += ["};", "", "const uint16_t kCaseStage1[kStage1Entries] = {"]
        L += emit_list(t.case_stage1, 32)
        L.append("};")
        lines, _ = emit_stage2("kCaseStage2", t.case_blocks)
        L += lines
        L.append("const CaseRec kCaseRecords[kCaseRecordCount] = {")
        for r in t.case_recs:
            L.append("    {%d, %d, %d, %d, %d, %d, %d, %d}," % r)
        L += ["};", "const uint32_t kCasePool[kCasePoolSize] = {"]
        L += emit_list(t.case_pool, 16, "0x%X")
        L += ["};", "const TurkicFold kFoldTurkic[kFoldTurkicCount] = {"]
        L += ["    {0x%04X, 0x%04X}," % p for p in t.turkic]
        L += ["};", "", "const uint16_t kDecompStage1[kStage1Entries] = {"]
        L += emit_list(t.decomp_stage1, 32)
        L.append("};")
        lines, _ = emit_stage2("kDecompStage2", t.decomp_blocks)
        L += lines
        L.append("const DecompRec kDecompRecords[kDecompRecordCount] = {")
        for r in t.decomp_recs:
            L.append("    {%d, %d, %d, %d}," % r)
        L += ["};", "const uint32_t kDecompPool[kDecompPoolSize] = {"]
        L += emit_list(t.decomp_pool, 16, "0x%X")
        L += ["};", "", "const uint64_t kCompKeys[kCompCount] = {"]
        L += emit_list([k for k, _ in t.comp], 8, "0x%Xull")
        L += ["};", "const uint32_t kCompValues[kCompCount] = {"]
        L += emit_list([v for _, v in t.comp], 16, "0x%X")
        L += ["};", "", "const ScxRange kScxRanges[kScxRangeCount] = {"]
        L += ["    {0x%04X, 0x%04X, %d, %d}," % r for r in t.scx_ranges]
        L += ["};", "const uint8_t kScxPool[kScxPoolSize] = {"]
        L += emit_list(t.scx_pool, 32)
        L += ["};", "", "const uint16_t kNfkcCfStage1[kStage1Entries] = {"]
        L += emit_list(t.cf_stage1, 32)
        L.append("};")
        lines, _ = emit_stage2("kNfkcCfStage2", t.cf_blocks)
        L += lines
        L.append("const NfkcCfRec kNfkcCfRecords[kNfkcCfRecordCount] = {")
        for r in t.cf_recs:
            L.append("    {%d, %d, 0x%02X}," % r)
        L += ["};", "const uint32_t kNfkcCfPool[kNfkcCfPoolSize] = {"]
        L += emit_list(t.cf_pool, 16, "0x%X")
        L += ["};", "", "const char* const kScriptNames[kScriptCount] = {"]
        L += ["    %s," % cpp_string(n) for n in self.u.script_names]
        L += ["};", "const char* const kScriptCodes[kScriptCount] = {"]
        L += ["    %s," % cpp_string(n) for n in self.u.script_codes]
        L += ["};", "", "}  // namespace bolt::unicode", ""]
        return "\n".join(L)


def generate(data_dir=None, caps=None):
    """Verify inputs and return {relative output path: text}."""
    data_dir = Path(data_dir) if data_dir else ROOT / "THIRD_PARTY/unicode"
    verify(data_dir)
    if caps is None:
        caps = read_caps(ROOT / LIMITS_HEADER)
    ucd = Ucd(data_dir)
    tables = Tables(ucd, caps)
    em = Emitter(ucd, tables, sha256(data_dir / "manifest.json"))
    return {OUT_HEADER: em.header(), OUT_SOURCE: em.source()}


def check(outputs, out_root):
    for rel in sorted(outputs):
        path = Path(out_root) / rel
        if not path.is_file() or path.read_bytes() != outputs[rel].encode("utf-8"):
            raise GenError("stale output: %s (run python3 -I tools/gen_unicode.py)" % rel)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="verify and compare; write nothing")
    ap.add_argument("--data-dir", default=None, help="THIRD_PARTY/unicode (default: in this repo)")
    ap.add_argument("--out-root", default=None, help="repository root for outputs (default: this repo)")
    a = ap.parse_args(argv)
    out_root = Path(a.out_root) if a.out_root else ROOT
    try:
        outputs = generate(a.data_dir)
        if a.check:
            check(outputs, out_root)
            print("gen_unicode: ok (Unicode %s, %d outputs current)" % (VERSION, len(outputs)))
            return 0
        for rel, text in sorted(outputs.items()):
            path = out_root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        print("gen_unicode: wrote %s" % ", ".join(sorted(outputs)))
        return 0
    except (GenError, OSError, KeyError, json.JSONDecodeError) as e:
        print("gen_unicode: FAILED: %s" % e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
