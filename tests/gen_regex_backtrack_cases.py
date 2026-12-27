#!/usr/bin/env python3
"""Random patterns for the backtracking regex engine, answered by other engines (G2CHK-1487).

    python3.14 tests/gen_regex_backtrack_cases.py -n 3000 -o tests/data/regex_backtrack_cases.txt
    python3.14 tests/gen_regex_backtrack_cases.py -n 300000 --seed 7 -o /path/cases.txt
    BOLT_REGEX_CASES=/path/cases.txt build/tests/test_bolt_regex_backtrack

Each line: oracle TAB pattern TAB text TAB answer. The answer is '-' (no match) or the byte
offsets "start end" of the match and of each group (-1 -1: unset), or the first few of them when
only those are comparable. Patterns lean on repeated and nested groups. Oracles, `-n` pairs each:

  py    Python re, the RE2 flavor (regex_compile)
  go    Go regexp, whose answers are RE2's, the RE2 flavor
  java  java.util.regex, the Java flavor (regex_compile_java)

Left out because the languages differ, not because this engine does:
  * `$`: Python's also matches before a final newline; it is written \\Z for Python.
  * \\s: Python's holds \\v and \\x1c-\\x1f; no text has them.
  * A repeated group whose body can match the empty string: RE2 drops an empty repetition that
    Python and Java keep, so (a*)+ on "aa" captures "aa" in RE2 and "" in the others, and a lazy
    body can even end elsewhere. Against Python only "is there a match, and where does it start"
    is compared there ("py0"); Go and Java check the whole answer.
  * Java leaves captures of abandoned repetitions behind when a repeated capturing group has a
    body of fixed length (its GroupCurly node) and sits in another repeated group or holds a
    capture: (([a-c])+){3} on "aaaa" gives \\1 = [3, 4) and \\2 = [1, 2). It also leaves such a
    group unset when the body is always empty, (^){0,3}. Only the match's own span is compared
    there ("java0").
  * {,n} and a second quantifier, which Python and Java read as something else.

Pairs on which Python or Java backtracks for too long are dropped, and counted on stdout.

Python before 3.13 leaves captures of abandoned repetitions behind; the script refuses it.
"""
import argparse
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile

ATOMS = ["a", "a", "a", "b", "b", "c", ".", "[ab]", "[^a]", "[^ab ]", "[a-c]", "\\w", "\\s", "\\W", "é"]
QUANTS = ["?", "*", "+", "{2}", "{3}", "{1,2}", "{0,2}", "{2,3}", "{2,}", "{0,3}", "{1,}", "{0}"]
TEXT = ["a"] * 6 + ["b"] * 4 + ["c", " ", "é", "\n"]

GO = r'''package main
import ("bufio"; "fmt"; "os"; "regexp"; "strings")
func main() {
  s := bufio.NewScanner(os.Stdin); w := bufio.NewWriter(os.Stdout); defer w.Flush()
  for s.Scan() {
    f := strings.SplitN(s.Text(), "\t", 2)
    m := regexp.MustCompile(f[0]).FindStringSubmatchIndex(strings.ReplaceAll(f[1], "\\n", "\n"))
    if m == nil { fmt.Fprintln(w, "-"); continue }
    fmt.Fprintln(w, strings.Trim(fmt.Sprint(m), "[]"))
  }
}
'''
JAVA = r'''import java.io.*; import java.util.regex.*; import static java.nio.charset.StandardCharsets.UTF_8;
public class M {
  static final class Slow extends RuntimeException {}
  record Fuel(String s, int[] left) implements CharSequence {
    public char charAt(int i) { if (--left[0] < 0) throw new Slow(); return s.charAt(i); }
    public int length() { return s.length(); }
    public CharSequence subSequence(int b, int e) { return s.substring(b, e); }
  }
  static int at(String s, int i) { return i < 0 ? -1 : s.substring(0, i).getBytes(UTF_8).length; }
  public static void main(String[] a) throws Exception {
    BufferedReader r = new BufferedReader(new InputStreamReader(System.in, UTF_8));
    PrintWriter w = new PrintWriter(new BufferedWriter(new OutputStreamWriter(System.out, UTF_8)));
    for (String l; (l = r.readLine()) != null; ) {
      int t = l.indexOf('\t'); String s = l.substring(t + 1).replace("\\n", "\n");
      Matcher m = Pattern.compile(l.substring(0, t)).matcher(new Fuel(s, new int[]{2000000}));
      boolean hit;
      try { hit = m.find(); } catch (Slow e) { w.println("?"); continue; }
      if (!hit) { w.println("-"); continue; }
      StringBuilder b = new StringBuilder();
      for (int i = 0; i <= m.groupCount(); i++)
        b.append(i > 0 ? " " : "").append(at(s, m.start(i))).append(' ').append(at(s, m.end(i)));
      w.println(b);
    }
    w.flush();
  }
}
'''


class Gen:
    def __init__(self, seed):
        self.r = random.Random(seed)

    def quant(self, p):
        if self.r.random() >= p:
            return ""
        return self.r.choice(QUANTS) + ("?" if self.r.random() < 0.3 else "")

    def seq(self, depth, inside=False):
        """(pattern, can match empty, has a fixed length); notes self.odd and self.stale"""
        out, empty, fixed = "", True, True
        for _ in range(self.r.choice([1, 1, 2, 2, 3])):
            if self.r.random() < 0.04:
                out += self.r.choice("^$")
                continue
            if depth < 4 and self.groups < 9 and self.r.random() < 0.55 - 0.1 * depth:
                self.groups += 1
                q = self.quant(0.75)
                body, e, f = self.seq(depth + 1, inside or q != "")
                self.odd |= e and q != ""
                atom = self.r.choice(["(", "(", "(?:"]) + body + ")"
                holds = "(" in body.replace("(?:", "")
                if f and q != "" and (inside or holds or e):
                    self.stale = True
            else:
                atom, e, f = self.r.choice(ATOMS), False, True
                q = self.quant(0.4) if atom != "é" else ""
            out += atom + q
            fixed &= f and q.rstrip("?") in ("", "{0}", "{2}", "{3}") and q != "?"
            empty &= e or q[:1] in ("?", "*") or q[:2] == "{0"
        return out, empty, fixed

    def pattern(self):
        while True:
            self.groups, self.odd, self.stale = 0, False, False
            p, _, _ = self.seq(0)
            if "(" not in p:
                continue
            if self.r.random() < 0.3:
                p = "^" + p
            if self.r.random() < 0.5:
                p += "$"
            return p, self.odd, self.stale

    def text(self):
        return "".join(self.r.choice(TEXT) for _ in range(self.r.choice([0, 1, 2, 3, 4, 5, 6, 8, 10, 14])))


class TooSlow(Exception):
    pass


def on_alarm(*_):
    raise TooSlow


def py_answer(p, t):
    signal.setitimer(signal.ITIMER_REAL, 0.25)
    try:
        m = re.compile(p.replace("$", r"\Z"), re.ASCII).search(t)
    except TooSlow:
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    if m is None:
        return "-"
    return " ".join(str(-1 if i < 0 else len(t[:i].encode())) for span in m.regs for i in span)


def ask(cmd, pairs):
    text = "".join("%s\t%s\n" % (p, t.replace("\n", "\\n")) for p, t in pairs)
    out = subprocess.run(cmd, input=text.encode(), stdout=subprocess.PIPE, check=True).stdout.decode()
    got = out.splitlines()
    assert len(got) == len(pairs), (cmd, len(got), len(pairs))
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=3000, help="pairs per oracle")
    ap.add_argument("--seed", type=int, default=1487)
    ap.add_argument("--texts", type=int, default=4, help="texts per pattern")
    ap.add_argument("-o", required=True)
    a = ap.parse_args()
    if sys.version_info < (3, 13):
        sys.exit("needs Python 3.13 or later (see the docstring)")
    signal.signal(signal.SIGALRM, on_alarm)
    gen, rows = Gen(a.seed), {"py": [], "go": [], "java": []}
    for name in rows:
        while len(rows[name]) < a.n:
            p, odd, stale = gen.pattern()
            rows[name] += [(p, gen.text(), odd if name == "py" else stale and name == "java") for _ in range(a.texts)]
    tmp = tempfile.mkdtemp()
    try:
        with open(os.path.join(tmp, "m.go"), "w") as f:
            f.write(GO)
        with open(os.path.join(tmp, "M.java"), "w") as f:
            f.write(JAVA)
        pairs = {k: [(p, t) for p, t, _ in v] for k, v in rows.items()}
        ans = {"py": [py_answer(p, t) for p, t in pairs["py"]],
               "go": ask(["go", "run", os.path.join(tmp, "m.go")], pairs["go"]),
               "java": ask(["java", os.path.join(tmp, "M.java")], pairs["java"])}
    finally:
        shutil.rmtree(tmp)
    with open(a.o, "w", encoding="utf-8", newline="\n") as f:
        for name, cases in rows.items():
            slow = 0
            for (p, t, odd), want in zip(cases, ans[name]):
                if want is None or want == "?":
                    slow += 1
                elif odd:   # only the comparable part
                    part = " ".join(want.split()[:1 if name == "py" else 2])
                    f.write("%s0\t%s\t%s\t%s\n" % (name, p, t.replace("\n", "\\n"), part))
                else:
                    f.write("%s\t%s\t%s\t%s\n" % (name, p, t.replace("\n", "\\n"), want))
            print("%s: %d pairs, %d dropped as too slow" % (name, len(cases) - slow, slow))


if __name__ == "__main__":
    main()
