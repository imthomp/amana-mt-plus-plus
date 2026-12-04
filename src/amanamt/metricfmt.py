"""Metric-score file rules shared by metric_scores.py and the tests: which files are read,
how language pairs are normalized, and how each line format is parsed."""
import math
import re

LANG = {"czech": "cs", "english": "en", "french": "fr", "german": "de", "spanish": "es", "cz": "cs"}
NAME = re.compile(r"(seg|segment|sentence-level)", re.I)
EXCL = re.compile(r"(/results/out/|winners|correl|system-outputs|/sgm/|/plain/|references|/sources/|/tables/|\.tau$|hybrid|"
                  r"-old/|remainder-for-testsuites|humanRanked|-rankings/|combined-human-and-automatic-ranks|\.(R|sh|py|pl|perl|tex|pdf|md|txt\.bak)$|readme)",
                  re.I)

def year_of(top):
    m = re.search(r"wmt(\d\d)", top, re.I)
    return 2000 + int(m.group(1))

def priority(rel):
    s = str(rel)
    if "final-metric-scores" in s: return 3
    if re.search(r"submissions-(processed|corrected)|FIX", s): return 2
    if "as-received" in s: return 0
    return 1

HT = re.compile(r"^ht(clean|raw)-en$", re.I)   # WMT11 featured task: Haitian Creole clean/raw SMS

def lp_norm(lp):
    if HT.match(lp):
        return "ht-en"
    parts = lp.lower().split("-")
    if len(parts) != 2:
        return None
    a, b = (LANG.get(x, x) for x in parts)   # maps WMT10 file-name languages ("german") too
    return f"{a}-{b}" if re.fullmatch(r"[a-z]{2,3}", a) and re.fullmatch(r"[a-z]{2,3}", b) else None

def isint(x):
    return re.fullmatch(r"-?\d+", x) is not None

def num(x):
    try:
        v = float(x); return "" if math.isnan(v) else x
    except ValueError:
        return None

def parse_lines(lines, year, filename):
    """Yield (metric, lp, testset, system, doc, seg, score) from the lines of one metric file
    (lp None = pair field not "<xx>-<yy>"; the caller counts and skips those)."""
    w10 = re.match(r"(.+?)-(.+?)-(.+)-seg\.scr$", filename) if year == 2010 else None
    for line in lines:
        f = line.rstrip("\n").split("\t") if "\t" in line else line.split()
        if w10:
            if len(f) < 5 or not isint(f[3]) or num(f[4]) is None: continue
            yield (w10.group(3), lp_norm(f"{w10.group(1)}-{w10.group(2)}"), f[0], f[1], f[2], f[3], num(f[4]))
        elif year == 2019 and len(f) >= 7 and isint(f[5]) and num(f[6]) is not None:
            yield (f[0], lp_norm(f[1]), f[2], f[4], f[3], f[5], num(f[6]))
        elif len(f) >= 6 and isint(f[4]) and num(f[5]) is not None and "-" in f[1]:
            m = HT.match(f[1])   # keep the clean/raw variant in the test-set name, as other WMT11 files do
            ts = f"{f[2]}.ht{m.group(1).lower()}" if m else f[2]
            yield (f[0], lp_norm(f[1]), ts, f[3], "", f[4], num(f[5]))

