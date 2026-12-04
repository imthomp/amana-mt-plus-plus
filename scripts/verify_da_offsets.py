"""Which line numbering do the WMT16-18 per-annotator DA item IDs ("sid") use? A provenance check:
join-rate tests cannot tell, because metric scores cover every line, so offsets 0 and +1 both
"join" at 100%. Each campaign is compared, at item offsets -1/0/+1, with an independent record that
uses the metric-score line numbers:

  exact  WMT17 segment-level campaign vs the metrics package's DA-seglevel.csv (official mean z per
         system x SID): share of (system, line) means equal to 1e-6.
  darr   WMT17/18 campaigns vs the metrics package's RR-seglevel.csv (DARR pairs derived from DA):
         share of (better, worse, SID) pairs where our mean(better) > mean(worse).
  xcamp  other WMT17 campaigns vs the WMT17 segment-level campaign (verified by 'exact'): Pearson r
         of (system, line) means on shared items; the right offset has the highest r.
  rr     WMT16 campaigns vs WMT16 relative-ranking judgments (early_judgments; their item join to
         metric scores is verified at offset 0): share of RR preference pairs where the DA means
         agree in direction.
The right offset should score near 1 (exact, darr) or clearly above the others (rr); a wrong one
near 0 (exact) or 0.5 (darr, rr). Segment means use SYSTEM + REPEAT rows (WMT convention, see
amanamt/wmtda.py); merged identical outputs ("sysA+sysB") credit every listed system. No metric score
and no held-out year is read.
Writes results/da_offsets.csv.
Usage: python -I verify_da_offsets.py <amanamt_bench dir> <metrics_pkg_x dir>
"""
import collections
import csv
import gzip
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.early import name_mapper

ROOT = Path(__file__).resolve().parents[1]
B, X = Path(sys.argv[1]), Path(sys.argv[2])
OFFSETS = (-1, 0, 1)

# per-campaign mean score per (system, sid)
acc = collections.defaultdict(lambda: collections.defaultdict(list))
with gzip.open(B / "da_judgments.csv.gz", "rt", newline="") as f:
    for r in csv.DictReader(f):
        if r["year"] not in ("2016", "2017", "2018") or r["primary"] != "1" or r["type"] not in ("SYSTEM", "REPEAT") \
                or r["protocol"] != "da-adequacy":
            continue
        for s in r["system"].split("+"):
            acc[(int(r["year"]), r["campaign"], r["lp"])][(s, int(r["item"]))].append(float(r["score"]))
means = {k: {sk: float(np.mean(v)) for sk, v in d.items()} for k, d in acc.items()}

def lookup(d, mapn, s, sid):
    m = mapn(s)
    return d.get((m, sid)) if m else None

rows = []
def report(key, method, n_by_off, score_by_off):
    best = max(OFFSETS, key=lambda o: score_by_off[o])
    second = max(score_by_off[o] for o in OFFSETS if o != best)
    rows.append(dict(year=key[0], campaign=key[1], lp=key[2], method=method,
                     **{f"score_off{o:+d}": round(score_by_off[o], 4) for o in OFFSETS},
                     **{f"n_off{o:+d}": n_by_off[o] for o in OFFSETS},
                     best_offset=best, margin=round(score_by_off[best] - second, 4)))
    print(rows[-1], flush=True)

# ---- exact: WMT17 segment-level campaign vs DA-seglevel.csv
off17 = collections.defaultdict(dict)
for line in open(X / "wmt17-metrics-task-package/manual-evaluation/DA-seglevel.csv"):
    f = line.split()
    if f[0] != "LP":
        off17[f[0]][(f[2], int(f[3]))] = float(f[4])
for key, d in sorted(means.items()):
    if key[:2] != (2017, "seg") or key[2] not in off17:
        continue
    mapn = name_mapper({s for s, _ in d})
    n, sc = {}, {}
    for o in OFFSETS:
        pairs = [(v, lookup(d, mapn, s, sid - o)) for (s, sid), v in off17[key[2]].items()]
        pairs = [(a, b) for a, b in pairs if b is not None]
        n[o] = len(pairs); sc[o] = float(np.mean([abs(a - b) < 1e-6 for a, b in pairs])) if pairs else 0.0
    report(key, "exact:DA-seglevel", n, sc)

# ---- xcamp: other WMT17 campaigns vs the WMT17 segment-level campaign (verified exactly above at
# offset 0): Pearson r of (system, line) means on shared items; the right offset has the highest r.
for key, d in sorted(means.items()):
    if key[0] != 2017 or key[1] == "seg" or (2017, "seg", key[2]) not in means:
        continue
    ref = means[(2017, "seg", key[2])]; mapn = name_mapper({s for s, _ in d})
    n, sc = {}, {}
    for o in OFFSETS:
        pairs = [(v, lookup(d, mapn, s, sid - o)) for (s, sid), v in ref.items()]
        pairs = [(a, b) for a, b in pairs if b is not None]
        n[o] = len(pairs); sc[o] = float(np.corrcoef(*zip(*pairs, strict=True))[0, 1]) if len(pairs) > 10 else 0.0
    report(key, "xcamp:r-vs-2017-seg", n, sc)

# ---- darr: WMT17 / WMT18 campaigns vs RR-seglevel.csv
darr = collections.defaultdict(list)
for year, rel in ((2017, "wmt17-metrics-task-package/manual-evaluation/RR-seglevel.csv"),
                  (2018, "wmt18-metrics-task-package/wmt18-metrics-task-package/manual-evaluation/RR-seglevel.csv")):
    for line in open(X / rel):
        f = line.split()
        if f[0] == "LP":
            continue
        sid, better, worse = f[2], f[3], f[4]   # LP DATA SID BETTER WORSE (WMT18 header omits DATA)
        darr[(year, f[0])].append((int(sid), better, worse))
for key, d in sorted(means.items()):
    if key[0] not in (2017, 2018) or key[1] == "seg" or (key[0], key[2]) not in darr:
        continue
    mapn = name_mapper({s for s, _ in d})
    n, sc = {}, {}
    for o in OFFSETS:
        agree = []
        for sid, b, w in darr[(key[0], key[2])]:
            vb, vw = lookup(d, mapn, b, sid - o), lookup(d, mapn, w, sid - o)
            if vb is not None and vw is not None and vb != vw:
                agree.append(vb > vw)
        n[o] = len(agree); sc[o] = float(np.mean(agree)) if agree else 0.0
    report(key, "darr:RR-seglevel", n, sc)

# ---- rr: WMT16 campaigns vs WMT16 relative ranking (item = metric line, offset 0 verified)
rr = collections.defaultdict(list)
screens = collections.defaultdict(list)
with gzip.open(B / "early_judgments.csv.gz", "rt", newline="") as f:
    for r in csv.DictReader(f):
        if r["year"] == "2016" and r["protocol"] == "rr" and r["is_ref"] == "0" and r["score"] not in ("", "-1"):
            screens[(r["lp"], r["group"], r["item"])].append((r["system"], int(r["score"])))
for (lp, g, item), sysr in screens.items():
    for (s1, r1), (s2, r2) in itertools.combinations(sysr, 2):
        if r1 != r2:
            rr[lp].append((int(item), s1, s2) if r1 < r2 else (int(item), s2, s1))
for key, d in sorted(means.items()):
    if key[0] != 2016 or key[2] not in rr:
        continue
    mapn = name_mapper({s for s, _ in d})
    n, sc = {}, {}
    for o in OFFSETS:
        agree = []
        for item, b, w in rr[key[2]]:
            vb, vw = lookup(d, mapn, b, item - o), lookup(d, mapn, w, item - o)
            if vb is not None and vw is not None and vb != vw:
                agree.append(vb > vw)
        n[o] = len(agree); sc[o] = float(np.mean(agree)) if agree else 0.0
    report(key, "rr:WMT16-relative-ranking", n, sc)

with open(ROOT / "results" / "da_offsets.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
