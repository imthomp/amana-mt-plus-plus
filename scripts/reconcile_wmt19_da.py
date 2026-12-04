"""Reconcile WMT19 DA sources: Graham's per-annotator release (parsed by da_wmt.py) vs.
mt-metrics-eval's wmt19 segment scores (wmt-z, wmt-raw). A provenance check, not an outcome.

Item IDs: sentence-level campaigns use the test-set line number (1-based); document-level
campaigns use "<doc>_<k>" with k the 0-based position of the sentence within the document, mapped
to a line number with mt-metrics-eval's wmt19/documents/<lp>.docs. System names are identical except
that Turkle names carry a ".<lp>" suffix (stripped). The item offset (0 or +1) that best
reproduces mtme is chosen per cell and reported.
For each lp x campaign: mean per-annotator z per (system, line) from SYSTEM rows, compared with
mtme wmt-z at the same (system, line): coverage, Pearson r, share with |diff| < 1e-6.
Output: results/wmt19_da_reconcile.csv
Usage: python -I reconcile_wmt19_da.py <da_judgments.csv.gz> <mt-metrics-eval-v2 root> [row types, default SYSTEM]
"""
import collections
import csv
import gzip
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from amanamt.mtme import read_seg

ROOT = Path(__file__).resolve().parents[1]
DA, MT = Path(sys.argv[1]), Path(sys.argv[2]) / "wmt19"
# Row types averaged per (system, line). REPEAT rows are the same output judged again (quality
# control); testing whether the official segment means include them.
TYPES = set((sys.argv[3] if len(sys.argv) > 3 else "SYSTEM").split(","))
OUTCSV = ROOT / "results" / ("wmt19_da_reconcile.csv" if TYPES == {"SYSTEM"} else
                             f"wmt19_da_reconcile_{'_'.join(sorted(TYPES)).lower()}.csv")

docmap = {}
def line_of(lp, item):
    if "_" not in item:
        return int(item)
    if lp not in docmap:
        pos, m = collections.Counter(), {}
        for i, l in enumerate(open(MT / "documents" / f"{lp}.docs")):
            d = l.rstrip("\n").split("\t")[1]; m[(d, pos[d])] = i + 1; pos[d] += 1
        docmap[lp] = m
    d, k = item.rsplit("_", 1)
    return docmap[lp].get((d, int(k)))

sums = collections.defaultdict(lambda: collections.defaultdict(list))
unmapped = collections.Counter()
with gzip.open(DA, "rt", newline="") as f:
    for r in csv.DictReader(f):
        if r["year"] != "2019" or r["type"] not in TYPES:
            continue
        ln = line_of(r["lp"], r["item"])
        if ln is None:
            unmapped[(r["lp"], r["campaign"])] += 1; continue
        sysn = r["system"][: -len(r["lp"]) - 1] if r["system"].endswith("." + r["lp"]) else r["system"]
        sums[(r["lp"], r["campaign"])][(sysn, ln)].append(float(r["score"]))

rows = []
for (lp, camp), cells in sorted(sums.items()):
    p = MT / "human-scores" / f"{lp}.wmt-z.seg.score"
    z = read_seg(p) if p.exists() else {}
    best = None
    for off in (0, 1):  # Turkle item IDs are 0-based line numbers; the others 1-based (checked here)
        a, b = [], []
        for (s, ln), v in cells.items():
            ln2 = ln + off
            if s in z and 0 < ln2 <= len(z[s]) and np.isfinite(z[s][ln2 - 1]):
                a.append(np.mean(v)); b.append(z[s][ln2 - 1])
        a, b = np.array(a), np.array(b)
        eq = float((np.abs(a - b) < 1e-6).mean()) if len(a) else -1
        if best is None or eq > best[0]:
            best = (eq, off, a, b)
    _, off, a, b = best
    n_mtme = sum(int(np.isfinite(v).sum()) for k, v in z.items())
    rows.append(dict(lp=lp, campaign=camp, item_offset=off, n_cells_tcd=len(cells), n_cells_mtme=n_mtme,
                     n_matched=len(a), unmapped_items=unmapped[(lp, camp)],
                     pearson=round(float(np.corrcoef(a, b)[0, 1]), 4) if len(a) > 2 else "",
                     share_equal=round(float((np.abs(a - b) < 1e-6).mean()), 4) if len(a) else ""))
    print(rows[-1], flush=True)
with open(OUTCSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
