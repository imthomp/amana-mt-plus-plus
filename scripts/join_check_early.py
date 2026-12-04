"""How well early-year human judgments (early_wmt.py) join to submitted metric scores
(metric_scores.py): share of judged (system, item) pairs that find a score, per year x task x lp,
under the best item offset (-1, 0 or +1). A provenance check, no correlation computed.
Test set per task: news -> newstest<year> (WMT09, 11-16; WMT10 newssyscombtest2010, joined by
document/segment and is handled separately), system-combination -> newssyscombtest2011,
featured-haitian(-combination) -> HCsyscombtest2011.ht<domain>.
System names: amanamt.early.name_mapper (shared with rr_reliability.py).
Writes results/join_check_early.csv
Usage: python -I join_check_early.py <early_judgments.csv.gz> <metric_scores dir>
"""
import collections
import csv
import gzip
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.early import load_segmap, name_mapper, seg_of, testset

ROOT = Path(__file__).resolve().parents[1]
EJ, MS = Path(sys.argv[1]), Path(sys.argv[2])

SEGMAP = load_segmap(EJ.parent / "wmt10_segmap.csv")
judg = collections.defaultdict(set)
with gzip.open(EJ, "rt", newline="") as f:
    for r in csv.DictReader(f):
        if r["protocol"] != "rr" or r["is_ref"] == "1" or r["year"] in ("2006", "2007", "2008"):
            continue
        ts = testset(int(r["year"]), r["task"], r["domain"])
        if ts:
            judg[(r["year"], r["task"], r["lp"], ts)].add((r["system"], int(r["item"])))

rows = []
for year in sorted({k[0] for k in judg}):
    scored = collections.defaultdict(set)   # (lp, ts) -> {(system, seg)}
    with gzip.open(MS / f"wmt{int(year) % 100:02d}.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            g = seg_of(int(year), r, SEGMAP)
            if g is not None:
                scored[(r["lp"], r["testset"])].add((r["system"], g))
    for (y, task, lp, ts), pairs in sorted(judg.items()):
        if y != year:
            continue
        have = scored.get((lp, ts), set())
        mapname = name_mapper({s for s, _ in have})
        best = None
        for off in (0, -1, 1):
            hit = sum((mapname(s), i + off) in have for s, i in pairs if mapname(s))
            if best is None or hit > best[0]:
                best = (hit, off)
        jsys = {s for s, _ in pairs}
        unmapped = sorted(s for s in jsys if not mapname(s))
        rows.append(dict(year=y, task=task, lp=lp, testset=ts, n_judged_pairs=len(pairs),
                         share_joined=round(best[0] / len(pairs), 4) if pairs else 0, item_offset=best[1],
                         n_systems_judged=len(jsys), n_systems_unmapped=len(unmapped),
                         unmapped_examples="|".join(unmapped[:4])))
        print(rows[-1], flush=True)
with open(ROOT / "results" / "join_check_early.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
