"""How well early-year human judgments (early_wmt.py) join to submitted metric scores
(metric_scores.py): share of judged (system, item) pairs that find a score, per year x task x lp,
under the best item offset (0 or +1). A provenance check, no correlation computed.
Test set per task: news -> newstest<year> (WMT09, 11-16; WMT10 newssyscombtest2010 joins by
document/segment and is handled separately), system-combination -> newssyscombtest2011,
featured-haitian(-combination) -> HCsyscombtest2011.ht<domain>.
System names: exact, then case/punctuation-insensitive, then without a trailing submission id.
Writes results/join_check_early.csv
Usage: python -I join_check_early.py <early_judgments.csv.gz> <metric_scores dir>
"""
import collections, csv, gzip, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EJ, MS = Path(sys.argv[1]), Path(sys.argv[2])

def testset(year, task, domain):
    if domain == "news-discussion":
        return f"newsdiscusstest{year}"
    if task == "news" or task == "shared":
        return f"newstest{year}"
    if task == "system-combination":
        return f"newssyscombtest{year}"
    if task.startswith("featured-haitian"):
        return f"HCsyscombtest{year}.ht{domain}"
    return None

def key(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())

judg = collections.defaultdict(set)
with gzip.open(EJ, "rt", newline="") as f:
    for r in csv.DictReader(f):
        if r["protocol"] != "rr" or r["is_ref"] == "1" or r["year"] in ("2006", "2007", "2008", "2010"):
            continue
        ts = testset(int(r["year"]), r["task"], r["domain"])
        if ts:
            judg[(r["year"], r["task"], r["lp"], ts)].add((r["system"], int(r["item"])))

rows = []
for year in sorted({k[0] for k in judg}):
    scored = collections.defaultdict(set)   # (lp, ts) -> {(system, seg)}
    with gzip.open(MS / f"wmt{int(year) % 100:02d}.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            scored[(r["lp"], r["testset"])].add((r["system"], int(r["seg"])))
    for (y, task, lp, ts), pairs in sorted(judg.items()):
        if y != year:
            continue
        have = scored.get((lp, ts), set())
        msys = {s for s, _ in have}
        by_key = {key(s): s for s in msys}; by_base = {key(re.sub(r"\.\d+$", "", s)): s for s in msys}
        def mapname(s):
            return s if s in msys else by_key.get(key(s)) or by_base.get(key(re.sub(r"\.\d+$", "", s)))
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
