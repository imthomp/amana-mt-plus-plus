"""Inventory and normalize the segment-level metric scores submitted to WMT09-19 metrics tasks
(and WMT10-12 automatic-evaluation releases). WMT08 ships outputs only (metrics must be re-run).

Formats (detected per line, not per file name):
  std   : METRIC LP TESTSET SYSTEM SEG SCORE [extra columns]       (WMT09, WMT11-18)
  doc   : METRIC LP TESTSET DOC SYSTEM SEG SCORE [extra]             (WMT19)
  wmt10 : TESTSET SYSTEM DOC SEG SCORE, metric and pair from the file name
          ("German-English-<METRIC>-seg.scr"); SEG is numbered within DOC. Only
          metricScores/complete is read (humanRanked is a subset).
Header/comment lines (non-numeric SEG) are skipped. Missing scores become blank.

Duplicates: one (year, metric, lp, testset) can occur in several files (as received, processed,
corrected, final). The kept file is the most final: final-metric-scores > submissions-processed/
-corrected/FIX > other > as-received. Excluded paths: system outputs, references, tables,
correlation outputs (*.tau), hybrid (system-level synthetic) files, "-old" and
"remainder-for-testsuites" copies, human-ranking/ranking-table directories, macOS "._"
files. (A bare "rank" exclusion, used until 2026-12-02, also dropped real metrics: WMT10 SVM_rank and
meteor-next-rank, WMT11 meteor-1.3-rank.)

Output: <out>/metric_scores/wmtYY.csv.gz (year, metric, lp, testset, system, doc, seg, score),
results/metric_inventory.csv (one row per kept year x metric x lp x testset, with the file used and
how many alternative files were skipped), results/metric_inventory_summary.json.
No correlation with any human label is computed.
Usage: python -I metric_scores.py <metrics_pkg_x dir> <output dir> [years,comma-separated: test only]
"""
import collections
import csv
import gzip
import io
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.metricfmt import EXCL, NAME, parse_lines, priority, year_of

ROOT = Path(__file__).resolve().parents[1]
X, OUT = Path(sys.argv[1]), Path(sys.argv[2]) / "metric_scores"
ONLY = {int(y) for y in sys.argv[3].split(",")} if len(sys.argv) > 3 else None  # testing: some years
SKIPPED = collections.Counter()   # rows whose pair field is not "<xx>-<yy>" (counted, not parsed)

def opener(p):
    """Decide by the gzip signature, not the extension: some WMT19 as-received files are plain
    text named *.gz."""
    with open(p, "rb") as fh:
        gz = fh.read(2) == b"\x1f\x8b"
    return io.TextIOWrapper(gzip.open(p), encoding="utf-8", errors="replace") if gz \
        else open(p, encoding="utf-8", errors="replace")

def rows_of(p, year):
    """Yield (metric, lp, testset, system, doc, seg, score) from one file (bad pair fields skipped)."""
    for r in _rows_of(p, year):
        if r[1] is None:
            SKIPPED[str(p.relative_to(X))] += 1; continue
        yield r

def _rows_of(p, year):
    return parse_lines(opener(p), year, p.name)

# ---- pass 1: per file, which (metric, lp, testset) keys it holds
# File list: METRIC_FILELIST (one path per line, e.g. from `find -type f`) avoids a slow
# Python walk of ~30k files on network storage; otherwise walk the tree.
import os

if os.environ.get("METRIC_FILELIST"):
    allfiles = sorted(Path(l.strip()) for l in open(os.environ["METRIC_FILELIST"]) if l.strip())
else:
    allfiles = sorted(p for p in X.rglob("*") if p.is_file())
cands = []
for p in allfiles:
    rel = p.relative_to(X)
    year = year_of(rel.parts[0])
    if ONLY and year not in ONLY:
        continue
    if p.name.startswith("._") or not NAME.search(p.name) or EXCL.search(str(rel)):
        continue
    if year == 2010 and "metricScores/complete" not in str(rel):
        continue
    cands.append((year, p, rel))

holders = collections.defaultdict(list)   # (year, metric, lp, ts) -> [(priority, rel, nrows)]
for year, p, rel in cands:
    cnt = collections.Counter()
    for r in rows_of(p, year):
        cnt[r[:3]] += 1
    for (m, lp, ts), n in cnt.items():
        holders[(year, m, lp, ts)].append((priority(rel), str(rel), n))
    print(f"scanned {rel} keys={len(cnt)}", flush=True)

winner = {k: max(v, key=lambda t: (t[0], t[2])) for k, v in holders.items()}
use = collections.defaultdict(set)        # rel -> keys it wins
for k, (pr, rel, n) in winner.items():
    use[rel].add(k)

# ---- pass 2: write the kept rows, one file per year; count coverage
OUT.mkdir(parents=True, exist_ok=True)
stats = collections.defaultdict(lambda: dict(systems=set(), segs=set(), rows=0, blank=0))
writers = {}
for year, p, rel in cands:
    keys = use.get(str(rel))
    if not keys:
        continue
    if year not in writers:
        fh = gzip.open(OUT / f"wmt{year % 100:02d}.csv.gz", "wt", newline="")
        w = csv.writer(fh); w.writerow(["year", "metric", "lp", "testset", "system", "doc", "seg", "score"])
        writers[year] = (fh, w)
    w = writers[year][1]
    for m, lp, ts, sysn, doc, seg, sc in rows_of(p, year):
        k = (year, m, lp, ts)
        if k not in keys:
            continue
        w.writerow([year, m, lp, ts, sysn, doc, seg, sc])
        s = stats[k]; s["systems"].add(sysn); s["segs"].add((doc, seg)); s["rows"] += 1
        s["blank"] += sc == ""
for fh, _ in writers.values():
    fh.close()

inv = []
for k in sorted(stats):
    year, m, lp, ts = k; s = stats[k]
    inv.append(dict(year=year, metric=m, lp=lp, testset=ts, n_systems=len(s["systems"]),
                    n_segments=len(s["segs"]), n_rows=s["rows"], n_blank=s["blank"],
                    file=winner[k][1], n_alt_files=len(holders[k]) - 1))
with open(ROOT / "results" / "metric_inventory.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(inv[0])); w.writeheader(); w.writerows(inv)
summ = {"files_scanned": len(cands), "files_used": len(use), "keys": len(inv),
        "metrics_per_year": {y: len({r["metric"] for r in inv if r["year"] == y})
                             for y in sorted({r["year"] for r in inv})},
        "newstest_pairs_per_year": {y: sorted({r["lp"] for r in inv if r["year"] == y
                                               and r["testset"].startswith("newstest")})
                                    for y in sorted({r["year"] for r in inv})},
        "testsets": collections.Counter(re.sub(r"\d{4}", "YYYY", r["testset"]) for r in inv),
        "no_segment_scores": ["wmt08 (outputs only; metrics must be re-run)"],
        "rows_skipped_bad_pair_field": dict(SKIPPED)}
(ROOT / "results" / "metric_inventory_summary.json").write_text(json.dumps(summ, indent=1, sort_keys=True))
print(json.dumps({k: v for k, v in summ.items() if k != "newstest_pairs_per_year"}, indent=1, sort_keys=True))
