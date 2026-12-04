"""Parse every WMT15-19 Direct Assessment release (Yvette Graham's TCD-hosted files) into one long
table, and count coverage. Complements early_wmt.py (WMT06-16 RR etc.) and the mt-metrics-eval
sets (WMT19+), and replaces the HF DA aggregate for WMT17-19 where per-annotator data are needed
(the HF release has no system names or annotator IDs).

Sources (under <da root>, each archive extracted into its own directory):
  - WMT15: DAseg-wmt-newstest2015 -- per-segment mean z only (no annotators, no system names):
    protocol da-seg-mean, item = line number.
  - WMT16: da-human-judgments/wmt2016-DA-seg-anon (segment-level campaign) and wmt2016-DA-sys-anon
    adequacy + fluency (system-level campaign). Per-annotator.
  - WMT17: segment-level campaign (anon-proc-hits-seg-*), system-level MTurk and Appraise
    (researchers) campaigns; the "combined" directory is the union of the last two and is flagged
    as a view (primary=0).
  - WMT18: one analysis directory mixing MTurk and researcher (Appraise) judgments. Pool per row:
    HITId "NA" = Appraise (researcher), an MTurk HIT id = crowd. Checked 2026-12-02: MTurk rows
    occur only in the into-English pairs plus en-ru and en-zh, exactly the crowd-evaluated pairs in
    the WMT18 findings (Bojar et al. 2018, sec. 3); totals are close to, not identical with, the
    paper's (researcher 101,189 / crowd 201,300 assessments).
  - WMT19: Appraise document-level (researchers), MTurk document- and sentence-level, Turkle
    sentence-level (researchers: participants' annotations, WMT19 findings sec. 3; row total
    matches the paper's "Total Turkle" exactly).
Per-annotator files: (ad|fl)-<sl><tl>-good-stnd[-redup].csv[.gz] = judgments of workers who passed
quality control, score = per-worker z (README). The -redup variant (re-expanded duplicate outputs;
WMT18 README: "the basis of overall scores for systems") is used when present.
Row types: SYSTEM, REF (human reference as a system), BAD_REF and REPEAT (quality-control items).
All are kept with their type; coverage counts SYSTEM rows only.

PRIVACY: some WorkerId values in these releases are real names/e-mail addresses. Every annotator
ID is replaced by a salted SHA-256 prefix; raw IDs are never written or printed.

Output: <out>/da_judgments.csv.gz, results/da_coverage.csv, results/da_coverage_summary.json
Usage: python -I da_wmt.py <da_tcd_x dir> <da16_x dir> <output dir>
"""
import collections
import csv
import gzip
import hashlib
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
X, X16, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
SALT = "amanamt++-da"
FIELDS = ["year", "campaign", "level", "lp", "protocol", "pool", "primary", "annotator", "item",
          "group", "system", "type", "score", "time"]
rows, inputs = [], []

def anon(year, campaign, wid):
    return hashlib.sha256(f"{SALT}|{year}|{campaign}|{wid}".encode()).hexdigest()[:12]

def opener(p):
    return io.TextIOWrapper(gzip.open(p), encoding="utf-8", newline="") if p.suffix == ".gz" \
        else open(p, encoding="utf-8", newline="")

def campaign_of(year, path):
    s = str(path)
    if year == 2016:
        if "DA-seg-anon" in s: return "seg", "seg", "crowd-mturk", 1
        return "sys", "sys", "crowd-mturk", 1
    if year == 2017:
        if "anon-proc-hits-seg" in s: return "seg", "seg", "crowd-mturk", 1
        if "sys-mturk" in s: return "sys-mturk", "sys", "crowd-mturk", 1
        if "sys-appraise" in s: return "sys-appraise", "sys", "researcher", 1
        if "sys-combined" in s: return "sys-combined", "sys", "mixed", 0
    if year == 2018:
        return "main", "sys", None, 1  # pool set per row below
    if year == 2019:
        name = [p for p in path.parts if "humaneval-newstest2019" in p][0].replace("-humaneval-newstest2019", "")
        # Turkle: shared-task participants' annotations (WMT19 findings, Barrault et al. 2019, sec. 3)
        pool = {"appraise": "researcher", "mturk": "crowd-mturk", "turkle": "researcher"}.get(name.split("-")[0], "unspecified")
        return name, ("doc" if "doclevel" in name else "sys"), pool, 1
    raise ValueError(path)

PAT = re.compile(r"^(ad|fl)-([a-z]{2})([a-z]{2})-good-stnd(-redup)?\.csv(\.gz)?$")
files = {}
for base, year_dirs in ((X16, {2016: "da-human-judgments"}),
                        (X, {2017: "newstest2017-", 2018: "newstest2018-", 2019: "newstest2019-"})):
    for year, prefix in year_dirs.items():
        for p in sorted(base.rglob("*")):
            m = PAT.match(p.name)
            if not m or not p.relative_to(base).parts[0].startswith(prefix):
                continue
            key = (year, p.parent, m.group(1), m.group(2), m.group(3))
            if m.group(4) or key not in files:  # prefer -redup
                files[key] = p

for (year, parent, kind, sl, tl), p in sorted(files.items()):
    inputs.append(p)
    camp, level, pool, primary = campaign_of(year, p)
    proto = {"ad": "da-adequacy", "fl": "da-fluency"}[kind]
    fh = opener(p); head = fh.readline(); fh.seek(0)
    # most files are tab-separated; the WMT19 MTurk document-level files are space-separated
    reader = csv.DictReader(fh, delimiter="\t") if "\t" in head else \
        (dict(zip(head.split(), line.split(), strict=False)) for line in list(fh)[1:] if line.strip())  # TODO(audit): verify field counts, then strict=True
    for r in reader:
        rows.append(dict(year=year, campaign=camp, level=level, lp=f"{sl}-{tl}", protocol=proto,
                         pool=pool or ("researcher" if r["HITId"] == "NA" else "crowd-mturk"),
                         primary=primary, annotator=anon(year, camp, r["WorkerId"]),
                         item=r["sid"], group=r["HITId"], system=r["sys_id"], type=r["type"],
                         score=r["score"], time=r["time"]))

# WMT15: segment-level means only
d15 = next(X.glob("DAseg-wmt-newstest2015"))
for p in sorted(d15.rglob("DAseg.newstest2015.human.*")):
    inputs.append(p); lp = p.name.rsplit(".", 1)[1]
    for i, line in enumerate(open(p, encoding="utf-8")):
        if line.strip():
            rows.append(dict(year=2015, campaign="DAseg", level="seg", lp=lp, protocol="da-seg-mean",
                             pool="crowd-mturk", primary=1, annotator="", item=str(i + 1), group="",
                             system="", type="SYSTEM", score=line.strip(), time=""))

OUT.mkdir(parents=True, exist_ok=True)
out = OUT / "da_judgments.csv.gz"
with gzip.open(out, "wt", newline="") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)

cells = collections.defaultdict(lambda: dict(systems=set(), items=set(), annotators=set(),
                                             groups=set(), judgments=0, qc=0))
for r in rows:
    c = cells[(r["year"], r["campaign"], r["level"], r["lp"], r["protocol"], r["pool"], r["primary"])]
    if r["type"] != "SYSTEM":
        c["qc"] += 1; continue
    c["systems"].add(r["system"]); c["items"].add(r["item"]); c["annotators"].add(r["annotator"])
    c["groups"].add(r["group"]); c["judgments"] += 1
cov = [dict(year=k[0], campaign=k[1], level=k[2], lp=k[3], protocol=k[4], pool=k[5], primary=k[6],
            n_systems=len(v["systems"] - {""}), n_source_items=len(v["items"]),
            n_annotators=len(v["annotators"] - {""}), n_hits=len(v["groups"] - {"", "NA"}),
            n_system_judgments=v["judgments"], n_ref_or_qc_rows=v["qc"])
       for k, v in sorted(cells.items())]
with open(ROOT / "results" / "da_coverage.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(cov[0])); w.writeheader(); w.writerows(cov)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

summ = {"long_table": str(out), "long_table_sha256": sha(out), "n_rows": len(rows), "n_cells": len(cov),
        "inputs_sha256": {str(p).replace(str(Path.home()), "~"): sha(p) for p in inputs},
        "by_year_campaign": collections.Counter(f'{r["year"]}/{r["campaign"]}/{r["protocol"]}' for r in rows),
        "types": collections.Counter(r["type"] for r in rows)}
(ROOT / "results" / "da_coverage_summary.json").write_text(json.dumps(summ, indent=1, sort_keys=True))
print(json.dumps({k: v for k, v in summ.items() if k != "inputs_sha256"}, indent=1, sort_keys=True))
