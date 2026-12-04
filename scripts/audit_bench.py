"""Invariant audit of the built benchmark tables. Run after every rebuild (early_wmt.py, da_wmt.py,
metric_scores.py); exits non-zero if any check fails. Checks only structure and provenance, never
an outcome (no correlation with human labels is computed).

Checks
  early_judgments.csv.gz
    E1 scores lie in the protocol's scale (rr / constituent-rr: -1 or 1..5; af: 1..5 or blank;
       constituent-accept: 1..3; edit-accept: 0/1/blank)
    E2 no system flagged non-reference has a reference-like name; every "_ref"-like one is flagged
    E3 every judged RR system in a metric year joins to the metric scores of its test set via
       amanamt.early.name_mapper, except the declared KNOWN_HOLES (one system each; see join_check_early)
    E4 pools come from the documented set
    E5 PRIVACY: every annotator is a 12-hex hash (WMT10 releases real MTurk worker IDs)
  da_judgments.csv.gz
    D1 PRIVACY: every annotator is a 12-hex hash or blank (no raw WorkerId, name or e-mail)
    D2 row types and primary flags from the documented set
  metric_scores/wmtYY.csv.gz + results/metric_inventory.csv
    M1 every lp is "<xx>-<yy>" (2-3 lowercase letters each)
    M2 the inventory and the score tables hold the same (year, metric, lp, testset) keys
    M3 orientation: the metrics LOWER_BETTER flips are exactly the declared list (new names that
       look like error rates must be decided, not silently defaulted)
Writes results/audit_bench.json.
Usage: python -I audit_bench.py <amanamt_bench dir>
"""
import collections
import csv
import gzip
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.early import LOWER_BETTER, is_ref, name_mapper, testset

ROOT = Path(__file__).resolve().parents[1]
B = Path(sys.argv[1])
METRIC_YEARS = {2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016}
# Judged systems without submitted metric scores (checked by hand in join_check_early.csv).
KNOWN_HOLES = {"2011/uedin", "2011/blank", "2016/ParFDA.4542", "2016/ParFDA.4543"}
KNOWN_HOLE_PREFIX = {"2009": "combo"}   # WMT09 multi-source combinations (multi-en)
DECLARED_LOWER = {"BlockErrCats", "CharacTER", "CHARACTER", "EnXErrCats", "ITER", "TER", "TERp",
                  "TERp_A", "WordBlockErrCats", "XEnErrCats", "wcd6p4er", "total-BS"}
HEX12 = re.compile(r"^[0-9a-f]{12}$")
POOLS = {"researcher", "researcher-mostly", "mixed-unseparable", "crowd-mturk", "unspecified"}
SCALE = {"rr": {"-1", "1", "2", "3", "4", "5"}, "constituent-rr": {"-1", "1", "2", "3", "4", "5"},
         "af": {"", "1", "2", "3", "4", "5"}, "constituent-accept": {"1", "2", "3"},
         "edit-accept": {"", "0", "1"}}
REFLIKE = re.compile(r"^_?ref(erence)?$|^human$", re.I)
fail, info = collections.defaultdict(list), {}

def bad(check, msg):
    if len(fail[check]) < 20:
        fail[check].append(msg)
    info.setdefault(f"{check}_n", 0); info[f"{check}_n"] += 1

# ---- early judgments
judged = collections.defaultdict(set)
with gzip.open(B / "early_judgments.csv.gz", "rt", newline="") as f:
    for r in csv.DictReader(f):
        ok = SCALE.get(r["protocol"])
        if ok is not None and r["score"] not in ok:
            bad("E1", f'{r["year"]}/{r["protocol"]}/{r["lp"]}: score {r["score"]!r}')
        if (r["is_ref"] == "1") != bool(is_ref(r["system"])) or (r["is_ref"] == "0" and REFLIKE.match(r["system"])):
            bad("E2", f'{r["year"]}: {r["system"]} is_ref={r["is_ref"]}')
        if not HEX12.match(r["annotator"]):
            bad("E5", f'{r["year"]}/{r["protocol"]}: annotator is not a hash (value withheld)')
        if r["pool"] not in POOLS:
            bad("E4", f'{r["year"]}: pool {r["pool"]}')
        if r["protocol"] == "rr" and r["is_ref"] == "0" and int(r["year"]) in METRIC_YEARS:
            ts = testset(int(r["year"]), r["task"], r["domain"])
            if ts:
                judged[(r["year"], r["lp"], ts)].add(r["system"])
for year in sorted({k[0] for k in judged}):
    msys = collections.defaultdict(set)
    with gzip.open(B / "metric_scores" / f"wmt{int(year) % 100:02d}.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            msys[(r["lp"], r["testset"])].add(r["system"])
    for (y, lp, ts), ss in judged.items():
        if y != year or (lp, ts) not in msys:
            continue   # a pair/test set with no metric scores at all is a coverage fact, not a join error
        mapn = name_mapper(msys[(lp, ts)])
        for s in ss:
            if not mapn(s) and f"{y}/{s}" not in KNOWN_HOLES and not s.startswith(KNOWN_HOLE_PREFIX.get(y, "\0")):
                bad("E3", f"{y} {lp} {ts}: {s}")

# ---- DA judgments
HEX = re.compile(r"^[0-9a-f]{12}$")
with gzip.open(B / "da_judgments.csv.gz", "rt", newline="") as f:
    for r in csv.DictReader(f):
        if r["annotator"] and not HEX.match(r["annotator"]):
            bad("D1", f'{r["year"]}/{r["campaign"]}: annotator is not a hash (value withheld)')
        if r["type"] not in {"SYSTEM", "REF", "BAD_REF", "REPEAT"} or r["primary"] not in {"0", "1"}:
            bad("D2", f'{r["year"]}/{r["campaign"]}: type {r["type"]} primary {r["primary"]}')

# ---- metric scores
LP = re.compile(r"^[a-z]{2,3}-[a-z]{2,3}$")
keys, names = set(), set()
for p in sorted((B / "metric_scores").glob("wmt*.csv.gz")):
    with gzip.open(p, "rt", newline="") as f:
        for r in csv.DictReader(f):
            keys.add((r["year"], r["metric"], r["lp"], r["testset"])); names.add(r["metric"])
for k in keys:
    if not LP.match(k[2]):
        bad("M1", f"{k}")
inv = {(r["year"], r["metric"], r["lp"], r["testset"]) for r in csv.DictReader(open(ROOT / "results" / "metric_inventory.csv"))}
for k in sorted(inv ^ keys):
    bad("M2", f"{k} in {'inventory only' if k in inv else 'scores only'}")
flipped = {m for m in names if LOWER_BETTER.search(m)}
for m in sorted(flipped ^ DECLARED_LOWER):
    bad("M3", f"{m}: {'flipped but not declared' if m in flipped else 'declared but absent from scores'}")
errlike = sorted(m for m in names if re.search(r"ter|wer|cder|err", m, re.I) and m not in flipped)
info["error_rate_like_names_kept_higher_better"] = errlike

out = {"checks_failed": sorted(fail), "failures": dict(fail), "info": info,
       "n_metric_keys": len(keys), "n_metric_names": len(names)}
(ROOT / "results" / "audit_bench.json").write_text(json.dumps(out, indent=1, sort_keys=True))
print(json.dumps(out, indent=1, sort_keys=True))
sys.exit(1 if fail else 0)
