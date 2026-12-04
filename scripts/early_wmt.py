"""Parse every WMT06-16 human judgment release into one long table, and count coverage.

Output (one row per system judgment):
  year, task, domain, lp, protocol, pool, annotator, item, group, system, is_ref, score, score_b
  - protocol: af (adequacy=score, fluency=score_b, 1-5), rr (rank 1-5, lower is better),
    constituent-rr, constituent-accept, edit (action string: EDIT/OK/BAD/N/A),
    edit-accept (1/0; WMT09 numeric, WMT10 YES/NO/UNK mapped to 1/0/blank).
  - Scores are copied as released, not recoded. Rank -1 = blank. Scale directions VERIFIED
    2026-12-02 (any outcome must orient them):
      * WMT07 rr and constituent-rr: HIGHER = BETTER (5 = best). Per-system mean rank correlates
        positively with mean adequacy (5 = "All") in every pair; constituent-rr agrees with rr.
      * WMT08 onward rr / constituent-rr: 1 = best (WMT08 ranks correlate negatively with the share
        of acceptable constituents).
      * WMT08 constituent-accept: 1 = Yes, 2 = No, 3 = Not Sure. Per-system share of 1 among {1, 2}
        reproduces Table 6 of Callison-Burch et al. (2008) exactly (de-en Europarl, es-en Europarl,
        en-de News checked); the paper excludes Not Sure.
      * WMT06/07 af: adequacy 5 = All ... 1 = None; fluency 5 = best.
      * WMT06 domain split (item <= 2000 Europarl, else News Commentary) matches Koehn & Monz
        (2006) Fig. 1: 2,000 in-domain + 1,064 out-of-domain sentences.
  - pool: row-level evidence first, else YEAR_POOL from the findings papers (WMT10 "-public" = general MTurk
    workers per its README; WMT13 judge IDs "researcher_N"/"turker_N"); otherwise "unspecified"
    (to be checked against each year's findings paper, not guessed).
  - item: source sentence index as given (constituent items for constituent protocols).
  - group: one ranking/judgment screen (rows judged together).
No translation or edit text is copied. Annotator IDs are salted SHA-256 prefixes (amanamt.early.annotator_hash):
WMT10 releases real MTurk worker IDs. Also writes <out>/wmt10_segmap.csv (lp, srcIndex, doc, seg).

Coverage (counts only, no correlations): results/early_coverage.csv and
results/early_coverage_summary.json, with SHA-256 of every parsed input file.

WMT06 note: test2006 = 2,000 Europarl (in-domain) + 1,064 News Commentary (out-of-domain)
sentences (Koehn & Monz 2006), so item id <= 2000 -> europarl, else news-commentary; the script
asserts max id <= 3064. WMT06 fields: task ||| annotator ||| item ||| system ||| type ||| score
||| seconds (the last is shared by all systems on a screen, so it is used as part of the group).

Usage: python -I early_wmt.py <wmt_early_x dir> <output dir for the long table>
"""
import collections
import csv
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.early import annotator_hash, is_ref, normalize_score, sysname

ROOT = Path(__file__).resolve().parents[1]
X, OUT = Path(sys.argv[1]), Path(sys.argv[2])
LANG = {"czech": "cs", "english": "en", "french": "fr", "german": "de", "spanish": "es",
        "hungarian": "hu", "russian": "ru", "hindi": "hi", "urdu": "ur", "finnish": "fi",
        "romanian": "ro", "turkish": "tr", "ces": "cs", "cze": "cs", "deu": "de", "eng": "en",
        "fin": "fi", "fre": "fr", "rus": "ru", "ron": "ro", "tur": "tr", "all": "all",
        "multisource": "multi", "haitian creole": "ht"}
FIELDS = ["year", "task", "domain", "lp", "protocol", "pool", "annotator", "item", "group",
          "system", "is_ref", "score", "score_b"]
rows, inputs = [], []

# Annotator pool per year where the findings paper states it (checked 2026-12-02; papers in
# ~/nobackup/archive/wmt_raw/findings/). Row-level evidence (WMT10 file split, WMT13 judge IDs)
# takes precedence. "researcher-mostly": participants and volunteers plus "a small number of paid
# annotators recruited by the participating sites". "mixed-unseparable": researchers and MTurk
# Turkers in one file with no per-row marker. WMT10 editing/acceptability: not stated -> unspecified.
YEAR_POOL = {2006: "researcher",          # Koehn & Monz 2006: participants and other volunteers
             2007: "researcher",          # Callison-Burch et al. 2007: participants, volunteers
             2008: "researcher-mostly",   # 2008 findings: participants, volunteers, few paid
             2009: "researcher-mostly",   # 2009 findings: same wording
             2011: "researcher-mostly",   # 2011 findings: same wording
             2012: "mixed-unseparable",   # 2012 findings: researchers + MTurk Turkers
             2014: "researcher",          # 2014 findings: "entirely from researchers"
             2015: "researcher",          # 2016 findings: WMT14-16 researchers only
             2016: "researcher"}

def lang(name):
    return LANG[re.sub(r"\s*\(.*\)$", "", name).strip().lower()]

def add(**kw):
    kw.setdefault("score_b", ""); kw.setdefault("domain", "")
    kw["score"] = normalize_score(kw["protocol"], kw["score"])
    kw["score_b"] = normalize_score(kw["protocol"], kw["score_b"])
    if kw.get("pool", "unspecified") == "unspecified":
        kw["pool"] = YEAR_POOL.get((kw["year"], kw["protocol"]), YEAR_POOL.get(kw["year"], "unspecified"))
    kw["is_ref"] = int(is_ref(kw["system"]))
    kw["annotator"] = annotator_hash(kw["year"], kw["annotator"])   # pool already decided from the raw ID
    rows.append(kw)

def src(p):
    inputs.append(p); return p

# ---- WMT06: adequacy/fluency
p = src(X / "wmt06" / "judgements-anonymized.txt")
af = collections.defaultdict(dict)
for line in open(p):
    task, ann, item, system, typ, score, secs = line.rstrip("\n").split(" ||| ")
    pair = task.split()[1]; s, t = pair.split("-")
    af[(pair, ann, item, secs, system)][typ] = score
maxid = 0
for (pair, ann, item, secs, system), v in af.items():
    s, t = pair.split("-"); maxid = max(maxid, int(item))
    add(year=2006, task="shared", domain="europarl" if int(item) <= 2000 else "news-commentary",
        lp=f"{lang(s)}-{lang(t)}", protocol="af", annotator=ann, item=item,
        group=f"{ann}:{item}:{secs}", system=system, score=v.get("ADEQUACY", ""),
        score_b=v.get("FLUENCY", ""))
assert maxid <= 3064, maxid

# ---- WMT07-09: TASK/TYPE files
TYPE = {"NIST": "af", "RANK": "rr", "CONSTITUENT": "constituent-rr",
        "CONSTITUENT_ACCEPT": "constituent-accept", "EDIT": "edit", "EDIT_ACCEPT": "edit-accept"}
for year, rel, delim in ((2007, "wmt07/judgements", ","),
                         (2008, "wmt08/wmt08-human-judgments.csv", ","),
                         (2009, "wmt09/wmt09-human-judgments.csv", "\t")):
    p = src(X / rel)
    for i, r in enumerate(csv.DictReader(open(p, newline=""), delimiter=delim)):
        words = r["TASK"].split()
        s, t = words[1].split("-"); domain = " ".join(words[2:]).lower().replace(" ", "-")
        proto = TYPE[r["TYPE"]]
        gid = r.get("JUDGEMENT_ID") or f"{year}:{i}"
        for k in range(5):
            system = (r.get(f"SYSTEM_{k}") or "").strip()
            if not system:
                continue
            a, b = r.get(f"SCORE_{k}_A", ""), r.get(f"SCORE_{k}_B", "")
            add(year=year, task="shared", domain=domain, lp=f"{lang(s)}-{lang(t)}",
                protocol=proto, annotator=r["ANNOTATOR_ID"], item=r["ITEM_ID"], group=gid,
                system=system, score=a, score_b=b if proto == "af" else "")

# ---- WMT10-14: five-way rank files (srclang,trglang,...,system{1..5}Id, system{1..5}rank)
# WMT10 data_RNK = the official expert pool ("shared-task participants, interested volunteers, and a
# small number of paid annotators", W10-1703 sec. 3), collected through an MTurk-hosted interface,
# hence MTurk-format judge IDs; data_RNK-public = general paid Turkers (not used officially).
RNK = [(2010, "wmt10/data_RNK.csv", "news", "researcher-mostly"),
       (2010, "wmt10/data_RNK-public.csv", "news", "crowd-mturk"),
       (2011, "wmt11/wmt11-maneval-indivsystems.RNK_results.csv", "news", None),
       (2011, "wmt11/wmt11-maneval-combosystems.RNK_results.csv", "system-combination", None),
       (2011, "wmt11/wmt11-maneval-HC-indivsystems.RNK_results.csv", "featured-haitian", None),
       (2011, "wmt11/wmt11-maneval-HC-combosystems.RNK_results.csv", "featured-haitian-combination", None),
       (2011, "wmt11/wmt11-maneval-tunablemetrics.RNK_results.csv", "tunable-metrics", None),
       (2012, "wmt12/manual-eval-judgments-2012/wmt12.RNK_results.csv", "news", None),
       (2013, "wmt13/wmt13-manual-evaluation/wmt13-judgments.csv", "news", None),
       (2014, "wmt14/wmt14-manual-evaluation/wmt14-judgments-anonymized.csv", "news", None)]
segmap = {}   # WMT10 (lp, srcIndex) -> (documentId, segmentId)
for year, rel, task, pool in RNK:
    p = src(X / rel)
    for i, r in enumerate(csv.DictReader(open(p, newline=""))):
        dom = re.search(r"\((.*)\)", r["srclang"]); dom = dom.group(1).lower() if dom else ""
        jp = pool or ("researcher" if r["judgeId"].startswith("researcher_") else
                      "crowd-mturk" if r["judgeId"].startswith("turker_") else "unspecified")
        for k in range(1, 6):
            system = r.get(f"system{k}Id", "")
            if not system:
                continue
            lp = f"{lang(r['srclang'])}-{lang(r['trglang'])}"
            if year == 2010:
                segmap[(lp, r["srcIndex"])] = (r["documentId"], r["segmentId"])
            add(year=year, task=task, domain=dom, lp=lp,
                protocol="rr", pool=jp, annotator=r["judgeId"], item=r["srcIndex"],
                group=f"{Path(rel).name}:{i}", system=sysname(system), score=r[f"system{k}rank"])

# ---- WMT10 editing and acceptability of edits
p = src(X / "wmt10" / "data_EDT.tsv")
edit_key = {}
for r in csv.DictReader(open(p, newline=""), delimiter="\t"):
    lp = f"{lang(r['srclang'])}-{lang(r['trglang'])}"
    edit_key[r["editId"]] = lp
    add(year=2010, task="news", lp=lp, protocol="edit", annotator=r["editorId"],
        item=r["srcIndex"], group=f"edit:{r['editId']}", system=r["system1Id"],
        score=r["system1actionStr"])
p = src(X / "wmt10" / "data_ACC.csv")
for i, r in enumerate(csv.DictReader(open(p, newline=""))):
    add(year=2010, task="news", lp=f"{lang(r['srclang'])}-{lang(r['trglang'])}",
        protocol="edit-accept", annotator=r["judgeId"], item=r["srcIndex"], group=f"acc:{i}",
        system=r["systemId"], score={"YES": "1", "NO": "0"}.get(r["judgment"], ""))

# ---- WMT15-16: pairwise expansions of five-way rankings; regroup by (judge, rankingID)
for year in (2015, 2016):
    for p in sorted((X / f"wmt{year % 100}" / f"wmt{year % 100}-master" / "data").glob(f"wmt{year % 100}.*-*.csv")):
        src(p)
        groups = collections.defaultdict(dict); dom = ""
        for r in csv.DictReader(open(p, newline="")):
            if r["system1Id"].startswith("newsdiscusstest"):
                dom = "news-discussion"   # WMT15 en-fr/fr-en were evaluated on newsdiscusstest2015
            g = groups[(r["judgeID"], r["rankingID"], r["srcIndex"], r["srclang"], r["trglang"])]
            for k in (1, 2):
                name, rank = sysname(r[f"system{k}Id"]), r[f"system{k}rank"]
                assert g.get(name, rank) == rank, (p, r)  # a system has one rank per screen
                g[name] = rank
        for (judge, rid, item, s, t), g in groups.items():
            for name, rank in g.items():
                add(year=year, task="news", domain=dom, lp=f"{lang(s)}-{lang(t)}", protocol="rr",
                    annotator=judge, item=item, group=f"{judge}:{rid}", system=name, score=rank)

# ---- write the long table (outside the repo; large)
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "wmt10_segmap.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["lp", "item", "doc", "seg"])
    for (lp, item), (doc, seg) in sorted(segmap.items()):
        w.writerow([lp, item, doc, seg])
out = OUT / "early_judgments.csv.gz"
tmp = OUT / f".early_judgments.{__import__('os').getpid()}.tmp.gz"   # atomic: readers never see a partial table
with gzip.open(tmp, "wt", newline="") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
tmp.replace(out)

# ---- coverage per year x task x domain x lp x protocol x pool (counts only)
cells = collections.defaultdict(lambda: dict(systems=set(), items=set(), annotators=set(),
                                             groups=set(), judgments=0))
for r in rows:
    c = cells[(r["year"], r["task"], r["domain"], r["lp"], r["protocol"], r["pool"])]
    if not r["is_ref"]:
        c["systems"].add(r["system"])
    c["items"].add(r["item"]); c["annotators"].add(r["annotator"]); c["groups"].add(r["group"])
    c["judgments"] += 1
cov = [dict(year=k[0], task=k[1], domain=k[2], lp=k[3], protocol=k[4], pool=k[5],
            n_systems=len(v["systems"]), n_source_items=len(v["items"]),
            n_annotators=len(v["annotators"]), n_screens=len(v["groups"]),
            n_system_judgments=v["judgments"]) for k, v in sorted(cells.items())]
with open(ROOT / "results" / "early_coverage.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(cov[0])); w.writeheader(); w.writerows(cov)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

summ = {"long_table": str(out), "long_table_sha256": sha(out), "n_rows": len(rows),
        "inputs_sha256": {str(p.relative_to(X)): sha(p) for p in inputs},
        "by_year_protocol": collections.Counter(f'{r["year"]}/{r["protocol"]}' for r in rows),
        "pools": collections.Counter(f'{r["year"]}/{r["pool"]}' for r in rows),
        "n_cells": len(cov)}
(ROOT / "results" / "early_coverage_summary.json").write_text(json.dumps(summ, indent=1, sort_keys=True))
print(json.dumps({k: v for k, v in summ.items() if k != "inputs_sha256"}, indent=1, sort_keys=True))
