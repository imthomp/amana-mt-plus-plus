"""Counts for the additional data sources in the proposal's data table: WMT23 ESA (en-de, the
ESA paper's release), WMT24 raw ESA with error spans (General MT repo), WMT25 ESA and MQM
(General MT repo + mt-metrics-eval), WMT25 submitted metrics, and CD-ESA (optional external
validity). Merges keys into results/proposal_stats.json (never overwrites other keys) and writes
results/data_sources_manifest.json with a SHA-256 for every input file.

'Items' = scored (system output, segment) pairs, excluding human references ("ref*"), tutorial
items and attention checks ("BAD" / "#bad"). 'Ratings' counts every annotation of an item.

Usage: python data_counts_extra.py <wmt_raw dir> <mt-metrics-eval-v2 root containing wmt25>
"""
import collections
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(sys.argv[1]); MT = Path(sys.argv[2])
st, manifest = {}, {}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    manifest[str(p)] = h.hexdigest()


def is_ref(s):
    return s.startswith("ref")


def finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


# --- WMT23 ESA en-de (wmt-conference/ErrorSpanAnnotation, campaign-ruction-rc5) -------------
def read_score(p):
    d = collections.defaultdict(list)
    for line in open(p, encoding="utf-8"):
        sysname, v = line.rstrip("\n").split("\t")
        d[sysname].append(float(v) if v != "None" else float("nan"))
    sha(p)
    return d

esa1, esa2, mqm1 = (read_score(RAW / "esa_wmt23" / f"en-de.{k}.seg.score") for k in ("ESA-1", "ESA-2", "MQM-1"))
n1 = n2 = both = with_mqm = 0
for s in esa1:
    if is_ref(s):
        continue
    for i, v in enumerate(esa1[s]):
        a, b, m = math.isfinite(v), math.isfinite(esa2[s][i]), math.isfinite(mqm1[s][i])
        n1 += a; n2 += b; both += a and b; with_mqm += (a or b) and m
st.update({"DataESATwentyThreePairs": 1,  # the release covers en-de only (file names)
           "DataESATwentyThreeItems": n1, "DataESATwentyThreeDoubleRated": both,
           "DataESATwentyThreeMatchedMQM": with_mqm,
           "DataESATwentyThreeSystems": sum(1 for s in esa1 if not is_ref(s))})

# --- WMT24 raw ESA with spans (wmt-conference/wmt24-news-systems/humeval) -------------------
n = spans = 0; pairs, users = set(), set()
for w in range(4):
    p = RAW / "wmt24_humeval" / f"w{w}.csv"; sha(p)
    for row in csv.reader(open(p, encoding="utf-8")):
        user, sysname, tgt_type, sl, tl, score, doc, errs = row[0], row[1], row[3], row[4], row[5], row[6], row[7], row[9]
        if "tutorial" in sysname or tgt_type == "BAD" or doc.endswith("#bad") or is_ref(sysname) or not finite(score):
            continue
        n += 1; pairs.add(f"{sl}-{tl}"); users.add(user)
        spans += len(json.loads(errs)) if errs not in ("", "[]") else 0
# Rows are ratings (an output can be rated more than once). Column 0 is an Appraise account,
# not a person, so no annotator count is reported.
st.update({"DataESARawTwentyFourRatings": n, "DataESARawTwentyFourPairs": len(pairs),
           "DataESARawTwentyFourSpans": spans})

# --- WMT25 ESA (wmt-conference/wmt25-general-mt/data/wmt25-genmt-humeval.jsonl) -----------
p = RAW / "wmt25_humeval" / "wmt25-genmt-humeval.jsonl"; sha(p)
items = ratings = multi = sp = 0; pairs, users = set(), set()
for line in open(p, encoding="utf-8"):
    d = json.loads(line)
    lp = d["doc_id"].split("_#_")[0]
    if d["doc_id"].endswith("#bad") or "tutorial" in d["doc_id"]:
        continue
    for sysname, anns in d["scores"].items():
        anns = [a for a in anns if finite(a.get("score"))]
        if is_ref(sysname) or not anns:
            continue
        items += 1; ratings += len(anns); multi += len(anns) >= 2; pairs.add(lp)
        for a in anns:
            users.add(a.get("annotator")); sp += len(a.get("errors") or [])
st.update({"DataESATwentyFiveItems": items, "DataESATwentyFiveRatings": ratings,
           "DataESATwentyFiveMultiRated": multi, "DataESATwentyFivePairs": len(pairs),
           "DataESATwentyFiveSpans": sp, "DataESATwentyFiveAnnotators": len(users)})
p = RAW / "wmt25_humeval" / "wmt25-genmt-humeval_control.jsonl"
if p.exists():
    sha(p)

# --- WMT25 MQM + submitted metrics (mt-metrics-eval-v2/wmt25) ------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from amanamt.mtme import read_seg
hs = MT / "wmt25" / "human-scores"
mq_items, mq_pairs = 0, set()
for f in sorted(hs.glob("*.mqm.seg.score")):
    lp = f.name.split(".")[0]; sha(f)
    k = sum(sum(1 for v in vals if math.isfinite(v)) for s, vals in read_seg(f).items() if not is_ref(s))
    if k:
        mq_items += k; mq_pairs.add(lp)
st.update({"DataMQMTwentyFiveItems": mq_items, "DataMQMTwentyFivePairs": len(mq_pairs)})
metrics = set()
for d in sorted((MT / "wmt25" / "metric-scores").glob("*")):
    for f in d.glob("*.seg.score"):
        metrics.add(f.name.split(".")[0].split("-refA")[0].split("-refB")[0].split("-src")[0])
st["DataMetricsTwentyFive"] = len(metrics)

# --- CD-ESA (HF FinnSchmidt/CD-ESA, public WMT23 + EMEA portion) ---------------------------
p = RAW / "cdesa" / "CD_ESA_wmt_emea.jsonl"; sha(p)
recs = ann = 0; pairs, doms = set(), set()
for line in open(p, encoding="utf-8"):
    r = json.loads(line)
    k = sum(1 for v in r["ESA_scores"].values() if finite(v))
    if not k:
        continue
    recs += 1; ann += k; pairs.add(r["lp"]); doms.add(r["domain"])
st.update({"DataCDESAItems": recs, "DataCDESARatings": ann, "DataCDESAPairs": len(pairs),
           "DataCDESADomains": len(doms)})

out = ROOT / "results" / "proposal_stats.json"; cur = json.loads(out.read_text())
for stale in ("DataESARawTwentyFourItems", "DataESARawTwentyFourAnnotators"):
    cur.pop(stale, None)
cur.update(st)
out.write_text(json.dumps(cur, indent=1, ensure_ascii=False, sort_keys=True))
(ROOT / "results" / "data_sources_manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
print(json.dumps(st, indent=1))
