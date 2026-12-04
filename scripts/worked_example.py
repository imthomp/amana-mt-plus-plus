"""Select the proposal's worked-example segment (WMT22 zh-en) and write its values
into results/proposal_stats.json (read-merge-write).  Selection rule, fixed here:
  - MT system outputs only (no refA/refB, no *_bestmbr reranking baselines);
  - MQM, crowd DA (wmt) and source-based DA (wmt-appraise) all present;
  - merged MQM has exactly one error and it is Major;
  - MT output 60-200 characters;
  - maximise (crowd-DA percentile - MQM percentile): crowd says good, expert says bad.
Percentiles are computed within zh-en over all outputs that have that score.
Usage: python worked_example.py <mt-metrics-eval-v2 root>
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
M = Path(sys.argv[1]) / "wmt22"
LP = "zh-en"

def seg_scores(path):
    d = {}
    for line in open(path):
        s, v = line.rstrip("\n").split("\t")
        d.setdefault(s, []).append(None if v == "None" else float(v))
    return d

def pct(d):
    vals = np.array([v for vs in d.values() for v in vs if v is not None])
    def f(v):
        return 100.0 * (np.sum(vals < v) + 0.5 * np.sum(vals == v)) / len(vals)
    return f

H = M / "human-scores"
lab = {"MQM": seg_scores(H / f"{LP}.mqm.seg.score"),
       "CrowdDA": seg_scores(H / f"{LP}.wmt.seg.score"),
       "SrcDA": seg_scores(H / f"{LP}.wmt-appraise.seg.score")}
met = {"COMET": seg_scores(M / "metric-scores" / LP / "COMET-22-refA.seg.score"),
       "Kiwi": seg_scores(M / "metric-scores" / LP / "COMETKiwi-src.seg.score"),
       "chrF": seg_scores(M / "metric-scores" / LP / "chrF-refA.seg.score")}
P = {k: pct(v) for k, v in {**lab, **met}.items()}

ratings = {}
for line in open(H / f"{LP}.mqm.merged.seg.rating"):
    s, j, *_ = line.rstrip("\n").split("\t")
    ratings.setdefault(s, []).append(None if j == "None" else json.loads(j))
src = open(M / "sources" / f"{LP}.txt").read().split("\n")
ref = open(M / "references" / f"{LP}.refA.txt").read().split("\n")

best = None
for s in lab["MQM"]:
    if s.startswith("ref") or "bestmbr" in s or any(s not in lab[k] for k in lab):
        continue
    out = open(M / "system-outputs" / LP / f"{s}.txt").read().split("\n")
    assert len(ratings[s]) == len(lab["MQM"][s]) == len(lab["CrowdDA"][s])
    for i in range(len(lab["MQM"][s])):
        if any(lab[k][s][i] is None for k in lab) or ratings[s][i] is None:
            continue
        errs = ratings[s][i]["errors"]
        if len(errs) != 1 or errs[0]["severity"].lower() != "major":
            continue
        if not 60 <= len(out[i]) <= 200:
            continue
        gap = P["CrowdDA"](lab["CrowdDA"][s][i]) - P["MQM"](lab["MQM"][s][i])
        if best is None or gap > best[0]:
            best = (gap, s, i, out[i], errs[0])

gap, s, i, mt, e = best
st = {
    "WorkedExSystem": s, "WorkedExSegIndex": i + 1,
    "WorkedExSource": src[i], "WorkedExRef": ref[i],
    "WorkedExMTPre": mt[:e["start"]], "WorkedExMTSpan": mt[e["start"]:e["end"]],
    "WorkedExMTPost": mt[e["end"]:],
    "WorkedExErrCategory": e["category"], "WorkedExErrSeverity": e["severity"].capitalize(),
}
for k, d in {**lab, **met}.items():
    v = d[s][i]
    st[f"WorkedEx{k}Raw"] = round(v, 3) if abs(v) < 10 else round(v, 1)
    st[f"WorkedEx{k}Pct"] = int(round(P[k](v)))

out_p = ROOT / "results" / "proposal_stats.json"
cur = json.loads(out_p.read_text()) if out_p.exists() else {}
cur.update(st)
out_p.write_text(json.dumps(cur, indent=1, ensure_ascii=False, sort_keys=True))
print(json.dumps(st, indent=1, ensure_ascii=False))
