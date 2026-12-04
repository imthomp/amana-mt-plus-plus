"""Split-half MQM rank agreement (tau*) on the DEVELOPMENT years WMT20-23 only.
WMT24 is never read (it is the untouched final test).
For each MQM test set: split raters into two random halves; each half scores the items
its raters annotated (mean over its raters); compute each metric's flattened segment-level
Spearman rho against each half; tau* = Kendall tau between the two metric-score vectors.
Repeated over random splits. Writes keys into results/proposal_stats.json and a CSV.
Usage: python pilot_tau_star.py <mt-metrics-eval-v2 root>
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from amanamt.mtme import read_seg, rater_scores, metric_files

ROOT = Path(__file__).resolve().parents[1]; MT = Path(sys.argv[1])
SETS = [("wmt20", "en-de"), ("wmt20", "zh-en"), ("wmt21.news", "en-de"), ("wmt21.news", "zh-en"),
        ("wmt22", "en-de"), ("wmt22", "en-ru"), ("wmt22", "zh-en"),
        ("wmt23", "en-de"), ("wmt23", "zh-en")]
NSPLIT = 200; rng = np.random.default_rng(20261118)

def flat(d, systems):
    return np.concatenate([d[s] for s in systems])

rows = []
for ts, lp in SETS:
    H = MT / ts / "human-scores"; R = rater_scores(H, lp)
    if len(R) < 2: print("skip", ts, lp, "raters", len(R)); continue
    mets = {m: read_seg(p) for m, p in metric_files(MT / ts / "metric-scores" / lp).items()}
    systems = sorted(set.intersection(*[set(v) for v in R.values()]))
    systems = [s for s in systems if not s.startswith("ref") and all(s in d for d in mets.values())]
    M = {m: flat(d, systems) for m, d in mets.items()}
    M = {m: v for m, v in M.items() if np.isfinite(v).mean() > 0.9}
    Rf = {r: flat(d, systems) for r, d in R.items()}
    raters = sorted(Rf); taus = []
    for _ in range(NSPLIT):
        perm = rng.permutation(raters); A, B = perm[:len(raters)//2], perm[len(raters)//2:]
        vecs = []
        for half in (A, B):
            with np.errstate(all="ignore"):
                h = np.nanmean(np.vstack([Rf[r] for r in half]), axis=0)
            vec = []
            for m in sorted(M):
                ok = np.isfinite(h) & np.isfinite(M[m])
                vec.append(spearmanr(h[ok], M[m][ok])[0])
            vecs.append(vec)
        taus.append(kendalltau(vecs[0], vecs[1])[0])
    taus = np.array(taus)
    rows.append(dict(testset=ts, lp=lp, n_raters=len(raters), n_metrics=len(M), n_systems=len(systems),
                     tau_mean=float(taus.mean()), tau_lo=float(np.quantile(taus, .025)), tau_hi=float(np.quantile(taus, .975))))
    print(rows[-1], flush=True)

import csv

with open(ROOT / "results" / "pilot_tau_star.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
st = {"PilotTauStarNSets": len(rows),
      "PilotTauStarMin": round(min(r["tau_mean"] for r in rows), 2),
      "PilotTauStarMax": round(max(r["tau_mean"] for r in rows), 2),
      "PilotTauStarMedian": round(float(np.median([r["tau_mean"] for r in rows])), 2),
      "PilotTauStarNSplits": NSPLIT}
for r in rows:
    if (r["testset"], r["lp"]) == ("wmt22", "zh-en"):
        st["PilotTauStarZhTwentyTwo"] = round(r["tau_mean"], 2)
p = ROOT / "results" / "proposal_stats.json"; cur = json.loads(p.read_text()); cur.update(st)
p.write_text(json.dumps(cur, indent=1, ensure_ascii=False, sort_keys=True)); print(st)
