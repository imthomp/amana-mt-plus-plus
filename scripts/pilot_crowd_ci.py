"""Bootstrap CIs for the pilot's full-label taus (WMT22 zh-en, development year).

pilot_exchange_rate.py reports the full-budget tau of crowd DA and source-based DA against the
full-MQM metric ranking from a single computation (no CI). This script keeps its exact setup
(same labels: raw `wmt` and `wmt-appraise` views; same systems; same metric filter; per-metric
finite masks; flattened segment-level Spearman) and adds a bootstrap over source segments:
  - "fixed": MQM reference vector fixed on all segments, as in the pilot;
  - "joint": the same resampled sources for the cheap label and MQM (as in rq1_cells.py).
Writes results/pilot_crowd_ci.csv and merges PilotXr{Crowd,Src}FullTau{Lo,Hi}[Joint] keys into
results/proposal_stats.json (existing keys untouched).
Usage: python pilot_crowd_ci.py <mt-metrics-eval-v2 root> [n_boot]
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from amanamt.mtme import read_seg, metric_files

ROOT = Path(__file__).resolve().parents[1]; MT = Path(sys.argv[1]) / "wmt22"; LP = "zh-en"
B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
rng = np.random.default_rng(20261130)
H = MT / "human-scores"
lab = {"MQM": read_seg(H / f"{LP}.mqm.seg.score"), "Crowd DA": read_seg(H / f"{LP}.wmt.seg.score"),
       "Source-based DA": read_seg(H / f"{LP}.wmt-appraise.seg.score")}
mets = {m: read_seg(p) for m, p in metric_files(MT / "metric-scores" / LP).items()}
systems = sorted(s for s in set.intersection(*[set(v) for v in lab.values()])
                 if not s.startswith("ref") and all(s in d for d in mets.values()))
nseg = len(lab["MQM"][systems[0]])
L = {k: np.vstack([v[s] for s in systems]) for k, v in lab.items()}
M = {m: np.vstack([d[s] for s in systems]) for m, d in mets.items()}
M = {m: v for m, v in M.items() if np.isfinite(v).mean() > 0.9}
names = sorted(M)

def vec(h, cols):
    out = []
    for m in names:
        a, b = h[:, cols].ravel(), M[m][:, cols].ravel(); ok = np.isfinite(a) & np.isfinite(b)
        out.append(spearmanr(a[ok], b[ok])[0])
    return np.array(out)

ref_full = vec(L["MQM"], np.arange(nseg))
rows, st = [], {}
for k, key in (("Crowd DA", "Crowd"), ("Source-based DA", "Src")):
    avail = np.where(np.isfinite(L[k]).any(axis=0))[0]
    point = kendalltau(vec(L[k], avail), ref_full)[0]
    fixed, joint = [], []
    for _ in range(B):
        d = rng.choice(avail, len(avail), replace=True)
        v = vec(L[k], d)
        fixed.append(kendalltau(v, ref_full)[0]); joint.append(kendalltau(v, vec(L["MQM"], d))[0])
    for mode, arr in (("fixed", fixed), ("joint", joint)):
        arr = np.array(arr)
        rows.append(dict(source=k, mode=mode, n_sources=len(avail), n_metrics=len(names),
                         n_systems=len(systems), tau=round(float(point), 4),
                         ci_lo=round(float(np.quantile(arr, .025)), 4),
                         ci_hi=round(float(np.quantile(arr, .975)), 4),
                         share_below_zero=round(float((arr < 0).mean()), 4), n_boot=B))
        print(rows[-1], flush=True)
        suf = "" if mode == "fixed" else "Joint"
        st[f"PilotXr{key}FullTauLo{suf}"] = round(rows[-1]["ci_lo"], 2)
        st[f"PilotXr{key}FullTauHi{suf}"] = round(rows[-1]["ci_hi"], 2)

with open(ROOT / "results" / "pilot_crowd_ci.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
p = ROOT / "results" / "proposal_stats.json"; cur = json.loads(p.read_text()); cur.update(st)
p.write_text(json.dumps(cur, indent=1, ensure_ascii=False, sort_keys=True)); print(st)
