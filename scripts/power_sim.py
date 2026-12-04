"""Precision of the RQ3 primary outcome, estimated on a development year only (WMT23 en-de).

RQ3's primary outcome is a paired gain in Kendall tau_b: tau_b(procedure ranking, MQM ranking)
minus tau_b(comparator ranking, MQM ranking), with a bootstrap CI over source sentences. Its noise
is estimated here with two cheap-label sources of the same protocol, the two ESA rounds (ESA-1,
ESA-2) from the ESA authors' release. Their observed gap is reported separately (it is not zero:
the rounds are not exchangeable); only the bootstrap SD of their paired gain is used. That SD, at
a given number of source sentences, is the SE the final test can expect; the minimum detectable
gain at 80% power and two-sided alpha = .05 is (1.96 + 0.84) * SE.

Only WMT23 en-de is touched (a development year). No WMT24-26 human label is read: the WMT24
en-es source count used for extrapolation comes from results/cell_coverage.csv (coverage only).

Caveats (stated with the result): MQM rater uncertainty is not resampled (the official WMT23 en-de
MQM has no per-rater files), so the SE is a lower bound; the procedure's own variability may differ
from a raw label source's; the SE at the WMT24 en-es source count is extrapolated as n^-1/2.

Usage: python power_sim.py <wmt_raw dir> <mt-metrics-eval-v2 root> [n_boot]
Merges Power* keys into results/proposal_stats.json; writes results/power_sim.csv.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from amanamt.mtme import read_seg, metric_files

ROOT = Path(__file__).resolve().parents[1]
RAW, MT = Path(sys.argv[1]), Path(sys.argv[2])
B = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
SEED = 20261130
SUBSET_M = 15   # conservative check: a smaller fixed common metric set

esa1 = read_seg(RAW / "esa_wmt23" / "en-de.ESA-1.seg.score")
esa2 = read_seg(RAW / "esa_wmt23" / "en-de.ESA-2.seg.score")
mqm = read_seg(MT / "wmt23" / "human-scores" / "en-de.mqm.seg.score")
systems = sorted(s for s in esa1 if not s.startswith("ref"))
mets = {m: read_seg(p) for m, p in metric_files(MT / "wmt23" / "metric-scores" / "en-de").items()}

# Items: (system, segment) with both ESA rounds and official MQM finite.
nseg = len(esa1[systems[0]])
ok = np.ones((len(systems), nseg), bool)
for lab in (esa1, esa2, mqm):
    ok &= np.array([np.isfinite(lab[s]) for s in systems])
segs = np.where(ok.any(0))[0]
# Fixed common metric set: finite on every kept item for every system.
keep = [m for m, d in mets.items() if all(s in d for s in systems)
        and all(np.isfinite(d[s][ok[i]]).all() for i, s in enumerate(systems))]
Mtx = {m: np.array([mets[m][s] for s in systems]) for m in keep}
L = {k: np.array([lab[s] for s in systems]) for k, lab in (("e1", esa1), ("e2", esa2), ("mqm", mqm))}

def corr_vec(seg_idx, label):
    """Flattened segment-level Spearman of every kept metric with `label` over the sampled sources."""
    sub = ok[:, seg_idx]
    y = rankdata(L[label][:, seg_idx][sub])
    X = np.stack([rankdata(Mtx[m][:, seg_idx][sub]) for m in keep], 1)
    yc = y - y.mean(); Xc = X - X.mean(0)
    return (Xc * yc[:, None]).sum(0) / np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum())

def gain(seg_idx):
    r_m, r_1, r_2 = (corr_vec(seg_idx, k) for k in ("mqm", "e1", "e2"))
    return kendalltau(r_1, r_m).statistic - kendalltau(r_2, r_m).statistic

rng = np.random.default_rng(SEED)
GRID = [50, 100, int(len(segs))]
all_keep = list(keep)
subset = sorted(rng.choice(all_keep, SUBSET_M, replace=False).tolist())
rows = []
for mset, names in (("all", all_keep), ("subset15", subset)):
    keep = names
    for n in GRID:
        g = np.array([gain(rng.choice(segs, n, replace=True)) for _ in range(B)])
        rows.append(dict(metric_set=mset, n_metrics=len(names), n_sources=n,
                         mean_gain=float(g.mean()), se=float(g.std(ddof=1))))
        print(rows[-1], flush=True)
keep = all_keep
full_gain = float(gain(segs))

# Extrapolate to the WMT24 en-es source count (coverage file, not outcomes): fit se = c / sqrt(n).
def fit(mset):
    rr = [r for r in rows if r["metric_set"] == mset]
    return float(np.mean([r["se"] * math.sqrt(r["n_sources"]) for r in rr])), rr[-1]["se"]
c, se_full = fit("all"); c15, se_full15 = fit("subset15")
cov = [r for r in csv.DictReader(open(ROOT / "results" / "cell_coverage.csv"))
       if r["testset"] == "wmt24" and r["lp"] == "en-es" and r["protocol"] == "mqm"]
n_enes = int(cov[0]["n_source_segments"])
Z = 1.959964 + 0.841621
st = {"PowerNSourcesDev": int(len(segs)), "PowerNSystemsDev": len(systems), "PowerNMetricsDev": len(keep),
      "PowerNBoot": B, "PowerSEDev": round(se_full, 3), "PowerMDEDev": round(Z * se_full, 3),
      "PowerNSourcesEnEs": n_enes, "PowerSEEnEs": round(c / math.sqrt(n_enes), 3),
      "PowerMDEEnEs": round(Z * c / math.sqrt(n_enes), 3),
      "PowerNMetricsSubset": SUBSET_M, "PowerMDEDevSubset": round(Z * se_full15, 3),
      "PowerMDEEnEsSubset": round(Z * c15 / math.sqrt(n_enes), 3),
      "PowerObservedGapESARoundsDev": round(full_gain, 3)}
with open(ROOT / "results" / "power_sim.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
p = ROOT / "results" / "proposal_stats.json"; cur = json.loads(p.read_text()); cur.update(st)
p.write_text(json.dumps(cur, indent=1, ensure_ascii=False, sort_keys=True))
print(json.dumps(st, indent=1))
