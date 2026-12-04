"""Split-half reliability of each DA campaign's metric ranking (the tau* logic without MQM), and
cross-campaign agreement where two campaigns judged the same pair. First target: WMT19 (per-
annotator DA from da_wmt.py; metric scores from mt-metrics-eval). Benchmark year, not held back.

Per (lp, campaign, pool) cell:
  - segment label = mean over SYSTEM + REPEAT judgments per (system, line) (WMT convention);
    human references ("HUMAN", "ref*") excluded from systems.
  - fixed common metric set: metrics finite on every item labelled in the cell.
  - metric score = flattened segment-level Spearman (STAT, as in rq1_cells.py) over the items a
    label source covers.
  - split-half: annotators randomly split into two halves (an annotator's REPEAT rows stay with
    them); each half labels the items its annotators judged; tau_b between the two halves' metric
    vectors. NSPLIT random splits -> mean and 2.5/97.5% quantiles. Halves are half-size panels, so
    this is a lower bound on full-panel reliability (as for MQM tau*).
Cross-campaign (same lp, different campaigns): tau_b between full-data metric vectors on items
both labelled, common metric set of the pair; bootstrap over source segments (B_CROSS).
Writes results/split_half_wmt19.csv and results/cross_campaign_wmt19.csv.
Usage: python -I split_half.py <da_judgments.csv.gz> <mt-metrics-eval-v2 root> [nsplit] [b_cross]
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.mtme import metric_files, read_seg
from amanamt.wmtda import load_da

ROOT = Path(__file__).resolve().parents[1]
DA, MT = Path(sys.argv[1]), Path(sys.argv[2]) / "wmt19"
NSPLIT = int(sys.argv[3]) if len(sys.argv) > 3 else 200
B_CROSS = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
SEED, STAT = 20261202, "spearman_flat"
rng = np.random.default_rng(SEED)

def is_ref(s):
    return s == "HUMAN" or s.lower().startswith("ref")

def to_arrays(rows, systems, nseg):
    """Rows -> (annotator index, flat cell index, score) arrays, dropping unknown systems/lines."""
    si = {s: i for i, s in enumerate(systems)}; ai = {}
    a_, c_, v_ = [], [], []
    for a, s, ln, v in rows:
        if s in si and 0 < ln <= nseg:
            a_.append(ai.setdefault(a, len(ai))); c_.append(si[s] * nseg + ln - 1); v_.append(v)
    return np.array(a_), np.array(c_), np.array(v_), len(ai)

def label_matrix(arr, shape, keep=None):
    """Mean score per (system, line); keep = boolean mask over annotators (None = all)."""
    a, c, v, _ = arr
    sel = np.ones(len(a), bool) if keep is None else keep[a]
    n = shape[0] * shape[1]
    tot = np.bincount(c[sel], v[sel], minlength=n); cnt = np.bincount(c[sel], minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (tot / np.where(cnt > 0, cnt, np.nan)).reshape(shape)

def metric_vec(lab, X, mask):
    y = rankdata(lab[mask]); Xs = rankdata(X[:, mask], axis=1)
    yc = y - y.mean(); Xc = Xs - Xs.mean(1, keepdims=True)
    return (Xc @ yc) / np.sqrt((Xc ** 2).sum(1) * (yc ** 2).sum())

cells = load_da(DA, 2019, MT)
rows_out, full = [], {}
for (lp, camp, pool), rows in sorted(cells.items()):
    mdir = MT / "metric-scores" / lp
    if not mdir.exists():
        continue
    mets = {m: read_seg(p) for m, p in metric_files(mdir).items()}
    systems = sorted({s for _, s, _, _ in rows if not is_ref(s)} & set.intersection(*[set(d) for d in mets.values()]))
    if len(systems) < 2:
        continue
    nseg = len(next(iter(mets.values()))[systems[0]])
    arr = to_arrays(rows, systems, nseg); shape = (len(systems), nseg)
    L = label_matrix(arr, shape)
    lab_ok = np.isfinite(L)
    keep = sorted(m for m, d in mets.items()
                  if all(np.isfinite(np.asarray(d[s])[lab_ok[i]]).all() for i, s in enumerate(systems)))
    X = np.stack([np.array([mets[m][s] for s in systems]) for m in keep])
    full[(lp, camp, pool)] = (systems, keep, L, X)
    nann = arr[3]
    taus = []
    for _ in range(NSPLIT):
        inA = np.zeros(nann, bool); inA[rng.permutation(nann)[: nann // 2]] = True
        vecs = []
        for half in (inA, ~inA):
            H = label_matrix(arr, shape, half)
            vecs.append(metric_vec(H, X, np.isfinite(H)))
        taus.append(kendalltau(vecs[0], vecs[1]).statistic)
    taus = np.array(taus)
    rows_out.append(dict(year=2019, lp=lp, campaign=camp, pool=pool, stat=STAT, n_annotators=nann,
                         n_systems=len(systems), n_items=int(lab_ok.sum()), n_metrics=len(keep),
                         split_half_tau_mean=round(float(np.nanmean(taus)), 4),
                         lo=round(float(np.nanquantile(taus, .025)), 4), hi=round(float(np.nanquantile(taus, .975)), 4),
                         n_splits=NSPLIT))
    print(rows_out[-1], flush=True)

with open(ROOT / "results" / "split_half_wmt19.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0])); w.writeheader(); w.writerows(rows_out)

# cross-campaign agreement on shared items
cross = []
keys = sorted(full)
for i, k1 in enumerate(keys):
    for k2 in keys[i + 1:]:
        if k1[0] != k2[0]:
            continue
        s1, m1, L1, X1 = full[k1]; s2, m2, L2, X2 = full[k2]
        systems = sorted(set(s1) & set(s2)); mets = sorted(set(m1) & set(m2))
        if len(systems) < 2 or len(mets) < 3:
            continue
        A = L1[[s1.index(s) for s in systems]]; B = L2[[s2.index(s) for s in systems]]
        X = X1[[m1.index(m) for m in mets]][:, [s1.index(s) for s in systems]]
        ok = np.isfinite(A) & np.isfinite(B); segs = np.where(ok.any(0))[0]
        if len(segs) < 10:
            continue
        point = kendalltau(metric_vec(A, X, ok), metric_vec(B, X, ok)).statistic
        bs = []
        for _ in range(B_CROSS):
            d = rng.choice(segs, len(segs), replace=True)
            okd = ok[:, d]
            bs.append(kendalltau(metric_vec(A[:, d], X[:, :, d], okd), metric_vec(B[:, d], X[:, :, d], okd)).statistic)
        cross.append(dict(year=2019, lp=k1[0], a=f"{k1[1]}/{k1[2]}", b=f"{k2[1]}/{k2[2]}", stat=STAT,
                          n_systems=len(systems), n_source_segments=len(segs), n_items=int(ok.sum()),
                          n_metrics=len(mets), tau_b=round(float(point), 4),
                          ci_lo=round(float(np.nanquantile(bs, .025)), 4), ci_hi=round(float(np.nanquantile(bs, .975)), 4),
                          n_boot=B_CROSS))
        print(cross[-1], flush=True)
if cross:
    with open(ROOT / "results" / "cross_campaign_wmt19.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cross[0])); w.writeheader(); w.writerows(cross)
