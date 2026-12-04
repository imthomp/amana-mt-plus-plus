"""RQ1 cell computation on DEVELOPMENT years only (WMT20-23): for every cheap-label protocol that
shares a test set and language pair with MQM, the Kendall tau_b between the protocol's metric
ranking and the MQM metric ranking, on matched items, with a bootstrap CI over source segments.

Hold-back: WMT24, WMT25 and WMT26 human labels are never read (asserted below).

Per (test set, pair):
  - systems: in every label file compared and every metric file; human references excluded.
  - fixed common metric set: metrics finite on every item labelled by MQM and by every protocol
    compared in this pair (one set per pair, shared by all its protocols).
  - per protocol: items = (system, segment) with both the protocol's label and MQM finite.
    Each metric's score under a label source is the segment-level correlation STAT over those
    items; the metric ranking is the vector of these scores. tau_b(protocol vector, MQM vector).
  - bootstrap: resample source segments with replacement (same draw for both label sources),
    recompute both vectors and tau_b; percentile 95% CI.
STAT is "spearman_flat" (flattened over systems x segments, as in the pilot and power_sim.py).
The frozen rules do not yet name this statistic; it is a decision to fix before the freeze.

Sources: mt-metrics-eval v2 (primary rows of results/cell_coverage.csv) and the ESA authors'
WMT23 en-de release (two ESA rounds on the official MQM outputs).

Writes results/rq1_cells_dev.csv. No paper macros: these are development-year diagnostics until
the rules are frozen.
Usage: python rq1_cells.py <wmt_raw dir> <mt-metrics-eval-v2 root> [n_boot]
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from amanamt.mtme import read_seg, metric_files

ROOT = Path(__file__).resolve().parents[1]
RAW, MT = Path(sys.argv[1]), Path(sys.argv[2])
B = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
SEED, STAT = 20261130, "spearman_flat"
DEV = ["wmt20", "wmt21.news", "wmt21.tedtalks", "wmt22", "wmt23"]
assert not any(t.startswith(("wmt24", "wmt25", "wmt26")) for t in DEV)

cov = list(csv.DictReader(open(ROOT / "results" / "cell_coverage.csv")))
cells = {}
for r in cov:
    if r["testset"] in DEV and r["primary"] == "True":
        cells.setdefault((r["testset"], r["lp"]), {})[r["protocol"]] = r

def label_sets(ts, lp, protos):
    H = MT / ts / "human-scores"
    out = {p: read_seg(H / f"{lp}.{p}.seg.score") for p in protos}
    if (ts, lp) == ("wmt23", "en-de"):  # ESA authors' release, same outputs and segments
        for k in ("ESA-1", "ESA-2"):
            out[f"esa-authors-{k[-1]}"] = read_seg(RAW / "esa_wmt23" / f"en-de.{k}.seg.score")
    return out

def scores(lab, X, seg_idx, ok):
    """Metric score vector: Spearman over items in ok restricted to sampled segments seg_idx."""
    sub = ok[:, seg_idx]
    y = rankdata(lab[:, seg_idx][sub])
    Xs = rankdata(X[:, :, seg_idx][:, sub], axis=1)  # metrics x items
    yc = y - y.mean(); Xc = Xs - Xs.mean(1, keepdims=True)
    return (Xc @ yc) / np.sqrt((Xc ** 2).sum(1) * (yc ** 2).sum())

rng = np.random.default_rng(SEED)
rows = []
OUTCSV = ROOT / "results" / "rq1_cells_dev.csv"

def flush_rows():
    """Rewrite the CSV after every cell, so a timed-out job keeps the finished cells."""
    with open(OUTCSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for (ts, lp), protos in sorted(cells.items()):
    if not any(p.startswith("mqm") for p in protos):
        continue
    mq = "mqm" if "mqm" in protos else sorted(p for p in protos if p.startswith("mqm"))[0]
    others = [p for p in protos if p != mq]
    L = label_sets(ts, lp, list(protos))
    others += [k for k in L if k.startswith("esa-authors")]
    if not others:
        continue
    mets = {m: read_seg(p) for m, p in metric_files(MT / ts / "metric-scores" / lp).items()}
    systems = sorted(s for s in L[mq] if not s.startswith("ref") and all(s in L[o] for o in others)
                     and all(s in d for d in mets.values()))
    if len(systems) < 2:
        continue
    lab = {k: np.array([L[k][s] for s in systems]) for k in [mq] + others}
    mq_ok = np.isfinite(lab[mq])
    any_lab = mq_ok & np.any([np.isfinite(lab[o]) for o in others], axis=0)
    keep = sorted(m for m, d in mets.items()
                  if all(np.isfinite(d[s][any_lab[i]]).all() for i, s in enumerate(systems)))
    X = np.stack([np.array([mets[m][s] for s in systems]) for m in keep])  # metrics x sys x seg
    for o in others:
        ok = mq_ok & np.isfinite(lab[o])
        segs = np.where(ok.any(0))[0]
        if len(keep) < 3 or len(segs) < 10:
            rows.append(dict(testset=ts, lp=lp, protocol=o, mqm=mq, stat=STAT, n_systems=len(systems),
                             n_source_segments=len(segs), n_items=int(ok.sum()), n_metrics=len(keep),
                             tau_b=None, ci_lo=None, ci_hi=None, n_boot=0, note="too small"))
            continue
        t0 = time.time()
        point = kendalltau(scores(lab[o], X, segs, ok), scores(lab[mq], X, segs, ok)).statistic
        bs = []
        for _ in range(B):
            draw = rng.choice(segs, len(segs), replace=True)
            bs.append(kendalltau(scores(lab[o], X, draw, ok), scores(lab[mq], X, draw, ok)).statistic)
        bs = np.array(bs)
        rows.append(dict(testset=ts, lp=lp, protocol=o, mqm=mq, stat=STAT, n_systems=len(systems),
                         n_source_segments=len(segs), n_items=int(ok.sum()), n_metrics=len(keep),
                         tau_b=round(float(point), 4), ci_lo=round(float(np.nanquantile(bs, .025)), 4),
                         ci_hi=round(float(np.nanquantile(bs, .975)), 4), n_boot=B,
                         note=f"{time.time() - t0:.0f}s"))
        print(rows[-1], flush=True)
        flush_rows()

flush_rows()
print("cells:", len(rows))
