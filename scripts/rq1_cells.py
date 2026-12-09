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

Writes results/rq1_cells_dev.csv (Layer A, spearman_flat) or results/rq1_cells_dev_<layer>_<stat>.csv. No paper
macros: these are development-year diagnostics until the rules are frozen.
--layer A: each year's submitted metric scores (mtme metric-scores/); B: our fixed set (amanamt.layerb, ranked
metrics with complete stage-2 scores). --stat acc_untied (RQ1 cross-protocol primary, pre-freeze correction 2026-12-08), acc_eq (WMT-comparable,
with tie calibration) or spearman_flat (secondary); amanamt.pairwise.
Usage: python rq1_cells.py <wmt_raw dir> <mt-metrics-eval-v2 root> [n_boot] [--layer A|B] [--stat ...] [--bench DIR]
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.mtme import metric_files, read_human, read_seg  # noqa: E402
from amanamt.pairwise import ItemPairs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("raw"); ap.add_argument("mtme"); ap.add_argument("n_boot", nargs="?", type=int, default=1000)
ap.add_argument("--layer", choices=["A", "B"], default="A")
ap.add_argument("--stat", choices=["spearman_flat", "acc_eq", "acc_untied"], default="spearman_flat")
ap.add_argument("--bench", default=str(Path.home() / "nobackup/archive/amanamt_bench"))
ap.add_argument("--metric-set", choices=["all", "family", "out_of_sample"], default="all",
                help="Layer B only (rules §6a): one per family, or out-of-sample metrics (amanamt.overlap status 'no')")
args = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]
RAW, MT, B = Path(args.raw), Path(args.mtme), args.n_boot
SEED, STAT, LAYER = 20261130, args.stat, args.layer
LB = None
if LAYER == "B":
    from amanamt.layerb import LayerB
    from mtscore.registry import METRICS
    LB = LayerB(args.bench, "stage2_wmt19-25")
    LB_METRICS = sorted(m for m, x in METRICS.items() if x.ranked and x.backend != "judge"
                        and (Path(args.bench) / "modern_scores/stage2_wmt19-25" / m).is_dir())
DEV = ["wmt20", "wmt21.news", "wmt21.tedtalks", "wmt22", "wmt23"]
assert not any(t.startswith(("wmt24", "wmt25", "wmt26")) for t in DEV)

cov = list(csv.DictReader(open(ROOT / "results" / "cell_coverage.csv")))
cells = {}
for r in cov:
    if r["testset"] in DEV and r["primary"] == "True":
        cells.setdefault((r["testset"], r["lp"]), {})[r["protocol"]] = r

def label_sets(ts, lp, protos):
    out = {p: read_human(MT, ts, lp, p) for p in protos}
    if (ts, lp) == ("wmt23", "en-de"):  # ESA authors' release, same outputs and segments
        for k in ("ESA-1", "ESA-2"):
            out[f"esa-authors-{k[-1]}"] = read_seg(RAW / "esa_wmt23" / f"en-de.{k}.seg.score")
    return out

def scores(lab, X, seg_idx, ok):
    """Metric score vector for the sampled segments seg_idx (with repeats): STAT per metric over items in ok."""
    if STAT in ("acc_eq", "acc_untied"):   # pairs are enumerated once per (label source, metric) in a cell; draws only reweight
        counts = np.bincount(seg_idx, minlength=ok.shape[1])
        if (id(lab), id(ok)) not in _PAIRS:
            gold = np.where(ok, lab, np.nan)
            _PAIRS[id(lab), id(ok)] = [ItemPairs(gold, np.where(ok, x, np.nan)) for x in X]
        if STAT == "acc_untied":
            return np.array([ip.acc_untied(counts) for ip in _PAIRS[id(lab), id(ok)]])
        return np.array([ip.acc(counts)[0] for ip in _PAIRS[id(lab), id(ok)]])
    sub = ok[:, seg_idx]
    y = rankdata(lab[:, seg_idx][sub])
    Xs = rankdata(X[:, :, seg_idx][:, sub], axis=1)  # metrics x items
    yc = y - y.mean(); Xc = Xs - Xs.mean(1, keepdims=True)
    return (Xc @ yc) / np.sqrt((Xc ** 2).sum(1) * (yc ** 2).sum())

_PAIRS = {}   # cleared for every (cell, protocol), so array ids cannot go stale
rng = np.random.default_rng(SEED)
rows = []
OUTCSV = ROOT / "results" / ("rq1_cells_dev.csv" if (LAYER, STAT) == ("A", "spearman_flat")
                              else f"rq1_cells_dev_{LAYER}_{STAT}{'' if args.metric_set == 'all' else '_' + args.metric_set}.csv")
assert args.metric_set == "all" or LAYER == "B", "--metric-set applies to Layer B only"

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
    if LAYER == "A":
        mets = {m: read_seg(p) for m, p in metric_files(MT / ts / "metric-scores" / lp).items()}
        systems = sorted(s for s in L[mq] if not s.startswith("ref") and all(s in L[o] for o in others)
                         and all(s in d for d in mets.values()))
    else:
        have = set(LB.outputs.system[(LB.outputs.testset == ts) & (LB.outputs.lp == lp)])
        systems = sorted(s for s in L[mq] if not s.startswith("ref") and all(s in L[o] for o in others) and s in have)
        n_seg = len(next(iter(L[mq].values())))
        ms = LB_METRICS
        if args.metric_set == "family":
            from amanamt.layerb import ONE_PER_FAMILY
            ms = [m for m in ms if m in ONE_PER_FAMILY.values()]
        elif args.metric_set == "out_of_sample":
            from amanamt.overlap import status
            ms = [m for m in ms if status(m, 2000 + int(ts[3:5]), lp) == "no"]
        mets = {m: dict(zip(systems, LB.matrix(m, ts, lp, systems, n_seg), strict=True)) for m in ms}
    if len(systems) < 2:
        continue
    lab = {k: np.array([L[k][s] for s in systems]) for k in [mq] + others}
    mq_ok = np.isfinite(lab[mq])
    any_lab = mq_ok & np.any([np.isfinite(lab[o]) for o in others], axis=0)
    keep = sorted(m for m, d in mets.items()
                  if all(np.isfinite(d[s][any_lab[i]]).all() for i, s in enumerate(systems)))
    X = np.stack([np.array([mets[m][s] for s in systems]) for m in keep])  # metrics x sys x seg
    for o in others:
        _PAIRS.clear()
        ok = mq_ok & np.isfinite(lab[o])
        segs = np.where(ok.any(0))[0]
        if len(keep) < 3 or len(segs) < 10:
            rows.append(dict(testset=ts, lp=lp, protocol=o, mqm=mq, layer=LAYER, stat=STAT, n_systems=len(systems),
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
        rows.append(dict(testset=ts, lp=lp, protocol=o, mqm=mq, layer=LAYER, stat=STAT, n_systems=len(systems),
                         n_source_segments=len(segs), n_items=int(ok.sum()), n_metrics=len(keep),
                         tau_b=round(float(point), 4), ci_lo=round(float(np.nanquantile(bs, .025)), 4),
                         ci_hi=round(float(np.nanquantile(bs, .975)), 4), n_boot=B,
                         note=f"{time.time() - t0:.0f}s"))
        print(rows[-1], flush=True)
        flush_rows()

flush_rows()
print("cells:", len(rows))
