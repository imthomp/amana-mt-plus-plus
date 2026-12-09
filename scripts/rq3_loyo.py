"""RQ3 leave-one-year-out on the development years (WMT20-23): tune the procedure's thresholds on three years, apply
them to the fourth, and compare with stratification alone and pooled labels (rules §3, §7, §10.0). End-to-end dry
run of the code that will run once on WMT24 after the freeze. DRAFT design: notes/rq3_procedure_design.md.

Pairs: development (test set, pair) with MQM and at least one cheap slice (primary protocols in
results/cell_coverage.csv other than MQM variants; the ESA authors' two rounds for WMT23 en-de). Systems: non-human,
with Layer B outputs, labelled by MQM and every slice. Items: MQM-labelled. Metric set: Layer B ranked non-judge
metrics finite on every item (--metric-set out_of_sample keeps only status "no", rules §6). D2 metrics: BLEU, chrF,
TER (Layer B, unranked).
Tuning: grid over Theta (procedure.py); objective = mean tau_b(procedure, MQM) over the training years' pairs; ties
-> the least intervention (grid order: no diagnostics first). Held-out year: point taus, and a bootstrap over
source segments (same draw for every method, diagnostics recomputed per draw) of the gains procedure - strat and
procedure - pooled, per pair and averaged over the year's pairs.
Writes results/rq3_loyo_dev{_oos}.csv (per held-out pair) and results/rq3_loyo_dev_slices{_oos}.csv (diagnostics).
Usage: python -I scripts/rq3_loyo.py <wmt_raw dir> <mt-metrics-eval-v2 root> [--n-boot 500] [--metric-set all|out_of_sample]
"""
import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.holdback import check  # noqa: E402
from amanamt.mtme import read_human, read_seg  # noqa: E402
from amanamt.procedure import PairData, Theta, _Cache, d1, d2, taus  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEV = ("wmt20", "wmt21.news", "wmt21.tedtalks", "wmt22", "wmt23")
D2_SET = ("BLEU", "chrF", "TER")
GRID = [Theta()] + [Theta(t1=a, t2=b, mode=m) for a, b, m in itertools.product(
    (None, 0.5, 0.6, 0.7, 0.8), (None, 0.0, 0.05, 0.10, 0.15), ("drop", "down")) if (a, b) != (None, None)]
SEED = 20261209


def load_pairs(raw, mt, bench, metric_set):
    from mtscore.registry import METRICS

    from amanamt.layerb import LayerB
    from amanamt.overlap import status
    lb = LayerB(bench, "stage2_wmt19-25")
    ranked = sorted(m for m, x in METRICS.items() if x.ranked and x.backend != "judge"
                    and (Path(bench) / "modern_scores/stage2_wmt19-25" / m).is_dir())
    texts = pd.read_parquet(Path(bench) / "text_stage2/texts.parquet", columns=["key", "hyp", "ref"]).set_index("key")
    cov = [r for r in csv.DictReader(open(ROOT / "results/cell_coverage.csv"))
           if r["testset"] in DEV and r["primary"] == "True"]
    by = {}
    for r in cov:
        by.setdefault((r["testset"], r["lp"]), []).append(r["protocol"])
    pairs = []
    for (ts, lp), protos in sorted(by.items()):
        if "mqm" not in protos:
            continue
        check(ts)
        cheap = [p for p in protos if not p.startswith("mqm")]
        L = {p: read_human(mt, ts, lp, p) for p in ["mqm"] + cheap}
        if (ts, lp) == ("wmt23", "en-de"):
            for k in ("1", "2"):
                L[f"esa-authors-{k}"] = read_seg(Path(raw) / "esa_wmt23" / f"en-de.ESA-{k}.seg.score")
        sl = [p for p in L if p != "mqm"]
        if not sl:
            continue
        o = lb.outputs[(lb.outputs.testset == ts) & (lb.outputs.lp == lp)]
        have = set(o.system)
        systems = sorted(s for s in L["mqm"] if not s.startswith("ref") and s != "HUMAN" and s in have
                         and all(s in L[p] for p in sl))
        if len(systems) < 2:
            continue
        n = len(L["mqm"][systems[0]])
        M = np.array([L["mqm"][s][:n] for s in systems]); ok = np.isfinite(M)
        lab = {p: np.where(ok, np.array([L[p][s][:n] for s in systems]), np.nan) for p in sl}
        year = 2000 + int(ts[3:5])
        X = {m: lb.matrix(m, ts, lp, systems, n) for m in ranked + list(D2_SET)}
        mset = [m for m in ranked if np.isfinite(X[m][ok]).all()
                and (metric_set == "all" or status(m, year, lp) == "no")]
        if len(mset) < 3 or not all(np.isfinite(X[m][ok]).all() for m in D2_SET):
            continue
        oo = o[o.system.isin(systems)]
        same = np.zeros(M.shape, bool)
        t = texts.loc[oo.key]
        hit = (t.hyp.str.strip() == t.ref.str.strip()).to_numpy()
        same[[systems.index(s) for s in oo.system], oo.line.to_numpy()] = hit
        pairs.append(PairData(ts, lp, year, systems, lab, np.where(ok, M, np.nan),
                              {m: np.where(ok, X[m], np.nan) for m in mset},
                              {m: np.where(ok, X[m], np.nan) for m in D2_SET}, same & ok))
        print(ts, lp, "slices", sl, "systems", len(systems), "metrics", len(mset), flush=True)
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw"); ap.add_argument("mtme"); ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--metric-set", choices=["all", "out_of_sample"], default="all")
    ap.add_argument("--bench", default=str(Path.home() / "nobackup/archive/amanamt_bench"))
    a = ap.parse_args()
    pairs = load_pairs(a.raw, a.mtme, a.bench, a.metric_set)
    caches = {id(p): _Cache() for p in pairs}
    point = {(id(p), th): taus(p, th, sorted(p.X), cache=caches[id(p)])[0]["procedure"] for p in pairs for th in GRID}
    rng = np.random.default_rng(SEED)
    rows, srows = [], []
    years = sorted({p.year for p in pairs})
    for y in years:
        train = [p for p in pairs if p.year != y]
        obj = [np.mean([point[(id(p), th)] for p in train]) for th in GRID]
        best = GRID[int(np.argmax(np.round(obj, 9)))]   # first maximiser = least intervention
        test = [p for p in pairs if p.year == y]
        gains = {"strat": [], "pool": []}
        for p in test:
            ms = sorted(p.X)
            t, wts, diag = taus(p, best, ms, cache=caches[id(p)])
            segs = np.flatnonzero(np.isfinite(p.mqm).sum(0) >= 2)
            bs = []
            for _ in range(a.n_boot):
                w = np.bincount(rng.choice(segs, len(segs)), minlength=p.mqm.shape[1]).astype(float)
                tb, _, _ = taus(p, best, ms, w=w, cache=caches[id(p)])
                bs.append((tb["procedure"] - tb["stratification"], tb["procedure"] - tb["pooled"]))
            bs = np.array(bs)
            gains["strat"].append(bs[:, 0]); gains["pool"].append(bs[:, 1])
            rows.append(dict(held_out_year=y, testset=p.testset, lp=p.lp, theta=best.label(), n_slices=len(p.slices),
                             n_systems=len(p.systems), n_metrics=len(ms), tau_procedure=round(t["procedure"], 4),
                             tau_stratification=round(t["stratification"], 4), tau_pooled=round(t["pooled"], 4),
                             gain_vs_strat=round(t["procedure"] - t["stratification"], 4),
                             gain_vs_strat_lo=round(float(np.quantile(bs[:, 0], .025)), 4),
                             gain_vs_strat_hi=round(float(np.quantile(bs[:, 0], .975)), 4),
                             gain_vs_pool=round(t["procedure"] - t["pooled"], 4),
                             gain_vs_pool_lo=round(float(np.quantile(bs[:, 1], .025)), 4),
                             gain_vs_pool_hi=round(float(np.quantile(bs[:, 1], .975)), 4),
                             metric_set=a.metric_set, n_boot=a.n_boot))
            print(rows[-1], flush=True)
            for s, (v1, v2, flag) in diag.items():
                srows.append(dict(held_out_year=y, testset=p.testset, lp=p.lp, slice=s, weight=wts[s],
                                  d1=None if v1 is None else round(v1, 4), d2=None if v2 is None else round(v2, 4),
                                  d1_any=None if d1(p.slices[s], p.same) is None else round(d1(p.slices[s], p.same), 4),
                                  d2_any=round(d2(_Cache(), s, p.slices[s], p.D), 4), flagged=flag))
        g1, g2 = np.mean(gains["strat"], 0), np.mean(gains["pool"], 0)
        rows.append(dict(held_out_year=y, testset="MEAN", lp="", theta=best.label(), n_slices="", n_systems="",
                         n_metrics="", tau_procedure="", tau_stratification="", tau_pooled="",
                         gain_vs_strat=round(float(np.mean([r["gain_vs_strat"] for r in rows if r["held_out_year"] == y and r["testset"] != "MEAN"])), 4),
                         gain_vs_strat_lo=round(float(np.quantile(g1, .025)), 4), gain_vs_strat_hi=round(float(np.quantile(g1, .975)), 4),
                         gain_vs_pool=round(float(np.mean([r["gain_vs_pool"] for r in rows if r["held_out_year"] == y and r["testset"] != "MEAN"])), 4),
                         gain_vs_pool_lo=round(float(np.quantile(g2, .025)), 4), gain_vs_pool_hi=round(float(np.quantile(g2, .975)), 4),
                         metric_set=a.metric_set, n_boot=a.n_boot))
        print(rows[-1], flush=True)
        write(a.metric_set, rows, srows)   # after every held-out year, so a timeout keeps finished folds
    print("done")


def write(metric_set, rows, srows):
    tag = "" if metric_set == "all" else "_oos"
    for name, rr in ((f"rq3_loyo_dev{tag}", rows), (f"rq3_loyo_dev_slices{tag}", srows)):
        if rr:
            with open(ROOT / f"results/{name}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)


if __name__ == "__main__":
    main()
