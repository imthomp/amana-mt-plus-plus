"""Independent recomputation of the development-year headline numbers (audit rule: recompute from raw data with
fresh code, not the pipeline). Written 2026-12-09 from the rules text (analysis_rules §3, §10.6), deliberately
without amanamt.pairwise, amanamt.layerb or amanamt.labelsources: plain loops, its own parquet join, scipy's tau_b.

Checks (point estimates only; CIs are bootstrap reruns of the same statistic):
  A. results/rq1_cells_dev_B_acc_untied.csv: per row, tau_b between the cheap protocol's and MQM's Layer B metric
     rankings, each metric scored by item-grouped untied pairwise accuracy.
  B. results/segment_fidelity_dev.csv: per row, untied pairwise accuracy of the cheap label against MQM.
Definitions used here (from the rules, not the code):
  untied accuracy of score m against gold g on one segment = mean over system pairs (i, j) with both finite and
  g_i != g_j of 1 if sign(m_i - m_j) == sign(g_i - g_j), 1/2 if m_i == m_j, else 0; overall = mean over segments
  that have at least one such pair.
  Cells: systems with labels in both sources and Layer B outputs, human references (ref*) excluded; items =
  (system, segment) with both labels finite; metric set = metrics finite on every item labelled by MQM and by any
  protocol compared in the pair (A), or on every item of the row (B).
Writes results/independent_check_rq1.csv with ours, pipeline's and the absolute difference.
Usage: python -I scripts/independent_check_rq1.py <wmt_raw dir> <mt-metrics-eval-v2 root> [--bench DIR]
"""
import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[1]
HELD = ("wmt24", "wmt25", "wmt26")


def read_seg_file(p):
    d = {}
    for line in open(p, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip():
            continue
        f = line.split("\t")
        if len(f) < 2:
            f = line.rsplit(None, 1)
        d.setdefault(f[0], []).append(np.nan if f[1] == "None" else float(f[1]))
    return d


def labels(mt, raw, ts, lp, proto):
    assert not ts.startswith(HELD), ts
    if proto.startswith("esa-authors-"):
        return read_seg_file(raw / "esa_wmt23" / f"en-de.ESA-{proto[-1]}.seg.score")
    return read_seg_file(mt / ts / "human-scores" / f"{lp}.{proto}.seg.score")


def untied_acc(gold, pred):
    """gold, pred: systems x segments arrays (NaN = missing). Per segment, all system pairs via outer differences."""
    per_seg = []
    iu = np.triu_indices(gold.shape[0], 1)
    for c in range(gold.shape[1]):
        g, m = gold[:, c], pred[:, c]
        dg, dm = np.subtract.outer(g, g)[iu], np.subtract.outer(m, m)[iu]
        use = np.isfinite(dg) & np.isfinite(dm) & (dg != 0)
        if use.any():
            dg, dm = dg[use], dm[use]
            per_seg.append(np.mean(np.where(dm == 0, 0.5, (np.sign(dm) == np.sign(dg)).astype(float))))
    return float(np.mean(per_seg)) if per_seg else float("nan")


def untied_acc_loop(gold, pred):
    """Reference implementation with explicit loops (tested equal to untied_acc)."""
    per_seg = []
    for c in range(gold.shape[1]):
        tot = n = 0.0
        for i, j in itertools.combinations(range(gold.shape[0]), 2):
            gi, gj, mi, mj = gold[i, c], gold[j, c], pred[i, c], pred[j, c]
            if np.isnan(gi) or np.isnan(gj) or np.isnan(mi) or np.isnan(mj) or gi == gj:
                continue
            n += 1
            tot += 0.5 if mi == mj else float((mi > mj) == (gi > gj))
        if n:
            per_seg.append(tot / n)
    return float(np.mean(per_seg)) if per_seg else float("nan")


class Scores:
    """Own join: outputs table (testset, lp, system, line, key) -> metric parquet (key, score); orientation from the
    mtscore registry (declared, not inferred)."""

    def __init__(self, bench):
        from mtscore.registry import METRICS
        self.reg = METRICS
        self.bench = Path(bench)
        self.out = pd.read_parquet(self.bench / "text_stage2/outputs.parquet",
                                   columns=["testset", "lp", "system", "line", "key"])
        d = self.bench / "modern_scores/stage2_wmt19-25"
        self.metrics = sorted(m for m, x in METRICS.items() if x.ranked and x.backend != "judge" and (d / m).is_dir())
        self.cache = {}

    def series(self, m):
        if m not in self.cache:
            d = self.bench / "modern_scores/stage2_wmt19-25" / m
            s = pd.concat([pd.read_parquet(p) for p in sorted(d.glob("part-*.parquet"))])[["key", "score"]]
            s = s.drop_duplicates("key").set_index("key").score.astype(float)
            self.cache[m] = s if self.reg[m].higher_better else -s
        return self.cache[m]

    def systems(self, ts, lp):
        return set(self.out.system[(self.out.testset == ts) & (self.out.lp == lp)])

    def matrix(self, m, ts, lp, systems, n_seg):
        o = self.out[(self.out.testset == ts) & (self.out.lp == lp)]
        s = self.series(m)
        X = np.full((len(systems), n_seg), np.nan)
        for i, name in enumerate(systems):
            r = o[o.system == name]
            X[i, r.line.to_numpy()] = s.reindex(r.key).to_numpy()
        return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw"); ap.add_argument("mtme")
    ap.add_argument("--bench", default=str(Path.home() / "nobackup/archive/amanamt_bench"))
    a = ap.parse_args()
    raw, mt = Path(a.raw), Path(a.mtme)
    sc = Scores(a.bench)
    rows = []

    # A. RQ1 dev cells
    A = list(csv.DictReader(open(ROOT / "results/rq1_cells_dev_B_acc_untied.csv")))
    by_pair = {}
    for r in A:
        by_pair.setdefault((r["testset"], r["lp"], r["mqm"]), []).append(r)
    for (ts, lp, mq), rs in by_pair.items():
        protos = [r["protocol"] for r in rs]
        L = {p: labels(mt, raw, ts, lp, p) for p in [mq] + protos}
        have = sc.systems(ts, lp)
        systems = sorted(s for s in L[mq] if not s.startswith("ref") and all(s in L[p] for p in protos) and s in have)
        n_seg = len(next(iter(L[mq].values())))
        G = np.array([L[mq][s] for s in systems])
        P = {p: np.array([L[p][s] for s in systems]) for p in protos}
        any_lab = np.isfinite(G) & np.any([np.isfinite(P[p]) for p in protos], axis=0)
        X = {m: sc.matrix(m, ts, lp, systems, n_seg) for m in sc.metrics}
        mset = [m for m in sc.metrics if np.isfinite(X[m][any_lab]).all()]
        for r in rs:
            ok = np.isfinite(G) & np.isfinite(P[r["protocol"]])
            g, p = np.where(ok, G, np.nan), np.where(ok, P[r["protocol"]], np.nan)
            va = [untied_acc(g, np.where(ok, X[m], np.nan)) for m in mset]
            vb = [untied_acc(p, np.where(ok, X[m], np.nan)) for m in mset]
            tau = kendalltau(vb, va).statistic
            rows.append(dict(check="A_rq1_tau", testset=ts, lp=lp, protocol=r["protocol"], ours=round(tau, 4),
                             pipeline=float(r["tau_b"]), abs_diff=round(abs(tau - float(r["tau_b"])), 4),
                             n_metrics_ours=len(mset), n_metrics_pipeline=int(r["n_metrics"])))
            print(rows[-1], flush=True)

    # B. segment fidelity
    for r in csv.DictReader(open(ROOT / "results/segment_fidelity_dev.csv")):
        ts, lp, mq, o = r["testset"], r["lp"], r["mqm"], r["protocol"]
        Lm, Lo = labels(mt, raw, ts, lp, mq), labels(mt, raw, ts, lp, o)
        have = sc.systems(ts, lp)
        systems = sorted(s for s in Lm if not s.startswith("ref") and s != "HUMAN" and s in Lo and s in have)
        g, p = np.array([Lm[s] for s in systems]), np.array([Lo[s] for s in systems])
        ok = np.isfinite(g) & np.isfinite(p)
        acc = untied_acc(np.where(ok, g, np.nan), np.where(ok, p, np.nan))
        rows.append(dict(check="B_segment_acc", testset=ts, lp=lp, protocol=o, ours=round(acc, 4),
                         pipeline=float(r["acc_untied"]), abs_diff=round(abs(acc - float(r["acc_untied"])), 4),
                         n_metrics_ours="", n_metrics_pipeline=""))
        print(rows[-1], flush=True)

    with open(ROOT / "results/independent_check_rq1.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("max abs diff", max(r["abs_diff"] for r in rows), "rows", len(rows))


if __name__ == "__main__":
    main()
