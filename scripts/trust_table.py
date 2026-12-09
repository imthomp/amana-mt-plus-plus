"""Metric trust table, development years (rules §3 secondary output, added 2026-12-08): per Layer B metric and
condition (direction, resource tier), (1) agreement with MQM: untied pairwise accuracy against MQM with a 95%
bootstrap CI over source segments; (2) stability across label sources: how far the metric's rank moves between
MQM and each cheap protocol in the RQ1 matched contrasts; (3) training overlap (amanamt.overlap status per year/pair).
Descriptive: no tests. WMT24 is added as the primary column only after the final test.

Cells and items exactly as the RQ1 development cells (results/rq1_cells_dev_B_acc_untied.csv): per (test set, pair)
the non-human systems in MQM, every compared protocol and Layer B; per contrast the items both MQM and the protocol
label; the common metric set of the pair. Second-MQM rows (mqm.unb) are not cheap and are skipped for (2).
Writes results/trust_table_dev_cells.csv (metric x contrast) and results/trust_table_dev.csv (metric x condition).
Usage: python -I scripts/trust_table.py <wmt_raw dir> <mt-metrics-eval-v2 root> [--n-boot 200] [--bench DIR]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.mtme import read_human, read_seg  # noqa: E402
from amanamt.overlap import status  # noqa: E402
from amanamt.pairwise import ItemPairs  # noqa: E402
from amanamt.typology import direction, tier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261209


def ranks(v: dict) -> dict:
    """Average ranks, 1 = best."""
    s = pd.Series(v).rank(ascending=False, method="average")
    return s.to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw"); ap.add_argument("mtme"); ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--bench", default=str(Path.home() / "nobackup/archive/amanamt_bench"))
    a = ap.parse_args()
    from mtscore.registry import METRICS

    from amanamt.layerb import LayerB
    lb = LayerB(a.bench, "stage2_wmt19-25")
    metrics = sorted(m for m, x in METRICS.items() if x.ranked and x.backend != "judge"
                     and (Path(a.bench) / "modern_scores/stage2_wmt19-25" / m).is_dir())
    rng = np.random.default_rng(SEED)
    rq1 = pd.read_csv(ROOT / "results/rq1_cells_dev_B_acc_untied.csv")
    rows = []
    for (ts, lp, mq), g in rq1.groupby(["testset", "lp", "mqm"]):
        protos = list(g.protocol)
        L = {}
        for p in [mq] + protos:
            L[p] = (read_seg(Path(a.raw) / "esa_wmt23" / f"en-de.ESA-{p[-1]}.seg.score")
                    if p.startswith("esa-authors-") else read_human(a.mtme, ts, lp, p))
        have = set(lb.outputs.system[(lb.outputs.testset == ts) & (lb.outputs.lp == lp)])
        systems = sorted(s for s in L[mq] if not s.startswith("ref") and all(s in L[p] for p in protos) and s in have)
        n_seg = len(next(iter(L[mq].values())))
        lab = {k: np.array([L[k][s] for s in systems]) for k in L}
        any_lab = np.isfinite(lab[mq]) & np.any([np.isfinite(lab[p]) for p in protos], axis=0)
        X = {m: lb.matrix(m, ts, lp, systems, n_seg) for m in metrics}
        mset = [m for m in metrics if np.isfinite(X[m][any_lab]).all()]
        year = 2000 + int(ts[3:5])
        # (1) agreement with MQM once per pair, on every MQM-labelled item of the pair's systems
        okm = np.isfinite(lab[mq]); segm = np.flatnonzero(okm.sum(0) >= 2)
        Wm = [np.bincount(rng.choice(segm, len(segm)), minlength=n_seg).astype(float) for _ in range(a.n_boot)]
        one = {}
        for m in mset:
            ip = ItemPairs(np.where(okm, lab[mq], np.nan), np.where(okm, X[m], np.nan))
            b = [ip.acc_untied(w) for w in Wm]
            one[m] = (ip.acc_untied(), float(np.quantile(b, .025)), float(np.quantile(b, .975)))
        for p in protos:
            ok = np.isfinite(lab[mq]) & np.isfinite(lab[p])
            segs = np.flatnonzero(ok.sum(0) >= 2)
            G, P = np.where(ok, lab[mq], np.nan), np.where(ok, lab[p], np.nan)
            if len(segs) < 10:
                continue
            accg = {m: ItemPairs(G, np.where(ok, X[m], np.nan)).acc_untied() for m in mset}
            accp = {m: ItemPairs(P, np.where(ok, X[m], np.nan)).acc_untied() for m in mset}
            rg, rp = ranks(accg), ranks(accp)
            for m in mset:
                rows.append(dict(metric=m, testset=ts, year=year, lp=lp, direction=direction(lp), tier=tier(lp),
                                 protocol=p, second_mqm=p.startswith("mqm"), acc_vs_mqm_pair=round(one[m][0], 4),
                                 ci_lo=round(one[m][1], 4), ci_hi=round(one[m][2], 4),
                                 acc_vs_mqm_matched=round(accg[m], 4),
                                 acc_vs_protocol=round(accp[m], 4), rank_mqm=rg[m], rank_protocol=rp[m],
                                 rank_shift=abs(rg[m] - rp[m]), n_metrics=len(mset), overlap=status(m, year, lp)))
        print(ts, lp, "done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "results/trust_table_dev_cells.csv", index=False)
    cheap = d[~d.second_mqm]
    first = d.drop_duplicates(["metric", "testset", "lp"])   # (1) is per pair, identical across its contrasts
    out = []
    for cond in ("direction", "tier"):
        for (m, c), x in cheap.groupby(["metric", cond]):
            f = first[(first.metric == m) & (first[cond] == c)]
            out.append(dict(metric=m, condition=cond, value=c, n_pairs=f[["testset", "lp"]].drop_duplicates().shape[0],
                            mean_acc_vs_mqm=round(f.acc_vs_mqm_pair.mean(), 4), min_ci_lo=round(f.ci_lo.min(), 4),
                            mean_rank_mqm=round(x.rank_mqm.mean(), 2), mean_rank_shift=round(x.rank_shift.mean(), 2),
                            max_rank_shift=x.rank_shift.max(), n_contrasts=len(x),
                            overlap_yes=int((x.overlap == "yes").sum()), overlap_unknown=int((x.overlap == "unknown").sum())))
    pd.DataFrame(out).to_csv(ROOT / "results/trust_table_dev.csv", index=False)
    print("rows", len(d), "summary", len(out))


if __name__ == "__main__":
    main()
