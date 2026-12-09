"""RQ1 secondary outcomes on development years (WMT20-23): do AmanaMT's findings survive a change of protocol, and how
does one protocol move across years? (proposal §6 RQ1; rules §3: secondary).

Per primary development cell (results/cell_coverage.csv, primary rows; test set x pair x protocol) meeting the
minimums (rules §5: 6 systems, 100 source segments, 8 metrics): each Layer B ranked non-judge metric's item-grouped
untied pairwise accuracy against that protocol's labels (amanamt.pairwise), on items (non-human system, segment)
with a finite label; metrics must be finite on every such item. Per cell: mean accuracy over metrics (with a
95% bootstrap CI over source segments), the top metric, and AmanaMT's groupings (amanamt.typology: direction,
resource tier, morphology, all from v1's own maps).
Writes results/rq1_findings_dev_cells.csv (one row per cell) and results/rq1_findings_dev_metrics.csv (cell x metric).
Summaries (direction / tier / morphology by protocol, top metric, year effect) are made from these files by
freeze_package.py or by hand inspection; nothing here is a test. Development diagnostics.
Usage: python -I scripts/rq1_findings.py <mt-metrics-eval-v2 root> [--n-boot 200] [--bench DIR]
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.mtme import read_human  # noqa: E402
from amanamt.pairwise import ItemPairs  # noqa: E402
from amanamt.typology import direction, key_language, morphology, tier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEV = ("wmt20", "wmt21.news", "wmt21.tedtalks", "wmt21.flores", "wmt22", "wmt23")
MIN_SYS, MIN_SEG, MIN_MET = 6, 100, 8
SEED = 20261209


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mtme"); ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--bench", default=str(Path.home() / "nobackup/archive/amanamt_bench"))
    a = ap.parse_args()
    from mtscore.registry import METRICS

    from amanamt.layerb import LayerB
    lb = LayerB(a.bench, "stage2_wmt19-25")
    metrics = sorted(m for m, x in METRICS.items() if x.ranked and x.backend != "judge"
                     and (Path(a.bench) / "modern_scores/stage2_wmt19-25" / m).is_dir())
    rng = np.random.default_rng(SEED)
    cells = [r for r in csv.DictReader(open(ROOT / "results/cell_coverage.csv"))
             if r["testset"] in DEV and r["primary"] == "True"]
    crow, mrow = [], []
    for r in cells:
        ts, lp, proto = r["testset"], r["lp"], r["protocol"]
        L = read_human(a.mtme, ts, lp, proto)
        have = set(lb.outputs.system[(lb.outputs.testset == ts) & (lb.outputs.lp == lp)])
        systems = sorted(s for s in L if not s.startswith("ref") and s != "HUMAN" and s in have)
        if len(systems) < MIN_SYS:
            continue
        n_seg = max(len(v) for v in L.values())
        G = np.full((len(systems), n_seg), np.nan)
        for i, s in enumerate(systems):
            G[i, :len(L[s])] = L[s]
        ok = np.isfinite(G)
        segs = np.flatnonzero(ok.sum(0) >= 2)
        acc = {}
        for m in metrics:
            x = lb.matrix(m, ts, lp, systems, n_seg)
            if np.isfinite(x[ok]).all():
                acc[m] = ItemPairs(np.where(ok, G, np.nan), np.where(ok, x, np.nan))
        if len(segs) < MIN_SEG or len(acc) < MIN_MET:
            continue
        point = {m: ip.acc_untied() for m, ip in acc.items()}
        bs = []
        for _ in range(a.n_boot):
            w = np.bincount(rng.choice(segs, len(segs)), minlength=n_seg).astype(float)
            bs.append(np.mean([ip.acc_untied(w) for ip in acc.values()]))
        top = max(point, key=point.get)
        crow.append(dict(testset=ts, year=2000 + int(ts[3:5]), lp=lp, protocol=proto, direction=direction(lp),
                         language=key_language(lp), tier=tier(lp), morphology=morphology(lp), n_systems=len(systems),
                         n_segments=len(segs), n_metrics=len(point), mean_acc=round(float(np.mean(list(point.values()))), 4),
                         ci_lo=round(float(np.quantile(bs, .025)), 4), ci_hi=round(float(np.quantile(bs, .975)), 4),
                         top_metric=top, top_acc=round(point[top], 4), n_boot=a.n_boot))
        print(crow[-1], flush=True)
        mrow += [dict(testset=ts, lp=lp, protocol=proto, metric=m, acc_untied=round(v, 4),
                      rank=int(sorted(point.values(), reverse=True).index(v)) + 1) for m, v in point.items()]
    for name, rows in (("cells", crow), ("metrics", mrow)):
        with open(ROOT / f"results/rq1_findings_dev_{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("cells", len(crow))


if __name__ == "__main__":
    main()
