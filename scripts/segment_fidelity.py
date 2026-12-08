"""Segment-level fidelity of cheap human labels to MQM, development years only (WMT20-23).

Question (Isaac, 2026-12-08): can cheap annotation protocols reproduce expert MQM judgments at the segment level,
not just at the level of metric rankings (RQ1/RQ3)? Pre-specified as a descriptive secondary analysis of label
quality (analysis_rules §3, added 2026-12-08). Hold-back: WMT24-26 are never read (holdback.check).

Per (test set, pair) with MQM and at least one cheap protocol (results/cell_coverage.csv primary rows, as in
rq1_cells.py; plus the ESA authors' two WMT23 en-de rounds):
  - cheap vs MQM: item-grouped pairwise accuracy on MQM-untied pairs (amanamt.pairwise acc_untied), with the cheap
    label in the metric's place: within a source segment, does the cheap label order two systems as MQM does?
    Outputs = (system, segment) finite in both; human references excluded. 95% bootstrap CI over source segments.
  - MQM ceiling, where per-rater MQM exists on shared outputs: random rater halves (mean within half), acc_untied of
    half B against half A and of A against B, averaged, over outputs both halves rated; N_SPLIT splits. Halves have
    fewer raters than the official MQM score, so this is a lower bound on MQM's own segment-level agreement.
  - metric reference: acc_untied of each Layer B ranked non-judge metric against MQM on the same outputs as each
    cheap protocol; best and median reported (best is chosen on the same data, so it is optimistic).
Writes results/segment_fidelity_dev.csv. Development diagnostics: no paper macros before the freeze.
Usage: python segment_fidelity.py <wmt_raw dir> <mt-metrics-eval-v2 root> [--bench DIR] [--n-boot 1000] [--n-split 100]
"""
import argparse
import csv
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.holdback import check  # noqa: E402
from amanamt.mtme import rater_scores, read_human, read_seg  # noqa: E402
from amanamt.pairwise import ItemPairs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("raw"); ap.add_argument("mtme")
ap.add_argument("--bench", default=str(Path.home() / "nobackup/archive/amanamt_bench"))
ap.add_argument("--n-boot", type=int, default=1000)
ap.add_argument("--n-split", type=int, default=100)
args = ap.parse_args() if __name__ == "__main__" else ap.parse_args(["raw", "mtme"])
ROOT, RAW, MT = Path(__file__).resolve().parents[1], Path(args.raw), Path(args.mtme)
DEV = ["wmt20", "wmt21.news", "wmt21.tedtalks", "wmt22", "wmt23"]
SEED = 20261208


def is_ref(s: str) -> bool:
    return s.startswith("ref") or s == "HUMAN"


def cheap_protocols(labels):
    """Protocols compared against MQM: everything except MQM variants (e.g. WMT22 en-ru mqm.unb is Unbabel's
    expert MQM, not a cheap protocol; found 2026-12-08 at acc_untied .986)."""
    return [p for p in labels if not p.startswith("mqm")]


def acc_ci(gold, pred, segs, rng, n_boot):
    ip = ItemPairs(gold, pred)
    point = ip.acc_untied()
    bs = [ip.acc_untied(np.bincount(rng.choice(segs, len(segs), replace=True), minlength=gold.shape[1]))
          for _ in range(n_boot)]
    return point, np.nanquantile(bs, .025), np.nanquantile(bs, .975)


def mqm_ceiling(ts, lp, systems, n_seg, rng, n_split):
    R = rater_scores(MT / ts / "human-scores", lp)
    if len(R) < 2:
        return None
    raters = sorted(R)
    M = np.full((len(raters), len(systems), n_seg), np.nan)
    for i, r in enumerate(raters):
        for j, s in enumerate(systems):
            if s in R[r]:
                M[i, j, :len(R[r][s])] = R[r][s][:n_seg]
    if (np.isfinite(M).sum(0) >= 2).sum() < 100:   # needs outputs rated by >= 2 raters
        return None
    vals = []
    with np.errstate(invalid="ignore"):
        for _ in range(n_split):
            perm = rng.permutation(len(raters)); a, b = perm[: len(raters) // 2], perm[len(raters) // 2:]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # outputs a half did not rate -> NaN, dropped below
                A, B = np.nanmean(M[a], 0), np.nanmean(M[b], 0)
            ok = np.isfinite(A) & np.isfinite(B)
            A, B = np.where(ok, A, np.nan), np.where(ok, B, np.nan)
            vals.append((ItemPairs(A, B).acc_untied() + ItemPairs(B, A).acc_untied()) / 2)
    v = np.array(vals, float)
    return float(np.nanmean(v)), float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975)), len(raters)


def main():
    from mtscore.registry import METRICS

    from amanamt.layerb import LayerB
    lb = LayerB(args.bench, "stage2_wmt19-25")
    metrics = sorted(m for m, x in METRICS.items() if x.ranked and x.backend != "judge"
                     and (Path(args.bench) / "modern_scores/stage2_wmt19-25" / m).is_dir())
    rng = np.random.default_rng(SEED)
    cells = {}
    for r in csv.DictReader(open(ROOT / "results" / "cell_coverage.csv")):
        if r["testset"] in DEV and r["primary"] == "True":
            cells.setdefault((r["testset"], r["lp"]), set()).add(r["protocol"])
    rows = []
    for (ts, lp), protos in sorted(cells.items()):
        check(ts)
        mq = "mqm" if "mqm" in protos else next((p for p in sorted(protos) if p.startswith("mqm")), None)
        if mq is None:
            continue
        L = {p: read_human(MT, ts, lp, p) for p in protos}
        if (ts, lp) == ("wmt23", "en-de"):
            for k in ("ESA-1", "ESA-2"):
                L[f"esa-authors-{k[-1]}"] = read_seg(RAW / "esa_wmt23" / f"en-de.{k}.seg.score")
        others = cheap_protocols(L)
        if not others:
            continue
        n_seg = len(next(iter(L[mq].values())))
        have = set(lb.outputs.system[(lb.outputs.testset == ts) & (lb.outputs.lp == lp)])
        ceiling = None
        for o in others:
            systems = sorted(s for s in L[mq] if not is_ref(s) and s in L[o] and s in have)
            if len(systems) < 2:
                continue
            gold = np.array([L[mq][s] for s in systems]); pred = np.array([L[o][s] for s in systems])
            ok = np.isfinite(gold) & np.isfinite(pred)
            segs = np.flatnonzero(ok.sum(0) >= 2)
            if len(segs) < 10:
                continue
            g, p = np.where(ok, gold, np.nan), np.where(ok, pred, np.nan)
            point, lo, hi = acc_ci(g, p, segs, rng, args.n_boot)
            X = {m: lb.matrix(m, ts, lp, systems, n_seg) for m in metrics}
            mac = {m: ItemPairs(g, np.where(ok, x, np.nan)).acc_untied() for m, x in X.items()
                   if np.isfinite(x[ok]).all()}
            if ceiling is None:
                ceiling = mqm_ceiling(ts, lp, sorted(s for s in L[mq] if not is_ref(s)), n_seg, rng, args.n_split) or ()
            best = max(mac, key=mac.get) if mac else None
            rows.append(dict(testset=ts, lp=lp, mqm=mq, protocol=o, n_systems=len(systems), n_segments=len(segs),
                             n_outputs=int(ok[:, segs].sum()), acc_untied=round(point, 4), ci_lo=round(lo, 4),
                             ci_hi=round(hi, 4),
                             mqm_split=round(ceiling[0], 4) if ceiling else None,
                             mqm_split_lo=round(ceiling[1], 4) if ceiling else None,
                             mqm_split_hi=round(ceiling[2], 4) if ceiling else None,
                             mqm_raters=ceiling[3] if ceiling else None,
                             metric_best=best, metric_best_acc=round(mac[best], 4) if best else None,
                             metric_median_acc=round(float(np.median(list(mac.values()))), 4) if mac else None,
                             n_metrics=len(mac), n_boot=args.n_boot, n_split=args.n_split if ceiling else 0))
            print(rows[-1], flush=True)
            with open(ROOT / "results" / "segment_fidelity_dev.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("rows:", len(rows))


if __name__ == "__main__":
    main()
