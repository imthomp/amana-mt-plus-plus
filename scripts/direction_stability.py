"""Split stability by translation direction at matched volume (Layer B; development diagnostic, no macros).

Question (Isaac, 2026-12-08, after Licht et al. 2022 report lower XSTS agreement for X-en than en-X): Layer A
split-half stability is lower into English than out of English for researcher pools (RR 2010-16, DA 2017-18) and the
reverse for crowd pools, but the less stable direction usually has fewer labelled items. This script removes the
volume difference: within each (year, source), every cell (pair) is subsampled to the same number K of source segments
(K = the smallest cell's labelled-segment count among cells with >= MIN_SEG), and split stability is recomputed.

Per cell: the source's own labelled outputs (no matching to another source); Layer B ranked non-judge metrics finite
on all of them; native statistic (DA: untied-pair accuracy; RR: DARR Kendall), as in rq1_premqm.py. R_SUB random
K-segment subsamples x N_SPLIT annotator halves (amanamt.premqm.split_stability); reported: mean tau_b and the
2.5/97.5% quantiles over all R_SUB x N_SPLIT values, mean annotators per subsample. Annotator counts are not equalised
(reported instead) unless --match-annotators: then each subsample also keeps A random annotators, A = the smallest
cell's annotator count in the group (>= 4), written to direction_stability_B_annmatched.csv. Groups need cells in both directions (X-en and en-X); non-English pairs are skipped.
Writes results/direction_stability_B.csv.
Usage: python direction_stability.py [--bench DIR] [--mtme DIR] [--r-sub 20] [--n-split 25] [--match-annotators]
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.premqm import build, cell_matrix, finite_metrics, load_labels, split_stability, stage_of  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bench", default=str(Path.home() / "nobackup/archive/amanamt_bench"))
ap.add_argument("--mtme", default=str(Path.home() / "nobackup/archive/mtme/mt-metrics-eval-v2"))
ap.add_argument("--r-sub", type=int, default=20)
ap.add_argument("--n-split", type=int, default=25)
ap.add_argument("--match-annotators", action="store_true")
ap.add_argument("--out", default=None)
args = ap.parse_args()
ROOT, BENCH = Path(__file__).resolve().parents[1], Path(args.bench)
OUT = Path(args.out) if args.out else ROOT / "results" / (
    "direction_stability_B_annmatched.csv" if args.match_annotators else "direction_stability_B.csv")
SEED, MIN_SEG = 20261202, 100
GROUPS = {2010: ["rr/researcher", "rr/crowd-mturk"], 2011: ["rr/researcher"], 2013: ["rr/researcher", "rr/crowd-mturk"],
          2014: ["rr/researcher"], 2015: ["rr/researcher"], 2016: ["rr/researcher", "da/sys-adequacy"],
          2017: ["da/sys-appraise", "da/sys-mturk"], 2018: ["da/main-researcher", "da/main-crowd"]}


def annotator_subset(src, keep):
    """The source restricted to rows by the given annotators."""
    from amanamt.labelsources import PairSource, ScalarSource
    m = np.isin(src.ann, list(keep))
    if isinstance(src, PairSource):
        return PairSource(src.ann[m], src.line[m], src.better[m], src.worse[m], src.n_seg)
    assert isinstance(src, ScalarSource)
    return ScalarSource(src.ann[m], src.sys[m], src.line[m], src.score[m], src.n_sys, src.n_seg)


def direction(lp: str) -> str | None:
    s, t = lp.split("-")
    return "X-en" if t == "en" else "en-X" if s == "en" else None


def main():
    from mtscore.registry import METRICS

    from amanamt.layerb import LayerB
    rng = np.random.default_rng(SEED)
    lb = LayerB(BENCH, "stage1_wmt10-18")
    metrics = sorted(m for m, x in METRICS.items() if x.ranked and x.backend != "judge"
                     and (BENCH / "modern_scores" / "stage1_wmt10-18" / m).is_dir())
    rows = []
    for year, sources in GROUPS.items():
        assert stage_of(year) == "stage1_wmt10-18"
        labels = load_labels(BENCH, year, set(sources), BENCH / "da_judgments.csv.gz", Path(args.mtme))
        for src in sources:
            cells = {}
            for (s, ts, lp), rws in labels.items():
                if s != src or direction(lp) is None:
                    continue
                sidx, systems, n_seg, Xall = cell_matrix(lb, metrics, ts, lp)
                S = build(src, rws, sidx, n_seg)
                segs = S.segments()
                S = S.restrict({o for o in S.outputs() if o[1] in set(segs.tolist())})
                keep = finite_metrics(Xall, S.outputs())
                cells[(ts, lp)] = (S, Xall[keep], segs, len(keep), len({x for x, _ in S.outputs()}))
            ok = {k: v for k, v in cells.items() if len(v[2]) >= MIN_SEG and v[3] >= 8}
            dirs = {direction(lp) for _, lp in ok}
            if dirs != {"X-en", "en-X"}:
                print(f"{year} {src}: skipped (directions with >= {MIN_SEG} segments: {sorted(dirs)})", flush=True)
                continue
            K = min(len(v[2]) for v in ok.values())
            A = max(4, min(len(v[0].annotators()) for v in ok.values()))   # used with --match-annotators
            for (ts, lp), (S, X, segs, n_met, n_sys) in sorted(ok.items()):
                t0 = time.time()
                taus, anns = [], []
                for _ in range(args.r_sub):
                    pick = set(rng.choice(segs, K, replace=False).tolist())
                    sub = S.restrict({o for o in S.outputs() if o[1] in pick})
                    if args.match_annotators and len(sub.annotators()) > A:
                        keep_a = set(rng.choice(sub.annotators(), A, replace=False).tolist())
                        sub = annotator_subset(sub, keep_a)
                    anns.append(len(sub.annotators()))
                    taus.append(split_stability(sub, X, rng, args.n_split))
                t = np.concatenate(taus) if taus else np.array([])
                t = t[np.isfinite(t)]
                rows.append(dict(year=year, source=src, testset=ts, lp=lp, direction=direction(lp), K=K,
                                 A=A if args.match_annotators else None,
                                 n_segments_full=len(segs), n_systems=n_sys, n_metrics=n_met,
                                 n_ann_full=len(S.annotators()), n_ann_sub_mean=round(float(np.mean(anns)), 1),
                                 split_tau_mean=round(float(t.mean()), 4) if len(t) else None,
                                 lo=round(float(np.quantile(t, .025)), 4) if len(t) else None,
                                 hi=round(float(np.quantile(t, .975)), 4) if len(t) else None,
                                 n_values=len(t), seconds=round(time.time() - t0)))
                print(rows[-1], flush=True)
                with open(OUT, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("cells:", len(rows))


if __name__ == "__main__":
    main()
