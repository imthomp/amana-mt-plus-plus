"""RQ1, pre-MQM benchmark years (WMT10-19): within-year protocol contrasts on matched outputs, Layer B metrics.

analysis_rules §2/§3: within a year, two label sources that judged the same outputs are compared by the Kendall
tau_b between their metric rankings; each source scores metrics with its native statistic (amanamt.labelsources:
DA = item-grouped pairwise accuracy on human-untied pairs; RR = DARR-style Kendall, metric ties discordant). The
target for each contrast is the sources' own rater/item split stability on the same matched outputs (annotator
halves; the halves judge partly different items, so this is rater/item split stability, not rater-only).

Contrasts (year: source A vs source B; cells = test set x pair):
  2010: RR crowd-mturk vs RR researcher-mostly (newssyscombtest2010)
  2013: RR crowd-mturk vs RR researcher
  2016: DA sys adequacy (crowd) vs RR researcher;  DA sys adequacy vs DA sys fluency (crowd)
  2017: DA sys-mturk (crowd) vs DA sys-appraise (researcher)
  2018: DA main crowd-mturk vs DA main researcher
DA seg campaigns (WMT15-17) label one system per segment, so they carry no item-grouped pairs and are not used;
WMT17 sys-combined is the union of the two primary sources (non-primary) and is not used.

Matched outputs = (system, segment) labelled by both sources; RR pairs are kept only if both outputs are matched.
Systems: non-reference, present in Layer B (stage1 judged outputs); "+"-merged DA names credit each system;
spellings of one system across sources (WMT16 RR 'KIT.4482' vs DA 'KIT') are merged by amanamt.labelsources
alias_groups (same base name and identical output text on every shared line).
Metrics: Layer B ranked non-judge metrics, kept per cell only if finite on every matched output.
Bootstrap: source segments with replacement, the same draw for both sources (N_BOOT, seed 20261202).
Split stability: N_SPLIT random annotator halves per source (needs >= 4 annotators); tau_b between halves.
Label loading, cell matrices and split stability live in amanamt.premqm (shared with direction_stability.py).
Cell minimums (analysis_rules §3 recommendation): >= 6 systems, >= 100 source segments, >= 8 metrics.

Hold-back: only WMT10-19 labels are read (asserted). Development diagnostics: no paper macros.
  2019: DA mturk-doclevel (crowd, document context) vs DA turkle-sntlevel (researcher, sentence) (zh-en only:
        the only WMT19 pair two sources judged; stage-2 outputs, test set wmt19; items via amanamt.wmtda.load_da)
--metric-set (analysis_rules §6a): all (primary, whole ranked set); family (one per family, amanamt.layerb.ONE_PER_FAMILY);
out_of_sample (drops metrics whose training status for the year and pair is "yes" or "unknown", amanamt.overlap).
--da-score: z (primary: per-worker z, the released "good-stnd" scores) or raw (0-100, scripts/da_raw.py; the
raw-vs-normalized secondary analysis). RR contrasts do not change.
Writes results/rq1_premqm_B[_<metric-set>][_raw].csv (rewritten after every cell).
Usage: python rq1_premqm.py [--bench DIR] [--mtme DIR] [--n-boot 1000] [--n-split 200] [--years 2010,...]
       [--metric-set all|family|out_of_sample] [--da-score z|raw] [--out PATH]
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.layerb import ONE_PER_FAMILY  # noqa: E402
from amanamt.premqm import build, cell_matrix, finite_metrics, load_labels, split_stability, stage_of  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bench", default=str(Path.home() / "nobackup/archive/amanamt_bench"))
ap.add_argument("--n-boot", type=int, default=1000)
ap.add_argument("--n-split", type=int, default=200)
ap.add_argument("--years", default="2010,2013,2016,2017,2018,2019")
ap.add_argument("--mtme", default=str(Path.home() / "nobackup/archive/mtme/mt-metrics-eval-v2"))
ap.add_argument("--metric-set", choices=["all", "family", "out_of_sample"], default="all")
ap.add_argument("--da-score", choices=["z", "raw"], default="z")
ap.add_argument("--out", default=None)
args = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]
BENCH = Path(args.bench)
YEARS = [int(y) for y in args.years.split(",")]
assert all(2010 <= y <= 2019 for y in YEARS), "pre-MQM benchmark years only"
SEED, MIN_SYS, MIN_SEG, MIN_MET = 20261202, 6, 100, 8
TAG = "".join(f"_{t}" for t in (args.metric_set, args.da_score) if t not in ("all", "z"))
OUT = Path(args.out) if args.out else ROOT / "results" / f"rq1_premqm_B{TAG}.csv"
DA_TABLE = BENCH / ("da_judgments.csv.gz" if args.da_score == "z" else "da_judgments_raw.csv.gz")


CONTRASTS = {2010: [("rr/crowd-mturk", "rr/researcher")], 2013: [("rr/crowd-mturk", "rr/researcher")],
             2016: [("da/sys-adequacy", "rr/researcher"), ("da/sys-adequacy", "da/sys-fluency")],
             2017: [("da/sys-mturk", "da/sys-appraise")], 2018: [("da/main-crowd", "da/main-researcher")],
             2019: [("da19/mturk-doclevel", "da19/turkle-sntlevel")]}


def q(v, p):
    v = v[np.isfinite(v)]
    return round(float(np.quantile(v, p)), 4) if len(v) else None


def main():
    from mtscore.registry import METRICS

    from amanamt.layerb import LayerB
    from amanamt.overlap import status
    lbs = {}

    def layer(stage):
        if stage not in lbs:
            lbs[stage] = LayerB(BENCH, stage)
        return lbs[stage]

    def metric_set(stage, year, lp):
        ms = sorted(m for m, x in METRICS.items() if x.ranked and x.backend != "judge"
                    and (BENCH / "modern_scores" / stage / m).is_dir())
        if args.metric_set == "family":
            ms = [m for m in ms if m in ONE_PER_FAMILY.values()]
        elif args.metric_set == "out_of_sample":   # §6: drop trained-on ("yes") and undisclosed ("unknown")
            ms = [m for m in ms if status(m, year, lp) == "no"]
        return ms
    rng = np.random.default_rng(SEED)
    rows = []

    def flush():
        with open(OUT, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    for year in YEARS:
        labels = load_labels(BENCH, year, {s for c in CONTRASTS[year] for s in c}, DA_TABLE, Path(args.mtme))
        for sa, sb in CONTRASTS[year]:
            cells = sorted({(ts, lp) for s, ts, lp in labels if s == sa} & {(ts, lp) for s, ts, lp in labels if s == sb})
            for ts, lp in cells:
                t0 = time.time()
                stage = stage_of(year)
                lb = layer(stage)
                metrics = metric_set(stage, year, lp)
                sidx, systems, n_seg, Xall = cell_matrix(lb, metrics, ts, lp)
                A, Bs = (build(s, labels[(s, ts, lp)], sidx, n_seg) for s in (sa, sb))
                matched = A.outputs() & Bs.outputs()
                A, Bs = A.restrict(matched), Bs.restrict(matched)
                segs = np.intersect1d(A.segments(), Bs.segments())
                used = {x for x in matched if x[1] in set(segs.tolist())}
                keep = finite_metrics(Xall, used)
                X = Xall[keep]
                base = dict(year=year, testset=ts, lp=lp, source_a=sa, source_b=sb, stat_a=A.native, stat_b=Bs.native,
                            n_systems=len({s for s, _ in used}), n_source_segments=len(segs), n_outputs=len(used),
                            n_metrics=len(keep), n_ann_a=len(A.annotators()), n_ann_b=len(Bs.annotators()),
                            metric_set=args.metric_set, da_score=args.da_score)
                base["meets_minimums"] = (base["n_systems"] >= MIN_SYS and base["n_source_segments"] >= MIN_SEG
                                          and base["n_metrics"] >= MIN_MET)
                if len(keep) < 3 or len(segs) < 10 or len(systems) < 2:
                    rows.append(base | dict(tau_b=None, ci_lo=None, ci_hi=None, split_a=None, split_a_lo=None,
                                            split_a_hi=None, split_b=None, split_b_lo=None, split_b_hi=None,
                                            n_boot=0, n_split=0, note="too small"))
                    print(rows[-1], flush=True); flush()
                    continue
                point = kendalltau(A.stat(X), Bs.stat(X)).statistic
                bs = []
                for _ in range(args.n_boot):
                    c = np.bincount(rng.choice(segs, len(segs), replace=True), minlength=n_seg)
                    bs.append(kendalltau(A.stat(X, c), Bs.stat(X, c)).statistic)
                bs = np.array(bs, float)
                ta, tb = split_stability(A, X, rng, args.n_split), split_stability(Bs, X, rng, args.n_split)
                rows.append(base | dict(
                    tau_b=round(float(point), 4), ci_lo=q(bs, .025), ci_hi=q(bs, .975),
                    split_a=round(float(np.nanmean(ta)), 4) if len(ta) else None, split_a_lo=q(ta, .025),
                    split_a_hi=q(ta, .975),
                    split_b=round(float(np.nanmean(tb)), 4) if len(tb) else None, split_b_lo=q(tb, .025),
                    split_b_hi=q(tb, .975), n_boot=args.n_boot, n_split=args.n_split,
                    note=f"{time.time() - t0:.0f}s; metrics: {'|'.join(metrics[k] for k in keep)}"))
                print({k: v for k, v in rows[-1].items() if k != "note"}, f"{time.time() - t0:.0f}s", flush=True)
                flush()
    if rows:
        flush()
    print("cells:", len(rows))


if __name__ == "__main__":
    main()
