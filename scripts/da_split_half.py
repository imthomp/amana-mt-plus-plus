"""Split-half reliability of WMT16-18 DA campaigns' metric rankings, and crowd-vs-researcher
agreement where both pools judged the same year and pair (WMT17 sys-mturk vs sys-appraise; WMT18
MTurk vs Appraise rows). Benchmark years, development diagnostics: no paper macros.

Labels: per-annotator DA (da_wmt.py), primary rows, SYSTEM + REPEAT (WMT convention); item ID =
metric line number (offset 0, verified by verify_da_offsets.py); merged identical outputs
("sysA+sysB") credit every listed system. Human references excluded.
Metrics: submitted segment scores (metric_scores.py) on newstest<year>; spelling variants merged
(amanamt.early.canonicalize_systems); names joined with amanamt.early.name_mapper; orientation declared
(amanamt.early.LOWER_BETTER), Oracle/random baselines excluded (amanamt.early.EXCLUDE). Common metric set per
cell: metrics scoring >= 98% of the cell's labelled (system, line) items; items then restricted to
those every kept metric scores.
STAT: flattened segment-level Spearman (as split_half.py / rq1_cells.py). The approved-but-not-
frozen primary (item-grouped pairwise accuracy) is added once the advisor confirms it.
Split-half: annotators randomly halved (NSPLIT); each half labels the items its annotators judged;
tau_b between halves' metric vectors. Halves label partly different items, so this is rater/item
split stability, not an MQM-style ceiling.
Cross-pool: tau_b between full-data vectors on items both pools labelled, common metrics of both
cells; bootstrap over source lines (B_CROSS).
Writes results/da_split_half.csv, results/da_cross_pool.csv (rewritten after every year).
STAT acc_untied (added 2026-12-09): item-grouped untied pairwise accuracy, items grouped by source line; writes
results/da_{split_half,cross_pool}_acc_untied.csv. Bootstrap reweights lines (same as resampling them).
Usage: python -I da_split_half.py <amanamt_bench dir> [nsplit] [b_cross] [years] [spearman_flat|acc_untied]
"""
import collections
import csv
import gzip
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.early import EXCLUDE, LOWER_BETTER, canonicalize_systems, name_mapper

ROOT = Path(__file__).resolve().parents[1]
B = Path(sys.argv[1])
NSPLIT = int(sys.argv[2]) if len(sys.argv) > 2 else 200
B_CROSS = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
YEARS = [int(y) for y in sys.argv[4].split(",")] if len(sys.argv) > 4 else [2016, 2017, 2018]
STAT = sys.argv[5] if len(sys.argv) > 5 else "spearman_flat"   # or acc_untied (RQ1 primary, rules §10.6)
assert STAT in ("spearman_flat", "acc_untied"), STAT
SEED, COVER = 20261202, 0.98
SUFFIX = "" if STAT == "spearman_flat" else f"_{STAT}"
rng = np.random.default_rng(SEED)

def is_ref(s):
    return s == "HUMAN" or s.lower().startswith(("ref", "_ref"))

def corr_vec(lab, X):
    """Spearman of each metric row of X (metrics x items) with lab (items)."""
    y = rankdata(lab); Xs = rankdata(X, axis=1)
    yc = y - y.mean(); Xc = Xs - Xs.mean(1, keepdims=True)
    return (Xc @ yc) / np.sqrt((Xc ** 2).sum(1) * (yc ** 2).sum())

def line_pairs(lines):
    """All (i, j) item pairs sharing a source line: (pi, pj, pg) with pg = line-group index 0..G-1."""
    ul, inv = np.unique(lines, return_inverse=True)
    pi, pj, pg = [], [], []
    for g in range(len(ul)):
        ix = np.flatnonzero(inv == g)
        a, b = np.triu_indices(len(ix), 1)
        pi.append(ix[a]); pj.append(ix[b]); pg.append(np.full(len(a), g))
    cat = lambda v: np.concatenate(v) if v else np.array([], int)  # noqa: E731
    return cat(pi), cat(pj), cat(pg), len(ul)


def acc_vec(lab, X, pairs, w=None):
    """Item-grouped untied pairwise accuracy of each metric row of X against lab (NaN = unlabelled item): per source
    line, mean over pairs the humans did not tie (metric tie = 1/2); then mean over lines (weights w per line, e.g.
    bootstrap multiplicities). Same definition as amanamt.pairwise.ItemPairs.acc_untied."""
    pi, pj, pg, G = pairs
    dl = lab[pi] - lab[pj]
    use = np.isfinite(dl) & (dl != 0)
    pi, pj, pg, dl = pi[use], pj[use], pg[use], dl[use]
    dX = X[:, pi] - X[:, pj]
    sc = np.where(dX == 0, 0.5, (np.sign(dX) == np.sign(dl)).astype(float))
    n = np.bincount(pg, minlength=G).astype(float)
    w = np.ones(G) if w is None else np.asarray(w, float)
    rows = (n > 0) & (w > 0)
    per = np.stack([np.bincount(pg, weights=r, minlength=G) for r in sc])[:, rows] / n[rows]
    return per @ w[rows] / w[rows].sum()


def means(ann, item, score, nitem, keep=None):
    sel = np.ones(len(ann), bool) if keep is None else keep[ann]
    tot = np.bincount(item[sel], score[sel], minlength=nitem); cnt = np.bincount(item[sel], minlength=nitem)
    with np.errstate(invalid="ignore", divide="ignore"):
        return tot / np.where(cnt > 0, cnt, np.nan)

split_rows, cross_rows = [], []
def write_outputs():
    for name, rows in (("da_split_half", split_rows), ("da_cross_pool", cross_rows)):
        if rows:
            with open(ROOT / "results" / f"{name}{SUFFIX}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

for year in YEARS:
    cells = collections.defaultdict(list)   # (campaign, pool, lp, protocol) -> [(ann, system, line, score)]
    with gzip.open(B / "da_judgments.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["year"] != str(year) or r["primary"] != "1" or r["type"] not in ("SYSTEM", "REPEAT"):
                continue
            for s in r["system"].split("+"):
                if not is_ref(s):
                    cells[(r["campaign"], r["pool"], r["lp"], r["protocol"])].append(
                        (r["annotator"], s, int(r["item"]), float(r["score"])))
    need = {k[2] for k in cells}
    M = collections.defaultdict(dict)   # lp -> metric -> {(system, line): score}
    with gzip.open(B / "metric_scores" / f"wmt{year % 100:02d}.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["lp"] in need and r["testset"] == f"newstest{year}" and r["score"] != "" and not EXCLUDE.match(r["metric"]):
                M[r["lp"]].setdefault(r["metric"], {})[(r["system"], int(r["seg"]))] = float(r["score"])
    M = {lp: canonicalize_systems(m) for lp, m in M.items()}
    full = {}
    for ck, rows in sorted(cells.items()):
        camp, pool, lp, proto = ck
        mets = M.get(lp)
        if not mets:
            continue
        mapn = name_mapper({s for d in mets.values() for s, _ in d})
        rows = [(a, mapn(s), ln, v) for a, s, ln, v in rows if mapn(s)]
        items = sorted({(s, ln) for _, s, ln, _ in rows})
        keep = sorted(m for m, d in mets.items() if sum(x in d for x in items) >= COVER * len(items))
        if len(keep) < 3:
            continue
        items = [x for x in items if all(x in mets[m] for m in keep)]
        iidx = {x: i for i, x in enumerate(items)}
        rows = [r for r in rows if (r[1], r[2]) in iidx]
        if len(items) < 50:
            continue
        aidx = {}
        ann = np.array([aidx.setdefault(a, len(aidx)) for a, _, _, _ in rows])
        item = np.array([iidx[(s, ln)] for _, s, ln, _ in rows]); score = np.array([v for *_, v in rows])
        sign = np.array([-1.0 if LOWER_BETTER.search(m) else 1.0 for m in keep])
        X = np.array([[mets[m][x] for x in items] for m in keep]) * sign[:, None]
        L = means(ann, item, score, len(items))
        pairs = line_pairs(np.array([ln for _, ln in items])) if STAT == "acc_untied" else None
        vec = (lambda lab, w=None, X=X, pairs=pairs: acc_vec(lab, X, pairs, w)) if STAT == "acc_untied" else None
        fullvec = vec(L) if vec else corr_vec(L, X)
        full[ck] = (keep, items, L, X, fullvec)
        taus = []
        if len(aidx) >= 4:
            for _ in range(NSPLIT):
                inA = np.zeros(len(aidx), bool); inA[rng.permutation(len(aidx))[: len(aidx) // 2]] = True
                vecs = []
                for half in (inA, ~inA):
                    H = means(ann, item, score, len(items), half); ok = np.isfinite(H)
                    vecs.append(vec(H) if vec else corr_vec(H[ok], X[:, ok]))
                taus.append(kendalltau(*vecs).statistic)
        taus = np.array(taus, float)
        split_rows.append(dict(year=year, campaign=camp, pool=pool, lp=lp, protocol=proto, stat=STAT,
                               n_annotators=len(aidx), n_items=len(items), n_lines=len({ln for _, ln in items}),
                               n_systems=len({s for s, _ in items}), n_metrics=len(keep),
                               n_flipped=int((sign < 0).sum()),
                               split_half_tau_mean=round(float(np.nanmean(taus)), 4) if len(taus) else "",
                               lo=round(float(np.nanquantile(taus, .025)), 4) if len(taus) else "",
                               hi=round(float(np.nanquantile(taus, .975)), 4) if len(taus) else "",
                               n_splits=len(taus)))
        print(split_rows[-1], flush=True)
    # crowd vs researcher, same year / lp / protocol
    for ck, (k1, it1, L1, X1, _) in full.items():
        camp, pool, lp, proto = ck
        if pool != "crowd-mturk":
            continue
        for ck2, (k2, it2, L2, X2, _) in full.items():
            if ck2[1] != "researcher" or ck2[2:] != (lp, proto):
                continue
            common = [m for m in k1 if m in k2]
            shared = sorted(set(it1) & set(it2))
            if len(common) < 3 or len({ln for _, ln in shared}) < 10:
                continue
            p1 = {x: i for i, x in enumerate(it1)}; p2 = {x: i for i, x in enumerate(it2)}
            i1 = np.array([p1[x] for x in shared]); i2 = np.array([p2[x] for x in shared])
            c1 = [k1.index(m) for m in common]
            A, Bv, Xs = L1[i1], L2[i2], X1[c1][:, i1]
            lines = np.array([ln for _, ln in shared]); ul = np.unique(lines)
            by_line = {l: np.where(lines == l)[0] for l in ul}
            if STAT == "acc_untied":
                pairs = line_pairs(lines)   # line groups are in np.unique order, i.e. ul's order
                point = kendalltau(acc_vec(A, Xs, pairs), acc_vec(Bv, Xs, pairs)).statistic
            else:
                point = kendalltau(corr_vec(A, Xs), corr_vec(Bv, Xs)).statistic
            bs = []
            for _ in range(B_CROSS):
                draw = rng.choice(len(ul), len(ul), replace=True)
                if STAT == "acc_untied":
                    w = np.bincount(draw, minlength=len(ul))
                    bs.append(kendalltau(acc_vec(A, Xs, pairs, w), acc_vec(Bv, Xs, pairs, w)).statistic)
                    continue
                sel = np.concatenate([by_line[ul[d]] for d in draw])
                bs.append(kendalltau(corr_vec(A[sel], Xs[:, sel]), corr_vec(Bv[sel], Xs[:, sel])).statistic)
            cross_rows.append(dict(year=year, lp=lp, protocol=proto, crowd=camp, researcher=ck2[0], stat=STAT,
                                   n_metrics=len(common), n_shared_items=len(shared), n_shared_lines=len(ul),
                                   tau_b=round(float(point), 4),
                                   ci_lo=round(float(np.nanquantile(bs, .025)), 4) if bs else "",
                                   ci_hi=round(float(np.nanquantile(bs, .975)), 4) if bs else "", n_boot=B_CROSS))
            print(cross_rows[-1], flush=True)
    write_outputs()
    print(f"year {year} done", flush=True)
write_outputs()
