"""Split-half reliability of relative-ranking (RR) metric rankings, and researcher-vs-crowd
agreement, for WMT09 and WMT11-16 (benchmark years; WMT06-08 have no metric scores; WMT10 needs
its document/segment join, done separately).

Human preferences: from each ranking screen (group), every pair of non-reference systems whose
ranks differ (rank -1 = blank, skipped; ties skipped, as in WMT DARR). Lower rank = better (all
years here; WMT07, where higher = better, has no metric scores).
Metric score per label source: WMT Kendall-like tau = (Conc - Disc) / (Conc + Disc) over the
source's preference pairs, metric ties counted as Discordant (WMT17 DARR convention).
Metric orientation: declared (LOWER_BETTER name families), never inferred from data; a
label-free Spearman check against an anchor metric (BLEU / Meteor / chrF) flags conflicts for
manual checking against the metrics-task papers. Oracle and random baselines are excluded.
Cell = year x task x domain x lp x pool. Common metric set per cell: metrics scoring >= 98% of
the judged (system, item) pairs; preference pairs then kept only if every kept metric scores both
outputs. Systems without metric scores are dropped (results/join_check_early.csv lists them).
Split-half: annotators randomly halved (NSPLIT); tau_b between halves' metric vectors.
Cross-pool (researcher vs crowd-mturk, same year/task/domain/lp): tau_b between full vectors,
bootstrap over source items (B_CROSS).
Writes results/rr_split_half.csv, results/rr_cross_pool.csv.
Usage: python -I rr_reliability.py <early_judgments.csv.gz> <metric_scores dir> [nsplit] [b_cross] [years]
"""
import collections, csv, gzip, itertools, re, sys
from pathlib import Path
import numpy as np
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[1]
EJ, MS = Path(sys.argv[1]), Path(sys.argv[2])
NSPLIT = int(sys.argv[3]) if len(sys.argv) > 3 else 200
B_CROSS = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
YEARS = [int(y) for y in sys.argv[5].split(",")] if len(sys.argv) > 5 else [2009, 2011, 2012, 2013, 2014, 2015, 2016]
SEED, STAT = 20261202, "darr_kendall_ties_disc"
ANCHOR = re.compile(r"^(BLEU|bleu|sentBLEU|Meteor|METEOR|meteor|chrF|CHRF)", re.I)
# Orientation is DECLARED, not inferred: error-rate families are lower-is-better; all other
# metrics higher-is-better. The anchor correlation only flags conflicts for checking against the
# metrics-task papers (column orientation_conflicts); nothing is flipped on correlation.
LOWER_BETTER = re.compile(r"^(TER|TERp|WER|PER|CDER|wcd|CharacTER|ITER)|ErrCats|BlockErr", re.I)
# Not metrics of translation quality to rank: oracle built from human judgments (circular),
# random baselines, and a leaked header row.
EXCLUDE = re.compile(r"^(Oracle|random\d*|metric)$", re.I)
rng = np.random.default_rng(SEED)

def testset(year, task, domain):
    if domain == "news-discussion": return f"newsdiscusstest{year}"
    if task in ("news", "shared"): return f"newstest{year}"
    if task == "system-combination": return f"newssyscombtest{year}"
    if task.startswith("featured-haitian"): return f"HCsyscombtest{year}.ht{domain}"
    return None

def key(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())

def tau_like(D, sel):
    """D: pairs x metrics score differences (better - worse); sel: boolean over pairs."""
    d = D[sel]
    c = (d > 0).sum(0); n = len(d)
    return (2 * c - n) / max(n, 1)   # (Conc - Disc) / (Conc + Disc), ties count as Disc

split_rows, cross_rows = [], []
for year in YEARS:
    # human preference pairs per cell
    screens = collections.defaultdict(list)
    with gzip.open(EJ, "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["year"] != str(year) or r["protocol"] != "rr" or r["is_ref"] == "1":
                continue
            ts = testset(year, r["task"], r["domain"])
            if ts is None or r["score"] in ("", "-1"):
                continue
            screens[(r["task"], r["domain"], r["lp"], r["pool"], ts, r["group"], r["annotator"], int(r["item"]))].append(
                (r["system"], int(r["score"])))
    cells = collections.defaultdict(list)   # (task, domain, lp, pool, ts) -> [(ann, item, better, worse)]
    for (task, dom, lp, pool, ts, g, ann, item), sysr in screens.items():
        for (s1, r1), (s2, r2) in itertools.combinations(sysr, 2):
            if r1 != r2:
                cells[(task, dom, lp, pool, ts)].append((ann, item, s1, s2) if r1 < r2 else (ann, item, s2, s1))
    # metric scores needed
    need = {(c[2], c[4]) for c in cells}
    M = collections.defaultdict(dict)   # (lp, ts) -> metric -> {(system, seg): score}
    with gzip.open(MS / f"wmt{year % 100:02d}.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if (r["lp"], r["testset"]) in need and r["score"] != "":
                M[(r["lp"], r["testset"])].setdefault(r["metric"], {})[(r["system"], int(r["seg"]))] = float(r["score"])
    full = {}
    for ck, pairs in sorted(cells.items()):
        task, dom, lp, pool, ts = ck
        mets = M.get((lp, ts), {})
        if not mets:
            continue
        msys = {s for d in mets.values() for s, _ in d}
        by_key = {key(s): s for s in msys}
        mapn = lambda s: s if s in msys else by_key.get(key(s))
        pairs = [(a, i, mapn(b), mapn(w)) for a, i, b, w in pairs if mapn(b) and mapn(w)]
        if len(pairs) < 100:
            continue
        judged = {(b, i) for _, i, b, _ in pairs} | {(w, i) for _, i, _, w in pairs}
        keep = sorted(m for m, d in mets.items() if not EXCLUDE.match(m)
                      and sum(x in d for x in judged) >= 0.98 * len(judged))
        if len(keep) < 3:
            continue
        pairs = [p for p in pairs if all((p[2], p[1]) in mets[m] and (p[3], p[1]) in mets[m] for m in keep)]
        # label-free orientation against an anchor metric
        anchor = next((m for m in keep if ANCHOR.match(m)), None)
        items = sorted(judged)
        sign = {m: -1 if LOWER_BETTER.search(m) else 1 for m in keep}
        conflicts = []
        for m in keep:
            if anchor is None or m == anchor:
                continue
            xs = [(mets[m][x], mets[anchor][x]) for x in items if x in mets[m] and x in mets[anchor]]
            rho = spearmanr(*zip(*xs)).statistic if len(xs) > 10 else 1
            if rho * sign[m] < 0:
                conflicts.append(f"{m}:{rho:.2f}")
        D = np.array([[sign[m] * (mets[m][(b, i)] - mets[m][(w, i)]) for m in keep] for _, i, b, w in pairs])
        anns = np.array([a for a, _, _, _ in pairs]); uann = np.unique(anns)
        itm = np.array([i for _, i, _, _ in pairs])
        fullvec = tau_like(D, np.ones(len(pairs), bool))
        full[ck] = (keep, D, itm, fullvec)
        taus = []
        if len(uann) >= 4:
            for _ in range(NSPLIT):
                A = set(rng.permutation(uann)[: len(uann) // 2]); inA = np.isin(anns, list(A))
                taus.append(kendalltau(tau_like(D, inA), tau_like(D, ~inA)).statistic)
        taus = np.array(taus, float)
        split_rows.append(dict(year=year, task=task, domain=dom, lp=lp, pool=pool, testset=ts, stat=STAT,
                               n_annotators=len(uann), n_pairs=len(pairs), n_items=len(set(itm)),
                               n_metrics=len(keep), anchor=anchor or "", n_flipped=sum(v < 0 for v in sign.values()),
                               flipped="|".join(m for m in keep if sign[m] < 0),
                               orientation_conflicts="|".join(conflicts),
                               split_half_tau_mean=round(float(np.nanmean(taus)), 4) if len(taus) else "",
                               lo=round(float(np.nanquantile(taus, .025)), 4) if len(taus) else "",
                               hi=round(float(np.nanquantile(taus, .975)), 4) if len(taus) else "",
                               n_splits=len(taus)))
        print(split_rows[-1], flush=True)
    # researcher vs crowd within the same year/task/domain/lp
    for (task, dom, lp, pool, ts), (k1, D1, i1, v1) in full.items():
        if pool != "researcher":
            continue
        other = (task, dom, lp, "crowd-mturk", ts)
        if other not in full:
            continue
        k2, D2, i2, v2 = full[other]
        common = [m for m in k1 if m in k2]
        if len(common) < 3:
            continue
        c1 = [k1.index(m) for m in common]; c2 = [k2.index(m) for m in common]
        point = kendalltau(v1[c1], v2[c2]).statistic
        items = np.union1d(i1, i2); bs = []
        idx1 = collections.defaultdict(list); idx2 = collections.defaultdict(list)
        for j, it in enumerate(i1): idx1[it].append(j)
        for j, it in enumerate(i2): idx2[it].append(j)
        for _ in range(B_CROSS):
            draw = rng.choice(items, len(items), replace=True)
            s1 = np.concatenate([idx1[it] for it in draw if it in idx1] or [np.array([], int)]).astype(int)
            s2 = np.concatenate([idx2[it] for it in draw if it in idx2] or [np.array([], int)]).astype(int)
            a = ((D1[s1][:, c1] > 0).sum(0) * 2 - len(s1)) / max(len(s1), 1)
            b = ((D2[s2][:, c2] > 0).sum(0) * 2 - len(s2)) / max(len(s2), 1)
            bs.append(kendalltau(a, b).statistic)
        cross_rows.append(dict(year=year, task=task, domain=dom, lp=lp, testset=ts, stat=STAT, n_metrics=len(common),
                               n_pairs_researcher=len(D1), n_pairs_crowd=len(D2), tau_b=round(float(point), 4),
                               ci_lo=round(float(np.nanquantile(bs, .025)), 4), ci_hi=round(float(np.nanquantile(bs, .975)), 4),
                               n_boot=B_CROSS))
        print(cross_rows[-1], flush=True)

for name, rows in (("rr_split_half.csv", split_rows), ("rr_cross_pool.csv", cross_rows)):
    if rows:
        with open(ROOT / "results" / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
