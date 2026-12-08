"""Pre-MQM label sources (WMT10-19) on Layer B: label loading, per-cell metric matrices and annotator-split stability.

Shared by scripts/rq1_premqm.py (within-year protocol contrasts) and scripts/direction_stability.py (split stability
by translation direction). Moved from rq1_premqm.py unchanged on 2026-12-08.

Sources: "rr/<pool>" (relative ranking screens from early_judgments.csv.gz), "da/<campaign>" (WMT16-18 DA rows from
da_judgments[_raw].csv.gz), "da19/<campaign>" (WMT19 DA via amanamt.wmtda.load_da, which maps items to lines and
names to mtme's spelling). Lines are 0-based throughout; references are excluded.
"""
import collections
import csv
import gzip
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

from amanamt.early import is_ref, testset
from amanamt.labelsources import PairSource, ScalarSource, alias_groups, screen_pairs

RR = {"rr/crowd-mturk": lambda r: r["pool"] == "crowd-mturk",
      "rr/researcher": lambda r: r["pool"] in ("researcher", "researcher-mostly")}
DA = {"da/sys-adequacy": lambda r: r["campaign"] == "sys" and r["protocol"] == "da-adequacy",
      "da/sys-fluency": lambda r: r["campaign"] == "sys" and r["protocol"] == "da-fluency",
      "da/sys-mturk": lambda r: r["campaign"] == "sys-mturk",
      "da/sys-appraise": lambda r: r["campaign"] == "sys-appraise",
      "da/main-crowd": lambda r: r["campaign"] == "main" and r["pool"] == "crowd-mturk",
      "da/main-researcher": lambda r: r["campaign"] == "main" and r["pool"] == "researcher"}
STAGE = {2019: "stage2_wmt19-25"}      # other years: stage1_wmt10-18
MIN_ANN = 4


def stage_of(year: int) -> str:
    return STAGE.get(year, "stage1_wmt10-18")


def load_labels(bench: Path, year: int, want: set, da_table: Path, mtme: Path) -> dict:
    """{(source, testset, lp): rows}; RR rows = (annotator, line, [(system, rank)]) per screen, DA rows =
    (annotator, system, line, score)."""
    assert 2010 <= year <= 2019, "pre-MQM benchmark years only"
    out = collections.defaultdict(list)
    if any(s.startswith("rr/") for s in want):
        screens = collections.defaultdict(list)
        with gzip.open(bench / "early_judgments.csv.gz", "rt", newline="") as f:
            for r in csv.DictReader(f):
                if r["year"] != str(year) or r["protocol"] != "rr" or r["is_ref"] == "1" or r["task"] != "news":
                    continue
                ts = testset(year, r["task"], r["domain"])
                if ts is None or r["score"] in ("", "-1"):
                    continue
                for s in want:
                    if s.startswith("rr/") and RR[s](r):
                        screens[(s, ts, r["lp"], r["group"], r["annotator"], int(r["item"]))].append(
                            (r["system"], int(r["score"])))
        for (s, ts, lp, _, ann, item), sysr in screens.items():
            out[(s, ts, lp)].append((ann, item - 1, sysr))
    if any(s.startswith("da/") for s in want):
        with gzip.open(da_table, "rt", newline="") as f:
            for r in csv.DictReader(f):
                if r["year"] != str(year) or r["type"] not in ("SYSTEM", "REPEAT"):
                    continue
                for s in want:
                    if s.startswith("da/") and DA[s](r):
                        for name in r["system"].split("+"):
                            if not is_ref(name):
                                out[(s, f"newstest{year}", r["lp"])].append(
                                    (r["annotator"], name, int(r["item"]) - 1, float(r["score"])))
    if any(s.startswith("da19/") for s in want):
        from amanamt.wmtda import load_da
        for (lp, camp, _pool), rows in load_da(da_table, year, Path(mtme) / "wmt19").items():
            if f"da19/{camp}" in want:
                out[(f"da19/{camp}", "wmt19", lp)] += [(a, x, ln - 1, v) for a, x, ln, v in rows if not is_ref(x)]
    return out


def build(src: str, rows, sidx: dict, n_seg: int):
    if src.startswith("rr/"):
        scr = [(a, ln, [(sidx[x], rk) for x, rk in sysr if x in sidx]) for a, ln, sysr in rows]
        a, s, b, w = screen_pairs(scr)
        return PairSource(a, s, b, w, n_seg)
    rows = [r for r in rows if r[1] in sidx]
    return ScalarSource([r[0] for r in rows], [sidx[r[1]] for r in rows], [r[2] for r in rows],
                        [r[3] for r in rows], len(set(sidx.values())), n_seg)


def cell_matrix(lb, metrics: list, ts: str, lp: str):
    """(sidx, systems, n_seg, X) for one test set x pair of Layer B outputs: sidx maps every system spelling to a
    canonical index (labelsources.alias_groups); X = metrics x canonical systems x segments, alias rows merged
    (identical text on shared lines, so fmax only fills gaps)."""
    o = lb.outputs[(lb.outputs.testset == ts) & (lb.outputs.lp == lp)]
    names = sorted(set(o.system))
    canon = alias_groups(o)
    systems = sorted(set(canon.values()))
    sidx = {s: systems.index(canon[s]) for s in names}
    n_seg = int(o.line.max()) + 1 if len(o) else 0
    X = np.full((len(metrics), len(systems), n_seg), np.nan)
    for k, m in enumerate(metrics):
        for s, row in zip(names, lb.matrix(m, ts, lp, names, n_seg), strict=True):
            X[k, sidx[s]] = np.fmax(X[k, sidx[s]], row)
    return sidx, systems, n_seg, X


def finite_metrics(X: np.ndarray, outputs: set) -> list:
    """Indices of metrics finite on every (system, segment) in outputs."""
    ui = np.array(sorted(outputs)).reshape(-1, 2)
    return [k for k in range(len(X)) if len(ui) and np.isfinite(X[k][ui[:, 0], ui[:, 1]]).all()]


def split_stability(src, X: np.ndarray, rng, n: int, min_ann: int = MIN_ANN) -> np.ndarray:
    """tau_b between the metric vectors of n random annotator halves (empty if fewer than min_ann annotators)."""
    anns = src.annotators()
    if len(anns) < min_ann:
        return np.array([])
    taus = []
    for _ in range(n):
        half = set(rng.permutation(anns)[: len(anns) // 2])
        taus.append(kendalltau(src.stat(X, ann_subset=half), src.stat(X, ann_subset=set(anns) - half)).statistic)
    return np.array(taus, float)
