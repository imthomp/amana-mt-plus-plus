"""The RQ3 procedure (proposal §4.2) and its comparators, as pure functions on one (test set, pair).

DRAFT 2026-12-09 for Isaac and Eric K. Ringger to confirm before the freeze: the proposal and rules fix the steps,
not these details. Every choice not fixed in notes/analysis_rules.md is a named field of Theta or a module constant,
listed in notes/rq3_procedure_design.md with its reason.

Pair data (PairData): systems x segments matrices on one fixed set of systems and segments, restricted to items MQM
labels ("For every comparison, the cheap-label and MQM rankings use the same fixed metric set, systems and
segments", proposal §4.2):
  slices  {name: labels}  cheap label sources of this test set, one per protocol x year (stratification unit)
  mqm     labels          the target
  X       {metric: scores} ranked metrics (fixed common set: finite on every MQM item)
  D       {metric: scores} D2 reference metrics (BLEU, chrF, TER), never ranked
  same    bool            output text identical to the reference (D1)
Statistic everywhere: item-grouped untied pairwise accuracy (rules §10.6), optional per-segment weights w (bootstrap).

Steps:
  1. stratify: per slice, metric scores against that slice's labels.
  2. diagnose: D1 = mean within-slice percentile of reference-identical outputs (expected near the top); flag if
     below t1. D2 = (mean agreement among the D2 metrics) - (mean agreement of D2 metrics with the slice's labels);
     flag if above t2. Flagged slices get weight 0 (mode "drop") or w_down ("down"). If every slice is flagged, all
     weights fall back to 1 (the procedure never returns nothing).
  3. out of sample: the metric set is restricted to metrics not trained on the year's labels (applies to every
     method compared, so it changes what is measured, not the comparison).
  4. calibrate: not implemented (optional in the proposal; no spans on most development cells).
  combine: metric score = weighted mean over slices of the per-slice scores; equal weight per slice.
Comparators: stratification alone = steps 1 + combine with all weights 1; pooled = per-item mean of slice labels
z-scored within slice, scored as one label source.
"""
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import kendalltau, rankdata

from .pairwise import ItemPairs

D1_MIN_ITEMS = 20   # D1 undefined (no flag) with fewer labelled reference-identical outputs


@dataclass
class PairData:
    testset: str
    lp: str
    year: int
    systems: list
    slices: dict
    mqm: np.ndarray
    X: dict
    D: dict
    same: np.ndarray


@dataclass(frozen=True)
class Theta:
    t1: float | None = None      # D1 threshold (None = D1 off)
    t2: float | None = None      # D2 threshold (None = D2 off)
    mode: str = "drop"           # "drop" | "down"
    w_down: float = 0.5

    def label(self):
        return f"t1={self.t1},t2={self.t2},{self.mode}"


@dataclass
class _Cache:
    ip: dict = field(default_factory=dict)


def _ip(cache, key, gold, pred):
    if key not in cache.ip:
        cache.ip[key] = ItemPairs(gold, np.where(np.isfinite(gold), pred, np.nan))
    return cache.ip[key]


def scores(cache, name, lab, X, mset, w=None):
    return np.array([_ip(cache, (name, m), lab, X[m]).acc_untied(w) for m in mset])


def d1(lab, same):
    """Mean percentile (0-1, higher = better) of reference-identical outputs among the slice's labelled items."""
    ok = np.isfinite(lab)
    v = lab[ok]
    if (same & ok).sum() < D1_MIN_ITEMS:
        return None
    pct = (rankdata(v, method="average") - 0.5) / len(v)   # ties share their average rank
    return float(pct[same[ok]].mean())


def d2(cache, name, lab, D, w=None):
    """Inter-reference-metric agreement minus reference-metric agreement with the slice labels."""
    ms = sorted(D)
    inter = [_ip(cache, ("D2", name, a, b), np.where(np.isfinite(lab), D[a], np.nan), D[b]).acc_untied(w)
             for a in ms for b in ms if a != b]
    hum = [_ip(cache, ("D2h", name, m), lab, D[m]).acc_untied(w) for m in ms]
    return float(np.mean(inter) - np.mean(hum))


def weights(cache, pd_: PairData, th: Theta, w=None):
    out, diag = {}, {}
    for s, lab in pd_.slices.items():
        a = d1(lab, pd_.same) if th.t1 is not None else None
        b = d2(cache, s, lab, pd_.D, w) if th.t2 is not None else None
        flag = (a is not None and a < th.t1) or (b is not None and b > th.t2)
        out[s] = (0.0 if th.mode == "drop" else th.w_down) if flag else 1.0
        diag[s] = (a, b, flag)
    if not any(out.values()):
        out = {s: 1.0 for s in out}
    return out, diag


def combined(cache, pd_: PairData, mset, wts, w=None):
    tot = sum(wts.values())
    return sum(wts[s] * scores(cache, s, lab, pd_.X, mset, w) for s, lab in pd_.slices.items()) / tot


def pooled_labels(pd_: PairData):
    zs = []
    for lab in pd_.slices.values():
        ok = np.isfinite(lab)
        z = np.full(lab.shape, np.nan)
        z[ok] = (lab[ok] - lab[ok].mean()) / (lab[ok].std() or 1.0)
        zs.append(z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # items no slice labels stay NaN
        return np.nanmean(np.stack(zs), 0)


def taus(pd_: PairData, th: Theta, mset, w=None, cache=None):
    """tau_b with the MQM ranking for the procedure, stratification alone and pooled labels."""
    cache = cache or _Cache()
    target = scores(cache, "mqm", pd_.mqm, pd_.X, mset, w)
    wts, diag = weights(cache, pd_, th, w)
    proc = combined(cache, pd_, mset, wts, w)
    strat = combined(cache, pd_, mset, {s: 1.0 for s in pd_.slices}, w)
    pool = scores(cache, "pooled", pooled_labels(pd_), pd_.X, mset, w)
    t = lambda v: float(kendalltau(v, target).statistic)  # noqa: E731
    return dict(procedure=t(proc), stratification=t(strat), pooled=t(pool)), wts, diag
