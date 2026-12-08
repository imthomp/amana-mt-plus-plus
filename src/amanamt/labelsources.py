"""Label sources for the pre-MQM RQ1 contrasts (analysis_rules §2, §3): each source scores a set of metrics on
(system, segment) outputs with its protocol's native statistic, so two sources can be compared on matched outputs.

- ScalarSource (DA): segment label = mean of the per-worker z scores over the source's rows for that
  (system, segment); statistic = item-grouped pairwise accuracy on human-untied pairs (amanamt.pairwise
  ItemPairs.acc_untied; the RQ1 cross-protocol statistic, pre-freeze correction 2026-12-08).
- PairSource (RR): preference pairs (annotator, segment, better system, worse system) from ranking screens;
  statistic = DARR-style Kendall (Conc - Disc) / (Conc + Disc), metric ties counted as discordant (as in
  scripts/rr_reliability.py and amanamt.early.tau_like).

Both take X = metrics x systems x segments (higher = better, no NaN on the outputs used), a per-segment
multiplicity `counts` (bootstrap over source segments; default 1 each) and an optional annotator subset (split
stability). Systems and segments are integer indices into X.
"""
import numpy as np

from amanamt.pairwise import ItemPairs


def scalar_gold(sys_idx, line, score, n_sys: int, n_seg: int) -> np.ndarray:
    """n_sys x n_seg mean score; NaN where the (system, segment) has no row."""
    tot = np.zeros((n_sys, n_seg)); cnt = np.zeros((n_sys, n_seg))
    np.add.at(tot, (sys_idx, line), score)
    np.add.at(cnt, (sys_idx, line), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, tot / cnt, np.nan)


def screen_pairs(screens):
    """screens: iterable of (annotator, segment, [(system, rank), ...]) with rank 1 = best; blank (-1) ranks and
    equal ranks give no pair, nor
    does one system listed twice (two spellings merged into one index). Returns arrays (annotator, segment, better, worse)."""
    a, s, b, w = [], [], [], []
    for ann, seg, sysr in screens:
        sysr = [(x, r) for x, r in sysr if r >= 1]
        for i in range(len(sysr)):
            for j in range(i + 1, len(sysr)):
                (x1, r1), (x2, r2) = sysr[i], sysr[j]
                if r1 != r2 and x1 != x2:
                    a.append(ann); s.append(seg)
                    b.append(x1 if r1 < r2 else x2); w.append(x2 if r1 < r2 else x1)
    return np.array(a, dtype=object), np.array(s, int), np.array(b, int), np.array(w, int)


class ScalarSource:
    native = "acc_untied"

    def __init__(self, ann, sys_idx, line, score, n_sys: int, n_seg: int):
        self.ann, self.sys, self.line = np.asarray(ann, dtype=object), np.asarray(sys_idx, int), np.asarray(line, int)
        self.score, self.n_sys, self.n_seg = np.asarray(score, float), n_sys, n_seg
        self._pairs = None

    def outputs(self) -> set:
        return set(zip(self.sys.tolist(), self.line.tolist(), strict=True))

    def restrict(self, keep: set) -> "ScalarSource":
        m = np.array([(s, ln) in keep for s, ln in zip(self.sys.tolist(), self.line.tolist(), strict=True)], bool)
        return ScalarSource(self.ann[m], self.sys[m], self.line[m], self.score[m], self.n_sys, self.n_seg)

    def annotators(self) -> np.ndarray:
        return np.unique(self.ann)

    def segments(self) -> np.ndarray:
        """Segments with at least two systems labelled (the only ones that carry pairs)."""
        g = np.isfinite(scalar_gold(self.sys, self.line, self.score, self.n_sys, self.n_seg))
        return np.flatnonzero(g.sum(0) >= 2)

    def stat(self, X: np.ndarray, counts=None, ann_subset=None) -> np.ndarray:
        if ann_subset is None:
            if self._pairs is None or self._pairs[0] is not X:
                gold = scalar_gold(self.sys, self.line, self.score, self.n_sys, self.n_seg)
                self._pairs = (X, [ItemPairs(gold, np.where(np.isfinite(gold), x, np.nan)) for x in X])
            pairs = self._pairs[1]
        else:
            m = np.isin(self.ann, list(ann_subset))
            gold = scalar_gold(self.sys[m], self.line[m], self.score[m], self.n_sys, self.n_seg)
            pairs = [ItemPairs(gold, np.where(np.isfinite(gold), x, np.nan)) for x in X]
        return np.array([p.acc_untied(counts) for p in pairs])


class PairSource:
    native = "darr_kendall_ties_disc"

    def __init__(self, ann, line, better, worse, n_seg: int):
        self.ann, self.line = np.asarray(ann, dtype=object), np.asarray(line, int)
        self.better, self.worse, self.n_seg = np.asarray(better, int), np.asarray(worse, int), n_seg
        self._D = None

    def outputs(self) -> set:
        return set(zip(self.better.tolist(), self.line.tolist(), strict=True)) | set(zip(self.worse.tolist(), self.line.tolist(), strict=True))

    def restrict(self, keep: set) -> "PairSource":
        m = np.array([(b, ln) in keep and (w, ln) in keep
                      for b, w, ln in zip(self.better.tolist(), self.worse.tolist(), self.line.tolist(), strict=True)], bool)
        return PairSource(self.ann[m], self.line[m], self.better[m], self.worse[m], self.n_seg)

    def annotators(self) -> np.ndarray:
        return np.unique(self.ann)

    def segments(self) -> np.ndarray:
        return np.unique(self.line)

    def stat(self, X: np.ndarray, counts=None, ann_subset=None) -> np.ndarray:
        if self._D is None or self._D[0] is not X:
            self._D = (X, X[:, self.better, self.line] - X[:, self.worse, self.line])   # metrics x pairs
        D = self._D[1]
        w = np.ones(len(self.line)) if counts is None else np.asarray(counts, float)[self.line]
        if ann_subset is not None:
            w = w * np.isin(self.ann, list(ann_subset))
        n = w.sum()
        if n == 0:
            return np.full(len(X), np.nan)
        return (2 * ((D > 0) * w).sum(1) - n) / n


def alias_groups(outputs) -> dict:
    """{system name: canonical name} for one (test set, pair) of Layer B outputs (columns system, line, key).
    Label tables spell some systems differently across sources (WMT16 RR 'KIT.4482', DA 'KIT'); Layer B holds
    each spelling with the lines its source judged. Two names are one system if they agree after dropping a
    trailing submission id and their output texts (keys) are identical on every line both cover (>= 1 line).
    Names that share a base but differ on a common line (two submissions of one team) stay separate."""
    import re
    by = {s: dict(zip(g.line.tolist(), g.key.tolist(), strict=True)) for s, g in outputs.groupby("system")}
    canon = {s: s for s in by}
    base = {}
    for s in sorted(by):
        base.setdefault(re.sub(r"\.\d+$", "", s), []).append(s)
    for names in base.values():
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                ca, cb = canon[a], canon[b]
                if ca == cb:
                    continue
                common = by[a].keys() & by[b].keys()
                if common and all(by[a][ln] == by[b][ln] for ln in common):
                    for s, c in canon.items():
                        if c == cb:
                            canon[s] = ca
    return canon
