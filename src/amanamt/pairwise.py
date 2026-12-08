"""Item-grouped pairwise accuracy with tie calibration (acc_eq; Deutsch et al. 2023, arXiv 2305.14324): RQ1's
primary statistic for scalar protocols (analysis_rules §10.6), as WMT has used since 2023.

Semantics follow mt-metrics-eval (stats.KendallWithTiesOpt, variant "acc23", average_by="item";
tau_optimization.py at commit 68a481a, read but not executed here):
- an item is a source segment (a column of the systems x segments matrices); its pairs are all pairs of systems
  with both a human and a metric score there; items with no pair are skipped;
- with tie threshold eps, a pair is correct if the human scores tie and |metric diff| <= eps, or the human scores
  differ and the metric orders the pair the same way with |metric diff| > eps;
- accuracy = mean over items of the per-item share of correct pairs; eps is chosen from {0} and the observed
  |metric diff| values to maximise it (smallest such eps), i.e. calibrated on the data being scored.
acc_untied (cross-protocol RQ1 statistic, pre-freeze correction 2026-12-08): see ItemPairs.acc_untied.
Bootstrap support: `acc(counts)` weights items by how often a resample drew them, which equals scoring the
resampled matrix with duplicated columns, without re-enumerating pairs.
"""
import numpy as np


class ItemPairs:
    def __init__(self, gold: np.ndarray, metric: np.ndarray):
        """gold, metric: systems x segments; NaN = missing."""
        if gold.shape != metric.shape:
            raise ValueError("gold and metric shapes differ")
        n_sys, n_seg = gold.shape
        ii, jj = np.triu_indices(n_sys, 1)
        ok = np.isfinite(gold) & np.isfinite(metric)
        pair_ok = ok[ii] & ok[jj]                                   # pairs x segments
        p_idx, col = np.nonzero(pair_ok)
        gi, gj = gold[ii[p_idx], col], gold[jj[p_idx], col]
        mi, mj = metric[ii[p_idx], col], metric[jj[p_idx], col]
        h, m = np.sign(gi - gj), np.sign(mi - mj)
        d = np.abs(mi - mj)
        c0 = ((h != 0) & (m == h)).astype(float)                    # correct when not tied by eps
        c1 = (h == 0).astype(float)                                 # correct when tied by eps
        # acc_untied: human-untied pairs only, metric tie = 1/2 (a random tie-break), no calibration
        u = h != 0
        self.u_col, self.u_score = col[u], np.where(m[u] == 0, 0.5, (m[u] == h[u]).astype(float))
        self.u_n = np.bincount(self.u_col, minlength=n_seg)
        order = np.argsort(d, kind="stable")
        self.n_seg = n_seg
        self.col, self.d = col[order], d[order]
        self.c0, self.delta = c0[order], (c1 - c0)[order]
        self.n_pairs = np.bincount(col, minlength=n_seg)            # pairs per item
        last = np.r_[self.d[1:] != self.d[:-1], True] if len(self.d) else np.zeros(0, bool)   # end of each run of equal diffs
        self.ends, self.eps_values = np.nonzero(last)[0], self.d[last]

    def acc(self, counts: np.ndarray | None = None) -> tuple[float, float]:
        """(accuracy, eps). counts: per-segment multiplicity (bootstrap), default 1 each."""
        k = np.ones(self.n_seg) if counts is None else np.asarray(counts, dtype=float)
        rows = (self.n_pairs > 0) & (k > 0)
        if not rows.any():
            return float("nan"), float("nan")
        w_col = np.zeros(self.n_seg)
        w_col[rows] = k[rows] / (k[rows].sum() * self.n_pairs[rows])
        w = w_col[self.col]
        base = float(w @ self.c0)                                   # eps < every diff: no metric ties
        cum = np.cumsum(w * self.delta)[self.ends]                  # eps = each distinct diff
        cand_eps = np.r_[0.0, self.eps_values]
        cand_acc = np.r_[base + (cum[0] if self.eps_values[0] == 0 else 0.0), base + cum]
        best = int(np.argmax(cand_acc >= cand_acc.max() - 1e-12))   # smallest eps at the max, robust to float noise
        return float(cand_acc[best]), float(cand_eps[best])

    def acc_untied(self, counts: np.ndarray | None = None) -> float:
        """Item-grouped pairwise accuracy on pairs the humans did not tie; a metric tie scores 1/2. No tie
        calibration, so the statistic scores the same decision under every label source (cross-protocol RQ1
        comparisons: MQM ties ~half of all pairs, DA almost none; research log 2026-12-08)."""
        k = np.ones(self.n_seg) if counts is None else np.asarray(counts, dtype=float)
        rows = (self.u_n > 0) & (k > 0)
        if not rows.any():
            return float("nan")
        per_item = np.bincount(self.u_col, weights=self.u_score, minlength=self.n_seg)[rows] / self.u_n[rows]
        return float(np.average(per_item, weights=k[rows]))
