import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.pairwise import ItemPairs  # noqa: E402


def mtme_acc23_item(gold, metric):
    """Direct transcription of mt-metrics-eval's tau_optimization loop (acc_23, rows = items, sample_rate 1)."""
    rows = {}
    pairs = []
    for c in range(gold.shape[1]):
        vals = [(g, m) for g, m in zip(gold[:, c], metric[:, c], strict=True) if np.isfinite(g) and np.isfinite(m)]
        for (g1, m1), (g2, m2) in combinations(vals, 2):
            h = np.sign(g1 - g2)
            mm = np.sign(m1 - m2)
            st = [0, 0]  # [correct, total] at eps=0 (metric tie only if equal)
            st[0] = int((h == 0 and mm == 0) or (h != 0 and mm == h)); st[1] = 1
            tie = int(h == 0)
            pairs.append((abs(m1 - m2), c, st[0], tie))
            rows.setdefault(c, [0, 0])
            rows[c][0] += st[0]; rows[c][1] += 1
    if not rows:
        return float("nan")
    total = sum(a / n for a, n in rows.values())
    thresholds, taus = [0.0], [total / len(rows)]
    for d, c, cor, tie in sorted(pairs, key=lambda p: p[0]):
        a, n = rows[c]
        total -= a / n
        rows[c][0] = a - cor + tie
        total += rows[c][0] / n
        if thresholds[-1] == d:
            taus[-1] = total / len(rows)
        else:
            thresholds.append(d); taus.append(total / len(rows))
    i = int(np.nanargmax(taus))
    return taus[i], thresholds[i]


def _rand(rng, n_sys=6, n_seg=9):
    g = rng.integers(0, 4, (n_sys, n_seg)).astype(float)       # many human ties
    m = np.round(rng.normal(size=(n_sys, n_seg)), 1)            # some metric ties
    g[rng.random(g.shape) < .15] = np.nan
    m[rng.random(m.shape) < .1] = np.nan
    return g, m


def test_matches_mtme_transcription():
    rng = np.random.default_rng(0)
    for _ in range(200):
        g, m = _rand(rng)
        acc, eps = ItemPairs(g, m).acc()
        ref_acc, ref_eps = mtme_acc23_item(g, m)
        assert np.isclose(acc, ref_acc), (acc, ref_acc)   # eps can differ only between equally good thresholds


def test_bootstrap_counts_equal_duplicated_columns():
    rng = np.random.default_rng(1)
    for _ in range(50):
        g, m = _rand(rng)
        draw = rng.integers(0, g.shape[1], g.shape[1])
        counts = np.bincount(draw, minlength=g.shape[1])
        acc, _ = ItemPairs(g, m).acc(counts)
        ref, _ = mtme_acc23_item(g[:, draw], m[:, draw])
        assert np.isclose(acc, ref)


def test_perfect_and_empty():
    g = np.array([[1., 2.], [2., 1.], [3., 3.]])
    assert np.isclose(ItemPairs(g, g * 10).acc()[0], 1.0)
    # Unique optimum: human ties a pair the metric separates by 0.5; tying at eps=0.5 fixes it, 1.0 breaks a pair.
    gold = np.array([[1.], [1.], [3.]])
    met = np.array([[1.], [1.5], [2.5]])
    acc, eps = ItemPairs(gold, met).acc()
    assert np.isclose(acc, 1.0) and eps == 0.5
    assert np.isnan(ItemPairs(np.full((2, 2), np.nan), np.ones((2, 2))).acc()[0])


def _untied_brute(gold, metric):
    accs = []
    for c in range(gold.shape[1]):
        v = [(g, m) for g, m in zip(gold[:, c], metric[:, c], strict=True) if np.isfinite(g) and np.isfinite(m)]
        sc = [0.5 if m1 == m2 else float(np.sign(m1 - m2) == np.sign(g1 - g2))
              for (g1, m1), (g2, m2) in combinations(v, 2) if g1 != g2]
        if sc:
            accs.append(np.mean(sc))
    return np.mean(accs) if accs else float("nan")


def test_acc_untied_matches_brute_force_and_bootstrap():
    rng = np.random.default_rng(2)
    for _ in range(100):
        g, m = _rand(rng)
        ip = ItemPairs(g, m)
        assert np.isclose(ip.acc_untied(), _untied_brute(g, m))
        draw = rng.integers(0, g.shape[1], g.shape[1])
        assert np.isclose(ip.acc_untied(np.bincount(draw, minlength=g.shape[1])), _untied_brute(g[:, draw], m[:, draw]))


def test_acc_untied_ignores_human_ties_and_halves_metric_ties():
    gold = np.array([[1.], [1.], [2.]])     # pair (0,1) human-tied: ignored
    met = np.array([[5.], [0.], [5.]])      # (0,2) metric tie -> 0.5; (1,2) correct -> 1
    assert np.isclose(ItemPairs(gold, met).acc_untied(), 0.75)
