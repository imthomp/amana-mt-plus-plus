import numpy as np

from amanamt.early import tau_like
from amanamt.labelsources import PairSource, ScalarSource, scalar_gold, screen_pairs
from amanamt.pairwise import ItemPairs


def test_scalar_gold_means_and_missing():
    g = scalar_gold([0, 0, 1], [0, 0, 1], [1.0, 3.0, 5.0], 2, 3)
    assert g[0, 0] == 2.0 and g[1, 1] == 5.0
    assert np.isnan(g[0, 1]) and np.isnan(g[1, 2])


def test_screen_pairs_skips_ties_and_blanks():
    a, s, b, w = screen_pairs([("x", 4, [(0, 1), (1, 3), (2, 3), (3, -1)])])
    assert sorted(zip(b.tolist(), w.tolist(), strict=True)) == [(0, 1), (0, 2)]
    assert set(s.tolist()) == {4} and set(a.tolist()) == {"x"}


def test_pair_source_matches_tau_like_and_counts_ties_discordant():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3, 4, 6)); X[1, 0, 2] = X[1, 1, 2]          # one metric tie
    src = PairSource(["a"] * 5, [2, 2, 3, 5, 0], [0, 2, 1, 3, 0], [1, 3, 0, 2, 3], 6)
    D = (X[:, src.better, src.line] - X[:, src.worse, src.line]).T
    assert np.allclose(src.stat(X), tau_like(D, np.ones(5, bool)))
    assert src.stat(X)[1] == tau_like(D, np.ones(5, bool))[1]


def test_pair_source_counts_equal_duplicated_segments():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(2, 3, 4))
    src = PairSource(["a", "b", "a"], [0, 1, 3], [0, 1, 2], [1, 2, 0], 4)
    counts = np.array([2, 0, 0, 1])
    dup = PairSource(["a", "a", "a"], [0, 0, 3], [0, 0, 2], [1, 1, 0], 4)
    assert np.allclose(src.stat(X, counts), dup.stat(X))


def test_pair_source_annotator_subset_and_restrict():
    X = np.arange(2 * 3 * 2, dtype=float).reshape(2, 3, 2)
    src = PairSource(["a", "b"], [0, 1], [2, 0], [0, 2], 2)
    assert np.allclose(src.stat(X, ann_subset={"a"}), [1.0, 1.0])
    assert np.allclose(src.stat(X, ann_subset={"b"}), [-1.0, -1.0])
    r = src.restrict({(2, 0), (0, 0)})
    assert len(r.line) == 1 and r.annotators().tolist() == ["a"]


def test_scalar_source_equals_itempairs_on_mean_gold():
    rng = np.random.default_rng(2)
    n_sys, n_seg = 4, 5
    sys_idx = rng.integers(0, n_sys, 40); line = rng.integers(0, n_seg, 40); sc = rng.normal(size=40)
    ann = rng.choice(["a", "b", "c"], 40)
    X = rng.normal(size=(2, n_sys, n_seg))
    src = ScalarSource(ann, sys_idx, line, sc, n_sys, n_seg)
    gold = scalar_gold(sys_idx, line, sc, n_sys, n_seg)
    want = [ItemPairs(gold, x).acc_untied() for x in X]
    assert np.allclose(src.stat(X), want)
    m = ann == "a"
    gold_a = scalar_gold(sys_idx[m], line[m], sc[m], n_sys, n_seg)
    assert np.allclose(src.stat(X, ann_subset={"a"}), [ItemPairs(gold_a, x).acc_untied() for x in X], equal_nan=True)
    counts = np.array([1, 0, 2, 1, 0])
    assert np.allclose(src.stat(X, counts), [ItemPairs(gold, x).acc_untied(counts) for x in X])


def test_scalar_source_restrict_and_segments():
    src = ScalarSource(["a"] * 4, [0, 1, 0, 2], [0, 0, 1, 2], [1.0, 2.0, 3.0, 4.0], 3, 3)
    assert src.segments().tolist() == [0]
    r = src.restrict({(0, 0), (0, 1)})
    assert r.outputs() == {(0, 0), (0, 1)} and r.segments().tolist() == []


def test_alias_groups_merges_spellings_with_identical_outputs_only():
    import pandas as pd

    from amanamt.labelsources import alias_groups
    o = pd.DataFrame({"system": ["KIT", "KIT", "KIT.4482", "KIT.4482", "a.1", "a.2", "online-B"],
                      "line": [0, 1, 1, 2, 0, 0, 0],
                      "key": ["k0", "k1", "k1", "k2", "x", "y", "z"]})
    c = alias_groups(o)
    assert c["KIT"] == c["KIT.4482"]
    assert c["a.1"] != c["a.2"]                 # same team, different output on a shared line
    assert c["online-B"] == "online-B"


def test_alias_groups_needs_a_shared_line():
    import pandas as pd

    from amanamt.labelsources import alias_groups
    o = pd.DataFrame({"system": ["KIT", "KIT.4482"], "line": [0, 1], "key": ["k0", "k1"]})
    c = alias_groups(o)
    assert c["KIT"] != c["KIT.4482"]
