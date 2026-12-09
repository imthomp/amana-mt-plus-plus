import importlib.util
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "segment_budget", Path(__file__).resolve().parents[1] / "scripts" / "segment_budget.py")
sb = importlib.util.module_from_spec(spec); sys.modules["segment_budget"] = sb; spec.loader.exec_module(sb)


def test_gold_and_probe_are_different_rated_raters():
    rng = np.random.default_rng(0)
    R = np.full((4, 3, 5), np.nan)
    R[0, :, :] = 10; R[2, :, :] = 20          # two raters everywhere
    R[1, 0, 0] = 30                           # a third rater on one output
    R[:, 2, 4] = np.nan; R[3, 2, 4] = 40      # one output with a single rater
    for _ in range(20):
        g, p = sb.draw_gold_probe(R, rng)
        assert np.isnan(g[2, 4]) and np.isnan(p[2, 4])
        both = np.isfinite(g)
        assert (g[both] != p[both]).all()
        assert set(np.unique(g[both])) <= {10, 20, 30}
