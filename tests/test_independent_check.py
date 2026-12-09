import importlib.util
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "independent_check_rq1", Path(__file__).resolve().parents[1] / "scripts" / "independent_check_rq1.py")
ic = importlib.util.module_from_spec(spec); sys.modules["independent_check_rq1"] = ic; spec.loader.exec_module(ic)


def test_vectorised_equals_loop_with_ties_and_nans():
    rng = np.random.default_rng(3)
    g = rng.integers(0, 4, size=(6, 30)).astype(float); m = rng.integers(0, 3, size=(6, 30)).astype(float)
    g[rng.random(g.shape) < .15] = np.nan; m[rng.random(m.shape) < .1] = np.nan
    assert abs(ic.untied_acc(g, m) - ic.untied_acc_loop(g, m)) < 1e-12


def test_matches_pipeline_definition():
    from amanamt.pairwise import ItemPairs
    rng = np.random.default_rng(4)
    g = rng.integers(0, 5, size=(7, 40)).astype(float); m = rng.normal(size=(7, 40)); m[0, :5] = m[1, :5]
    g[rng.random(g.shape) < .1] = np.nan
    assert abs(ic.untied_acc(g, m) - ItemPairs(g, np.where(np.isfinite(g), m, np.nan)).acc_untied()) < 1e-12
