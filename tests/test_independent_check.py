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


def test_da_split_half_acc_vec_matches_itempairs():
    import ast
    src = (Path(__file__).resolve().parents[1] / "scripts" / "da_split_half.py").read_text()
    tree = ast.parse(src)
    ns = {"np": np}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("line_pairs", "acc_vec"):
            exec(compile(ast.Module([node], []), "da_split_half", "exec"), ns)
    from amanamt.pairwise import ItemPairs
    rng = np.random.default_rng(5)
    S, N = 5, 30
    g = rng.integers(0, 4, size=(S, N)).astype(float); g[rng.random(g.shape) < .2] = np.nan
    X = rng.normal(size=(3, S, N)); X[:, 0, :4] = X[:, 1, :4]
    lines = np.tile(np.arange(N), S); lab = g.ravel(); Xf = X.reshape(3, -1)
    got = ns["acc_vec"](lab, Xf, ns["line_pairs"](lines))
    want = [ItemPairs(g, np.where(np.isfinite(g), X[k], np.nan)).acc_untied() for k in range(3)]
    assert np.allclose(got, want)
    w = rng.integers(0, 3, N)
    got_w = ns["acc_vec"](lab, Xf, ns["line_pairs"](lines), w)
    want_w = [ItemPairs(g, np.where(np.isfinite(g), X[k], np.nan)).acc_untied(w) for k in range(3)]
    assert np.allclose(got_w, want_w)
