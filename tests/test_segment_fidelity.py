import importlib.util
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "segment_fidelity", Path(__file__).resolve().parents[1] / "scripts" / "segment_fidelity.py")
sf = importlib.util.module_from_spec(spec); sys.modules["segment_fidelity"] = sf; spec.loader.exec_module(sf)


def test_mqm_variants_are_not_cheap_protocols():
    # regression 2026-12-08: WMT22 en-ru mqm.unb (Unbabel expert MQM) was compared as if it were a cheap protocol
    assert sf.cheap_protocols({"mqm": 0, "mqm.unb": 0, "wmt-appraise-z": 0, "esa-authors-1": 0}) == \
        ["wmt-appraise-z", "esa-authors-1"]


def test_acc_ci_identical_labels_is_one():
    rng = np.random.default_rng(0)
    g = rng.normal(size=(5, 40))
    point, lo, hi = sf.acc_ci(g, g.copy(), np.arange(40), rng, 50)
    assert point == 1.0 and lo == 1.0 and hi == 1.0


def test_acc_ci_reversed_labels_is_zero():
    rng = np.random.default_rng(1)
    g = rng.normal(size=(5, 40))
    assert sf.acc_ci(g, -g, np.arange(40), rng, 20)[0] == 0.0
