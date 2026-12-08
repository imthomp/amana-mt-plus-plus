import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt import holdback, layerb  # noqa: E402
from amanamt.mtme import read_human  # noqa: E402


def test_holdback_refuses_wmt24_26():
    for ts in ["wmt24", "wmt25", "wmt26", "WMT24"]:
        with pytest.raises(holdback.HeldOutError):
            read_human("/nonexistent", ts, "en-de", "mqm")
    assert holdback.check("wmt23") == "wmt23"


def test_matrix_places_and_orients(tmp_path, monkeypatch):
    pytest.importorskip("mtscore")
    out = pd.DataFrame({"testset": "wmt22", "lp": "en-de", "system": ["A", "A", "B"], "line": [0, 2, 1],
                        "key": ["k1", "k2", "k3"]})
    (tmp_path / "text_stage2").mkdir()
    out.to_parquet(tmp_path / "text_stage2" / "outputs.parquet")
    for m, vals in {"TER": [10.0, 20.0, 30.0], "chrF": [1.0, 2.0, None]}.items():
        d = tmp_path / "modern_scores" / "stage2_wmt19-25" / m
        d.mkdir(parents=True)
        pd.DataFrame({"key": ["k1", "k2", "k3"], "score": vals}).to_parquet(d / "part-00000.parquet")
    lb = layerb.LayerB(tmp_path, "stage2_wmt19-25")
    ter = lb.matrix("TER", "wmt22", "en-de", ["A", "B"], 3)
    assert np.array_equal(ter, np.array([[-10, np.nan, -20], [np.nan, -30, np.nan]]), equal_nan=True)  # negated
    chrf = lb.matrix("chrF", "wmt22", "en-de", ["A", "B"], 3)
    assert np.isnan(chrf[1, 1]) and chrf[0, 2] == 2.0
    with pytest.raises(ValueError):
        lb.matrix("chrF", "wmt22", "en-de", ["A", "B"], 2)


def test_one_per_family_matches_rules():
    """analysis_rules §6a: the nine non-judge families, each represented by its largest reference-based metric."""
    from amanamt.layerb import ONE_PER_FAMILY
    assert set(ONE_PER_FAMILY) == {"COMET-20", "COMET-22", "UniTE", "CometKiwi", "xCOMET", "MetricX-23",
                                   "MetricX-24", "BERTScore", "BLEURT"}
    assert not any(m.endswith("-QE") or "QE-" in m for m in ONE_PER_FAMILY.values())


def test_one_per_family_metrics_are_ranked_in_mtscore():
    import pytest
    registry = pytest.importorskip("mtscore.registry")   # private package: not installed in CI
    from amanamt.layerb import ONE_PER_FAMILY
    ranked = {m for m, x in registry.METRICS.items() if x.ranked and x.backend != "judge"}
    assert set(ONE_PER_FAMILY.values()) <= ranked
