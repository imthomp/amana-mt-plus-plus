"""Layer B metric scores (our fixed metric set, mtscore output) as systems x segments matrices, the same shape as
mt-metrics-eval's per-system score arrays, so analyses can swap Layer A (submitted) for Layer B (ours).

Scores join to outputs by text key: <bench>/modern_scores/<stage>/<metric>/part-*.parquet (key, score) and the
stage's outputs table (testset, lp, system, line, key). Orientation is declared in the mtscore registry; lower-is-
better metrics (TER, MetricX) are negated so higher is always better. Missing = NaN (never imputed).
"""
from pathlib import Path

import numpy as np
import pandas as pd

# analysis_rules §6a near-duplicates sensitivity: one metric per family, largest available size, reference-based
# mode where both exist. Judge families (Gemma 4, Qwen3.6) join when judge scores exist.
ONE_PER_FAMILY = {"COMET-20": "COMET-20", "COMET-22": "COMET-22", "UniTE": "UniTE", "CometKiwi": "CometKiwi-23-XXL",
                  "xCOMET": "xCOMET-XXL", "MetricX-23": "MetricX-23-XL", "MetricX-24": "MetricX-24-XXL",
                  "BERTScore": "BERTScore", "BLEURT": "BLEURT-20"}
OUTPUTS = {"stage1_wmt10-18": "text/judged.parquet", "stage2_wmt19-25": "text_stage2/outputs.parquet"}


class LayerB:
    def __init__(self, bench, stage: str):
        self.bench, self.stage = Path(bench), stage
        self.outputs = pd.read_parquet(self.bench / OUTPUTS[stage], columns=["testset", "lp", "system", "line", "key"])
        self._scores = {}

    def scores(self, metric: str) -> pd.Series:
        if metric not in self._scores:
            from mtscore.registry import METRICS
            d = self.bench / "modern_scores" / self.stage / metric
            s = pd.concat([pd.read_parquet(p, columns=["key", "score"]) for p in sorted(d.glob("part-*.parquet"))])
            s = s.set_index("key").score.astype(float)
            if not s.index.is_unique:
                raise ValueError(f"{metric}: duplicate keys in {d}")
            self._scores[metric] = s if METRICS[metric].higher_better else -s
        return self._scores[metric]

    def matrix(self, metric: str, testset: str, lp: str, systems: list, n_seg: int) -> np.ndarray:
        """systems x n_seg; NaN where the system has no output at that segment or the metric left it unscored."""
        o = self.outputs[(self.outputs.testset == testset) & (self.outputs.lp == lp) & self.outputs.system.isin(systems)]
        if (o.line >= n_seg).any():
            raise ValueError(f"{testset} {lp}: output line beyond the {n_seg} segments")
        out = np.full((len(systems), n_seg), np.nan)
        row = {s: i for i, s in enumerate(systems)}
        out[o.system.map(row).to_numpy(), o.line.to_numpy()] = self.scores(metric).reindex(o.key).to_numpy()
        return out
