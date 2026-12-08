"""WMT26 scoring input for mtscore: official-set texts only, reference kept only if human (native/postedit).

Policy from results/wmt26_checks.json and analysis_rules §1/§6a: challenge sets are out of scope (no WMT human
evaluation); synthetic (pseudo) references are excluded from reference-based scoring, so those keys get ref=None
(reference-based metrics leave them null; QE metrics and judges still score them). The text key is unchanged,
so scores join back to text_stage3/outputs.parquet. No human labels are read.
Usage: python -I scripts/wmt26_score_input.py <bench dir>
Output: <bench>/text_stage3/score_input.parquet (key, src, hyp, ref, src_lang, tgt_lang)
"""
import json
import sys
from pathlib import Path

import pandas as pd

HUMAN_REFS = {"native", "postedit"}


def build(texts: pd.DataFrame, outputs: pd.DataFrame) -> pd.DataFrame:
    off = outputs[outputs.collection == "official"]
    kinds = off.groupby("key").ref_type.agg(lambda s: frozenset(s))
    mixed = kinds[kinds.map(lambda k: bool(k & HUMAN_REFS) and bool(k - HUMAN_REFS))]
    if len(mixed):
        raise ValueError(f"{len(mixed)} keys have both human and non-human reference types")
    x = texts[texts.key.isin(kinds.index)].copy()
    human = kinds[kinds.map(lambda k: bool(k & HUMAN_REFS))].index
    x.loc[~x.key.isin(human), "ref"] = None
    if not x.key.is_unique or len(x) != len(kinds):
        raise ValueError("score input keys do not match the official keys one to one")
    return x[["key", "src", "hyp", "ref", "src_lang", "tgt_lang"]].reset_index(drop=True)


def main(bench: Path) -> None:
    d = bench / "text_stage3"
    x = build(pd.read_parquet(d / "texts.parquet"), pd.read_parquet(d / "outputs.parquet"))
    x.to_parquet(d / "score_input.parquet", index=False)
    print(json.dumps({"keys": len(x), "with_human_ref": int(x.ref.notna().sum()), "human_scores_read": False}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
