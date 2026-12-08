"""Coverage count (no outcomes): which stage-2 judge units carry any segment-level human label.

Sizing input for the judge run (Isaac, 2026-12-07: "isn't 1450 gpu-hours a ton"). For each mtme test set and
pair, a (system, segment) is *labelled* if any `*.seg.score` file in human-scores/ (any protocol, incl. per-rater
files) has a finite value there. Only finite/missing masks are kept; no score value is aggregated, stored or
printed, so this is a coverage count allowed before the WMT24 final test (analysis_rules.md §1 "Hold-back").
Usage: python -I scripts/judge_coverage.py <mtme v2 root> <bench dir> <out json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.mtme import read_seg  # noqa: E402

MAX_CHARS = 3900   # long-tail threshold, as in scripts/judge_time_items.py


def labelled_rows(hdir: Path, lp: str) -> set[tuple[str, int]]:
    """(system, 0-based segment index) pairs with a finite human score in any protocol file for this pair."""
    rows = set()
    for p in sorted(hdir.glob(f"{lp}.*.seg.score")):
        for system, v in read_seg(p).items():
            rows.update((system, int(i)) for i in np.flatnonzero(np.isfinite(v)))
    return rows


def main(mt: Path, bench: Path, out: Path) -> None:
    o = pd.read_parquet(bench / "text_stage2" / "outputs.parquet", columns=["testset", "lp", "system", "line", "key"])
    o["labelled"] = False
    for (ts, lp), idx in o.groupby(["testset", "lp"]).groups.items():
        rows = labelled_rows(mt / ts / "human-scores", lp)
        sub = o.loc[idx]
        o.loc[idx, "labelled"] = [(s, int(i)) in rows for s, i in zip(sub.system, sub.line, strict=True)]
    units = pd.read_parquet(bench / "text_stage2" / "judge_units.parquet")
    t = pd.read_parquet(bench / "text_stage2" / "texts.parquet", columns=["key", "src", "hyp", "ref"])
    chars = (t.src.str.len() + t.hyp.str.len() + t.ref.fillna("").str.len()).set_axis(t.key)
    need = set(o.key[o.labelled])
    u_need = units[units.key.isin(need)]
    first = o.drop_duplicates("key").set_index("key").testset
    res = {"stage2_units": len(units), "stage2_units_labelled": len(u_need),
           "stage2_long_tail_units": int((chars.reindex(units.key).values > MAX_CHARS).sum()),
           "stage2_long_tail_units_labelled": int((chars.reindex(u_need.key).values > MAX_CHARS).sum()),
           "output_rows": len(o), "output_rows_labelled": int(o.labelled.sum()),
           "units_by_testset": units.key.map(first).value_counts().sort_index().to_dict(),
           "labelled_units_by_testset": u_need.key.map(first).value_counts().sort_index().to_dict(),
           "human_score_values_read": "finite/missing masks only; no values kept"}
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
