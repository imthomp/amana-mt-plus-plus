"""Attach a WMT26 judge-prompt domain to every stage-2 output (amanamt.judgedomain over mtme's .docs labels).

Reads only documents/*.docs (never human-scores/). Output rows follow text_stage2/outputs.parquet
(testset, lp, line) and are checked against it line by line. A text key that occurs under two judge
domains is judged once per domain, so the judge unit is (key, domain); the summary counts such keys.

Outputs: <bench>/text_stage2/judge_domains.parquet (testset, lp, line, key, label, domain),
         <bench>/text_stage2/judge_units.parquet (key, domain: one row per unique judge unit),
         results/judge_domains_summary.json
Usage: python -I scripts/judge_domains_mtme.py <mtme dir> <bench dir>
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.judgedomain import TESTSET_DEFAULT, judge_domain  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main(mtme: Path, bench: Path):
    ot = pd.read_parquet(bench / "text_stage2" / "outputs.parquet", columns=["testset", "lp", "line", "key"])
    labels = {}
    for ts, lp in ot[["testset", "lp"]].drop_duplicates().itertuples(index=False):
        p = mtme / ts / "documents" / f"{lp}.docs"
        labels[(ts, lp)] = [x.split("\t")[0] for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else None
    missing = sorted(f"{ts} {lp}" for (ts, lp), v in labels.items() if v is None)
    lab = [labels[(ts, lp)][i] if labels[(ts, lp)] is not None else "" for ts, lp, i in
           zip(ot.testset, ot.lp, ot.line, strict=True)]
    ot["label"] = lab
    # Pairs without a .docs file take the test set's default domain (KeyError if it has none: decide first).
    ot["domain"] = [judge_domain(ts, x) if x else TESTSET_DEFAULT[ts] for ts, x in zip(ot.testset, ot.label, strict=True)]
    units = ot[["key", "domain"]].drop_duplicates()
    multi = units.key.duplicated(keep=False)
    od = bench / "text_stage2"
    ot.to_parquet(od / "judge_domains.parquet", index=False)
    units.to_parquet(od / "judge_units.parquet", index=False)
    s = {"outputs": len(ot), "unique_keys": int(ot.key.nunique()), "judge_units": len(units),
         "keys_in_two_or_more_domains": int(units.key[multi].nunique()), "pairs_without_docs": missing,
         "units_by_domain": units.domain.value_counts().to_dict(),
         "outputs_by_testset_domain": ot.groupby(["testset", "domain"]).size().rename("n").reset_index()
         .assign(k=lambda d: d.testset + "/" + d.domain).set_index("k").n.to_dict(),
         "human_scores_read": False}
    (ROOT / "results" / "judge_domains_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
