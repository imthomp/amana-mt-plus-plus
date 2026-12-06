"""Timing sample for the LLM judges (metric plan step 3, AM_judgetime): N random stage-2 judge units.

Judge unit = (text key, judge domain) from text_stage2/judge_units.parquet (scripts/judge_domains_mtme.py).
Unit key = text key for single-domain keys, "<key>:<domain>" for the 4 keys judged under two domains, so
mtscore.judge's unique-key rule holds. The long tail (src+hyp+ref over MAX_CHARS characters, which holds
every prompt over ~7k tokens; measured 2026-12-05) is excluded: it gets its own long-context pass.
Output: <bench>/judge_time/items.parquet in mtscore.judge's format (ref_type "human": mtme standard refs).
Usage: python -I scripts/judge_time_items.py <bench dir> [n]
"""
import json
import sys
from pathlib import Path

import pandas as pd

MAX_CHARS = 3900
SEED = 20261205


def unit_table(bench: Path) -> pd.DataFrame:
    t = pd.read_parquet(bench / "text_stage2" / "texts.parquet", columns=["key", "src", "hyp", "ref", "src_lang", "tgt_lang"])
    u = pd.read_parquet(bench / "text_stage2" / "judge_units.parquet").merge(t, on="key", validate="many_to_one")
    multi = u.key.duplicated(keep=False)
    u["text_key"] = u.key
    u.loc[multi, "key"] = u.text_key[multi] + ":" + u.domain[multi]
    assert u.key.is_unique
    u["ref_type"] = "human"
    u["chars"] = u.src.str.len() + u.hyp.str.len() + u.ref.fillna("").str.len()
    return u


def main(bench: Path, n: int):
    u = unit_table(bench)
    s = u[u.chars <= MAX_CHARS].sample(n=n, random_state=SEED)
    od = bench / "judge_time"; od.mkdir(exist_ok=True)
    s.drop(columns=["chars"]).to_parquet(od / "items.parquet", index=False)
    print(json.dumps({"units": len(u), "long_tail_excluded": int((u.chars > MAX_CHARS).sum()), "sample": len(s),
                      "by_domain": s.domain.value_counts().to_dict(), "with_ref": int(s.ref.notna().sum())}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
