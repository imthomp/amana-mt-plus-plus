"""WMT26 scoring-input checks (no human labels read): scope, reference policy, language codes, edge cases.

Reads only text_stage3/{texts,outputs}.parquet (built by scripts/textbuild_wmt26.py from the typed items/pairs
files) and mtscore's language tables. Writes counts to results/wmt26_checks.json.
Usage: python -I scripts/wmt26_checks.py <bench dir> <out json>
"""
import json
import sys
from pathlib import Path

import pandas as pd
from mtscore.judge import LANG_NAMES, lang_name
from mtscore.registry import SPM_TARGETS, lang_base

HUMAN_REFS = {"native", "postedit"}        # analysis_rules §1: synthetic (pseudo) references are excluded
SELF_REF = {("native", "human_scratch"), ("postedit", "human_postedit"), ("pseudo", "pseudo_ref")}
# Not in the XLM-R or mT5 pretraining language lists (the encoders behind COMET-family, BLEURT/MetricX models).
OUT_OF_PRETRAINING = {"lij", "lld", "sme", "arz"}


def main(bench: Path, out: Path) -> None:
    t = pd.read_parquet(bench / "text_stage3" / "texts.parquet").set_index("key")
    o = pd.read_parquet(bench / "text_stage3" / "outputs.parquet").join(t[["hyp", "ref", "tgt_lang"]], on="key")
    off = o[o.collection == "official"]
    same = off.hyp == off.ref
    self_ref = same & pd.Series([(r, s) in SELF_REF for r, s in zip(off.ref_type, off.system_type, strict=True)],
                                index=off.index)
    codes = sorted(set(t.src_lang) | set(t.tgt_lang))
    missing_names = []
    for c in codes:
        try:
            lang_name(c)
        except KeyError:
            missing_names.append(c)
    res = {
        "rows": len(o), "rows_by_collection": o.collection.value_counts().to_dict(),
        "challenge_out_of_scope": "challenge sets have no WMT human evaluation (README: scored by their authors' "
                                  "own code), so they are not judged outputs under analysis_rules §6a",
        "official_rows": len(off), "official_unique_keys": int(off.key.nunique()),
        "official_ref_type": off.ref_type.value_counts().to_dict(),
        "official_rows_with_human_ref": int(off.ref_type.isin(HUMAN_REFS).sum()),
        "official_keys_with_human_ref": int(off.key[off.ref_type.isin(HUMAN_REFS)].nunique()),
        "unknown_ref_rows_official": int((off.ref_type == "unknown").sum()),
        "official_self_reference_rows": int(self_ref.sum()),
        "official_mt_equal_to_human_ref": int((same & off.ref_type.isin(HUMAN_REFS) & (off.system_type == "mt")).sum()),
        "official_empty_hyp": int(off.hyp_is_empty.sum()),
        "official_domains": off.domain.value_counts().to_dict(),
        "lang_codes": codes, "judge_missing_lang_names": missing_names,
        "spm_targets": sorted(c for c in set(t.tgt_lang) if lang_base(c) in SPM_TARGETS),
        "targets_outside_encoder_pretraining": sorted(c for c in set(t.tgt_lang) if lang_base(c) in OUT_OF_PRETRAINING),
        "n_judge_lang_names": len(LANG_NAMES),
        "human_scores_read": False,
    }
    out.write_text(json.dumps(res, indent=2, default=int) + "\n")
    print(json.dumps(res, indent=2, default=int))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
