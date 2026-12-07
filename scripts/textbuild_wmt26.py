"""Build text-only WMT26 scoring inputs from the pinned typed items and pairs files."""
import json
import sys
from pathlib import Path

import pandas as pd
from textbuild_mtme import key

TEXT = ["src", "hyp", "ref", "src_lang", "tgt_lang"]
ITEM = ["item_id", "collection", "lp", "domain", "challenge_set", "doc_id", "para_idx",
        "src_lang", "tgt_lang", "src", "ref_text", "ref_type"]
PAIR = [*ITEM, "system", "system_type", "hyp", "is_reference_candidate", "hyp_is_empty"]
RELEASE = "99e33155f885"


def build(inputs: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    items = pd.read_parquet(inputs / "data/items/evaluation-00000.parquet", columns=ITEM)
    paths = sorted((inputs / "data/pairs").glob("evaluation-*.parquet"))
    if {p.stem.removeprefix("evaluation-") for p in paths} != set(items.lp):
        raise ValueError("pair files do not cover exactly the pairs in the pinned items table")
    pairs = pd.concat([pd.read_parquet(p, columns=PAIR) for p in paths], ignore_index=True)
    if pairs.duplicated(["item_id", "system"]).any():
        raise ValueError("duplicate WMT26 item/system rows")
    if not items.item_id.is_unique or set(pairs.item_id) != set(items.item_id):
        raise ValueError("pair files and items have different item coverage")
    if len(pairs) != 363242 or len(items) != 26885:
        raise ValueError("row totals differ from the pinned typed release")
    by_item = items.set_index("item_id").loc[pairs.item_id, ITEM[1:]].reset_index(drop=True)
    if not pairs[ITEM[1:]].equals(by_item):
        raise ValueError("item metadata or text differs between the typed tables")
    pairs = pairs.rename(columns={"ref_text": "ref", "doc_id": "doc", "para_idx": "line"})
    if pairs[["src", "hyp", "src_lang", "tgt_lang"]].isna().any().any():
        raise ValueError("WMT26 scoring inputs have a null source, hypothesis, or language")
    pairs["key"] = [key(src, hyp, ref, tgt) for src, hyp, ref, tgt in
                    zip(pairs.src, pairs.hyp, pairs.ref.fillna(""), pairs.tgt_lang, strict=True)]
    texts = pairs[["key", *TEXT]].drop_duplicates()
    if not texts.key.is_unique:
        raise ValueError("scoring key collision or inconsistent text metadata")
    pairs["testset"] = "wmt26"
    pairs["is_human"] = pairs.system_type.isin(["human_scratch", "human_postedit"])
    return texts, pairs.drop(columns=TEXT)


def main(inputs: Path, output: Path) -> None:
    texts, outputs = build(inputs)
    output.mkdir(parents=True, exist_ok=True)
    texts.to_parquet(output / "texts.parquet", index=False)
    outputs.to_parquet(output / "outputs.parquet", index=False)
    print(json.dumps({"revision": RELEASE, "unique_texts": len(texts), "outputs": len(outputs),
                      "by_collection": outputs.collection.value_counts().to_dict(),
                      "human_scores_read": False}), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
