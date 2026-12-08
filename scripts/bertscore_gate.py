"""Check the mtscore wrapper against the upstream BERTScorer API on real outputs."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from bert_score import BERTScorer
from mtscore.backends import BERTSCORE_MAX_TOKENS, bertscore
from mtscore.registry import METRICS
from mtscore.run import model_revision


def main(items_path: Path, out: Path) -> None:
    items = pd.read_parquet(items_path, columns=["src", "hyp", "ref", "tgt_lang"])
    with_ref = items.dropna(subset=["ref"])
    longest = with_ref.loc[with_ref.hyp.str.len().nlargest(8).index]   # the 512-token cap must hold on ~40k-token texts
    valid = pd.concat([with_ref.sample(n=512, random_state=20261207), longest])
    items = pd.concat([valid, items[items.ref.isna()].head(16)], ignore_index=True)
    metric = METRICS["BERTScore"]
    actual = bertscore(metric, items.src.tolist(), items.hyp.tolist(), items.ref.tolist(),
                       items.tgt_lang.tolist(), batch_size=16)
    scorer = BERTScorer(model_type=metric.model, num_layers=10, batch_size=16, device="cuda",
                        idf=False, rescale_with_baseline=False, use_fast_tokenizer=False)
    scorer._tokenizer.model_max_length = BERTSCORE_MAX_TOKENS   # Isaac's 512-token cap (2026-12-07)
    _, _, expected = scorer.score(valid.hyp.tolist(), valid.ref.tolist())
    measured = np.asarray(actual[:len(valid)], dtype=float)
    delta = float(np.max(np.abs(measured - expected.numpy())))
    nulls_ok = all(value is None for value in actual[len(valid):])
    passed = bool(np.isfinite(measured).all() and delta <= 1e-6 and nulls_ok)
    result = {"pass": passed, "encoder": metric.model, "revision": model_revision(metric.model),
              "upstream_hash": scorer.hash, "n_compared": len(valid),
              "n_missing_refs": len(items) - len(valid), "missing_refs_preserved": nulls_ok,
              "max_abs_diff": delta, "max_tokens": BERTSCORE_MAX_TOKENS, "n_longest_included": len(longest)}
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    if not passed:
        raise SystemExit("BERTScore wrapper disagrees with upstream")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
