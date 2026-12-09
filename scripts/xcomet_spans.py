"""xCOMET error spans on WMT23 en-de (development year; Isaac 2026-12-09): does a span-predicting metric mark the
errors MQM marks as well as a second human annotation does? Feeds error_level_fidelity.py (source "xcomet_xl" /
"xcomet_xxl") and RQ2's span -> score question.

Same checkpoints and call as mtscore's comet backend (Unbabel/XCOMET-XL, -XXL; reference-based; load_from_checkpoint
(download_model(id)); model.predict(..., gpus=1)). Layer B stored only scores, so this reruns the model on the
WMT23 en-de outputs (non-human systems) and keeps pred.metadata.error_spans. Consistency check: the rerun scores
must match the stored Layer B scores for the same keys (reported; |diff| should be at floating-point level).
Writes <bench>/xcomet_spans/wmt23_en-de.<metric>.jsonl.gz: {"key", "system", "line", "score", "spans"}.
Usage (GPU): python scripts/xcomet_spans.py [--bench DIR] [--metrics xCOMET-XL,xCOMET-XXL] [--batch-size 8]
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.holdback import check  # noqa: E402

MODEL = {"xCOMET-XL": "Unbabel/XCOMET-XL", "xCOMET-XXL": "Unbabel/XCOMET-XXL"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(Path.home() / "nobackup/archive/amanamt_bench"))
    ap.add_argument("--metrics", default="xCOMET-XL,xCOMET-XXL")
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()
    check("wmt23")
    B = Path(a.bench)
    o = pd.read_parquet(B / "text_stage2/outputs.parquet")
    o = o[(o.testset == "wmt23") & (o.lp == "en-de") & ~o.is_human].drop_duplicates("key")
    t = pd.read_parquet(B / "text_stage2/texts.parquet").set_index("key").loc[o.key]
    keep = t.ref.notna().to_numpy()
    o, t = o[keep], t[keep]
    print("outputs", len(o), flush=True)
    from comet import download_model, load_from_checkpoint
    out_dir = B / "xcomet_spans"; out_dir.mkdir(exist_ok=True)
    for m in a.metrics.split(","):
        model = load_from_checkpoint(download_model(MODEL[m]))
        data = [{"src": s, "mt": h, "ref": r} for s, h, r in zip(t.src, t.hyp, t.ref, strict=True)]
        pred = model.predict(data, batch_size=a.batch_size, gpus=1, progress_bar=False)
        spans = pred.metadata.error_spans
        stored = pd.concat([pd.read_parquet(p) for p in sorted((B / "modern_scores/stage2_wmt19-25" / m).glob("part-*.parquet"))])
        stored = stored.drop_duplicates("key").set_index("key").score.reindex(o.key).to_numpy(float)
        diff = np.abs(np.array(pred.scores) - stored)
        print(m, "max |rerun - stored|", float(np.nanmax(diff)), "median", float(np.nanmedian(diff)), flush=True)
        with gzip.open(out_dir / f"wmt23_en-de.{m}.jsonl.gz", "wt") as f:
            for k, s, ln, sc, sp in zip(o.key, o.system, o.line, pred.scores, spans, strict=True):
                f.write(json.dumps({"key": k, "system": s, "line": int(ln), "score": float(sc),
                                    "spans": sp}, default=lambda v: v.item() if hasattr(v, "item") else str(v)) + "\n")
        del model


if __name__ == "__main__":
    main()
