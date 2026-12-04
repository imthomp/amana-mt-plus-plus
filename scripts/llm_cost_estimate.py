"""Rough LLM-judge cost estimate for the proposal's scope decisions.
Items to judge: every MQM-labelled output in WMT20-24 (non-reference systems) + every scored cESA
(item, model) pair. Input tokens per item = fixed prompt overhead + (source + MT + reference) text,
estimated as UTF-8 bytes / BYTES_PER_TOKEN (rough; no tokenizer call). Output tokens per item fixed.
Prices: Anthropic first-party list prices per 1M tokens (claude-api skill table cached 2026-11-03),
Batch API = 50% off. Writes keys to results/proposal_stats.json.
Usage: python llm_cost_estimate.py <mt-metrics-eval-v2 root> <annotations.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from amanamt.mtme import read_seg

ROOT = Path(__file__).resolve().parents[1]; MT = Path(sys.argv[1]); CESA = Path(sys.argv[2])
PROMPT_OVERHEAD, OUT_TOK, BYTES_PER_TOKEN = 400, 200, 3.0
PRICES = {"Opus": (4.0, 20.0), "Sonnet": (2.0, 10.0), "Haiku": (0.10, 0.50)}   # $ per 1M in/out

def lines(p): return open(p, encoding="utf-8").read().split("\n")
n_items, text_bytes = 0, 0
for ts, lps in {"wmt20": ["en-de", "zh-en"], "wmt21.news": ["en-de", "en-ru", "zh-en"],
                "wmt22": ["en-de", "en-ru", "zh-en"], "wmt23": ["en-de", "he-en", "zh-en"],
                "wmt24": ["en-de", "en-es", "ja-zh"]}.items():
    for lp in lps:
        d = read_seg(MT / ts / "human-scores" / f"{lp}.mqm.seg.score")
        src = lines(MT / ts / "sources" / f"{lp}.txt")
        refs = sorted((MT / ts / "references").glob(f"{lp}.*.txt")); ref = lines(refs[0])
        for s, v in d.items():
            if s.startswith("ref"): continue
            f = MT / ts / "system-outputs" / lp / f"{s}.txt"
            if not f.exists(): continue
            out = lines(f)
            for i in np.where(np.isfinite(v))[0]:
                n_items += 1; text_bytes += len((src[i] + out[i] + ref[i]).encode())
mqm_items = n_items
d = json.load(open(CESA))
for pair, recs in d.items():
    for r in recs:
        if str(r.get("item_i", "")).startswith(("welcome", "rand")) or any("tutorial" in it.get("item_id", "tutorial") for it in r.get("item", [])):
            continue
        for it, ann in zip(r.get("item", []), r.get("annotation", []), strict=False):  # TODO(audit): verify equal lengths, then strict=True
            for model, a in ann.items():
                if a.get("score") is None: continue
                n_items += 1; text_bytes += len((str(it.get("src", "")) + str(it["tgt"].get(model, ""))).encode())
in_tok = n_items * PROMPT_OVERHEAD + text_bytes / BYTES_PER_TOKEN; out_tok = n_items * OUT_TOK
st = {"CostItemsMQM": mqm_items, "CostItemsCESA": n_items - mqm_items, "CostItemsTotal": n_items,
      "CostInputMTok": round(in_tok / 1e6, 1), "CostOutputMTok": round(out_tok / 1e6, 1)}
for k, (pi, po) in PRICES.items():
    full = in_tok / 1e6 * pi + out_tok / 1e6 * po
    st[f"Cost{k}USD"] = int(round(full)); st[f"Cost{k}BatchUSD"] = int(round(full / 2))
p = ROOT / "results" / "proposal_stats.json"; cur = json.loads(p.read_text()); cur.update(st)
p.write_text(json.dumps(cur, indent=1, ensure_ascii=False, sort_keys=True)); print(json.dumps(st, indent=1))
