"""Counts for the proposal's data table (Table: human label types). Writes keys to
results/proposal_stats.json. 'Items' = scored (system output, segment) labels, non-missing.
Sources: HF RicardoRei/wmt-da-human-evaluation (DA, WMT17-22); mt-metrics-eval v2 (pSQM, MQM,
DA+SQM, ESA; source-based DA WMT22); WMT26 humeval annotations.json (cESA).
Usage: python data_counts.py <mt-metrics-eval-v2 root> <annotations.json>
"""
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from amanamt.mtme import read_seg

ROOT = Path(__file__).resolve().parents[1]; MT = Path(sys.argv[1]); CESA = Path(sys.argv[2])
st = {}
words = {17: "Seventeen", 18: "Eighteen", 19: "Nineteen", 20: "Twenty", 21: "TwentyOne", 22: "TwentyTwo",
         23: "TwentyThree", 24: "TwentyFour"}

# DA (HF release)
from datasets import Dataset, concatenate_datasets

shards = sorted(glob.glob(str(Path.home() / ".cache/huggingface/datasets/RicardoRei___wmt-da-human-evaluation/default/0.0.0/*/*.arrow")))
df = concatenate_datasets([Dataset.from_file(s) for s in shards]).to_pandas()
df = df[df["score"].notna()]
st["DataDAItems"] = int(len(df)); st["DataDAPairs"] = int(df["lp"].nunique())
st["DataDAYearsMin"] = int(df["year"].min()); st["DataDAYearsMax"] = int(df["year"].max())

def mtme(ts, suffix):
    n, pairs = 0, set()
    for p in sorted((MT / ts / "human-scores").glob(f"*.{suffix}.seg.score")):
        lp = p.name.split(".")[0]
        if not p.name.startswith(f"{lp}.{suffix}.seg"): continue
        d = read_seg(p)
        k = sum(int(np.isfinite(v).sum()) for s, v in d.items() if not s.startswith("ref"))
        if k: n += k; pairs.add(lp)
    return n, pairs

agg = collections.defaultdict(lambda: [0, set()])
for key, parts in {"PSQM": [("wmt20", "psqm")],
                   "MQM": [("wmt20", "mqm"), ("wmt21.news", "mqm"), ("wmt22", "mqm"), ("wmt23", "mqm"), ("wmt24", "mqm")],
                   "SrcDA": [("wmt22", "wmt-appraise")],
                   "DASQM": [("wmt23", "da-sqm")], "ESA": [("wmt24", "esa")]}.items():
    for ts, suf in parts:
        n, pr = mtme(ts, suf); agg[key][0] += n; agg[key][1] |= {f"{ts}:{x}" for x in pr}
    st[f"Data{key}Items"] = agg[key][0]; st[f"Data{key}TestSets"] = len(agg[key][1])
    st[f"Data{key}Pairs"] = len({x.split(":")[1] for x in agg[key][1]})

# cESA
d = json.load(open(CESA))
n_scored = n_spans = 0; users = set(); raters = collections.defaultdict(set); pairs = set(); excluded = 0
for pair, recs in d.items():
    for r in recs:
        ii = str(r.get("item_i", ""))
        if ii.startswith(("welcome", "rand")) or any("tutorial" in it.get("item_id", "tutorial") for it in r.get("item", [])):
            excluded += 1; continue
        for it, ann in zip(r.get("item", []), r.get("annotation", []), strict=False):  # TODO(audit): verify equal lengths, then strict=True
            for model, a in ann.items():
                if a.get("score") is None: continue
                n_scored += 1; n_spans += len(a.get("error_spans") or []); users.add(r["user_id"]); pairs.add(pair)
                raters[(pair, it["item_id"], model)].add(r["user_id"])
st.update({"DataCESAItems": n_scored, "DataCESAPairs": len(pairs), "DataCESAAnnotators": len(users),
           "DataCESASpans": n_spans, "DataCESAMultiRated": sum(len(v) >= 2 for v in raters.values()),
           "DataCESAExcludedRecords": excluded})
p = ROOT / "results" / "proposal_stats.json"; cur = json.loads(p.read_text()); cur.update(st)
p.write_text(json.dumps(cur, indent=1, ensure_ascii=False, sort_keys=True)); print(json.dumps(st, indent=1))
