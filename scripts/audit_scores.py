"""Audit every finished metric in one scoring stage (see amanamt.scoreaudit for the rules).

Metrics whose shard metas are not all complete are listed as in progress, not failed.
Writes results/score_audit_<stage>.json (one file per stage, overwritten as a whole).
Usage: python -I scripts/audit_scores.py <scores stage dir> <items texts.parquet>
"""
import glob
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.scoreaudit import audit_metric  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main(stage: Path, items: Path):
    it = pd.read_parquet(items, columns=["key", "ref"])
    items_keys, null_ref = set(it.key), set(it.key[it.ref.isna()])
    isha = sha256(items)
    out = {"stage": stage.name, "items": str(items), "items_sha256": isha, "n_items": len(items_keys),
           "n_null_ref": len(null_ref), "metrics": {}, "in_progress": []}
    for d in sorted(p for p in stage.iterdir() if p.is_dir()):
        metas = [json.load(open(f)) for f in sorted(glob.glob(str(d / "meta-*.json")))]
        n = metas[0].get("nshards") if metas else None
        if not metas or len(metas) < n or not all(m.get("complete") for m in metas):
            out["in_progress"].append(d.name)
            continue
        scores = pd.concat([pd.read_parquet(f, columns=["key", "score"]) for f in sorted(d.glob("part-*.parquet"))],
                           ignore_index=True)
        r = audit_metric(metas, scores, items_keys, null_ref, isha)
        out["metrics"][d.name] = r
        print(d.name, "PASS" if r["pass"] else "FAIL", r["problems"], flush=True)
    out["all_pass"] = all(r["pass"] for r in out["metrics"].values())
    (ROOT / "results" / f"score_audit_{stage.name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "metrics"}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
