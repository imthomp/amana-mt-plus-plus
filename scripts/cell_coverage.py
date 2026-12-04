"""Coverage (not outcomes) of every protocol x year x pair cell in mt-metrics-eval, and which
cells pass each candidate set of minimums in notes/analysis_rules.md. Reads only counts of
systems, source segments, raters and metric files; computes no correlation. Writes
results/cell_coverage.csv and results/cell_coverage_summary.json (summary over primary rows).
WMT06-16 judgments are covered by early_wmt.py (results/early_coverage.csv).

Usage: python cell_coverage.py <mt-metrics-eval-v2 root>
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from amanamt.mtme import read_seg, metric_files

ROOT = Path(__file__).resolve().parents[1]; MT = Path(sys.argv[1])
TESTSETS = ["wmt19", "wmt20", "wmt21.news", "wmt21.flores", "wmt21.tedtalks", "wmt22", "wmt23",
            "wmt23.sent", "wmt24", "wmt25"]  # wmt24pp has no human scores
# Rows that re-present labels counted in another row: same judgments, other normalization or
# segmentation. Kept in the CSV with primary=False; summaries count primary rows only.
Z_VIEW = {"wmt-raw": "wmt-z", "wmt": "wmt-z", "wmt-appraise": "wmt-appraise-z"}
SEG_VIEW = {"wmt23.sent": "sentence split of wmt23 en-de MQM (no metric scores)"}
CANDIDATES = {  # (systems, source segments, common metrics, MQM raters)
    "lenient":     (4, 50, 6, 2),
    "recommended": (6, 100, 8, 4),
    "strict":      (8, 200, 10, 4),
}
rows = []
for ts in TESTSETS:
    H = MT / ts / "human-scores"
    for p in sorted(H.glob("*.seg.score")):
        lp, proto = p.name.split(".")[0], p.name[len(p.name.split(".")[0]) + 1:-len(".seg.score")]
        if any(t in proto for t in ("-rater", "-col", "esa-human")):
            continue  # per-rater / per-column sub-views of another cell, not cells themselves
        d = read_seg(p)
        sys_ok = [s for s, v in d.items() if not s.startswith("ref") and np.isfinite(v).any()]
        if not sys_ok:
            continue
        seg_any = np.zeros(len(next(iter(d.values()))), bool)
        for s in sys_ok:
            seg_any |= np.isfinite(d[s])
        mdir = MT / ts / "metric-scores" / lp
        n_met = len(metric_files(mdir)) if mdir.exists() else 0
        n_rat = len(list(H.glob(f"{lp}.mqm.rater*.seg.rating"))) if proto.startswith("mqm") else None
        r = dict(testset=ts, lp=lp, protocol=proto, n_systems=len(sys_ok),
                 n_source_segments=int(seg_any.sum()), n_metrics=n_met, n_mqm_raters=n_rat)
        for name, (ms, mg, mm, mr) in CANDIDATES.items():
            # RQ1 eligibility: systems, segments, metrics. The rater minimum applies only to
            # the split-half tau* / exchange-rate analysis (MQM cells), reported separately.
            r[f"pass_{name}"] = len(sys_ok) >= ms and r["n_source_segments"] >= mg and n_met >= mm
            r[f"xr_{name}"] = None if n_rat is None else bool(r[f"pass_{name}"] and n_rat >= mr)
        r["primary"], r["view_of"] = True, ""
        if ts in SEG_VIEW:
            r["primary"], r["view_of"] = False, SEG_VIEW[ts]
        rows.append(r)
# A raw view is non-primary only if its z-normalized counterpart became a row (some z files,
# e.g. wmt22 en-liv/liv-en wmt-appraise-z, are all None, so the raw file is the only copy).
have = {(r["testset"], r["lp"], r["protocol"]) for r in rows}
for r in rows:
    z = Z_VIEW.get(r["protocol"])
    if z and (r["testset"], r["lp"], z) in have:
        r["primary"], r["view_of"] = False, f'{r["testset"]}/{r["lp"]}/{z}'
out = ROOT / "results" / "cell_coverage.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
allrows, rows = rows, [r for r in rows if r["primary"]]
summ = {name: {"cells": len(rows), "pass": sum(r[f"pass_{name}"] for r in rows),
               "fail": [f'{r["testset"]}/{r["lp"]}/{r["protocol"]}' for r in rows if not r[f"pass_{name}"]],
               "mqm_cells": sum(r["n_mqm_raters"] is not None for r in rows),
               "mqm_tau_star_eligible": sum(bool(r[f"xr_{name}"]) for r in rows),
               "mqm_not_tau_star_eligible": [f'{r["testset"]}/{r["lp"]}' for r in rows if r[f"xr_{name}"] is False],
               "minimums_systems_segments_metrics_mqmraters": CANDIDATES[name]}
        for name in CANDIDATES}
summ["non_primary_rows"] = len(allrows) - len(rows)
(ROOT / "results" / "cell_coverage_summary.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ, indent=1))
