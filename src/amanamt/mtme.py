"""Small readers for mt-metrics-eval v2 files (shared by the proposal pilots)."""
import json
import re
from pathlib import Path

import numpy as np


def read_seg(path):
    d = {}
    for line in open(path):
        line = line.rstrip("\n")
        if not line.strip():
            continue
        f = line.split("\t")
        if len(f) < 2:
            f = line.rsplit(None, 1)
        s, v = f[0], f[1]
        d.setdefault(s, []).append(np.nan if v == "None" else float(v))
    return {k: np.array(v) for k, v in d.items()}

def rater_scores(hdir, lp):
    """{rater: {sys: array}} from {lp}.mqm.raterN.seg.rating (score = -sum of WMT error weights)."""
    out = {}
    for p in sorted(Path(hdir).glob(f"{lp}.mqm.rater*.seg.rating")):
        r = re.search(r"\.(rater\d+)\.seg\.rating$", p.name).group(1)
        d = {}
        for line in open(p):
            f = line.rstrip("\n").split("\t")
            s, j = f[0], f[1]
            if j == "None":
                d.setdefault(s, []).append(np.nan)
            else:
                d.setdefault(s, []).append(-sum(e["score"] for e in json.loads(j)["errors"]))
        out[r] = {k: np.array(v) for k, v in d.items()}
    return out

def metric_files(mdir):
    """One file per metric: drop -refB duplicates (keep refA / source-only variants)."""
    return {p.name[:-len(".seg.score")]: p for p in sorted(Path(mdir).glob("*.seg.score"))
            if "-refB" not in p.name and not re.search(r"-ref[C-Z]\b", p.name)}


def read_human(mt_root, testset, lp, protocol):
    """Segment-level human scores {system: array} for one protocol; refuses held-out test sets (holdback.check)."""
    from .holdback import check
    check(testset)
    return read_seg(Path(mt_root) / testset / "human-scores" / f"{lp}.{protocol}.seg.score")
