"""Shared readers for the per-annotator DA long table (da_wmt.py output).

WMT19 item/system conventions, verified against mt-metrics-eval by reconcile_wmt19_da.py:
  - document-level IDs "<doc>_<k>": k is 0-based within the document -> line via <lp>.docs
  - Turkle IDs: 0-based line numbers (line = id + 1); other sentence-level IDs: 1-based lines
  - Turkle system names carry a ".<lp>" suffix
  - official segment score = mean over SYSTEM + REPEAT rows of the (system, line)
"""
import collections
import csv
import gzip
from pathlib import Path

SEG_TYPES = {"SYSTEM", "REPEAT"}

class LineMapper:
    def __init__(self, mtme_year_dir):
        self.root, self.maps = Path(mtme_year_dir), {}

    def __call__(self, lp, campaign, item):
        if "_" in item:
            if lp not in self.maps:
                pos, m = collections.Counter(), {}
                for i, l in enumerate(open(self.root / "documents" / f"{lp}.docs")):
                    d = l.rstrip("\n").split("\t")[1]; m[(d, pos[d])] = i + 1; pos[d] += 1
                self.maps[lp] = m
            d, k = item.rsplit("_", 1)
            return self.maps[lp].get((d, int(k)))
        return int(item) + (1 if campaign.startswith("turkle") else 0)

def norm_system(system, lp):
    return system[: -len(lp) - 1] if system.endswith("." + lp) else system

def load_da(path, year, mtme_year_dir=None):
    """{(lp, campaign, pool): [(annotator, system, line, score)]} for SYSTEM + REPEAT rows."""
    mapper = LineMapper(mtme_year_dir) if mtme_year_dir else None
    out = collections.defaultdict(list)
    with gzip.open(path, "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["year"] != str(year) or r["type"] not in SEG_TYPES or r["primary"] != "1":
                continue
            line = mapper(r["lp"], r["campaign"], r["item"]) if mapper else int(r["item"])
            if line is None:
                continue
            out[(r["lp"], r["campaign"], r["pool"])].append(
                (r["annotator"], norm_system(r["system"], r["lp"]), line, float(r["score"])))
    return out
