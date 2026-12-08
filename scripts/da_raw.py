"""Raw (0-100) per-judgment DA scores for WMT16-19, keyed exactly like da_judgments.csv.gz (amanamt.daparse), for the
raw-vs-normalized secondary analysis (analysis_rules §6: per-worker z is primary).

Sources: each campaign directory's (ad|fl)-good-raw[-redup].csv[.gz] (judgments of workers who passed quality
control, all pairs in one file; -redup preferred, as for the z files). Pair = Input.src-Input.trg.
Audit (written to results/da_raw_audit.json): rows join one to one with the z table on (year, campaign, lp,
protocol, annotator, HIT, item, system, type), using keys unique in both; within each annotator x campaign x
protocol x pair the z score must be an increasing affine function of the raw score (Pearson r = 1 up to rounding;
the releases standardize per worker and pair, so pooling a worker's pairs gives r < 1, checked 2026-12-08).
Usage: python -I da_raw.py <da_tcd_x dir> <da16_x dir> <bench dir>
Output: <bench>/da_judgments_raw.csv.gz, results/da_raw_audit.json
"""
import collections
import csv
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.daparse import FIELDS, records, row  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAT = re.compile(r"^(ad|fl)-good-raw(-redup)?\.csv(\.gz)?$")
KEY = ("year", "campaign", "lp", "protocol", "annotator", "group", "item", "system", "type")


def raw_files(x, x16):
    files = {}
    for base, year_dirs in ((x16, {2016: "da-human-judgments"}),
                            (x, {2017: "newstest2017-", 2018: "newstest2018-", 2019: "newstest2019-"})):
        for year, prefix in year_dirs.items():
            for p in sorted(base.rglob("*")):
                m = PAT.match(p.name)
                if not m or not p.relative_to(base).parts[0].startswith(prefix):
                    continue
                key = (year, p.parent, m.group(1))
                if m.group(2) or key not in files:   # prefer -redup
                    files[key] = p
    return files


def unique_index(rows):
    c = collections.Counter(tuple(str(r[k]) for k in KEY) for r in rows)
    return {tuple(str(r[k]) for k in KEY): r for r in rows if c[tuple(str(r[k]) for k in KEY)] == 1}, c


def main(x, x16, bench):
    rows = []
    for (year, _parent, kind), p in sorted(raw_files(x, x16).items()):
        rows += [row(year, p, kind, f"{r['Input.src']}-{r['Input.trg']}", r) for r in records(p)]
    with gzip.open(bench / "da_judgments_raw.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    with gzip.open(bench / "da_judgments.csv.gz", "rt", newline="") as f:
        z = [r for r in csv.DictReader(f) if r["year"] != "2015"]
    zi, zc = unique_index(z); ri, rc = unique_index(rows)
    common = zi.keys() & ri.keys()
    by = collections.defaultdict(list)
    for k in common:
        by[(k[0], k[1], k[2], k[3], k[4])].append((float(ri[k]["score"]), float(zi[k]["score"])))
    rs = []
    for v in by.values():
        a = np.array(v)
        if len(a) >= 3 and a[:, 0].std() > 0 and a[:, 1].std() > 0:
            rs.append(np.corrcoef(a[:, 0], a[:, 1])[0, 1])
    rs = np.array(rs)
    camp = collections.Counter((r["year"], r["campaign"], r["protocol"]) for r in rows)
    zcamp = collections.Counter((r["year"], r["campaign"], r["protocol"]) for r in z)
    res = {"raw_rows": len(rows), "z_rows_2016_19": len(z),
           "rows_by_campaign": {"|".join(map(str, k)): {"raw": camp[k], "z": zcamp.get((str(k[0]), k[1], k[2]), 0)}
                                for k in sorted(camp)},
           "z_campaigns_without_raw": sorted("|".join(k) for k in zcamp if (int(k[0]), k[1], k[2]) not in camp),
           "unique_keys_z": len(zi), "unique_keys_raw": len(ri), "joined": len(common),
           "joined_share_of_z": round(len(common) / max(len(z), 1), 4),
           "annotator_groups": len(rs), "min_r_raw_vs_z": round(float(rs.min()), 6) if len(rs) else None,
           "share_r_above_0.999": round(float((rs > 0.999).mean()), 4) if len(rs) else None,
           "worker_ids_written": False}
    (ROOT / "results" / "da_raw_audit.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
