"""Recover source index and system(s) for each WMT15 segment-level DA score (Graham's DAseg
release gives source, reference, MT text and a mean z score per line, but no system name).

For each DA line:
  1. source index: lines of newstest2015-<pair>-src whose text equals the DA source (whitespace
     normalized); if several, keep those whose reference also matches.
  2. systems: every submitted system whose output at that index equals the DA MT text. Several
     systems can share an identical output, so a line may map to more than one system; that is
     kept (n_systems_matched), not resolved by guessing.
  3. if no exact MT match: best difflib ratio over systems at that index, reported as "fuzzy" with
     its ratio (used only if ratio >= FUZZY_MIN; otherwise "unmatched").
No human score is analysed here; this is an alignment table.
Output: <out>/wmt15_da_alignment.csv, results/wmt15_da_alignment_summary.json
Usage: python -I align_wmt15_da.py <DAseg-wmt-newstest2015 dir> <wmt15-submitted-data/txt dir> <out dir>
"""
import collections
import csv
import difflib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DA, TXT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
FUZZY_MIN = 0.9

def norm(s):
    return re.sub(r"\s+", " ", s).strip()

def lines(p):
    return [norm(l) for l in open(p, encoding="utf-8", errors="replace")]

rows, summ = [], {}
for hp in sorted(DA.rglob("DAseg.newstest2015.human.*")):
    lp = hp.name.rsplit(".", 1)[1]; sl, tl = lp.split("-"); k = sl + tl
    d = {f: lines(next(DA.rglob(f"DAseg.newstest2015.{f}.{lp}"))) for f in ("source", "reference", "mt-system")}
    src = lines(TXT / "sources" / f"newstest2015-{k}-src.{sl}")
    ref = lines(TXT / "references" / f"newstest2015-{k}-ref.{tl}")
    outs = {re.sub(rf"^newstest2015\.|\.{lp}$", "", p.name): lines(p)
            for p in sorted((TXT / "system-outputs" / "newstest2015" / lp).iterdir())}
    by_src = collections.defaultdict(list)
    for i, s in enumerate(src):
        by_src[s].append(i)
    c = collections.Counter()
    for j in range(len(d["source"])):
        cand = by_src.get(d["source"][j], [])
        if len(cand) > 1:
            cand = [i for i in cand if ref[i] == d["reference"][j]] or cand
        if not cand:
            c["no_source"] += 1
            rows.append(dict(lp=lp, da_line=j + 1, src_index="", systems="", n_systems_matched=0,
                             match="no_source", ratio="")); continue
        i = cand[0]; mt = d["mt-system"][j]
        exact = [s for s, o in outs.items() if i < len(o) and o[i] == mt]
        if exact:
            m, sysl, ratio = "exact", exact, 1.0
        else:
            best = max(((difflib.SequenceMatcher(None, o[i], mt).ratio(), s) for s, o in outs.items()
                        if i < len(o)), default=(0, ""))
            ratio = round(best[0], 3)
            m, sysl = ("fuzzy", [best[1]]) if ratio >= FUZZY_MIN else ("unmatched", [])
        c[m] += 1; c["multi_system"] += len(sysl) > 1; c["ambiguous_source"] += len(cand) > 1
        rows.append(dict(lp=lp, da_line=j + 1, src_index=i + 1, systems="|".join(sysl),
                         n_systems_matched=len(sysl), match=m, ratio=ratio))
    summ[lp] = dict(c, n_lines=len(d["source"]), n_submitted_systems=len(outs))
    print(lp, summ[lp], flush=True)

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "wmt15_da_alignment.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
(ROOT / "results" / "wmt15_da_alignment_summary.json").write_text(json.dumps(summ, indent=1, sort_keys=True))
