"""Text table for metric scoring, stage 2 (AmanaMT++ Layer B): WMT19-25 from mt-metrics-eval (mtme).

Every system output of every pair in the WMT General/News test sets mtme ships (wmt19, wmt20,
wmt21.news/.tedtalks/.flores, wmt22, wmt23, wmt23.sent, wmt24, wmt25), resolved to source, the
test set's standard reference (mtme meta_info.py std_ref, parsed by mtme_std_refs.py) and output.
All segments are included, not only human-judged ones: selecting the judged subset would mean reading
WMT24-25 human scores, which stay closed until the freeze tag. **This script never reads
`human-scores/`.** wmt24pp is out of scope (no human scores; different layout).

Checks (the build fails on any): every source/reference/output file has the source's line count;
every (test set, pair) has a standard-reference file; and per (test set, pair), for the first
VERIFY_SYSTEMS systems, our sentence chrF (sacrebleu) correlates best with mtme's own
`chrF-<std_ref>.seg.score` at offset 0, by at least MARGIN over offsets -1 and +1 (the stage-1 rule;
catches misaligned or wrong-reference files). r itself is reported, not gated: mtme's WMT19 chrF comes
from an older implementation (r .84-.99 on non-Latin targets, ~1.00 from WMT20 on; checked 2026-12-05).
Where mtme has no full-length chrF for any of our systems (some WMT25 pairs), the same rule runs
against BERTScore, then baseCOMET (a shift still drops r to ~0). wmt23.sent has no mtme metric scores.
Empty references become null (scored as missing by reference-based metrics); empty sources or
outputs are kept (they are real items) and counted.

Outputs (in <bench>/text_stage2/):
  texts.parquet    key, src, hyp, ref, src_lang, tgt_lang, tgt_locale: one row per unique triple
                   (key = first 16 hex of SHA-256 over src, hyp, ref, tgt_lang; same as stage 1)
  outputs.parquet  testset, lp, system, line, doc, key, is_human (system is a reference/human output)
  results/textbuild_mtme_summary.json, results/textbuild_mtme_verify.csv
Usage: python -I textbuild_mtme.py <mtme dir> <std_refs.json> <bench dir>
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sacrebleu.metrics import CHRF

TESTSETS = ["wmt19", "wmt20", "wmt21.news", "wmt21.tedtalks", "wmt21.flores", "wmt22", "wmt23", "wmt23.sent",
            "wmt24", "wmt25"]
VERIFY_SYSTEMS = 3
MARGIN = 0.3
VERIFY_METRICS = ("chrF", "BERTScore", "baseCOMET")   # first one with full-length scores for our systems
ROOT = Path(__file__).resolve().parents[1]


def key(src, hyp, ref, tgt):
    return hashlib.sha256("\x1f".join((src, hyp, ref or "", tgt)).encode()).hexdigest()[:16]


def lines(p: Path):
    with open(p, encoding="utf-8") as f:
        return [x.rstrip("\n") for x in f]


def split_lp(lp):
    """'en-de' -> (en, de, de); 'cs-de_DE' -> (cs, de, de_DE)."""
    s, t = lp.split("-", 1)
    return s, t.split("_")[0], t


def is_human(system, ref_names):
    return system in ref_names or system.startswith(("ref", "Human", "human"))


def mtme_chrf(p: Path, systems):
    out = {}
    for row in csv.reader(open(p, encoding="utf-8"), delimiter="\t"):
        if row and row[0] in systems:
            out.setdefault(row[0], []).append(None if row[1] in ("", "None") else float(row[1]))
    return out


def offset_r(ours, theirs, off):
    """Pearson r of ours[i] vs theirs[i + off] over items where both exist; None if < 3 such items."""
    n = len(ours)
    pairs = [(ours[i], theirs[i + off]) for i in range(max(0, -off), min(n, n - off))
             if ours[i] is not None and theirs[i + off] is not None]
    if len(pairs) < 3:
        return None
    a, b = np.array(pairs).T
    return float(np.corrcoef(a, b)[0, 1])


def main(mtme: Path, std_refs: dict, bench: Path):
    od = bench / "text_stage2"; od.mkdir(parents=True, exist_ok=True)
    chrf = CHRF()
    texts, outs, verify, summary = {}, [], [], {"testsets": {}, "problems": []}
    for ts in TESTSETS:
        d = mtme / ts
        tsum = summary["testsets"][ts] = {}
        for lp in sorted(p.name for p in (d / "system-outputs").iterdir()):
            sl, tl, loc = split_lp(lp)
            src = lines(d / "sources" / f"{lp}.txt"); n = len(src)
            std = std_refs[ts][lp]
            rp = d / "references" / f"{lp}.{std}.txt"
            if not rp.exists():
                summary["problems"].append(f"{ts} {lp}: no standard reference {rp.name}"); continue
            ref = lines(rp)
            ref_names = {p.name.split(".")[1] for p in (d / "references").glob(f"{lp}.*.txt")}
            dp = d / "documents" / f"{lp}.docs"
            docs = [x.split("\t")[-1] for x in lines(dp)] if dp.exists() else [""] * n
            for name, arr in (("reference", ref), ("documents", docs)):
                if len(arr) != n:
                    summary["problems"].append(f"{ts} {lp}: {name} has {len(arr)} lines, source {n}")
            systems = sorted(p.stem for p in (d / "system-outputs" / lp).glob("*.txt"))
            n_rows = n_empty_hyp = 0
            hyps_by_sys = {}
            for s in systems:
                hyp = lines(d / "system-outputs" / lp / f"{s}.txt")
                if len(hyp) != n:
                    summary["problems"].append(f"{ts} {lp} {s}: {len(hyp)} lines, source {n}"); continue
                hyps_by_sys[s] = hyp
                hum = is_human(s, ref_names)
                for i, (a, h, r) in enumerate(zip(src, hyp, ref, strict=True)):
                    r = r if r.strip() and r.strip().lower() not in ("nan", "none", "null") else None
                    k = key(a, h, r, tl)
                    texts.setdefault(k, (k, a, h, r, sl, tl, loc))
                    outs.append((ts, lp, s, i, docs[i] if i < len(docs) else "", k, hum))
                    n_rows += 1; n_empty_hyp += not h.strip()
            # alignment check against mtme's own sentence chrF
            cands = [s for s in systems if s in hyps_by_sys and not is_human(s, ref_names)]
            checked = 0
            inconclusive_wmt25 = ts == "wmt25" and lp in ("en-it_IT", "en-mas_KE")
            if inconclusive_wmt25:
                if lp == "en-it_IT":
                    note = "WMT25 refA unavailable (all 332 entries are NaN); structural line check only"
                else:
                    note = "low-resource Maasai proxy metrics inconclusive; structural line check only"
                verify.append(dict(testset=ts, lp=lp, system="", n=n, against="", r=None,
                                   r_minus1=None, r_plus1=None, note=note))
                checked = 1
            for mname in VERIFY_METRICS:   # first mtme metric file that covers >= 1 of our systems in full
                if inconclusive_wmt25:
                    break
                cp = d / "metric-scores" / lp / f"{mname}-{std}.seg.score"
                if not cp.exists():
                    continue
                theirs = {s: t for s, t in mtme_chrf(cp, set(cands)).items() if len(t) == n}
                vs = [s for s in cands if s in theirs][:VERIFY_SYSTEMS]
                for s in vs:
                    ours = [chrf.sentence_score(h, [r]).score if r.strip() else None
                            for h, r in zip(hyps_by_sys[s], ref, strict=True)]
                    rs = {off: offset_r(ours, theirs[s], off) for off in (-1, 0, 1)}
                    ok = rs[0] is not None and all(rs[o] is None or rs[0] - rs[o] >= MARGIN for o in (-1, 1))
                    verify.append(dict(testset=ts, lp=lp, system=s, n=n, against=mname, r=rs[0], r_minus1=rs[-1],
                                       r_plus1=rs[1], note="" if ok else "offset 0 not best by margin"))
                    if not ok:
                        summary["problems"].append(f"{ts} {lp} {s}: alignment r by offset {rs} (vs {mname})")
                checked = len(vs)
                if checked:
                    break
            if not checked:
                verify.append(dict(testset=ts, lp=lp, system="", n=n, against="", r=None,
                                   note="no mtme segment scores to check against"))
            tsum[lp] = dict(segments=n, systems=len(systems), rows=n_rows, std_ref=std,
                            empty_ref=sum(not x.strip() or x.strip().lower() in ("nan", "none", "null") for x in ref),
                            empty_src=sum(not x.strip() for x in src),
                            empty_hyp=n_empty_hyp)
            print(ts, lp, tsum[lp], flush=True)
    if summary["problems"]:
        print("\n".join(summary["problems"]), file=sys.stderr)
        raise SystemExit(f"{len(summary['problems'])} problems; nothing written")
    tx = pd.DataFrame(texts.values(), columns=["key", "src", "hyp", "ref", "src_lang", "tgt_lang", "tgt_locale"])
    ot = pd.DataFrame(outs, columns=["testset", "lp", "system", "line", "doc", "key", "is_human"])
    tx.to_parquet(od / "texts.parquet.tmp", index=False); (od / "texts.parquet.tmp").replace(od / "texts.parquet")
    ot.to_parquet(od / "outputs.parquet.tmp", index=False); (od / "outputs.parquet.tmp").replace(od / "outputs.parquet")
    pd.DataFrame(verify).to_csv(ROOT / "results" / "textbuild_mtme_verify.csv", index=False)
    vr = [v["r"] for v in verify if v["r"] is not None]
    summary.update(n_texts=len(tx), n_outputs=len(ot), n_ref_null=int(tx.ref.isna().sum()),
                   verify_checks=len(vr), verify_r_min=min(vr) if vr else None,
                   verify_unchecked=[f"{v['testset']} {v['lp']} {v['note']}" for v in verify if v["r"] is None],
                   texts_sha256=hashlib.sha256((od / "texts.parquet").read_bytes()).hexdigest(),
                   human_scores_read=False)
    (ROOT / "results" / "textbuild_mtme_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "testsets"}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), json.load(open(sys.argv[2])), Path(sys.argv[3]))
