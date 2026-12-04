"""Text table for metric scoring (AmanaMT++ Layer B): every judged (year, test set, pair, system,
segment) of the early benchmark resolved to its exact source, reference and system-output text.

Stage 1 (this script): WMT10-18 from the statmt submission releases (txt / sgm / xml), RR judgments
(early_judgments) and per-annotator DA (da_judgments, WMT16-18). Not yet covered (documented gaps):
WMT06-09 (WMT06/09 outputs not staged; WMT07/08 formats), WMT11 Haitian Creole featured task,
WMT19 (mtme; separate loader). Segment convention: item (1-based global segment number, verified
against metric files by join_check_early.py / verify_da_offsets.py) -> line index item-1; this
script re-verifies it per (year, pair) with sentence chrF against a submitted lexical metric at
offsets -1/0/+1 (results/textbuild_verify.csv); a pair whose best offset is not 0 fails.

Outputs (in <bench>/text/):
  texts.parquet   key, src, hyp, ref, src_lang, tgt_lang: one row per unique text triple
                  (key = first 16 hex of SHA-256 over src, hyp, ref, tgt_lang)
  judged.parquet  year, testset, lp, system (judged name), out_system (file name), line, key
  results/textbuild_summary.json, results/textbuild_unmapped.csv, results/textbuild_verify.csv
Never reads WMT24-26 data. Usage: python -I textbuild.py <bench dir> <outputs_x dir> [years]
"""
import collections
import csv
import gzip
import hashlib
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd
from sacrebleu.metrics import CHRF
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.early import EXCLUDE, is_ref, name_mapper
from amanamt.early import testset as ts_of

ROOT = Path(__file__).resolve().parents[1]
B, OX = Path(sys.argv[1]), Path(sys.argv[2])
YEARS = [int(y) for y in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(range(2010, 2019))
LANG = {"cz": "cs"}
ROOTS = {2010: "wmt10-data/wmt10-data/xml", 2011: "wmt11-data/wmt11-data/sgm", 2012: "wmt12-data/wmt12-data/sgm",
         2013: "wmt13-data/wmt13-data/sgm", 2014: "wmt14-submissions/wmt14-data/txt",
         2015: "wmt15-submitted-data/wmt15-submitted-data/txt", 2016: "wmt16-submitted-data-v2/wmt16-submitted-data/txt",
         2017: "wmt17-submitted-data-v1/wmt17-submitted-data/txt", 2018: "wmt18-submitted-data-v1/wmt18-submitted-data/txt"}
# Release file names that differ from the judged system name. Each alias is a CANDIDATE: it is
# accepted only if the verification (our chrF vs the judged system's own submitted metric scores,
# results/textbuild_verify.csv, column alias) correlates at offset 0 like every other system.
ALIAS = {2012: {"onlineB": "goggle"}}   # WMT12 release ships "goggle.sgm" and no onlineB file
SEG = re.compile(r"<seg[^>]*>(.*?)</seg>", re.S | re.I)


def norm_lp(lp):
    s, t = lp.split("-")
    return f"{LANG.get(s, s)}-{LANG.get(t, t)}"


def read_text(p: Path):
    raw = p.read_bytes().decode("utf-8", errors="replace")
    if p.suffix in (".sgm", ".xml"):
        return [html.unescape(x.strip()) for x in SEG.findall(raw)]
    return raw.rstrip("\n").split("\n")


def outputs(year):
    """{(testset, lp): {system: path}} from file names."""
    res = collections.defaultdict(dict)
    root = OX / ROOTS[year] / ("tst-primary" if year == 2010 else "system-outputs")
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        n = p.name
        if year <= 2013:   # <ts>.<lp>.<sys>.(sgm|xml)
            m = re.match(r"^([^.]+)\.([a-z]{2,3}-[a-z]{2,3})\.(.+)\.(sgm|xml)$", n)
            if m:
                res[(m[1], norm_lp(m[2]))][m[3]] = p
        else:              # <ts>.<sys>.<lp>
            m = re.match(r"^([^.]+)\.(.+)\.([a-z]{2,3}-[a-z]{2,3})$", n)
            if m:
                res[(m[1], norm_lp(m[3]))][m[2]] = p
    if year == 2010:       # secondary submissions are separate files under tst-secondary
        for p in (OX / ROOTS[year] / "tst-secondary").rglob("*.xml"):
            m = re.match(r"^([^.]+)\.([a-z]{2,3}-[a-z]{2,3})\.(.+)\.xml$", p.name)
            if m:
                res[(m[1], norm_lp(m[2]))].setdefault(m[3], p)
    return res


def src_ref(year, ts, lp):
    s, t = lp.split("-")
    r = OX / ROOTS[year]
    rev = {v: k for k, v in LANG.items()}
    cands = {
        "src": [r / "sources" / f"{ts}-{s}{t}-src.{s}",
                r / "sources" / f"{ts}-{t}{s}-src.{s}", r / "sources" / f"{ts}-src.{s}.sgm",
                r / "sources" / f"{ts}-src.{rev.get(s, s)}.sgm", r / "src" / f"{ts}.{rev.get(s, s)}.src.xml",
                r / "src" / f"{ts}.{s}.src.xml"],
        "ref": [r / "references" / f"{ts}-{s}{t}-ref.{t}",
                r / "references" / f"{ts}-{t}{s}-ref.{t}", r / "references" / f"{ts}-ref.{t}.sgm",
                r / "references" / f"{ts}-ref.{rev.get(t, t)}.sgm", r / "ref" / f"{ts}.{rev.get(t, t)}.ref.xml",
                r / "ref" / f"{ts}.{t}.ref.xml",
                # WMT10 newssyscombtest2010: one reference file per pair, e.g. <ts>.en-cz.ref.xml
                r / "ref" / f"{ts}.{rev.get(s, s)}-{rev.get(t, t)}.ref.xml"]}
    out = {}
    for k, ps in cands.items():
        hit = [p for p in ps if p.exists()]
        out[k] = read_text(hit[0]) if hit else None
        out[k + "_path"] = hit[0] if hit else None
    return out["src"], out["ref"], out["src_path"]


DOC = re.compile(r'<doc[^>]*docid="([^"]*)"[^>]*>(.*?)</doc>', re.S | re.I)
SEGID = re.compile(r'<seg[^>]*id="?([^" >]+)"?[^>]*>', re.I)


def doc_lines(p):
    """{(docid, segid): 1-based global line} from an SGML/XML source, or {} for plain text.
    Needed where submitted metric scores number segments within each document (WMT10)."""
    if p is None or p.suffix not in (".sgm", ".xml"):
        return {}
    raw = p.read_bytes().decode("utf-8", errors="replace")
    res, ln = {}, 0
    for doc, body in DOC.findall(raw):
        for sid in SEGID.findall(body):
            ln += 1
            res[(doc, sid)] = ln
    return res


def judged_keys(year):
    """{(testset, lp, system): set(item)} for sentence-level judgments (RR, edit-accept; DA)."""
    jk = collections.defaultdict(set)
    with gzip.open(B / "early_judgments.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["year"] == str(year) and r["is_ref"] == "0" and r["protocol"] in ("rr", "af", "edit-accept"):
                ts = ts_of(year, r["task"], r["domain"])
                if ts:
                    jk[(ts, r["lp"], r["system"])].add(int(r["item"]))
    if year >= 2016:
        with gzip.open(B / "da_judgments.csv.gz", "rt", newline="") as f:
            for r in csv.DictReader(f):
                if r["year"] == str(year) and r["type"] in ("SYSTEM", "REPEAT"):
                    for s in r["system"].split("+"):
                        if not is_ref(s):
                            jk[(f"newstest{year}", r["lp"], s)].add(int(r["item"]))
    return jk


def tkey(src, hyp, ref, tgt):
    return hashlib.sha256("\x1f".join((src, hyp, ref or "", tgt)).encode()).hexdigest()[:16]


texts, judged, unmapped, verify, summary = {}, [], [], [], {}
chrf = CHRF()
for year in YEARS:
    outs, jk = outputs(year), judged_keys(year)
    # submitted lexical metric for verification: {(lp, ts, system): {seg: score}}
    vm = collections.defaultdict(dict); vname = {}
    with gzip.open(B / "metric_scores" / f"wmt{year % 100:02d}.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if re.match(r"^(sentBLEU|BLEU-4-v13a-c|BLEU|chrF\+?|chrF3|SIMPBLEU(_PREC)?|Meteor|METEOR|meteor[-_.a-z0-9]*|AMBER)$", r["metric"]) and r["score"] != "" \
                    and r["seg"].isdigit() and not EXCLUDE.match(r["metric"]):
                k = (r["lp"], r["testset"])
                if vname.setdefault(k, r["metric"]) == r["metric"]:
                    vm[(r["lp"], r["testset"], r["system"])][(r.get("doc") or "", r["seg"])] = float(r["score"])
    n_ok = n_items = 0
    for (ts, lp), sysfiles in sorted(outs.items()):
        need = {k: v for k, v in jk.items() if k[0] == ts and k[1] == lp}
        if not need:
            continue
        src, ref, src_path = src_ref(year, ts, lp)
        dl = doc_lines(src_path)
        mapn = name_mapper(set(sysfiles))
        tgt = lp.split("-")[1]
        for (_, _, sysj), items in need.items():
            n_items += len(items)
            osys = mapn(sysj) or (ALIAS.get(year, {}).get(sysj) if ALIAS.get(year, {}).get(sysj) in sysfiles else None)
            if not osys or src is None:
                unmapped.append(dict(year=year, testset=ts, lp=lp, system=sysj, n_items=len(items),
                                     reason="no source file" if src is None else "no output file"))
                continue
            hyp = read_text(sysfiles[osys])
            if len(hyp) != len(src) or (ref is not None and len(ref) != len(src)):
                unmapped.append(dict(year=year, testset=ts, lp=lp, system=sysj, n_items=len(items),
                                     reason=f"length mismatch src {len(src)} hyp {len(hyp)} ref {len(ref) if ref else None}"))
                continue
            for it in items:
                ln = it - 1
                if not 0 <= ln < len(src):
                    unmapped.append(dict(year=year, testset=ts, lp=lp, system=sysj, n_items=1, reason=f"item {it} out of range"))
                    continue
                k = tkey(src[ln], hyp[ln], ref[ln] if ref else None, tgt)
                texts.setdefault(k, (src[ln], hyp[ln], ref[ln] if ref else None, lp.split("-")[0], tgt))
                judged.append((year, ts, lp, sysj, osys, ln, k))
                n_ok += 1
            # verification: sentence chrF of our text vs the submitted lexical metric, offsets -1/0/+1
            vmn = name_mapper({s for (l, t, s) in vm if l == lp and t in (ts, "testset")})
            vs = vmn(sysj)
            sub = vm.get((lp, ts, vs)) or vm.get((lp, "testset", vs)) if vs else None
            if sub:   # (doc, seg) -> global 1-based line; doc-relative numbering where docs are given
                segs_int = [int(sg) for _, sg in sub]
                if len(set(segs_int)) == len(sub):          # globally numbered: seg is the line
                    sub = dict(zip(segs_int, sub.values(), strict=True))
                else:                                       # numbered within documents (WMT10)
                    glob_ = {dl[k]: v for k, v in sub.items() if k in dl}
                    if len(glob_) < len(sub):
                        raise SystemExit(f"{year} {ts} {lp} {sysj}: {len(sub) - len(glob_)} doc-relative "
                                         "metric segments not found in the source documents")
                    sub = glob_
            if sub and ref:
                segs = sorted(sub)[:300]
                row = dict(year=year, testset=ts, lp=lp, system=sysj, alias=osys if not mapn(sysj) else "", metric=vname.get((lp, ts)) or vname.get((lp, "testset")))
                for off in (-1, 0, 1):
                    pairs = [(chrf.sentence_score(hyp[s - 1 + off], [ref[s - 1 + off]]).score, sub[s])
                             for s in segs if 0 <= s - 1 + off < len(src)]
                    row[f"rho_off{off:+d}"] = round(float(spearmanr(*zip(*pairs, strict=True)).statistic), 4) if len(pairs) > 20 else ""
                got = {o: row[f"rho_off{o:+d}"] for o in (-1, 0, 1) if row[f"rho_off{o:+d}"] != ""}
                row["best_offset"] = max(got, key=got.get) if got else ""
                verify.append(row)
    summary[year] = dict(judged_items=n_items, mapped=n_ok)
    print(year, summary[year], flush=True)

od = B / "text"; od.mkdir(exist_ok=True)
tx = pd.DataFrame([(k, *v) for k, v in texts.items()], columns=["key", "src", "hyp", "ref", "src_lang", "tgt_lang"])
# Audit: every judged text must carry its source and reference (a missing file pattern once dropped
# all 31,873 WMT10 syscomb references silently; reference-based metrics would then return null).
for col in ("src", "ref", "hyp"):
    n_missing = int((tx[col].isna() | (tx[col] == "")).sum())
    summary[f"n_texts_missing_{col}"] = n_missing
    if col != "hyp" and n_missing:
        missing_keys = set(tx.key[tx[col].isna() | (tx[col] == "")])
        by = pd.DataFrame(judged, columns=["year", "testset", "lp", "system", "out_system", "line", "key"])
        print(by[by.key.isin(missing_keys)].groupby(["year", "testset", "lp"]).size().to_string())
        raise SystemExit(f"{n_missing} texts have no {col}; fix the file lookup in src_ref()")
tx.to_parquet(od / "texts.parquet.tmp", index=False); (od / "texts.parquet.tmp").replace(od / "texts.parquet")
jd = pd.DataFrame(judged, columns=["year", "testset", "lp", "system", "out_system", "line", "key"])
jd.to_parquet(od / "judged.parquet.tmp", index=False); (od / "judged.parquet.tmp").replace(od / "judged.parquet")
pd.DataFrame(unmapped).to_csv(ROOT / "results" / "textbuild_unmapped.csv", index=False)
vf = pd.DataFrame(verify)
vf.to_csv(ROOT / "results" / "textbuild_verify.csv", index=False)
bad = vf[vf["best_offset"].astype(str) != "0"] if len(vf) else vf
summary.update(n_texts=len(tx), n_judged_rows=len(jd), n_unmapped_rows=len(unmapped),
               n_verify=len(vf), n_verify_offset0_not_best=len(bad),
               texts_sha256=hashlib.sha256((od / "texts.parquet").read_bytes()).hexdigest())
(ROOT / "results" / "textbuild_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
