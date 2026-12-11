"""Error-level fidelity of ESA spans to MQM spans, WMT23 en-de (development year; Isaac 2026-12-08).

Third level after metric rankings (RQ1/RQ3) and segment-level ordering (segment_fidelity.py): does a span protocol mark
the same errors, with the same severity, as expert MQM on the same outputs? Descriptive secondary output (rules §3).

Sources, all on the same WMT23 en-de outputs (system x mtme line):
  mqm        official WMT23 MQM (mtme human-scores/en-de.mqm.merged.seg.rating; target-side errors, end-exclusive
             character offsets; critical -> major, because ESA has only minor/major; neutral and zero-length dropped)
  esa1/esa2  the ESA authors' two ESA rounds (Kocmi et al. 2024; wmt-conference/ErrorSpanAnnotation,
             campaign-ruction-rc5: 240315rc5ESA / 240520rc6ESA). Spans are end-INCLUSIVE character offsets (checked
             2026-12-08: 85% of ends fall on a word boundary read inclusively vs 22% exclusively). "missing" spans
             mark omissions and have no position: counted per output, not in character overlap.
  esaai1/2   the same authors' AI-assisted ESA rounds (ESA^AI; campaigns named GEMBA in the release:
             240315rc5GEMBA / 240520rc6GEMBA; mapping reproduces their en-de.ESAAI-{1,2}.seg.score)
  ai_prefill the AI's pre-filled spans that ESA^AI annotators saw and edited (batch field "mqm"); its "holistic"
             score is span-derived, so only its span rows and acc_spans mean anything
  mqm_esa    the ESA authors' own MQM campaign on the same items (240315rc5MQM), a second MQM annotation from
             another annotator pool: the MQM-vs-MQM reference.
Mapping: batch item (documentID, targetID, itemID) -> "_item" = system | mtme line | doc. Validated 2026-12-08: the
batch texts equal the mtme lines for all 2,705 TGT items, and the mapped CSV scores reproduce the authors' published
en-de.ESA-{1,2}.seg.score on all but a handful of rows (outputs annotated twice; the first annotation is kept here).

Per pair (X, G), on the outputs every source labels (so rows are comparable), with G as reference:
  error presence    share of outputs where X and G agree on "has any target error" and on "has a major error";
                    Cohen's kappa for both
  character spans   micro precision / recall / F1 of X's marked characters against G's (all severities; and major)
  severity          on characters both mark, share with the same severity
  span-derived      item-grouped untied pairwise accuracy (amanamt.pairwise) against G's MQM-weighted score of
  score             X's holistic score and of X's span-derived score (-(minor + 5 x major); omissions count as major)
95% CIs: bootstrap over source segments (mtme lines), 1,000 draws, seed 20261208 (fresh per pair: all rows share the same resamples).
Writes results/error_level_dev.csv. Development diagnostics; WMT24 en-es only after the final test.
Usage: python -I scripts/error_level_fidelity.py <esa_spans dir> <mt-metrics-eval-v2 root> [--n-boot 1000]
"""
import argparse
import ast
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.holdback import check  # noqa: E402
from amanamt.pairwise import ItemPairs  # noqa: E402

SEED = 20261208
WEIGHT = {"minor": 1, "major": 5}


def esa_spans(raw: str):
    """ESA/Appraise span list -> ([(start, end_exclusive, severity)], n_omissions). Ends are inclusive in the export."""
    spans, omit = [], 0
    for s in json.loads(raw or "[]"):
        sev = "major" if s.get("severity") in ("major", "critical") else "minor"
        if s.get("start_i") == "missing" or s.get("end_i") == "missing":
            omit += 1 if sev == "major" else 0
            spans.append((None, None, sev))
            continue
        a, e = int(s["start_i"]), int(s["end_i"]) + 1
        if e > a:
            spans.append((a, e, sev))
    return spans, omit


def mqm_spans(raw: str):
    """mtme MQM rating JSON -> [(start, end_exclusive, severity)], target side only; critical -> major."""
    out = []
    for e in json.loads(raw)["errors"]:
        sev = {"critical": "major", "major": "major", "minor": "minor"}.get(e["severity"])
        if e.get("is_source_error") or sev is None or e["end"] <= e["start"]:
            continue
        out.append((e["start"], e["end"], sev))
    return out


def char_map(spans):
    """{char index: severity}; a character inside a major and a minor span counts as major."""
    m = {}
    for a, e, sev in spans:
        if a is None:
            continue
        for i in range(a, e):
            if m.get(i) != "major":
                m[i] = sev
    return m


def span_score(spans):
    """MQM-style score from spans (higher is better); positionless omissions included."""
    return -float(sum(WEIGHT[s] for _, _, s in spans))


def kappa(x, y):
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    po = (x == y).mean(); pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def load_esa(D: Path, batch: str, scores: str):
    """{(system, line): (score, spans)}; first annotation kept when an output was annotated twice."""
    m = {}
    for b in json.load(open(D / batch)):
        for i in b["items"]:
            if i["itemType"] == "TGT" and "_item" in i:
                s, n, _ = [x.strip() for x in i["_item"].split("|")]
                m.setdefault((i["documentID"], i["targetID"], int(i["itemID"])), set()).add((s, int(n)))
    out, dup = {}, 0
    for r in csv.reader(open(D / scores)):
        if r[3] != "TGT":
            continue
        v = m.get((r[7], r[1], int(r[2])))
        if not v or len(v) != 1:
            continue
        (s, n), = v
        if (s, n) in out:
            dup += 1; continue
        out[(s, n)] = (float(r[6]), esa_spans(r[9])[0])
    return out, dup


def load_prefill(D: Path, batch: str):
    """AI pre-filled spans shown to ESA^AI annotators (batch item field "mqm", a Python-literal list; same
    end-inclusive offsets as the annotations). Score = span-derived (the AI gave no holistic score here)."""
    out = {}
    for b in json.load(open(D / batch)):
        for i in b["items"]:
            if i["itemType"] == "TGT" and "_item" in i:
                s, n, _ = [x.strip() for x in i["_item"].split("|")]
                raw = i.get("mqm") or []
                raw = ast.literal_eval(raw) if isinstance(raw, str) else raw   # string or already a list
                sp = esa_spans(json.dumps(raw))[0]
                out.setdefault((s, int(n)), (span_score(sp), sp))
    return out


def load_xcomet(path: Path, hyp: dict):
    """xcomet_spans.py output -> {(system, line): (score, spans)}; critical -> major. xCOMET's character offsets
    include the leading whitespace (or BOM) of the first subword (checked 2026-12-09: span text == hyp[a:z] for 29%
    of spans, found in hyp for 99.5%); offsets are trimmed to the non-space text, which is what MQM marks."""
    import gzip
    out = {}
    for line in gzip.open(path, "rt"):
        r = json.loads(line)
        h = hyp[r["key"]]
        sp = []
        for e in r["spans"]:
            a, z = trim(h, int(e["start"]), int(e["end"]))
            if z > a:
                sp.append((a, z, "major" if e["severity"] in ("major", "critical") else "minor"))
        out[(r["system"], r["line"])] = (r["score"], sp)
    return out


def trim(h: str, a: int, z: int):
    ws = " \t\n\ufeff\u00a0"
    while a < z and h[a] in ws:
        a += 1
    while z > a and h[z - 1] in ws:
        z -= 1
    return a, z


def load_mqm(MT: Path):
    out, cnt = {}, {}
    for line in open(MT / "wmt23/human-scores/en-de.mqm.merged.seg.rating"):
        f = line.rstrip("\n").split("\t"); s = f[0]; cnt[s] = cnt.get(s, -1) + 1
        if f[1] != "None":
            sp = mqm_spans(f[1]); out[(s, cnt[s])] = (span_score(sp), sp)
    return out


def run_pairs(src, pairs, n_boot, dups=None):
    """One row per (x, reference) pair. Each pair gets a fresh RNG with the same seed, so every row uses the same
    bootstrap resamples and a row's CI does not depend on which other pairs run before it."""
    rows = []
    for x, g in pairs:
        r = dict(x=x, reference=g, **compare(src[x], src[g], np.random.default_rng(SEED), n_boot),
                 dup_x=(dups or {}).get(x, 0), n_boot=n_boot)
        rows.append(r); print(r, flush=True)
    return rows


def compare(X, G, rng, n_boot):
    keys = sorted(set(X) & set(G))
    systems = sorted({s for s, _ in keys}); lines = sorted({n for _, n in keys})
    si = {s: i for i, s in enumerate(systems)}; li = {n: i for i, n in enumerate(lines)}
    seg = np.array([li[n] for _, n in keys])
    anyx = np.array([len(X[k][1]) > 0 for k in keys])   # omissions count as errors
    anyg = np.array([len(G[k][1]) > 0 for k in keys])
    majx = np.array([any(s == "major" for _, _, s in X[k][1]) for k in keys])
    majg = np.array([any(s == "major" for _, _, s in G[k][1]) for k in keys])
    per = np.zeros((len(keys), 7))   # inter, nx, ng, inter_major, nx_major, ng_major, same_severity
    for j, k in enumerate(keys):
        cx, cg = char_map(X[k][1]), char_map(G[k][1])
        both = cx.keys() & cg.keys()
        per[j] = (len(both), len(cx), len(cg),
                  sum(cx[i] == "major" and cg[i] == "major" for i in both),
                  sum(v == "major" for v in cx.values()), sum(v == "major" for v in cg.values()),
                  sum(cx[i] == cg[i] for i in both))
    gold = np.full((len(systems), len(lines)), np.nan); hol = gold.copy(); spn = gold.copy()
    for k in keys:
        gold[si[k[0]], li[k[1]]] = G[k][0]; hol[si[k[0]], li[k[1]]] = X[k][0]; spn[si[k[0]], li[k[1]]] = span_score(X[k][1])

    def stats(w_out, w_seg):
        S = (per * w_out[:, None]).sum(0)
        p, r = S[0] / S[1] if S[1] else np.nan, S[0] / S[2] if S[2] else np.nan
        pm, rm = S[3] / S[4] if S[4] else np.nan, S[3] / S[5] if S[5] else np.nan
        f = lambda a, b: 2 * a * b / (a + b) if a + b else np.nan  # noqa: E731
        wsum = w_out.sum()
        return dict(agree_any=float((w_out * (anyx == anyg)).sum() / wsum),
                    agree_major=float((w_out * (majx == majg)).sum() / wsum),
                    char_p=p, char_r=r, char_f1=f(p, r), major_p=pm, major_r=rm, major_f1=f(pm, rm),
                    sev_agree=S[6] / S[0] if S[0] else np.nan,
                    acc_holistic=ItemPairs(gold, hol).acc_untied(w_seg),
                    acc_spans=ItemPairs(gold, spn).acc_untied(w_seg))
    point = stats(np.ones(len(keys)), None)
    point["kappa_any"], point["kappa_major"] = kappa(anyx, anyg), kappa(majx, majg)
    bs = []
    for _ in range(n_boot):
        w_seg = np.bincount(rng.integers(0, len(lines), len(lines)), minlength=len(lines)).astype(float)
        bs.append(stats(w_seg[seg], w_seg))
    row = dict(n_outputs=len(keys), n_systems=len(systems), n_segments=len(lines),
               share_x_any=round(float(anyx.mean()), 4), share_g_any=round(float(anyg.mean()), 4))
    for k, v in point.items():
        row[k] = round(float(v), 4)
        if k in bs[0]:
            b = np.array([d[k] for d in bs], float)
            row[k + "_lo"], row[k + "_hi"] = (round(float(np.nanquantile(b, q)), 4) for q in (.025, .975))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("esa"); ap.add_argument("mtme"); ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--xcomet-dir", default=str(Path.home() / "nobackup/archive/amanamt_bench/xcomet_spans"))
    a = ap.parse_args()
    check("wmt23")
    D, MT = Path(a.esa), Path(a.mtme)
    src = {"mqm": load_mqm(MT), "ai_prefill": load_prefill(D, "batches_wmt23_en-de_gemba.json")}
    dups = {}
    for name, batch, scores in (("esa1", "batches_wmt23_en-de_esa.json", "240315rc5ESA.scores.csv"),
                                ("esa2", "batches_wmt23_en-de_esa.json", "240520rc6ESA.scores.csv"),
                                ("esaai1", "batches_wmt23_en-de_gemba.json", "240315rc5GEMBA.scores.csv"),
                                ("esaai2", "batches_wmt23_en-de_gemba.json", "240520rc6GEMBA.scores.csv"),
                                ("mqm_esa", "batches_wmt23_en-de_mqm.json", "240315rc5MQM.scores.csv")):
        src[name], dups[name] = load_esa(D, batch, scores)
    xf = {m: Path(a.xcomet_dir) / f"wmt23_en-de.{m}.jsonl.gz" for m in ("xCOMET-XL", "xCOMET-XXL")}
    if any(f.is_file() for f in xf.values()):
        import pandas as pd
        hyp = pd.read_parquet(Path(a.xcomet_dir).parent / "text_stage2/texts.parquet", columns=["key", "hyp"])
        hyp = dict(zip(hyp.key, hyp.hyp, strict=True))
        for m, f in xf.items():
            if f.is_file():
                src[m.lower().replace("-", "_")] = load_xcomet(f, hyp)
    # every pair on the same outputs: those all sources label (comparable rows)
    common = set.intersection(*(set(v) for v in src.values()))
    src = {k: {o: v[o] for o in common} for k, v in src.items()}
    print("common outputs", len(common), flush=True)
    pairs = [(x, "mqm") for x in ("esa1", "esa2", "esaai1", "esaai2", "ai_prefill", "mqm_esa")]
    pairs += [(x, "mqm") for x in ("xcomet_xl", "xcomet_xxl") if x in src]
    pairs += [("esa1", "esa2"), ("esaai1", "esaai2"), ("esa1", "mqm_esa"), ("esaai1", "ai_prefill"),
              ("esaai2", "ai_prefill"), ("esa1", "ai_prefill")]
    rows = run_pairs(src, pairs, a.n_boot, dups)
    out = Path(__file__).resolve().parents[1] / "results" / "error_level_dev.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
