"""Shared helpers for joining early-year (WMT09-16) human judgments to submitted metric scores.
Used by join_check_early.py and rr_reliability.py so the provenance check and the analysis use
the same test-set and system-name rules."""
import re
import numpy as np

ANCHOR = re.compile(r"^(BLEU|bleu|sentBLEU|Meteor|METEOR|meteor|chrF|CHRF)", re.I)
# Orientation is DECLARED, not inferred: error-rate families are lower-is-better; all other
# metrics higher-is-better. The anchor correlation only flags conflicts for checking against the
# metrics-task papers (column orientation_conflicts); nothing is flipped on correlation.
# Whole names, not prefixes: a case-insensitive "^TER" prefix also matched TerrorCat (bug fixed
# 2026-12-02). Covers TER, TERp, TERp_A, CharacTER/CHARACTER, ITER, wcd6p4er, *ErrCats.
# total-BS: "a simple sum" of the lengths of "bad segments" (word subsequences present only in
# the hypothesis or the reference), i.e. an error count (Stanojevic et al. 2015, WMT15 metrics task
# paper, sec. 2.2.2; Mark Fishel's metric, no own paper). Checked 2026-12-02.
# Checked and kept higher-is-better despite a label-free anchor conflict:
#   mp4ibm1 - IBM1 probability of morpheme + POS-4gram scores (Popovic et al. 2011, W11-2109,
#     eq. 3, sec. 3); released as log-probabilities (<= 0). The anchor conflict is sentence
#     length (unnormalized log-probability pooled over segments), which cancels within an item.
#   usaar-zwickel-cosine2meteor - Bayesian ridge regression from cosine similarity onto METEOR
#     (Vela and Tan 2015, W15-3051, sec. 3.3): a predicted METEOR. It anti-correlates with Meteor
#     in every WMT15 cell and its official WMT15 correlations are near zero; kept as designed
#     (orientation is never chosen from behaviour) and noted as anomalous.
#   TerrorCat - was only "conflicting" because a case-insensitive ^TER prefix flipped it.
#   depcheck - "1 - RDER", RDER = share of nodes post-edited by Depfix (Bojar et al. 2016, WMT16
#     metrics paper W16-2302, sec. 2.4.4). Released values are fractions (mean .72, 4.4% exactly 1),
#     consistent with 1 - RDER. Anchor conflict (rho -.29, en-cs only) noted as anomalous, not flipped.
LOWER_BETTER = re.compile(r"^(TER|TERp(_A)?|WER|PER|CDER|CharacTER|ITER|total-BS)$|^wcd\d|ErrCats$", re.I)
# Not metrics of translation quality to rank: oracle built from human judgments (circular),
# random baselines, and a leaked header row.
EXCLUDE = re.compile(r"^(Oracle|random\d*|metric)$", re.I)


def testset(year, task, domain):
    if year == 2010 and task == "news":
        return "newssyscombtest2010"   # WMT10 metric scores; joins by (document, segment), see seg_of
    if domain == "news-discussion": return f"newsdiscusstest{year}"   # WMT15 en-fr / fr-en
    if task in ("news", "shared"): return f"newstest{year}"
    if task == "system-combination": return f"newssyscombtest{year}"
    if task.startswith("featured-haitian"): return f"HCsyscombtest{year}.ht{domain}"
    return None

def key(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())

def case_key(s):
    """Punctuation-insensitive key that preserves case for the first join attempt."""
    return re.sub(r"[^A-Za-z0-9]", "", s)

def name_mapper(msys):
    """Judged system name -> metric-file system name: exact, then case/punctuation-insensitive,
    then without a trailing submission id (metric files name online systems "online-A.0", the
    judgments "online-A"). Exact-case normalized matches precede case-insensitive matches so
    metric files that spell the same online provider as both online-A and online-a do not make
    the released human name online-A falsely ambiguous. A key shared by two metric-file systems
    at the same matching stage is ambiguous and not used."""
    def index(f):
        d = {}
        for s in msys:
            d.setdefault(f(s), set()).add(s)
        return {k: next(iter(v)) for k, v in d.items() if len(v) == 1}
    by_case_key = index(case_key)
    by_case_base = index(lambda s: case_key(re.sub(r"\.\d+$", "", s)))
    by_key = index(key)
    by_base = index(lambda s: key(re.sub(r"\.\d+$", "", s)))
    def mapn(s):
        if s in msys: return s
        return (by_case_key.get(case_key(s))
                or by_case_base.get(case_key(re.sub(r"\.\d+$", "", s)))
                or by_key.get(key(s))
                or by_base.get(key(re.sub(r"\.\d+$", "", s))))
    return mapn

def canonicalize_systems(mets):
    """mets: {metric: {(system, seg): score}} for one pair/test set. Metric files sometimes spell
    one system differently (WMT16: DTED writes "online-a.0", the other metrics "online-A.0").
    Spellings that differ only in case/punctuation are merged to the spelling most metrics use,
    unless some single metric uses two of them (then they are distinct systems and kept apart).
    Returns a new dict with merged system names."""
    import collections
    users = collections.defaultdict(lambda: collections.defaultdict(set))   # key -> spelling -> metrics
    for m, d in mets.items():
        for s in {s for s, _ in d}:
            users[key(s)][s].add(m)
    canon = {}
    for k, sp in users.items():
        if len(sp) < 2:
            continue
        ms = [m for v in sp.values() for m in v]
        if len(ms) != len(set(ms)):
            continue   # one metric scores two spellings: distinct systems
        best = max(sorted(sp), key=lambda s: len(sp[s]))
        canon.update({s: best for s in sp if s != best})
    if not canon:
        return mets
    return {m: {(canon.get(s, s), g): v for (s, g), v in d.items()} for m, d in mets.items()}

def annotator_hash(year, raw):
    """Salted SHA-256 prefix of a released annotator ID. Some early releases use real Amazon MTurk
    worker IDs (WMT10), which can be linked to public profiles; raw IDs are never written."""
    import hashlib
    return hashlib.sha256(f"amanamt++-early|{year}|{raw}".encode()).hexdigest()[:12]

def load_segmap(path):
    """WMT10: {lp: {(document, segment): srcIndex}} written by early_wmt.py from the judgment files
    (README: srcIndex <-> (docid, segid) is one-to-one)."""
    import csv
    m = {}
    for r in csv.DictReader(open(path, newline="")):
        m.setdefault(r["lp"], {})[(r["doc"], r["seg"])] = int(r["item"])
    return m

def seg_of(year, r, segmap):
    """Metric-score row -> item index comparable with the judgments' item field. WMT10 metric
    files number segments within documents; every other year uses a global segment number.
    Returns None for a WMT10 segment never judged."""
    if year == 2010:
        return segmap.get(r["lp"], {}).get((r["doc"], r["seg"]))
    return int(r["seg"])

def normalize_score(protocol, value):
    """Normalize released missing-value markers without changing valid scale values."""
    return "" if protocol == "af" and value == "-" else value

def tau_like(D, sel):
    """D: pairs x metrics score differences (better - worse); sel: boolean over pairs."""
    d = D[sel]
    c = (d > 0).sum(0); n = len(d)
    return (2 * c - n) / max(n, 1)   # (Conc - Disc) / (Conc + Disc), ties count as Disc

def sysname(s):
    """newstest2013.cs-en.cu-zeman.2710 -> cu-zeman.2710; newstest2015.online-E.0.en-de.txt -> online-E.
    Submission numbers are kept: one team can submit several systems (WMT15 USAAR-gacha.3962 and
    .4108 are ranked on the same screen). Only the placeholder 0 of online systems is dropped."""
    parts = [p for p in s.split(".") if not (p.startswith(("newstest", "newsdiscusstest")) or p in ("txt", "0")
             or re.fullmatch(r"[a-z]{2}-[a-z]{2}", p))]
    return ".".join(parts) or s

def is_ref(s):
    return s.lower() in ("_ref", "ref", "reference", "human")
