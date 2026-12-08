"""Shared rules for parsing the WMT16-19 Direct Assessment releases (scripts/da_wmt.py: per-worker z table;
scripts/da_raw.py: raw 0-100 table). Moved here unchanged from da_wmt.py (2026-12-08) so both tables use the same
campaign/pool rules and the same salted annotator hash, and therefore join row for row.

PRIVACY: some WorkerId values in these releases are real names/e-mail addresses; `anon` replaces every one with a
salted SHA-256 prefix. Raw IDs are never written or printed.
"""
import csv
import gzip
import hashlib
import io

SALT = "amanamt++-da"
FIELDS = ["year", "campaign", "level", "lp", "protocol", "pool", "primary", "annotator", "item",
          "group", "system", "type", "score", "time"]


def anon(year, campaign, wid):
    return hashlib.sha256(f"{SALT}|{year}|{campaign}|{wid}".encode()).hexdigest()[:12]


def opener(p):
    return io.TextIOWrapper(gzip.open(p), encoding="utf-8", newline="") if p.suffix == ".gz" \
        else open(p, encoding="utf-8", newline="")


def campaign_of(year, path):
    s = str(path)
    if year == 2016:
        if "DA-seg-anon" in s: return "seg", "seg", "crowd-mturk", 1  # noqa: E701
        return "sys", "sys", "crowd-mturk", 1
    if year == 2017:
        if "anon-proc-hits-seg" in s: return "seg", "seg", "crowd-mturk", 1  # noqa: E701
        if "sys-mturk" in s: return "sys-mturk", "sys", "crowd-mturk", 1  # noqa: E701
        if "sys-appraise" in s: return "sys-appraise", "sys", "researcher", 1  # noqa: E701
        if "sys-combined" in s: return "sys-combined", "sys", "mixed", 0  # noqa: E701
    if year == 2018:
        return "main", "sys", None, 1  # pool set per row (HITId "NA" = Appraise researcher)
    if year == 2019:
        name = [p for p in path.parts if "humaneval-newstest2019" in p][0].replace("-humaneval-newstest2019", "")
        # Turkle: shared-task participants' annotations (WMT19 findings, Barrault et al. 2019, sec. 3)
        pool = {"appraise": "researcher", "mturk": "crowd-mturk", "turkle": "researcher"}.get(name.split("-")[0], "unspecified")
        return name, ("doc" if "doclevel" in name else "sys"), pool, 1
    raise ValueError(path)


def records(p):
    """Rows of one per-annotator file as dicts. Most files are tab-separated; the WMT19 MTurk document-level
    files are space-separated (field counts audited 2026-12-04: 0 mismatches)."""
    fh = opener(p); head = fh.readline(); fh.seek(0)
    if "\t" in head:
        yield from csv.DictReader(fh, delimiter="\t")
    else:
        for line in list(fh)[1:]:
            if line.strip():
                yield dict(zip(head.split(), line.split(), strict=True))


def row(year, p, kind, lp, r):
    """One output row (FIELDS) from a parsed record."""
    camp, level, pool, primary = campaign_of(year, p)
    return dict(year=year, campaign=camp, level=level, lp=lp, protocol={"ad": "da-adequacy", "fl": "da-fluency"}[kind],
                pool=pool or ("researcher" if r["HITId"] == "NA" else "crowd-mturk"), primary=primary,
                annotator=anon(year, camp, r["WorkerId"]), item=r["sid"], group=r["HITId"], system=r["sys_id"],
                type=r["type"], score=r["score"], time=r["time"])
