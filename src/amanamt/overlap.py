"""Training-overlap flags (analysis_rules §6, §6a): was a metric trained on a WMT year's human labels for a pair?

Rules live in data/training_overlap.json (sources quoted there). status(metric, year, lp) -> "yes" | "unknown" | "no":
"yes" if any rule marks the year and pair as trained; else "unknown" if any rule leaves it undisclosed; else "no".
Label type is ignored by default: training on any human label of a year means the year's test items were seen.
"""
import fnmatch
import json
from functools import lru_cache
from pathlib import Path

TABLE = Path(__file__).resolve().parents[2] / "data" / "training_overlap.json"


@lru_cache(maxsize=1)
def _rules() -> dict:
    fam = json.loads(TABLE.read_text())["families"]
    out = {}
    for f in fam.values():
        for m in f["metrics"]:
            if m in out:
                raise ValueError(f"{m} listed in two families")
            out[m] = f["rules"]
    return out


def metrics() -> set:
    return set(_rules())


def _match(rule: dict, year: int, lp: str, label: str | None) -> bool:
    if rule["years"] != "all" and year not in rule["years"]:
        return False
    if label and rule["label"] not in ("any", label):
        return False
    lps = ["*"] if rule["lps"] == "*" else rule["lps"]
    if not any(fnmatch.fnmatchcase(lp, p) for p in lps):
        return False
    return not any(fnmatch.fnmatchcase(lp, p) for p in rule.get("exclude", []))


def status(metric: str, year: int, lp: str, label: str | None = None) -> str:
    rules = _rules()
    if metric not in rules:
        raise KeyError(f"{metric} has no training-overlap entry in {TABLE.name}")
    hits = {r["status"] for r in rules[metric] if _match(r, year, lp, label)}
    return "yes" if "yes" in hits else "unknown" if "unknown" in hits else "no"
