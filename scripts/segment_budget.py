"""Segment-level exchange rate on WMT23 en-de (development year; Isaac 2026-12-09): how does untied pairwise accuracy
against MQM grow with the number of cheap ratings per output, and where does a second MQM rater sit?

The only development cell with several independent cheap ratings per output and per-rater MQM is WMT23 en-de: the
ESA authors' two ESA rounds and two ESA^AI rounds (scores in mtme format, validated in error_level_fidelity.py) and
10 MQM raters, each output rated by >= 2 of them (official files human-scores/en-de.mqm.raterN.seg.rating).
Design (same gold for every probe): per draw, each output gets one MQM rater drawn at random as GOLD; probes are
  MQM-1   a different MQM rater on that output (1 expert rating)
  ESA-B   B = 1 (each round alone, averaged over the two rounds) or 2 (mean of both rounds)
  ESAAI-B the same for AI-assisted ESA
Outputs: system x line rated by >= 2 MQM raters and by every probe source; human references excluded. Statistic:
item-grouped untied pairwise accuracy (amanamt.pairwise), the RQ1/RQ3 statistic. N_DRAW gold draws; the spread over
draws is reported, and a 95% bootstrap over source segments for the mean draw.
Writes results/segment_budget_dev.csv. Descriptive development diagnostic.
Usage: python scripts/segment_budget.py <wmt_raw dir> <mt-metrics-eval-v2 root> [--n-draw 50] [--n-boot 1000]
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.holdback import check  # noqa: E402
from amanamt.mtme import rater_scores, read_seg  # noqa: E402
from amanamt.pairwise import ItemPairs  # noqa: E402

SEED = 20261209


def draw_gold_probe(R, rng):
    """R: raters x systems x segments (NaN = not rated). Per output, a random rated rater as gold and a different
    rated rater as probe. Outputs with < 2 raters -> NaN."""
    rated = np.isfinite(R)
    key = np.where(rated, rng.random(R.shape), -1.0)
    order = np.argsort(-key, axis=0)                  # rated raters first, in random order
    g_idx, p_idx = order[0], order[1]
    gold = np.take_along_axis(R, g_idx[None], 0)[0]
    probe = np.take_along_axis(R, p_idx[None], 0)[0]
    two = rated.sum(0) >= 2
    return np.where(two, gold, np.nan), np.where(two, probe, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw"); ap.add_argument("mtme")
    ap.add_argument("--n-draw", type=int, default=50); ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    check("wmt23")
    RAW, MT = Path(a.raw), Path(a.mtme)
    cheap = {k: read_seg(RAW / "esa_wmt23" / f"en-de.{k}.seg.score") for k in ("ESA-1", "ESA-2")}
    cheap |= {k: read_seg(RAW / "esa_wmt23_spans" / f"en-de.{k}.seg.score") for k in ("ESAAI-1", "ESAAI-2")}
    Rd = rater_scores(MT / "wmt23" / "human-scores", "en-de")
    systems = sorted(s for s in set.intersection(*(set(v) for v in cheap.values()))
                     if not s.startswith("ref") and any(s in Rd[r] for r in Rd))
    n_seg = len(next(iter(cheap["ESA-1"].values())))
    raters = sorted(Rd)
    R = np.full((len(raters), len(systems), n_seg), np.nan)
    for i, r in enumerate(raters):
        for j, s in enumerate(systems):
            if s in Rd[r]:
                R[i, j, :len(Rd[r][s])] = Rd[r][s][:n_seg]
    C = {k: np.array([v[s][:n_seg] for s in systems]) for k, v in cheap.items()}
    ok = (np.isfinite(R).sum(0) >= 2) & np.all([np.isfinite(c) for c in C.values()], axis=0)
    probes = {"ESA-1": [C["ESA-1"], C["ESA-2"]], "ESA-2": [(C["ESA-1"] + C["ESA-2"]) / 2],
              "ESAAI-1": [C["ESAAI-1"], C["ESAAI-2"]], "ESAAI-2": [(C["ESAAI-1"] + C["ESAAI-2"]) / 2]}
    rng = np.random.default_rng(SEED)
    segs = np.flatnonzero(ok.sum(0) >= 2)
    vals = {k: [] for k in ["MQM-1", *probes]}
    boots = {k: np.zeros(a.n_boot) for k in vals}
    W = [np.bincount(rng.choice(segs, len(segs)), minlength=n_seg).astype(float) for _ in range(a.n_boot)]
    for _ in range(a.n_draw):
        gold, mq = draw_gold_probe(R, rng)
        g = np.where(ok, gold, np.nan)
        cur = {"MQM-1": [np.where(ok, mq, np.nan)]} | {k: [np.where(ok, x, np.nan) for x in v] for k, v in probes.items()}
        for k, xs in cur.items():
            ips = [ItemPairs(g, x) for x in xs]
            vals[k].append(np.mean([ip.acc_untied() for ip in ips]))
            boots[k] += np.array([np.mean([ip.acc_untied(w) for ip in ips]) for w in W]) / a.n_draw
    rows = []
    for k, v in vals.items():
        v = np.array(v)
        rows.append(dict(probe=k, ratings_per_output=int(k[-1]), protocol=k[:-2], n_systems=len(systems),
                         n_segments=len(segs), n_outputs=int(ok[:, segs].sum()), acc_untied=round(float(v.mean()), 4),
                         draw_sd=round(float(v.std()), 4), ci_lo=round(float(np.quantile(boots[k], .025)), 4),
                         ci_hi=round(float(np.quantile(boots[k], .975)), 4), n_draw=a.n_draw, n_boot=a.n_boot))
        print(rows[-1], flush=True)
    out = Path(__file__).resolve().parents[1] / "results" / "segment_budget_dev.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
