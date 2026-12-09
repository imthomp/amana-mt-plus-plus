"""Render notes/freeze_package.md: the one short document Eric K. Ringger reviews before the freeze tag.

Prose is fixed below; every data number is read from results/*.csv at render time (never typed), so rerunning an
analysis and this script keeps the document current. Build artifact: edit this script, not the .md.
Usage: python scripts/freeze_package.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def f2(x):
    if pd.isna(x):
        return ""
    return f"{round(x, 2) + 0.0:.2f}".replace("-0.", "−.").replace("0.", ".")   # + 0.0 turns -0.0 into 0.0


def ci(lo, hi):
    return f"[{f2(lo)}, {f2(hi)}]"


def table(df, cols, heads):
    out = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    return "\n".join(out)


def rq1_dev():
    d = pd.read_csv(R / "rq1_cells_dev_B_acc_untied.csv")
    d["protocol"] = d.protocol.where(~d.protocol.str.startswith("mqm"), d.protocol + " (second MQM, reference)")
    d["tau"] = d.tau_b.map(f2); d["ci"] = [ci(a, b) for a, b in zip(d.ci_lo, d.ci_hi, strict=True)]
    return table(d, ["testset", "lp", "protocol", "n_systems", "n_source_segments", "tau", "ci"],
                 ["test set", "pair", "label source", "systems", "segments", "τ_b vs MQM", "95% CI"])


def premqm():
    d = pd.read_csv(R / "rq1_premqm_B.csv")
    d = d[(d.metric_set == "all") & d.meets_minimums]
    g = d.groupby(["year", "source_a", "source_b"], sort=True).agg(
        cells=("tau_b", "size"), tau=("tau_b", "median"), sa=("split_a", "median"), sb=("split_b", "median"))
    g = g.reset_index()
    for c in ("tau", "sa", "sb"):
        g[c] = g[c].map(f2)
    return table(g, ["year", "source_a", "source_b", "cells", "tau", "sa", "sb"],
                 ["year", "source A", "source B", "cells", "median τ_b (A vs B)", "median split A", "median split B"])


def segfid():
    p = R / "segment_fidelity_dev.csv"
    d = pd.read_csv(p)
    d["acc"] = d.acc_untied.map(f2); d["ci"] = [ci(a, b) for a, b in zip(d.ci_lo, d.ci_hi, strict=True)]
    d["ceil"] = d.mqm_split.map(f2); d["best"] = d.metric_best_acc.map(f2) + " (" + d.metric_best + ")"
    d["med"] = d.metric_median_acc.map(f2)
    return table(d, ["testset", "lp", "protocol", "n_segments", "acc", "ci", "ceil", "med", "best"],
                 ["test set", "pair", "cheap protocol", "segments", "acc vs MQM", "95% CI", "MQM half vs half",
                  "median metric", "best metric"])


def direction():
    rows = []
    for tag, fn in (("segments matched", "direction_stability_B.csv"),
                    ("segments + annotators matched", "direction_stability_B_annmatched.csv")):
        d = pd.read_csv(R / fn)
        m = d.groupby(["year", "source", "direction"]).split_tau_mean.mean().unstack("direction")
        m = m.dropna().reset_index()
        m["gap"] = (m["en-X"] - m["X-en"]).map(f2); m["matching"] = tag
        rows.append(m)
    d = pd.concat(rows)
    return table(d, ["matching", "year", "source", "gap"],
                 ["matching", "year", "source", "split stability, en→X minus X→en"])


def budget():
    d = pd.read_csv(R / "segment_budget_dev.csv")
    d["acc"] = d.acc_untied.map(f2); d["ci"] = [ci(a, b) for a, b in zip(d.ci_lo, d.ci_hi, strict=True)]
    return table(d, ["protocol", "ratings_per_output", "acc", "ci"], ["probe", "ratings per output", "acc vs one MQM rater", "95% CI"])


def errlevel():
    d = pd.read_csv(R / "error_level_dev.csv")
    d = d[d.reference == "mqm"].copy()
    for c in ("share_x_any", "kappa_any", "char_f1", "char_p", "char_r"):
        d[c] = d[c].map(f2)
    d["f1ci"] = [ci(a, b) for a, b in zip(d.char_f1_lo, d.char_f1_hi, strict=True)]
    return table(d, ["x", "share_x_any", "kappa_any", "char_f1", "f1ci", "char_p", "char_r"],
                 ["source", "outputs with an error", "κ (has error)", "span F1", "95% CI", "precision", "recall"])


def anchoring():
    d = pd.read_csv(R / "error_level_dev.csv")
    d = d[d.reference == "ai_prefill"].copy()
    for c in ("char_f1", "char_p", "char_r"):
        d[c] = d[c].map(f2)
    return table(d, ["x", "char_f1", "char_p", "char_r"], ["annotation vs the AI pre-fill", "span F1", "precision", "recall"])


def indep():
    d = pd.read_csv(R / "independent_check_rq1.csv")
    return f"{len(d)} numbers recomputed, largest absolute difference {f2(d.abs_diff.max())}"


def loyo():
    p = R / "rq3_loyo_dev.csv"
    if not p.is_file():
        return "(not run yet)"
    d = pd.read_csv(p)
    d = d[d.testset != "MEAN"].copy()
    for c in ("tau_procedure", "tau_stratification", "tau_pooled", "gain_vs_strat"):
        d[c] = d[c].map(f2)
    d["gci"] = [ci(a, b) for a, b in zip(d.gain_vs_strat_lo, d.gain_vs_strat_hi, strict=True)]
    return table(d, ["held_out_year", "testset", "lp", "n_slices", "theta", "tau_procedure", "tau_stratification",
                     "tau_pooled", "gain_vs_strat", "gci"],
                 ["held-out year", "test set", "pair", "cheap slices", "tuned thresholds", "τ procedure",
                  "τ stratification", "τ pooled", "gain vs stratification", "95% CI"])


DOC = f"""# AmanaMT++ freeze package (for Eric K. Ringger)

AUTO-GENERATED by `scripts/freeze_package.py` from `results/*.csv`; do not hand-edit. All numbers below are
**development diagnostics** (WMT10–23). No WMT24–26 human label has been opened; the hold-back is enforced in code
(`src/amanamt/holdback.py`).

## What is being asked
1. Review the analysis rules, `notes/analysis_rules.md` (adopted by Isaac 2026-12-03, with dated pre-freeze
   corrections in §10).
2. If they are acceptable, Isaac commits and tags `freeze-2026-12` in the private repo.
3. The WMT24 final test (RQ3) then runs once, exactly as frozen. Later changes go in the deviations log.

## Changes since adoption (all logged in rules §10, "Pre-freeze corrections")
- **RQ3 comparator** (12-03): the official per-dataset WMT ranking was removed as a comparator. On an MQM test set
  it is computed from MQM, so it agrees with the target by construction. The comparator is now stratification
  alone; pooled labels are the naive floor.
- **Reproduction gate** (12-03, 12-04): an official-code check for metrics that mtme never scored with the same
  checkpoint, and a tie tolerance for floating-point-level swaps.
- **RQ1 statistic** (12-08): cross-protocol comparisons use item-grouped pairwise accuracy on **human-untied pairs**,
  without tie calibration. MQM ties a majority of within-segment system pairs while DA ties almost none. With tie
  calibration, a metric can score well under MQM by tying pairs, so the two rankings score different decisions.
  The change was made for this mechanical reason after a 20-draw smoke run. Full development results have now been
  seen under all three statistics, so no further outcome-driven change is allowed.
- **Cell rules** (12-08): matched volume for split-stability comparisons; system-name aliasing for matched outputs
  (needed for WMT16 DA vs RR); a note that the out-of-sample sensitivity is not computable for WMT17–19.
- **Two descriptive secondary outputs** (12-08): a metric trust table and segment-level label fidelity. Neither
  has tests or thresholds.

## Development diagnostics

### RQ1, MQM years: τ_b between the metric ranking under a cheap protocol and under MQM (Layer B, untied accuracy)
{rq1_dev()}

### RQ1, pre-MQM years: τ_b between the metric rankings of two protocols, cells meeting the minimums
"Split" is rater/item split stability of each source's own metric ranking (random annotator halves).
{premqm()}

### Direction (en→X vs X→en): the sign follows the amount of data
Split stability averaged over cells. With segments matched, crowd pools favour X→en, which has several times more
annotators. With annotators matched as well, en→X is ahead or level in every group. Direction alone is therefore not identified
here; matching the number of judgments per cell would be the clean control.
{direction()}

### Segment level: does a cheap label order two systems on a segment as MQM does?
Untied-pair accuracy of the cheap label against MQM (0.5 = chance), next to MQM's own rater-half agreement (a
lower bound for MQM, because halves have fewer raters) and to Layer B metrics on the same outputs (the best metric
is picked on these data, so it is optimistic).
{segfid()}

### Segment-level exchange rate (WMT23 en-de): ratings per output vs a single held-out MQM rater
Every probe is scored against the same gold (one MQM rater per output, drawn 50 times); a second MQM rater is the
expert reference point.
{budget()}

### Error level (WMT23 en-de, outputs every source labels): span agreement with official MQM
The ESA authors' release has two ESA rounds, two AI-assisted ESA rounds (ESA^AI), the AI pre-fill ESA^AI annotators
edited, and a second MQM campaign on the same outputs. A second MQM annotation agrees with official MQM no better
than plain ESA does; AI-assisted ESA agrees better, and so does the AI pre-fill on its own.
{errlevel()}

How much of the pre-fill annotators kept:
{anchoring()}

### Independent recomputation
Fresh code written from the rules text (own data join, own pair loops, scipy's τ_b) reproduces the headline
development numbers above: {indep()}.

### RQ3 dry run: leave-one-year-out on WMT20-23 (the code that runs once on WMT24)
**Decision needed before the freeze** (details in `notes/rq3_procedure_design.md`): the procedure drops or
down-weights whole protocol x year slices, so on a test set with one cheap slice it equals stratification alone by
construction. Six of the ten development pairs have one slice, and WMT24's human cheap label (en-es) is ESA only.
The WMT24 gain can therefore only differ from zero if the LLM judges are scored first (a second and third slice).
{loyo()}

## Known limits going into the freeze
- The LLM-judge metrics are not yet scored (waiting on GPU budget). They join Layer B under the rules' validity
  filters, fixed before any judge output is seen.
- The out-of-sample sensitivity is not computable for WMT17–19 (rules §6a).
- WMT25 has no per-rater MQM in the public data, so τ\\* and B\\* cannot be computed there unless the organizers share
  it (rules §10.5).
"""

if __name__ == "__main__":
    (ROOT / "notes" / "freeze_package.md").write_text(DOC)
    print("wrote notes/freeze_package.md")
